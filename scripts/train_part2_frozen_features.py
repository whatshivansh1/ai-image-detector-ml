#!/usr/bin/env python3
"""
Part 2 — Ideas 2 & 3:
  - Idea 2: Frozen Foundation Model Features (CLIP ViT-B-16 and DINOv2 ViT-B/14)
            extracted from clean + heavily-augmented training images, with a
            regularized linear / MLP classifier on top.
  - Idea 3: Frequency-Domain (2D FFT radial/azimuthal power spectrum) features
            evaluated alone and fused with CLIP + DINOv2.

Features are cached in checkpoints/features_*.npz so sweeps take < 5 seconds.
Uses ONLY RGB pixels (no metadata/filename checks).
"""

import io
import json
import random
import time
from pathlib import Path

import numpy as np
import open_clip
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from metrics_utils import compute_metrics, load_rows, save_and_print_report

SEED = 42
BATCH_SIZE = 32
CACHE_DIR = Path("checkpoints")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def heavy_augment_pil(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    if rng.random() < 0.85:
        fw = rng.uniform(0.70, 0.95)
        fh = rng.uniform(0.70, 0.95)
        cw, ch = max(64, int(round(w * fw))), max(64, int(round(h * fh)))
        left = rng.randint(0, max(0, w - cw))
        top = rng.randint(0, max(0, h - ch))
        img = img.crop((left, top, left + cw, top + ch))
    w, h = img.size
    if rng.random() < 0.70:
        scale = rng.uniform(0.55, 0.95)
        img = img.resize((max(64, int(round(w * scale))), max(64, int(round(h * scale)))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(45, 80), subsampling=2)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    if rng.random() < 0.45:
        w, h = img.size
        tw = rng.choice([750, 960, 1080])
        img = img.resize((tw, max(64, int(round(h * tw / w)))), Image.Resampling.BICUBIC)
        buf2 = io.BytesIO()
        img.save(buf2, format="JPEG", quality=rng.randint(68, 85), subsampling=2)
        buf2.seek(0)
        img = Image.open(buf2).convert("RGB")
    return img


def extract_fft_features(img: Image.Image, size: int = 128, n_bins: int = 32) -> np.ndarray:
    """Compute azimuthally averaged 2D FFT log-power spectrum + high/low freq & cardinal ratios."""
    gray = np.asarray(img.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gray = gray - gray.mean()
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(f))

    cy, cx = size // 2, size // 2
    y, x = np.ogrid[:size, :size]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_r = size // 2

    bins = np.linspace(1, max_r, n_bins + 1)
    radial = np.zeros(n_bins, dtype=np.float32)
    for i in range(n_bins):
        mask = (r >= bins[i]) & (r < bins[i + 1])
        radial[i] = mag[mask].mean() if mask.any() else 0.0

    # Normalize radial profile + add cardinal-axis vs diagonal energy ratio
    cardinal = (np.abs(x - cx) <= 2) | (np.abs(y - cy) <= 2)
    band = (r > 8) & (r <= 56)
    card_e = mag[band & cardinal].mean()
    diag_e = mag[band & (~cardinal)].mean()
    low_e = mag[r <= 14].mean()
    high_e = mag[(r > 18) & (r <= 56)].mean()

    feat = np.concatenate([
        radial,
        np.array([card_e / (diag_e + 1e-6), high_e / (low_e + 1e-6), mag.std()], dtype=np.float32),
    ])
    return feat


class DualBackboneDataset(Dataset):
    def __init__(self, rows: list[dict], clip_tf, dino_tf, augment_copy: bool = False, seed: int = 42):
        self.rows = rows
        self.clip_tf = clip_tf
        self.dino_tf = dino_tf
        self.augment_copy = augment_copy
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        if self.augment_copy:
            img = heavy_augment_pil(img, random.Random(self.seed + idx))
        clip_x = self.clip_tf(img)
        dino_x = self.dino_tf(img)
        fft_x = extract_fft_features(img)
        return (
            clip_x,
            dino_x,
            torch.from_numpy(fft_x),
            int(row["label"]),
            row["source"],
            int(row["is_seen"]),
            row.get("degradation", "clean"),
        )


@torch.no_grad()
def extract_split(rows, clip_model, dino_model, clip_tf, dino_tf, device, augment_copy=False, desc=""):
    ds = DualBackboneDataset(rows, clip_tf, dino_tf, augment_copy=augment_copy)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    clip_feats, dino_feats, fft_feats = [], [], []
    labels, sources, is_seen, degs = [], [], [], []
    t0 = time.time()
    for i, (cx, dx, fx, y, src, seen, deg) in enumerate(loader):
        cx = cx.to(device)
        dx = dx.to(device)
        cf = clip_model.encode_image(cx)
        cf = cf / cf.norm(dim=-1, keepdim=True)
        df = dino_model(dx)
        df = df / df.norm(dim=-1, keepdim=True)
        clip_feats.append(cf.cpu().numpy().astype(np.float32))
        dino_feats.append(df.cpu().numpy().astype(np.float32))
        fft_feats.append(fx.numpy().astype(np.float32))
        labels.extend(y.numpy().tolist())
        sources.extend(src)
        is_seen.extend(seen.numpy().tolist())
        degs.extend(deg)
        if (i + 1) % 20 == 0 or (i + 1) == len(loader):
            print(f"  [{desc}] batch {i+1}/{len(loader)} ({time.time()-t0:.1f}s)")
    return (
        np.vstack(clip_feats),
        np.vstack(dino_feats),
        np.vstack(fft_feats),
        np.array(labels),
        np.array(sources),
        np.array(is_seen),
        np.array(degs),
    )


def load_or_extract(cache_name: str, rows, clip_model, dino_model, clip_tf, dino_tf, device, augment_copy=False):
    path = CACHE_DIR / f"{cache_name}.npz"
    if path.exists():
        print(f"Loading cached features: {path}")
        d = np.load(path, allow_pickle=False)
        return d["clip"], d["dino"], d["fft"], d["y"], d["src"], d["seen"], d["deg"]
    c, d_f, f, y, src, seen, deg = extract_split(
        rows, clip_model, dino_model, clip_tf, dino_tf, device, augment_copy=augment_copy, desc=cache_name
    )
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez(path, clip=c, dino=d_f, fft=f, y=y, src=src, seen=seen, deg=deg)
    return c, d_f, f, y, src, seen, deg


def fit_and_eval_logreg(X_tr, y_tr, X_val, y_val, X_c, y_c, src_c, seen_c, deg_c, X_d, y_d, src_d, seen_d, deg_d, title, stem):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    best_c, best_auc = 1.0, -1.0
    from sklearn.metrics import roc_auc_score
    for c_val in [0.003, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
        clf = LogisticRegression(C=c_val, max_iter=1000, random_state=SEED)
        clf.fit(X_tr_s, y_tr)
        val_p = clf.predict_proba(X_val_s)[:, 1]
        auc = roc_auc_score(y_val, val_p)
        if auc > best_auc:
            best_auc = auc
            best_c = c_val

    clf = LogisticRegression(C=best_c, max_iter=1000, random_state=SEED)
    clf.fit(X_tr_s, y_tr)
    print(f"\n[{title}] best C={best_c}, val_auroc={best_auc:.4f}")

    p_c = clf.predict_proba(scaler.transform(X_c))[:, 1]
    p_d = clf.predict_proba(scaler.transform(X_d))[:, 1]

    cm = compute_metrics(p_c, y_c, src_c, seen_c, deg_c)
    dm = compute_metrics(p_d, y_d, src_d, seen_d, deg_d)
    save_and_print_report(title, stem, cm, dm)
    return p_c, p_d


def main():
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load frozen CLIP ViT-B-16 (OpenAI pretrained with QuickGELU)
    clip_model, _, clip_tf = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="openai", quick_gelu=True, device=device
    )
    clip_model.eval()

    # Load frozen DINOv2 ViT-B/14 at 224x224 (timm interpolates pos_embed cleanly, 5x faster on CPU)
    dino_model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(device)
    dino_model.eval()
    dino_cfg = timm.data.resolve_model_data_config(dino_model)
    dino_cfg["input_size"] = (3, 224, 224)
    dino_tf = timm.data.create_transform(**dino_cfg, is_training=False)

    manifest = Path("data/manifest.csv")
    deg_manifest = Path("data/test_degraded_manifest.csv")
    train_rows = load_rows(manifest, "train")
    val_rows = load_rows(manifest, "val")
    clean_rows = load_rows(manifest, "test")
    deg_rows = load_rows(deg_manifest, "test")

    # Extract/load clean + heavily-augmented training features
    tr_c1, tr_d1, tr_f1, tr_y1, _, _, _ = load_or_extract("feat_train_clean", train_rows, clip_model, dino_model, clip_tf, dino_tf, device, augment_copy=False)
    tr_c2, tr_d2, tr_f2, tr_y2, _, _, _ = load_or_extract("feat_train_aug", train_rows, clip_model, dino_model, clip_tf, dino_tf, device, augment_copy=True)

    val_c, val_d, val_f, val_y, _, _, _ = load_or_extract("feat_val", val_rows, clip_model, dino_model, clip_tf, dino_tf, device, augment_copy=False)
    tc_c, tc_d, tc_f, tc_y, tc_src, tc_seen, tc_deg = load_or_extract("feat_test_clean", clean_rows, clip_model, dino_model, clip_tf, dino_tf, device, augment_copy=False)
    td_c, td_d, td_f, td_y, td_src, td_seen, td_deg = load_or_extract("feat_test_deg", deg_rows, clip_model, dino_model, clip_tf, dino_tf, device, augment_copy=False)

    tr_c = np.vstack([tr_c1, tr_c2])
    tr_d = np.vstack([tr_d1, tr_d2])
    tr_f = np.vstack([tr_f1, tr_f2])
    tr_y = np.concatenate([tr_y1, tr_y2])

    # Idea 2A: Frozen CLIP ViT-B-16
    fit_and_eval_logreg(
        tr_c, tr_y, val_c, val_y,
        tc_c, tc_y, tc_src, tc_seen, tc_deg,
        td_c, td_y, td_src, td_seen, td_deg,
        "Part 2 Idea 2A: Frozen CLIP ViT-B-16 + Linear Probe (Clean+Aug Train)",
        "part2_clip_vitb16",
    )

    # Idea 2B: Frozen DINOv2 ViT-B/14
    fit_and_eval_logreg(
        tr_d, tr_y, val_d, val_y,
        tc_d, tc_y, tc_src, tc_seen, tc_deg,
        td_d, td_y, td_src, td_seen, td_deg,
        "Part 2 Idea 2B: Frozen DINOv2 ViT-B/14 + Linear Probe (Clean+Aug Train)",
        "part2_dinov2_vitb14",
    )

    # Idea 3A: Frequency-only (2D FFT Radial Profile)
    fit_and_eval_logreg(
        tr_f, tr_y, val_f, val_y,
        tc_f, tc_y, tc_src, tc_seen, tc_deg,
        td_f, td_y, td_src, td_seen, td_deg,
        "Part 2 Idea 3A: Frequency-Only (2D FFT Radial Spectrum)",
        "part2_fft_only",
    )

    # Idea 3B: Fused CLIP + DINOv2 + 2D FFT
    tr_all = np.hstack([tr_c, tr_d, tr_f])
    val_all = np.hstack([val_c, val_d, val_f])
    tc_all = np.hstack([tc_c, tc_d, tc_f])
    td_all = np.hstack([td_c, td_d, td_f])
    fit_and_eval_logreg(
        tr_all, tr_y, val_all, val_y,
        tc_all, tc_y, tc_src, tc_seen, tc_deg,
        td_all, td_y, td_src, td_seen, td_deg,
        "Part 2 Idea 3B: Fused CLIP + DINOv2 + 2D FFT (Teacher)",
        "part2_fused_clip_dinov2_fft",
    )


if __name__ == "__main__":
    main()
