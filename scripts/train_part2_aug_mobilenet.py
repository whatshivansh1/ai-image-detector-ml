#!/usr/bin/env python3
"""
Part 2 — Idea 1: MobileNetV3-Small trained with heavy WhatsApp/crop/resize/JPEG augmentation.
Tests how much data augmentation alone improves robustness to degraded images and unseen generators.
"""

import io
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from metrics_utils import compute_metrics, load_rows, save_and_print_report

SEED = 42
BATCH_SIZE = 32
EPOCHS = 8
LR = 3e-4


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class HeavyDegradationAugment:
    """Simulates crops, WhatsApp downscale+JPEG, screenshot re-saves, and mild blur."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        # 1. Random crop (65%-100%)
        if random.random() < 0.85:
            fw = random.uniform(0.65, 1.0)
            fh = random.uniform(0.65, 1.0)
            cw = max(64, int(round(w * fw)))
            ch = max(64, int(round(h * fh)))
            left = random.randint(0, max(0, w - cw))
            top = random.randint(0, max(0, h - ch))
            img = img.crop((left, top, left + cw, top + ch))

        # 2. Random downscale + resample
        if random.random() < 0.70:
            w, h = img.size
            scale = random.uniform(0.50, 0.95)
            interp = random.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
            img = img.resize((max(64, int(round(w * scale))), max(64, int(round(h * scale)))), interp)

        # 3. Optional mild Gaussian blur
        if random.random() < 0.15:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))

        # 4. First JPEG compression (WhatsApp-like Q=40..85, 4:2:0)
        if random.random() < 0.80:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(40, 85), subsampling=2)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")

        # 5. Optional second resize + JPEG re-encode (screenshot simulation)
        if random.random() < 0.40:
            w, h = img.size
            target_w = random.choice([640, 750, 960, 1080])
            if w != target_w:
                img = img.resize((target_w, max(64, int(round(h * target_w / w)))), Image.Resampling.BICUBIC)
            buf2 = io.BytesIO()
            img.save(buf2, format="JPEG", quality=random.randint(65, 85), subsampling=2)
            buf2.seek(0)
            img = Image.open(buf2).convert("RGB")

        return img


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict], transform=None):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"]), row["source"], int(row["is_seen"]), row.get("degradation", "clean")


def build_model() -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 1)
    return model


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    probs, labels, sources, is_seen_list, degs = [], [], [], [], []
    for imgs, y, src, seen, deg in loader:
        imgs = imgs.to(device)
        p = torch.sigmoid(model(imgs).squeeze(1)).cpu().numpy()
        probs.extend(p.tolist())
        labels.extend(y.numpy().tolist())
        sources.extend(src)
        is_seen_list.extend(seen.numpy().tolist())
        degs.extend(deg)
    return np.array(probs), np.array(labels), np.array(sources), np.array(is_seen_list), np.array(degs)


def main():
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    train_tf = transforms.Compose([
        HeavyDegradationAugment(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    manifest = Path("data/manifest.csv")
    deg_manifest = Path("data/test_degraded_manifest.csv")

    train_ds = ManifestDataset(load_rows(manifest, "train"), transform=train_tf)
    val_ds = ManifestDataset(load_rows(manifest, "val"), transform=eval_tf)
    clean_ds = ManifestDataset(load_rows(manifest, "test"), transform=eval_tf)
    deg_ds = ManifestDataset(load_rows(deg_manifest, "test"), transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    clean_loader = DataLoader(clean_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    deg_loader = DataLoader(deg_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_model().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_auc = -1.0
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / "part2_mobilenetv3_aug.pt"

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for imgs, y, _, _, _ in train_loader:
            imgs = imgs.to(device)
            y = y.float().to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs).squeeze(1), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        scheduler.step()

        val_probs, val_y, _, _, _ = predict(model, val_loader, device)
        val_acc = accuracy_score(val_y, val_probs >= 0.5)
        val_auc = roc_auc_score(val_y, val_probs)
        print(
            f"Epoch {epoch}/{EPOCHS} | train_loss={total_loss/len(train_ds):.4f} "
            f"| val_acc={val_acc:.4f} | val_auroc={val_auc:.4f} | elapsed={time.time()-t0:.1f}s"
        )
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    c_probs, c_y, c_src, c_seen, c_deg = predict(model, clean_loader, device)
    d_probs, d_y, d_src, d_seen, d_deg = predict(model, deg_loader, device)

    clean_m = compute_metrics(c_probs, c_y, c_src, c_seen, c_deg)
    deg_m = compute_metrics(d_probs, d_y, d_src, d_seen, d_deg)
    save_and_print_report("Part 2 Idea 1: MobileNetV3-Small + Heavy Augmentation", "part2_mobilenetv3_aug", clean_m, deg_m)


if __name__ == "__main__":
    main()
