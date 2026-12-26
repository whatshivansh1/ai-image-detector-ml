#!/usr/bin/env python3
"""
Part 1 Baseline: MobileNetV3-Small trained on clean seen generators + real photos.
Evaluates Accuracy, Balanced Accuracy, F1, Fake Recall, TPR@5%FPR, and AUROC
(with 95% bootstrap confidence intervals) per generator, seen vs. unseen,
and by degradation mode (whatsapp+crop vs. whatsapp+crop+screenshot).
Uses ONLY RGB pixels (no metadata/filename checks).
"""

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from tabulate import tabulate
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
BATCH_SIZE = 32
EPOCHS = 6
LR = 3e-4
NUM_WORKERS = 0


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
        label = int(row["label"])
        deg = row.get("degradation", "clean")
        return img, label, row["source"], int(row["is_seen"]), deg


def load_rows(csv_path: Path, split: str | None = None) -> list[dict]:
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return rows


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
        logits = model(imgs).squeeze(1)
        p = torch.sigmoid(logits).cpu().numpy()
        probs.extend(p.tolist())
        labels.extend(y.numpy().tolist())
        sources.extend(src)
        is_seen_list.extend(seen.numpy().tolist())
        degs.extend(deg)
    return np.array(probs), np.array(labels), np.array(sources), np.array(is_seen_list), np.array(degs)


def bootstrap_auroc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = max(0, min(idx, len(tpr) - 1))
    return float(tpr[idx])


def eval_subset(y: np.ndarray, p: np.ndarray) -> dict:
    preds = (p >= 0.5).astype(int)
    auc = float(roc_auc_score(y, p))
    lo, hi = bootstrap_auroc_ci(y, p)
    return {
        "n": int(len(y)),
        "acc": float(accuracy_score(y, preds)),
        "bal_acc": float(balanced_accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds)),
        "tpr_at_5fpr": tpr_at_fpr(y, p, 0.05),
        "auroc": auc,
        "auroc_ci95": [lo, hi],
    }


def compute_metrics(probs: np.ndarray, labels: np.ndarray, sources: np.ndarray, is_seen: np.ndarray, degs: np.ndarray) -> dict:
    results = {}
    results["Overall (All)"] = eval_subset(labels, probs)

    seen_mask = (labels == 0) | ((labels == 1) & (is_seen == 1))
    results["Seen Generators (vs Real)"] = eval_subset(labels[seen_mask], probs[seen_mask])

    unseen_mask = (labels == 0) | ((labels == 1) & (is_seen == 0))
    results["Unseen Generators (vs Real)"] = eval_subset(labels[unseen_mask], probs[unseen_mask])

    # Per-generator (each generator's fake vs all test real)
    real_mask = (labels == 0)
    for src in sorted(set(sources[labels == 1])):
        m = real_mask | (sources == src)
        gen_only = (sources == src)
        seen_flag = "Seen" if is_seen[gen_only][0] == 1 else "Unseen"
        sub = eval_subset(labels[m], probs[m])
        sub["n_fake"] = int(gen_only.sum())
        sub["fake_recall"] = float(accuracy_score(labels[gen_only], probs[gen_only] >= 0.5))
        results[f"{src} ({seen_flag})"] = sub

    # Per-degradation mode (if applicable)
    unique_degs = sorted(set(degs))
    if len(unique_degs) > 1:
        for d in unique_degs:
            dm = (degs == d)
            results[f"Mode: {d}"] = eval_subset(labels[dm], probs[dm])
            dm_unseen = dm & ((labels == 0) | ((labels == 1) & (is_seen == 0)))
            results[f"Mode: {d} (Unseen)"] = eval_subset(labels[dm_unseen], probs[dm_unseen])

    # Per real source (Real accuracy = 1 - FPR)
    for src in sorted(set(sources[labels == 0])):
        m = (sources == src)
        results[f"Real: {src}"] = {
            "n": int(m.sum()),
            "acc": float(accuracy_score(labels[m], probs[m] >= 0.5)),
        }

    return results


def main():
    set_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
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
    test_clean_ds = ManifestDataset(load_rows(manifest, "test"), transform=eval_tf)
    test_deg_ds = ManifestDataset(load_rows(deg_manifest, "test"), transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    clean_loader = DataLoader(test_clean_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    deg_loader = DataLoader(test_deg_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = build_model().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val_auc = -1.0
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / "mobilenetv3_baseline.pt"

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for imgs, y, _, _, _ in train_loader:
            imgs = imgs.to(device)
            y = y.float().to(device)
            optimizer.zero_grad()
            logits = model(imgs).squeeze(1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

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

    clean_metrics = compute_metrics(c_probs, c_y, c_src, c_seen, c_deg)
    deg_metrics = compute_metrics(d_probs, d_y, d_src, d_seen, d_deg)

    # Main comparison table
    table_rows = []
    for key in clean_metrics:
        cm = clean_metrics[key]
        dm = deg_metrics.get(key)
        if "auroc" in cm:
            ci_c = f"[{cm['auroc_ci95'][0]:.3f},{cm['auroc_ci95'][1]:.3f}]"
            ci_d = f"[{dm['auroc_ci95'][0]:.3f},{dm['auroc_ci95'][1]:.3f}]"
            rec_c = f"{cm['fake_recall']:.3f}" if "fake_recall" in cm else "-"
            rec_d = f"{dm['fake_recall']:.3f}" if "fake_recall" in dm else "-"
            table_rows.append([
                key,
                f"{cm['acc']:.3f}",
                rec_c,
                f"{cm['auroc']:.3f} {ci_c}",
                f"{cm['tpr_at_5fpr']:.3f}",
                f"{dm['acc']:.3f}",
                rec_d,
                f"{dm['auroc']:.3f} {ci_d}",
                f"{dm['tpr_at_5fpr']:.3f}",
            ])
        else:
            table_rows.append([
                key, f"{cm['acc']:.3f}", "-", "-", "-",
                f"{dm['acc']:.3f}", "-", "-", "-",
            ])

    headers = [
        "Split / Generator",
        "Clean Acc", "Clean Recall", "Clean AUROC (95% CI)", "Clean TPR@5%FPR",
        "Deg Acc", "Deg Recall", "Deg AUROC (95% CI)", "Deg TPR@5%FPR",
    ]
    md_table = tabulate(table_rows, headers=headers, tablefmt="github")

    # Degradation mode breakdown table
    deg_mode_rows = []
    for key, dm in deg_metrics.items():
        if key.startswith("Mode: "):
            ci = f"[{dm['auroc_ci95'][0]:.3f},{dm['auroc_ci95'][1]:.3f}]"
            deg_mode_rows.append([
                key.replace("Mode: ", ""),
                dm["n"],
                f"{dm['acc']:.3f}",
                f"{dm['bal_acc']:.3f}",
                f"{dm['auroc']:.3f} {ci}",
                f"{dm['tpr_at_5fpr']:.3f}",
            ])
    deg_mode_table = tabulate(
        deg_mode_rows,
        headers=["Degradation Mode", "N", "Acc", "Bal Acc", "AUROC (95% CI)", "TPR@5%FPR"],
        tablefmt="github",
    )

    print("\n=== Part 1: MobileNetV3-Small Baseline Results ===")
    print(md_table)
    print("\n=== Degradation Mode Breakdown ===")
    print(deg_mode_table)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "part1_baseline.json", "w") as f:
        json.dump({"clean": clean_metrics, "degraded": deg_metrics}, f, indent=2)
    with open(results_dir / "part1_baseline.md", "w") as f:
        f.write("# Part 1: MobileNetV3-Small Baseline Results\n\n")
        f.write(md_table + "\n\n")
        f.write("## Degradation Mode Breakdown\n\n")
        f.write(deg_mode_table + "\n")


if __name__ == "__main__":
    main()
