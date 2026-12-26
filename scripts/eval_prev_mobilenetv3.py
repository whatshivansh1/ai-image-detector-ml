#!/usr/bin/env python3
"""
Evaluate the user's existing MobileNetV3-Large model from:
  https://github.com/whatshivansh1/ai-image-authenticity-detector
  (prev_repo/models/ai_image_detector.pth)
using ONLY RGB pixels (no EXIF/filename/FFT heuristic rules), on both the
clean and degraded Part 1 test sets.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from tabulate import tabulate
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BATCH_SIZE = 32
MODEL_PATH = Path("prev_repo/models/ai_image_detector.pth")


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


def load_rows(csv_path: Path, split: str = "test") -> list[dict]:
    with open(csv_path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def load_prev_model() -> nn.Module:
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    m = models.mobilenet_v3_large(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader):
    probs, labels, sources, is_seen_list, degs = [], [], [], [], []
    for imgs, y, src, seen, deg in loader:
        logits = model(imgs)
        # In prev_repo/backend/main.py: ai_prob, real_prob = probabilities[0], probabilities[1]
        p = torch.softmax(logits, dim=1)[:, 0].cpu().numpy()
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


def compute_metrics(probs, labels, sources, is_seen, degs):
    results = {}
    results["Overall (All)"] = eval_subset(labels, probs)

    seen_mask = (labels == 0) | ((labels == 1) & (is_seen == 1))
    results["Seen Generators (vs Real)"] = eval_subset(labels[seen_mask], probs[seen_mask])

    unseen_mask = (labels == 0) | ((labels == 1) & (is_seen == 0))
    results["Unseen Generators (vs Real)"] = eval_subset(labels[unseen_mask], probs[unseen_mask])

    real_mask = (labels == 0)
    for src in sorted(set(sources[labels == 1])):
        m = real_mask | (sources == src)
        gen_only = (sources == src)
        seen_flag = "Seen" if is_seen[gen_only][0] == 1 else "Unseen"
        sub = eval_subset(labels[m], probs[m])
        sub["n_fake"] = int(gen_only.sum())
        sub["fake_recall"] = float(accuracy_score(labels[gen_only], probs[gen_only] >= 0.5))
        results[f"{src} ({seen_flag})"] = sub

    for src in sorted(set(sources[labels == 0])):
        m = (sources == src)
        results[f"Real: {src}"] = {"n": int(m.sum()), "acc": float(accuracy_score(labels[m], probs[m] >= 0.5))}

    return results


def main():
    # Exact preprocessing from prev_repo/backend/main.py
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = load_prev_model()

    clean_ds = ManifestDataset(load_rows(Path("data/manifest.csv"), "test"), transform=preprocess)
    deg_ds = ManifestDataset(load_rows(Path("data/test_degraded_manifest.csv"), "test"), transform=preprocess)

    clean_loader = DataLoader(clean_ds, batch_size=BATCH_SIZE, shuffle=False)
    deg_loader = DataLoader(deg_ds, batch_size=BATCH_SIZE, shuffle=False)

    c_probs, c_y, c_src, c_seen, c_deg = predict(model, clean_loader)
    d_probs, d_y, d_src, d_seen, d_deg = predict(model, deg_loader)

    clean_metrics = compute_metrics(c_probs, c_y, c_src, c_seen, c_deg)
    deg_metrics = compute_metrics(d_probs, d_y, d_src, d_seen, d_deg)

    table_rows = []
    for key in clean_metrics:
        cm = clean_metrics[key]
        dm = deg_metrics[key]
        if "auroc" in cm:
            ci_c = f"[{cm['auroc_ci95'][0]:.3f},{cm['auroc_ci95'][1]:.3f}]"
            ci_d = f"[{dm['auroc_ci95'][0]:.3f},{dm['auroc_ci95'][1]:.3f}]"
            rec_c = f"{cm['fake_recall']:.3f}" if "fake_recall" in cm else "-"
            rec_d = f"{dm['fake_recall']:.3f}" if "fake_recall" in dm else "-"
            table_rows.append([
                key,
                f"{cm['acc']:.3f}", rec_c, f"{cm['auroc']:.3f} {ci_c}", f"{cm['tpr_at_5fpr']:.3f}",
                f"{dm['acc']:.3f}", rec_d, f"{dm['auroc']:.3f} {ci_d}", f"{dm['tpr_at_5fpr']:.3f}",
            ])
        else:
            table_rows.append([key, f"{cm['acc']:.3f}", "-", "-", "-", f"{dm['acc']:.3f}", "-", "-", "-"])

    headers = [
        "Split / Generator",
        "Clean Acc", "Clean Recall", "Clean AUROC (95% CI)", "Clean TPR@5%FPR",
        "Deg Acc", "Deg Recall", "Deg AUROC (95% CI)", "Deg TPR@5%FPR",
    ]
    md_table = tabulate(table_rows, headers=headers, tablefmt="github")
    print("\n=== Previous GitHub MobileNetV3-Large (Pixel-Only) Results ===")
    print(md_table)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "part1_prev_mobilenetv3_large.json", "w") as f:
        json.dump({"clean": clean_metrics, "degraded": deg_metrics}, f, indent=2)
    with open(results_dir / "part1_prev_mobilenetv3_large.md", "w") as f:
        f.write("# Part 1: Previous GitHub MobileNetV3-Large (Pixel-Only) Results\n\n")
        f.write(md_table + "\n")


if __name__ == "__main__":
    main()
