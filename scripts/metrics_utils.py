"""Shared evaluation metrics and table formatting for Part 1 & Part 2."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from tabulate import tabulate


def load_rows(csv_path: Path, split: str | None = None) -> list[dict]:
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return rows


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


def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    is_seen: np.ndarray,
    degs: np.ndarray,
) -> dict:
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

    unique_degs = sorted(set(degs))
    if len(unique_degs) > 1:
        for d in unique_degs:
            dm = (degs == d)
            results[f"Mode: {d}"] = eval_subset(labels[dm], probs[dm])
            dm_unseen = dm & ((labels == 0) | ((labels == 1) & (is_seen == 0)))
            results[f"Mode: {d} (Unseen)"] = eval_subset(labels[dm_unseen], probs[dm_unseen])

    for src in sorted(set(sources[labels == 0])):
        m = (sources == src)
        results[f"Real: {src}"] = {"n": int(m.sum()), "acc": float(accuracy_score(labels[m], probs[m] >= 0.5))}

    return results


def save_and_print_report(title: str, out_stem: str, clean_metrics: dict, deg_metrics: dict):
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
    print(f"\n=== {title} ===")
    print(md_table)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / f"{out_stem}.json", "w") as f:
        json.dump({"clean": clean_metrics, "degraded": deg_metrics}, f, indent=2)
    with open(results_dir / f"{out_stem}.md", "w") as f:
        f.write(f"# {title}\n\n{md_table}\n")
