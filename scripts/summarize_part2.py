#!/usr/bin/env python3
"""
Save the best Part 2 Teacher (Frozen CLIP ViT-B-16 + StandardScaler + Linear Probe)
as a PyTorch checkpoint for Part 3 distillation, and generate a unified Part 1 vs Part 2
comparison table (Markdown + PNG).
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate


def save_clip_teacher():
    tr1 = np.load("checkpoints/feat_train_clean.npz")
    tr2 = np.load("checkpoints/feat_train_aug.npz")
    X_tr = np.vstack([tr1["clip"], tr2["clip"]])
    y_tr = np.concatenate([tr1["y"], tr2["y"]])

    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=0.005, max_iter=1000, random_state=42).fit(scaler.transform(X_tr), y_tr)

    # Fold StandardScaler + LogisticRegression into a single PyTorch Linear(512, 1)
    w = clf.coef_[0] / scaler.scale_
    b = clf.intercept_[0] - np.sum(clf.coef_[0] * scaler.mean_ / scaler.scale_)

    head = nn.Linear(X_tr.shape[1], 1)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(w.astype(np.float32)).unsqueeze(0))
        head.bias.copy_(torch.tensor([float(b)], dtype=torch.float32))

    torch.save({"head_state_dict": head.state_dict(), "clip_arch": "ViT-B-16", "pretrained": "openai"}, "checkpoints/part2_clip_teacher.pt")
    print("Saved PyTorch CLIP teacher head -> checkpoints/part2_clip_teacher.pt")


def build_comparison():
    models = [
        ("Prev GitHub MobileNetV3-Large (Part 1)", "results/part1_prev_mobilenetv3_large.json"),
        ("In-Domain MobileNetV3-Small (Part 1)", "results/part1_baseline.json"),
        ("Idea 1: MobileNetV3-Small + Heavy Aug", "results/part2_mobilenetv3_aug.json"),
        ("Idea 3A: Frequency-Only (2D FFT)", "results/part2_fft_only.json"),
        ("Idea 2B: Frozen DINOv2 ViT-B/14", "results/part2_dinov2_vitb14.json"),
        ("Idea 3B: Fused CLIP + DINOv2 + FFT", "results/part2_fused_clip_dinov2_fft.json"),
        ("Idea 2A: Frozen CLIP ViT-B-16 (Best)", "results/part2_clip_vitb16.json"),
    ]

    rows = []
    for name, path in models:
        with open(path) as f:
            d = json.load(f)
        c, dg = d["clean"], d["degraded"]
        rows.append([
            name,
            f"{c['Seen Generators (vs Real)']['auroc']:.3f}",
            f"{dg['Seen Generators (vs Real)']['auroc']:.3f}",
            f"{c['Unseen Generators (vs Real)']['auroc']:.3f}",
            f"{dg['Unseen Generators (vs Real)']['auroc']:.3f}",
            f"{dg['Midjourney (Unseen)']['auroc']:.3f}",
            f"{dg['Flux (Unseen)']['auroc']:.3f}",
            f"{dg['Overall (All)']['auroc']:.3f}",
            f"{dg['Overall (All)']['acc']:.3f}",
        ])

    headers = [
        "Model",
        "Seen Clean AUC",
        "Seen Deg AUC",
        "Unseen Clean AUC",
        "Unseen Deg AUC",
        "Deg Midjourney",
        "Deg Flux",
        "Overall Deg AUC",
        "Overall Deg Acc",
    ]
    md = tabulate(rows, headers=headers, tablefmt="github")
    print("\n=== Part 1 vs. Part 2 Comparison ===")
    print(md)
    with open("results/part2_comparison.md", "w") as f:
        f.write("# Part 1 vs. Part 2 Model Comparison\n\n" + md + "\n")

    # Render PNG
    def load_font(paths, size):
        for fp in paths:
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
        return ImageFont.load_default()

    f_title = load_font(["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"], 26)
    f_sub = load_font(["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"], 16)
    f_hdr = load_font(["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"], 15)
    f_cell = load_font(["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"], 15)
    f_bold = load_font(["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"], 15)

    col_w = [305, 130, 125, 145, 145, 130, 110, 135, 130]
    pad_x, pad_y = 28, 24
    W = sum(col_w) + 2 * pad_x
    row_h, hdr_h, title_h, foot_h = 42, 46, 76, 40
    H = pad_y * 2 + title_h + hdr_h + len(rows) * row_h + foot_h

    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    draw.text((pad_x, pad_y), "Part 2 Results: Beating the Baseline on Unseen & Degraded Images", fill="#0F172A", font=f_title)
    draw.text((pad_x, pad_y + 36), "Target: Unseen Degraded AUROC > 0.90 (Midjourney + FLUX.1-dev after WhatsApp JPEG, crop, resize & screenshot)", fill="#475569", font=f_sub)

    y0 = pad_y + title_h
    draw.rectangle([pad_x, y0, pad_x + sum(col_w), y0 + hdr_h], fill="#0F4C81")
    cx = pad_x
    for i, h in enumerate(headers):
        draw.text((cx + 10, y0 + 14), h, fill="#FFFFFF", font=f_hdr)
        cx += col_w[i]

    for idx, r in enumerate(rows):
        ry = y0 + hdr_h + idx * row_h
        is_best = idx == len(rows) - 1
        bg = "#ECFDF5" if is_best else ("#F8FAFC" if idx % 2 == 1 else "#FFFFFF")
        draw.rectangle([pad_x, ry, pad_x + sum(col_w), ry + row_h], fill=bg)
        draw.line([pad_x, ry + row_h, pad_x + sum(col_w), ry + row_h], fill="#CBD5E1", width=1)
        cx = pad_x
        for ci, val in enumerate(r):
            font = f_bold if (is_best or ci == 4) else f_cell
            color = "#065F46" if (is_best and ci in (0, 3, 4)) else ("#B91C1C" if (ci == 4 and float(val) < 0.80) else "#0F172A")
            draw.text((cx + (10 if ci == 0 else 22), ry + 12), val, fill=color, font=font)
            cx += col_w[ci]

    draw.rectangle([pad_x, y0, pad_x + sum(col_w), y0 + hdr_h + len(rows) * row_h], outline="#94A3B8", width=2)
    draw.text((pad_x, y0 + hdr_h + len(rows) * row_h + 12), "Frozen CLIP ViT-B-16 + Linear Probe (Clean+Aug, C=0.005) reaches 0.913 AUROC on degraded unseen generators (0.965 clean), exceeding the 0.90 target.", fill="#334155", font=f_sub)
    img.save("results/part2_comparison.png", format="PNG")
    print("Saved results/part2_comparison.png")


if __name__ == "__main__":
    save_clip_teacher()
    build_comparison()
