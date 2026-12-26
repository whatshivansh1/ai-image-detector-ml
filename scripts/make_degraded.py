#!/usr/bin/env python3
"""
Create a degraded copy of the Part 1 test set simulating real-world sharing:
  - Random crop (80%-95% of dimensions)
  - WhatsApp-style downscale/resize + JPEG compression (Q=55..72, 4:2:0 subsampling)
  - Screenshot re-save simulation (phone-width resample + second JPEG/PNG re-encode)

Reads data/manifest.csv (split == "test") and writes:
  - Degraded images under data/degraded/test/{real,fake}/
  - data/test_degraded_manifest.csv
"""

import csv
import io
import random
from pathlib import Path
from PIL import Image

SEED = 1337
MANIFEST_IN = Path("data/manifest.csv")
MANIFEST_OUT = Path("data/test_degraded_manifest.csv")
DEGRADED_ROOT = Path("data/degraded")


def degrade_image(img: Image.Image, rng: random.Random, apply_screenshot: bool) -> Image.Image:
    w, h = img.size

    # 1. Random crop (80% to 95% of width/height)
    crop_frac_w = rng.uniform(0.80, 0.95)
    crop_frac_h = rng.uniform(0.80, 0.95)
    cw = max(64, int(round(w * crop_frac_w)))
    ch = max(64, int(round(h * crop_frac_h)))
    left = rng.randint(0, max(0, w - cw))
    top = rng.randint(0, max(0, h - ch))
    img = img.crop((left, top, left + cw, top + ch))

    # 2. WhatsApp-style resize (cap longest side to 1280 or 1600, or mild downscale)
    w, h = img.size
    wa_max = rng.choice([1024, 1280, 1600])
    if max(w, h) > wa_max:
        scale = wa_max / max(w, h)
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.BILINEAR)
    elif rng.random() < 0.5:
        scale = rng.uniform(0.65, 0.90)
        img = img.resize((max(64, int(round(w * scale))), max(64, int(round(h * scale)))), Image.Resampling.BILINEAR)

    # 3. WhatsApp-style JPEG compression (4:2:0 subsampling, quality 55..72)
    buf = io.BytesIO()
    q_wa = rng.randint(55, 72)
    img.save(buf, format="JPEG", quality=q_wa, subsampling=2)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    # 4. Optional screenshot re-save simulation (50% of images)
    if apply_screenshot:
        w, h = img.size
        # Simulate screen viewport scaling (e.g., phone width 750 or 1080)
        target_w = rng.choice([750, 960, 1080])
        if w != target_w:
            scale = target_w / w
            new_h = max(64, int(round(h * scale)))
            img = img.resize((target_w, new_h), Image.Resampling.BICUBIC)
        buf2 = io.BytesIO()
        q_ss = rng.randint(70, 85)
        img.save(buf2, format="JPEG", quality=q_ss, subsampling=2)
        buf2.seek(0)
        img = Image.open(buf2).convert("RGB")

    return img


def main():
    with open(MANIFEST_IN, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]

    out_rows = []
    for idx, row in enumerate(rows):
        rng = random.Random(SEED + idx)
        src_path = Path(row["filepath"])
        img = Image.open(src_path).convert("RGB")
        apply_ss = (idx % 2 == 1)
        deg = degrade_image(img, rng, apply_screenshot=apply_ss)

        out_path = DEGRADED_ROOT / "test" / row["label_name"] / f"{src_path.stem}.jpg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        deg.save(out_path, format="JPEG", quality=85)

        new_row = dict(row)
        new_row["filepath"] = str(out_path)
        new_row["degradation"] = "whatsapp+crop+screenshot" if apply_ss else "whatsapp+crop"
        out_rows.append(new_row)

    with open(MANIFEST_OUT, "w", newline="") as f:
        fieldnames = list(out_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Generated {len(out_rows)} degraded test images -> {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
