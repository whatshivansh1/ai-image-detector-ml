#!/usr/bin/env python3
"""
Audit dataset integrity:
  1. Exact counts per split, label, and source.
  2. Zero MD5 duplicates (within-split and cross-split).
  3. Zero EXIF/metadata in clean PNGs (confirming pixel-only integrity).
  4. Resolution & file-format summary for clean vs. degraded test sets.
"""

import csv
import hashlib
from collections import Counter
from pathlib import Path
from PIL import Image


def audit_manifest(path: Path, name: str):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"=== {name} ({len(rows)} rows) ===")
    by_split_label = Counter((r["split"], r["label_name"]) for r in rows)
    for k in sorted(by_split_label):
        print(f"  {k[0]:5s} | {k[1]:4s} : {by_split_label[k]}")

    by_split_src = Counter((r["split"], r["source"], r["is_seen"]) for r in rows)
    print("  Breakdown by source:")
    for (sp, src, seen), cnt in sorted(by_split_src.items()):
        tag = "seen" if seen == "1" else "UNSEEN"
        print(f"    {sp:5s} | {src:16s} | {tag:6s} : {cnt}")

    # MD5 check
    seen_hashes = {}
    within_dups = 0
    cross_dups = 0
    exif_count = 0
    widths, heights = [], []

    for r in rows:
        p = Path(r["filepath"])
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen_hashes:
            if seen_hashes[h] == r["split"]:
                within_dups += 1
            else:
                cross_dups += 1
        else:
            seen_hashes[h] = r["split"]

        with Image.open(p) as im:
            w, h_px = im.size
            widths.append(w)
            heights.append(h_px)
            if im.getexif():
                exif_count += 1

    print(f"  MD5 duplicates -> within-split: {within_dups}, cross-split: {cross_dups}")
    print(f"  Images with EXIF metadata: {exif_count}")
    print(
        f"  Resolution -> width: min={min(widths)}, median={sorted(widths)[len(widths)//2]}, max={max(widths)} | "
        f"height: min={min(heights)}, median={sorted(heights)[len(heights)//2]}, max={max(heights)}"
    )
    assert within_dups == 0 and cross_dups == 0, "Duplicates found!"
    assert exif_count == 0, "EXIF metadata found!"


def main():
    audit_manifest(Path("data/manifest.csv"), "Clean Manifest")
    deg = Path("data/test_degraded_manifest.csv")
    if deg.exists():
        audit_manifest(deg, "Degraded Test Manifest")


if __name__ == "__main__":
    main()
