#!/usr/bin/env python3
"""
Build the Part 1 honest train/val/test dataset from public HuggingFace datasets.

Generators (6 total, including 1 GAN):
  Seen (train + val + test): BigGAN (GAN), SD15, ADM, VQDM
  Unseen (test only):        Midjourney, Flux

Real photos (multi-source):
  Real_GenImage   (TheKernel01/Tiny-GenImage Real)
  Real_COCO       (phiyodr/coco2017)
  Real_OpenImages (bitmind/open-images-v7)
  Real_iPhone     (ArkaMukherjee/iphone16-dataset, test-only, deduplicated)

All images are decoded to RGB, capped at max side 1024px (preserving aspect ratio),
and saved as metadata-free PNGs in data/clean/{split}/{label}/ with a manifest CSV.
Global MD5 deduplication guarantees zero cross-split or within-split duplicates.
"""

import csv
import hashlib
import io
import json
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PIL import Image

SEED = 42
DATA_DIR = Path("data/clean")
MANIFEST_PATH = Path("data/manifest.csv")
URL_CACHE_PATH = Path("data/url_cache_v2.json")
MAX_SIDE = 1024

TINY_GENIMAGE_MAP = {
    0: "Real_GenImage",
    1: "ADM",
    2: "BigGAN",
    3: "GLIDE",
    4: "Midjourney",
    5: "SD14",
    6: "SD15",
    7: "VQDM",
    8: "Wukong",
}


def fetch_json(url: str, retries: int = 6) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ai-detector-bench/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                time.sleep(0.35)
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if attempt == retries - 1:
                raise
            time.sleep((5 * (attempt + 1)) if e.code == 429 else (1.5 * (attempt + 1)))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))


def download_and_save(src_url: str, out_path: Path) -> bool:
    if out_path.exists():
        try:
            with Image.open(out_path) as im:
                im.load()
            return True
        except Exception:
            out_path.unlink(missing_ok=True)
    for attempt in range(4):
        try:
            req = urllib.request.Request(src_url, headers={"User-Agent": "ai-detector-bench/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = img.size
            if max(w, h) > MAX_SIDE:
                scale = MAX_SIDE / max(w, h)
                img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(".tmp.png")
            img.save(tmp_path, format="PNG", optimize=False)
            tmp_path.replace(out_path)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return False
            if attempt == 3:
                return False
            time.sleep((4 * (attempt + 1)) if e.code == 429 else (1.5 * (attempt + 1)))
        except Exception:
            if attempt == 3:
                return False
            time.sleep(1.5 * (attempt + 1))
    return False


def collect_tiny_genimage(targets: dict[str, int], split: str = "train", start_offset: int = 0) -> dict[str, list[str]]:
    collected = {k: [] for k in targets}
    offset = start_offset
    batch = 100
    while any(len(collected[k]) < targets[k] for k in targets):
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=TheKernel01/Tiny-GenImage&config=default&split={split}"
            f"&offset={offset}&length={batch}"
        )
        data = fetch_json(url)
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r["row"]
            gen_name = TINY_GENIMAGE_MAP.get(row["generator"])
            if gen_name in collected and len(collected[gen_name]) < targets[gen_name]:
                collected[gen_name].append(row["image"]["src"])
        offset += len(rows)
        if offset > 28000:
            break
    return collected


def collect_flux(target_count: int) -> list[str]:
    return collect_url_column("LukasT9/Flux-1-Dev-Images-1k", "train", "image", target_count)


def collect_url_column(dataset: str, split: str, col: str, target_count: int, offset_start: int = 0) -> list[str]:
    urls = []
    offset = offset_start
    batch = 100
    while len(urls) < target_count:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config=default&split={split}"
            f"&offset={offset}&length={batch}"
        )
        try:
            data = fetch_json(url)
        except Exception:
            break
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            val = r["row"].get(col)
            if isinstance(val, dict) and "src" in val:
                urls.append(val["src"])
            elif isinstance(val, str) and val.startswith("http"):
                urls.append(val)
            if len(urls) >= target_count:
                break
        offset += len(rows)
        if offset > offset_start + 5000:
            break
    return urls[:target_count]


def main():
    random.seed(SEED)
    v1_cache_path = Path("data/url_cache.json")
    if URL_CACHE_PATH.exists():
        print(f"Loading cached URLs from {URL_CACHE_PATH}...")
        with open(URL_CACHE_PATH) as f:
            cache = json.load(f)
    else:
        cache = {}
        if v1_cache_path.exists():
            print(f"Reusing Tiny-GenImage/Flux/iPhone URLs from {v1_cache_path}...")
            with open(v1_cache_path) as f:
                v1 = json.load(f)
            cache["tg_train"] = v1["tg_train"]
            cache["tg_test"] = v1["tg_test"]
            cache["flux_urls"] = collect_flux(100)
            cache["iphone_test_urls"] = v1["iphone_test_urls"]
        else:
            cache["tg_train"] = collect_tiny_genimage(
                {"Real_GenImage": 720, "BigGAN": 300, "SD15": 300, "ADM": 300, "VQDM": 300},
                split="train",
            )
            cache["tg_test"] = collect_tiny_genimage(
                {"Real_GenImage": 200, "BigGAN": 100, "SD15": 100, "ADM": 100, "VQDM": 100, "Midjourney": 100},
                split="validation",
            )
            cache["flux_urls"] = collect_flux(100)
            cache["iphone_test_urls"] = collect_url_column("ArkaMukherjee/iphone16-dataset", "test", "image", 50)

        print("Collecting COCO2017, OpenImages-v7, and DALLE3 URLs...")
        cache["coco_urls"] = collect_url_column("phiyodr/coco2017", "train", "coco_url", 800)
        cache["openimages_urls"] = collect_url_column("bitmind/open-images-v7", "train", "url", 350)
        cache["dalle3_urls"] = collect_url_column("ehristoforu/dalle-3-images", "train", "image", 420)
        print(
            f"Collected COCO={len(cache['coco_urls'])}, OpenImages={len(cache['openimages_urls'])}, DALLE3={len(cache['dalle3_urls'])}"
        )
        URL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(URL_CACHE_PATH, "w") as f:
            json.dump(cache, f)

    # Remove old Real_iPhone from train/val if present from v1
    for old_split in ("train", "val"):
        for p in (DATA_DIR / old_split / "real").glob("Real_iPhone_*.png"):
            p.unlink(missing_ok=True)

    plan = []

    def add_items(urls, split, label_str, source, is_seen):
        for i, u in enumerate(urls):
            out_path = DATA_DIR / split / label_str / f"{source}_{i:04d}.png"
            plan.append((u, out_path, split, label_str, source, is_seen))

    # Fake Seen (Train 250 each = 1250, Val 50 each = 250, Test 100 each = 500)
    for gen in ["BigGAN", "SD15", "ADM", "VQDM"]:
        u = cache["tg_train"][gen]
        add_items(u[:250], "train", "fake", gen, True)
        add_items(u[250:300], "val", "fake", gen, True)
        add_items(cache["tg_test"][gen][:100], "test", "fake", gen, True)

    d3 = cache["dalle3_urls"]
    add_items(d3[:250], "train", "fake", "DALLE3", True)
    add_items(d3[250:300], "val", "fake", "DALLE3", True)
    add_items(d3[300:400], "test", "fake", "DALLE3", True)

    # Fake Unseen (Test only: 100 each = 200)
    add_items(cache["tg_test"]["Midjourney"][:100], "test", "fake", "Midjourney", False)
    add_items(cache["flux_urls"][:100], "test", "fake", "Flux", False)

    # Real (Train 1250, Val 250, Test 410)
    add_items(cache["tg_train"]["Real_GenImage"][:600], "train", "real", "Real_GenImage", True)
    add_items(cache["tg_train"]["Real_GenImage"][600:720], "val", "real", "Real_GenImage", True)
    add_items(cache["tg_test"]["Real_GenImage"][:200], "test", "real", "Real_GenImage", True)

    coco = cache["coco_urls"]
    add_items(coco[:500], "train", "real", "Real_COCO", True)
    add_items(coco[500:600], "val", "real", "Real_COCO", True)
    add_items(coco[600:720], "test", "real", "Real_COCO", True)

    oi = cache["openimages_urls"]
    add_items(oi[:180], "train", "real", "Real_OpenImages", True)
    add_items(oi[180:220], "val", "real", "Real_OpenImages", True)
    add_items(oi[220:320], "test", "real", "Real_OpenImages", True)

    print(f"Ensuring {len(plan)} candidate images are downloaded...")
    downloaded = []
    for p in sorted((DATA_DIR / "test" / "real").glob("Real_Camera_*.png")):
        downloaded.append({
            "filepath": str(p),
            "split": "test",
            "label": 0,
            "label_name": "real",
            "source": "Real_Camera",
            "is_seen": 1,
        })
    failed = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(download_and_save, item[0], item[1]): item for item in plan}
        for i, fut in enumerate(as_completed(futures), 1):
            src_url, out_path, split, label_str, source, is_seen = futures[fut]
            if fut.result():
                downloaded.append({
                    "filepath": str(out_path),
                    "split": split,
                    "label": 1 if label_str == "fake" else 0,
                    "label_name": label_str,
                    "source": source,
                    "is_seen": int(is_seen),
                })
            else:
                failed += 1
            if i % 500 == 0 or i == len(plan):
                print(f"  Progress: {i}/{len(plan)} (ok={len(downloaded)}, failed={failed})")

    split_priority = {"test": 0, "val": 1, "train": 2}
    downloaded.sort(key=lambda r: (split_priority[r["split"]], r["label_name"], r["filepath"]))

    seen_md5 = set()
    unique_rows = []
    dup_removed = 0
    for r in downloaded:
        h = hashlib.md5(Path(r["filepath"]).read_bytes()).hexdigest()
        if h in seen_md5:
            dup_removed += 1
            continue
        seen_md5.add(h)
        unique_rows.append(r)

    quotas = {
        ("train", "Real_COCO"): 500,
        ("val", "Real_COCO"): 100,
        ("test", "Real_COCO"): 100,
        ("train", "Real_OpenImages"): 150,
        ("val", "Real_OpenImages"): 30,
        ("test", "Real_OpenImages"): 80,
    }
    counts = {}
    final_rows = []
    for r in unique_rows:
        key = (r["split"], r["source"])
        if key in quotas:
            c = counts.get(key, 0)
            if c >= quotas[key]:
                continue
            counts[key] = c + 1
        final_rows.append(r)

    final_rows.sort(key=lambda r: (r["split"], r["label_name"], r["filepath"]))
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "split", "label", "label_name", "source", "is_seen"])
        writer.writeheader()
        writer.writerows(final_rows)

    print(f"Deduplication removed {dup_removed} duplicates. Final manifest: {len(final_rows)} images.")


if __name__ == "__main__":
    main()
