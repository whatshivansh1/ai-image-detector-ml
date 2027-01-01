# Robust AI-Generated Image Detector (Part 1 Baseline)

Pixel-only AI-generated image detection benchmarked across **7 generators** (5 seen including 1 GAN + DALL-E 3, and 2 completely unseen: Midjourney & FLUX.1-dev) and **4 real photo sources**, evaluated on both **clean** and **WhatsApp/screenshot-degraded** test sets.

## 1. Dataset Composition (Audited)

All images are decoded to RGB pixels only (0 EXIF metadata, 0 within-split or cross-split MD5 duplicates, verified by `scripts/audit_dataset.py`).

| Split | Fake (Seen) | Fake (Unseen) | Real | Total |
|---|---|---|---|---|
| **Train** | 1,250 (`BigGAN`, `SD15`, `ADM`, `VQDM`, `DALLE3` × 250) | 0 | 1,080 (`Real_GenImage` 600 + `Real_COCO` 330 + `Real_OpenImages` 150) | **2,330** |
| **Val** | 249 (`BigGAN`, `SD15`, `ADM`, `VQDM` × 50 + `DALLE3` 49) | 0 | 250 (`Real_GenImage` 120 + `Real_COCO` 100 + `Real_OpenImages` 30) | **499** |
| **Test (Clean & Degraded)** | 500 (`BigGAN`, `SD15`, `ADM`, `VQDM`, `DALLE3` × 100) | 200 (`Midjourney` 100 + `Flux` 100) | 410 (`Real_GenImage` 200 + `Real_COCO` 100 + `Real_OpenImages` 80 + `Real_Camera` 30) | **1,110** |

- **Seen generators**: `BigGAN` (GAN), `SD15` (Stable Diffusion 1.5), `ADM`, `VQDM` (`TheKernel01/Tiny-GenImage`), `DALLE3` (`ehristoforu/dalle-3-images`)
- **Unseen generators (held out from training & validation)**: `Midjourney` (`TheKernel01/Tiny-GenImage`), `Flux` (`LukasT9/Flux-1-Dev-Images-1k`)
- **Real photos**: `Real_GenImage`, `Real_COCO` (`phiyodr/coco2017`), `Real_OpenImages` (`bitmind/open-images-v7`), `Real_Camera` (`iamkaikai/dpchallenge`, verified camera photos, test-only)

## 2. Degraded Test Set Pipeline (`scripts/make_degraded.py`)

Every test image is deterministically degraded with:
1. Random crop (`80%–95%` of width/height)
2. WhatsApp-style resize (cap max side to `1024 / 1280 / 1600` or downscale `0.65×–0.90×`)
3. WhatsApp-style JPEG compression (`quality=55–72`, `4:2:0` chroma subsampling)
4. Screenshot re-save simulation on 50% of images (phone-width resample to `750 / 960 / 1080` px + second JPEG re-encode at `quality=70–85`)

## 3. Reproducing Part 1

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Download, deduplicate, and organize clean dataset
.venv/bin/python scripts/build_dataset.py

# 2. Generate degraded test set
.venv/bin/python scripts/make_degraded.py

# 3. Audit dataset integrity (counts, 0 MD5 duplicates, 0 EXIF)
.venv/bin/python scripts/audit_dataset.py

# 4. Evaluate previous GitHub MobileNetV3-Large (pixel-only)
.venv/bin/python scripts/eval_prev_mobilenetv3.py

# 5. Train and evaluate in-domain MobileNetV3-Small baseline
.venv/bin/python scripts/train_eval_baseline.py

# 6. Part 2: Heavy-augmentation MobileNetV3-Small
.venv/bin/python scripts/train_part2_aug_mobilenet.py

# 7. Part 2: Frozen CLIP ViT-B-16, DINOv2 ViT-B/14, and 2D FFT experiments
.venv/bin/python scripts/train_part2_frozen_features.py

# 8. Export CLIP teacher checkpoint & generate Part 2 comparison table
.venv/bin/python scripts/summarize_part2.py
```

## 4. Part 1 Baseline Results

### A. Previous GitHub `MobileNetV3-Large` (`ai_image_detector.pth`, Pixel-Only)

Evaluated strictly on RGB pixels (without EXIF/filename/FFT rules) on the 1,110-image test set:

| Split / Generator | Clean Acc | Clean Recall | Clean AUROC (95% CI) | Clean TPR@5%FPR | Deg Acc | Deg Recall | Deg AUROC (95% CI) | Deg TPR@5%FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (All)** | 0.537 | - | **0.483** [0.450,0.517] | 0.103 | 0.500 | - | **0.507** [0.476,0.540] | 0.106 |
| **Seen Generators (vs Real)** | 0.447 | - | 0.414 [0.378,0.450] | 0.096 | 0.414 | - | 0.414 [0.378,0.450] | 0.064 |
| **Unseen Generators (vs Real)** | 0.454 | - | 0.654 [0.610,0.696] | 0.120 | 0.577 | - | 0.741 [0.700,0.779] | 0.210 |
| `ADM` (Seen) | 0.298 | 0.640 | 0.346 [0.296,0.404] | 0.020 | 0.363 | 0.110 | 0.197 [0.155,0.242] | 0.000 |
| `BigGAN` (Seen) | 0.200 | 0.140 | 0.103 [0.077,0.131] | 0.000 | 0.355 | 0.070 | 0.234 [0.191,0.274] | 0.000 |
| `DALLE3` (Seen) | 0.355 | 0.930 | 0.764 [0.702,0.822] | 0.410 | 0.500 | 0.810 | 0.723 [0.655,0.785] | 0.310 |
| `SD15` (Seen) | 0.355 | 0.930 | 0.567 [0.515,0.617] | 0.030 | 0.504 | 0.830 | 0.636 [0.584,0.681] | 0.010 |
| `VQDM` (Seen) | 0.280 | 0.550 | 0.291 [0.241,0.344] | 0.020 | 0.382 | 0.210 | 0.280 [0.233,0.329] | 0.000 |
| `Midjourney` (Unseen) | 0.347 | 0.890 | 0.479 [0.424,0.534] | 0.010 | 0.494 | 0.780 | 0.588 [0.533,0.646] | 0.010 |
| `Flux` (Unseen) | 0.369 | 1.000 | 0.830 [0.787,0.869] | 0.230 | 0.537 | 1.000 | 0.894 [0.860,0.923] | 0.410 |
| `Real: Real_COCO` | 0.280 | - | - | - | 0.590 | - | - | - |
| `Real: Real_Camera` | 0.167 | - | - | - | 0.233 | - | - | - |
| `Real: Real_GenImage` | 0.225 | - | - | - | 0.460 | - | - | - |
| `Real: Real_OpenImages` | 0.125 | - | - | - | 0.200 | - | - | - |

### B. In-Domain `MobileNetV3-Small` Baseline (Trained on Part 1 Train Split, Pixels Only)

| Split / Generator | Clean Acc | Clean Recall | Clean AUROC (95% CI) | Clean TPR@5%FPR | Deg Acc | Deg Recall | Deg AUROC (95% CI) | Deg TPR@5%FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (All)** | 0.831 | - | 0.901 [0.884,0.921] | 0.467 | 0.814 | - | 0.873 [0.854,0.894] | 0.414 |
| **Seen Generators (vs Real)** | 0.863 | - | 0.935 [0.917,0.950] | 0.556 | 0.836 | - | 0.923 [0.904,0.940] | 0.516 |
| **Unseen Generators (vs Real)** | 0.748 | - | **0.817** [0.779,0.851] | 0.245 | 0.692 | - | **0.748** [0.705,0.790] | 0.160 |
| `ADM` (Seen) | 0.812 | 0.950 | 0.946 [0.926,0.965] | 0.660 | 0.745 | 1.000 | 0.956 [0.942,0.971] | 0.710 |
| `BigGAN` (Seen) | 0.820 | 0.990 | 0.965 [0.951,0.977] | 0.710 | 0.745 | 1.000 | 0.958 [0.942,0.971] | 0.640 |
| `DALLE3` (Seen) | 0.800 | 0.890 | 0.905 [0.876,0.932] | 0.390 | 0.718 | 0.860 | 0.847 [0.811,0.881] | 0.280 |
| `SD15` (Seen) | 0.806 | 0.920 | 0.937 [0.916,0.954] | 0.560 | 0.737 | 0.960 | 0.918 [0.891,0.941] | 0.430 |
| `VQDM` (Seen) | 0.804 | 0.910 | 0.924 [0.900,0.946] | 0.460 | 0.743 | 0.990 | 0.937 [0.917,0.955] | 0.520 |
| `Midjourney` (Unseen) | 0.780 | 0.790 | 0.877 [0.843,0.907] | 0.360 | 0.724 | 0.890 | 0.847 [0.808,0.880] | 0.260 |
| `Flux` (Unseen) | 0.739 | 0.580 | **0.756** [0.702,0.799] | 0.130 | 0.653 | 0.530 | **0.650** [0.595,0.702] | 0.060 |
| `Real: Real_COCO` | 0.860 | - | - | - | 0.750 | - | - | - |
| `Real: Real_Camera` | 0.767 | - | - | - | 0.633 | - | - | - |
| `Real: Real_GenImage` | 0.730 | - | - | - | 0.630 | - | - | - |
| `Real: Real_OpenImages` | 0.800 | - | - | - | 0.750 | - | - | - |

### Degradation Mode Breakdown (In-Domain `MobileNetV3-Small`)

| Degradation Mode | N | Acc | Bal Acc | AUROC (95% CI) | TPR@5%FPR |
|---|---:|---:|---:|---:|---:|
| `whatsapp+crop` | 555 | 0.820 | 0.790 | 0.871 [0.837,0.902] | 0.391 |
| `whatsapp+crop` (Unseen) | 305 | 0.698 | 0.709 | 0.757 [0.693,0.806] | 0.150 |
| `whatsapp+crop+screenshot` | 555 | 0.807 | 0.782 | 0.876 [0.843,0.907] | 0.454 |
| `whatsapp+crop+screenshot` (Unseen) | 305 | 0.685 | 0.684 | 0.740 [0.684,0.798] | 0.170 |

---

## 5. Part 2: Beating the Baseline on Unseen & Degraded Images

Target: **AUROC > 0.90** on the two unseen generators (`Midjourney` + `Flux`) after WhatsApp/screenshot degradation, using **pixels only**.

| Model | Seen Clean AUC | Seen Deg AUC | Unseen Clean AUC | **Unseen Deg AUC** | Deg Midjourney | Deg Flux | Overall Deg AUC | Overall Deg Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prev GitHub `MobileNetV3-Large` (Part 1) | 0.414 | 0.414 | 0.654 | 0.741 | 0.588 | 0.894 | 0.507 | 0.500 |
| In-Domain `MobileNetV3-Small` (Part 1) | 0.935 | 0.923 | 0.817 | 0.748 | 0.847 | 0.650 | 0.873 | 0.814 |
| **Idea 1:** `MobileNetV3-Small` + Heavy Aug | 0.929 | 0.939 | 0.827 | 0.795 | 0.861 | 0.729 | 0.898 | 0.831 |
| **Idea 3A:** Frequency-Only (`2D FFT`) | 0.736 | 0.743 | 0.682 | 0.654 | 0.681 | 0.627 | 0.718 | 0.652 |
| **Idea 2B:** Frozen `DINOv2 ViT-B/14` | 0.912 | 0.892 | 0.684 | 0.642 | 0.777 | 0.507 | 0.820 | 0.746 |
| **Idea 3B:** Fused `CLIP + DINOv2 + FFT` | 0.988 | 0.962 | 0.927 | 0.863 | 0.937 | 0.789 | 0.934 | 0.859 |
| **Idea 2A (Best):** Frozen `CLIP ViT-B-16` (`Clean+Aug`, `C=0.005`) | **0.986** | **0.948** | **0.965** | **0.913** | **0.951** | **0.874** | **0.938** | **0.865** |

- **Best Teacher (`Frozen CLIP ViT-B-16 + Regularized Linear Probe`):** Achieves **0.965** AUROC (clean unseen) and **0.913** AUROC `[0.888, 0.934]` (degraded unseen), exceeding the `> 0.90` target.

