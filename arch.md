# KnightSight EdgeVision — Final Architecture

## Pipeline

```
INPUT (image or video frame)
         │
         ▼
┌─────────────────────────────────────────────────────┐
│ PREPROCESSOR                                        │
│  • Alpha strip: if 4-ch PNG, drop alpha → black bg  │
│  • Letterbox pad → preserve aspect ratio            │
│  • CLAHE  clip=2.0, tile=8×8  (full frame)         │  ← BONUS +3 (night module)
│  • HSV V-channel normalize    (glare suppression)   │  ← BONUS +3 (glare module)
│                                                     │
│  Note: fisheye/barrel distortion present in dataset │
│  No undistort needed — model trains on distorted    │
│  data and learns plate geometry implicitly.         │
│  Vignetting (dark border) handled by CLAHE tiles.   │
└─────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────┐
│ VEHICLE DETECTOR                                    │
│  Model:   YOLO26n pretrained COCO                   │
│  Input:   416×416                                   │
│  GFLOPs:  ~2.28                                     │
│  Size:    6.3 MB  (INT8 → ~1.6 MB)                 │  ← BONUS +3 (INT8 quant)
│  Export:  ONNX                                      │  ← BONUS +3 (ONNX export)
│  Classes: 2=car, 3=bike, 5=bus, 7=truck            │
│  Conf:    ≥ 0.4                                     │
└─────────────────────────────────────────────────────┘
         │
         ├─── no detection? ──────────────────────────────┐
         │                                                │
         ▼                                                ▼
  [Crop vehicle ROI]                         [full frame fallback]
         │                                                │
         └───────────────────┬────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────┐
│ PLATE DETECTOR                                      │
│  Teacher: YOLO26s  (trained first, higher accuracy) │  ← BONUS +4 (distillation)
│  Student: YOLO26n  (distilled from teacher)         │  ← BONUS +4 (distillation)
│  Input:   320×320  (vehicle crop — naturally small) │
│  GFLOPs:  ~1.35                                     │
│  Size:    ~6 MB   (INT8 → ~1.5 MB)                 │  ← BONUS +3 (INT8 quant)
│  Export:  ONNX                                      │  ← BONUS +3 (ONNX export)
│  Trained: Vietnamese dataset + Indian plate dataset │
│  Conf:    ≥ 0.4                                     │
└─────────────────────────────────────────────────────┘
         │
         ├─── plate area < 300 px²?  ──→ skip OCR, flag="too_small"
         ├─── plate area 300–1500 px²? → bicubic 2× upscale before OCR
         │
         ▼
┌─────────────────────────────────────────────────────┐
│ PLATE PREPROCESSOR                                  │
│  • Best frame selection (video): pick sharpest+     │
│    largest plate per track before running OCR       │
│    score = Laplacian variance × plate area          │
│  • Bicubic 2× upscale if plate area < 1500 px²     │
│    (INTER_LANCZOS4 — chars go 4px→8px wide)        │
│  • CLAHE  clip=3.0, tile=4×4  (tight, small crop)  │
│  • Skew correction (Hough transform)                │
│  • cv2.detailEnhance(sigma_s=10, sigma_r=0.15)      │
│  • Otsu binarize                                    │
└─────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────┐
│ OCR ENGINE                                          │
│  Primary:  PaddleOCR v3 mobile (recognition only)  │
│  GFLOPs:   ~0.5                                     │
│  Size:     ~15 MB                                   │
└─────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────┐
│ POST-PROCESSOR                                      │
│  Layer 1: strip spaces/hyphens, uppercase           │
│  Layer 2: position-aware char correction            │
│           (O↔0, I↔1, B↔8 based on position)        │
│  Layer 3: regex against all Indian plate formats    │
│           standard / BH / old / temp /             │
│           GOI / military / diplomatic               │
│  Layer 4: state code validation (36 valid codes)    │
│  Output:  text + format_type + verified bool        │
└─────────────────────────────────────────────────────┘
         │
         ▼  (video mode only)
┌─────────────────────────────────────────────────────┐
│ TRACKER  (NorFair, IoU-based)                       │  ← BONUS (multi-frame track)
│  • Persistent track ID per vehicle                  │
│  • Best frame selection: score = Laplacian var ×    │
│    plate area → OCR only the sharpest+largest frame │
│  • Character-level voting across frames:            │
│    per position, majority vote across all reads     │
│    (more robust than max-confidence full string)    │
│  • Kills OCR jitter across frames                   │
└─────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────┐
│ OUTPUT                                              │
│  {                                                  │
│    vehicle_bbox, vehicle_conf,                      │
│    plate_bbox,   plate_text,                        │
│    format_verified, plate_format,                   │
│    ocr_conf,     size_flag,                         │
│    authorized,   timestamp                          │
│  }                                                  │
└─────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────┐
│ STREAMLIT APP                                       │  ← BONUS +2 (clean UI)
│  • Live bounding box overlay                        │
│  • AUTHORIZED (green) / UNAUTHORIZED (red)          │  ← app layer only
│  • Editable whitelist in sidebar                    │    (use-case demo, not pipeline req)
│  • Detection log table + CSV download               │
│  • Image upload + video/webcam mode                 │
│  • Edge device emulator panel:                      │
│    - Device selector: T4 GPU / Colab CPU /          │
│      Jetson Orin NX / Jetson Nano / RPi 4           │
│    - Per-stage latency (measured or estimated)      │
│    - Estimated FPS for selected device              │
│    - Clearly labels estimated vs measured           │
└─────────────────────────────────────────────────────┘
```

---

## Budget

```
Component                          GFLOPs    Size (INT8)
────────────────────────────────────────────────────────
Vehicle detector  (YOLO26n 416²)    2.28      1.6 MB
Plate detector    (YOLO26n 320²)    1.35      1.5 MB
PaddleOCR mobile                    0.50     15.0 MB
────────────────────────────────────────────────────────
Total                               4.13     18.1 MB

Limit                             ≤ 5.0    ≤ 150 MB   ✓

Latency  (Colab T4 GPU):   ~8ms            ✓
Latency  (Colab CPU ONNX): ~76ms           ✓
```

---

## Bonus Points

| Bonus                       | Points | How                                              |
|-----------------------------|--------|--------------------------------------------------|
| Knowledge distillation      | +4     | YOLO26s teacher → YOLO26n student (plate)        |
| ONNX export                 | +3     | Both YOLO models, CPU fallback                   |
| INT8 quantization           | +3     | Both YOLO models, <2% accuracy drop              |
| Night/low-light module      | +3     | CLAHE at inference, documented in README         |
| Glare/reflection module     | +3     | HSV normalization, documented in README          |
| Clean UI/UX                 | +2     | Streamlit with ALLOW/DENY + CSV log              |
| **Total**                   | **+18**|                                                  |

Edge device benchmarking (+5) skipped — requires physical Jetson/Pi.

---

## Code Modules

```
vehicle_detector.py   ← Eval 2 (11PM Day 1)
plate_detector.py     ← Eval 3 (7AM Day 2)
ocr.py                ← Eval 3 (7AM Day 2)
preprocessor.py       ← CLAHE, glare, letterbox, skew
postprocessor.py      ← regex, char correction, whitelist
tracker.py            ← NorFair, video mode
pipeline.py           ← orchestrates everything
app.py                ← Streamlit UI (Final 9AM Day 2)
config.yaml           ← all hyperparameters, nothing hardcoded
train/
  prepare_dataset.py  ← split, convert, merge datasets
  train_plate.py      ← YOLO26s teacher training
  distill.py          ← YOLO26n student distillation
  augment_eval.py     ← synthetic night/blur/glare val set
evaluate/
  compute_map.py
  measure_retention.py
  benchmark_speed.py
```

---

## Evaluation Checkpoints

| Time        | Checkpoint | Module ready              |
|-------------|------------|---------------------------|
| 7PM  Day 1  | Eval 1     | Design pitch (this doc)   |
| 11PM Day 1  | Eval 2     | vehicle_detector.py       |
| 7AM  Day 2  | Eval 3     | plate_detector.py + ocr.py|
| 9AM  Day 2  | Final      | pipeline.py + app.py      |
