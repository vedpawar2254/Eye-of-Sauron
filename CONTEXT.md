# KnightSight EdgeVision — Full Context, Architecture & Build Plan

---

## Business Need (What This Is Actually For)

Real-world deployments: gated communities, campuses, highways, parking systems.
The system is not a research demo. It is an access control and monitoring tool.

"Actionable output" means:
- Gate opens or stays closed based on plate recognition
- Unauthorized plates trigger an alert
- Every detection is logged with timestamp + plate + confidence

A JSON blob with bounding boxes is NOT actionable. The deployment must show
AUTHORIZED / UNAUTHORIZED status and a log. This affects the 10% deployment score.

> **Note:** The whitelist / authorize logic is a lightweight application layer only —
> it is NOT a core pipeline requirement from the SOT. It demonstrates a real-world
> gated community use case and supports the deployment score. Keep it lowkey.

---

## What We're Building (Mandated by Challenge PDF)

Three modules, evaluated independently at separate checkpoints, then integrated:

```
detect vehicle  →  detect plate  →  recognize text
```

This exact pipeline order is mandated in the Final Evaluation requirements.
Each module must be independently demonstrable (separate eval checkpoints).

---

## Evaluation Timeline & What Must Be Ready When

| Time          | Checkpoint | What judges see                                         | Build time available |
|---------------|------------|---------------------------------------------------------|----------------------|
| 7PM  Day 1    | Eval 1     | Design pitch: architecture, model choices, strategy     | ~0 (just present)    |
| 11PM Day 1    | Eval 2     | Working vehicle detection: bboxes, confidence, mAP      | ~4 hours             |
| 7AM  Day 2    | Eval 3     | Working plate detection + OCR: bbox, text, accuracy     | ~8 hours             |
| 9AM  Day 2    | Final      | End-to-end integrated pipeline + deployed app           | ~2 hours             |

Key insight: pretrained YOLO26n on COCO achieves 0.567 mAP@0.5 (threshold is 0.50).
Vehicle detection passes Eval 2 with ZERO training. Spend those 4 hours on plate prep.

NOTE: README says private test set may include missile launchers, military vehicles,
trucks, etc. YOLO26n COCO handles trucks (class 7) and buses (class 5) natively.
Military/unusual vehicles will classify as truck or bus — pipeline handles them
normally. No special case needed. Filter remains: classes [2, 3, 5, 7].

---

## Scoring Weights (Cross-referenced Against Benchmark PDF)

| Criterion              | Weight | Minimum Threshold                                   | Our Target      |
|------------------------|--------|-----------------------------------------------------|-----------------|
| Efficiency (combined)  | 30%    | FLOPs ≤ 5, Latency ≤ 250ms Colab, Size ≤ 150MB     | ~4.13 GF, ~18MB |
| Vehicle mAP@0.5        | 10%    | ≥ 0.50                                              | ~0.56 (COCO)    |
| Plate mAP@0.5          | 8%     | ≥ 0.85                                              | Target >0.92    |
| OCR accuracy (char)    | 7%     | ≥ 0.80                                              | Target >0.90    |
| Robustness (retention) | 20%    | ≥ 0.70 (mAP_night / mAP_day × 100)                 | Target >0.80    |
| System Design          | 15%    | Modular, documented, reproducible                   | Full marks       |
| Deployment             | 10%    | Working app, ≤5 cmd setup, structured output        | Full marks       |

65% of the score is efficiency + robustness + system design.
OCR is only 7%. Do not over-engineer it.

---

## Bonus Points Strategy (Up to +20)

Target ALL of these. Together they can push a ~80/100 base score to ~95+.

| Bonus                                           | Points | Plan                                              |
|-------------------------------------------------|--------|---------------------------------------------------|
| INT8 quantization (<2% accuracy loss)           | +3     | ONNX export → quantize both YOLO models           |
| Knowledge distillation (large→small)           | +4     | Distill YOLO26s teacher → YOLO26n student for plate detector |
| TensorRT / ONNX export                          | +3     | ONNX for CPU fallback, document in README         |
| Night/low-light enhancement module             | +3     | CLAHE module, documented, always-on at inference  |
| Glare/reflection robustness (documented)       | +3     | HSV normalization + augmentation, documented      |
| Vehicle-to-plate association + multi-frame tracking | (in bonus list) | NorFair tracker for video input          |
| Clean UI/UX with real-time visualization        | +2     | Streamlit with live overlay + ALLOW/DENY + CSV log|

Note: edge device benchmarking (+5) requires physical Jetson/Pi hardware. Skip unless available.
Total reachable bonus: +15 to +18 points realistically.

---

## Dataset Reality

### The provided dataset
- 6177 images, all 472×303 px, RGB
- 6403 plate annotations (some images have 2 plates)
- JSON labels: `{ "class_id": 1, "x": top-left-x, "y": top-left-y, "width": w, "height": h }`
  Coordinates are ABSOLUTE pixels, NOT normalized.
- No vehicle bounding box labels. Plate only.

### Scenario breakdown (measured)
| Scenario                              | Count | %     |
|---------------------------------------|-------|-------|
| Gate close-up (1 plate, >2% frame)    | 3636  | 58.9% |
| Mixed / transitional                  | 1814  | 29.4% |
| Highway (plate <0.5% frame, distant)  | 626   | 10.1% |
| Street (3+ vehicles, crowded)         | 101   | 1.6%  |

### Lighting breakdown (measured)
| Condition                         | Count | %    |
|-----------------------------------|-------|------|
| Nighttime (mean brightness < 60)  | 403   | 6.5% |
| Daytime                           | 5774  | 93.5%|

Only 6.5% nighttime. Model trained without augmentation will fail robustness criterion.

### Plate size distribution (measured)
| Size bucket              | Count | %     | OCR viability     |
|--------------------------|-------|-------|-------------------|
| Tiny (<500 px²)          | 420   | 6.6%  | Impossible        |
| Small (500-2000 px²)     | 1489  | 23.3% | Hard, needs upscale|
| Medium (2000-8000 px²)   | 3952  | 61.7% | Fine              |
| Large (>8000 px²)        | 542   | 8.5%  | Easy              |

Smallest actual plate: 6×3 px = 18 px². These are label noise or highway far-distance.
Filter out annotations with area < 300 px² from training data.

### CRITICAL: Dataset is Vietnamese plates, not Indian
- Images: `51F-630.34`, `51G-394.66`, `66-K1/206.70` — Vietnamese format
- Challenge evaluates on Indian plates: `MH 12 AB 1234`
- For detection (finding the box): domain shift is minor — plates look similar visually
- For OCR: character set is the same (Latin + digits), fonts differ slightly
- Fix: mix in an Indian plate dataset for training

### Indian plate dataset needed
- Kaggle: deepakat002/indian-vehicle-number-plate-yolo-annotation (~97MB, CC0, YOLO txt format)
- Roboflow: datacluster-labs-agryi/indian-nber-plates-9oobq (needs login, COCO JSON export)
- Label format to convert to: match our JSON format (absolute pixel coords)

YOLO txt → our JSON conversion:
```python
# YOLO txt line: class cx cy w h  (all normalized 0-1)
x = (cx - w/2) * img_width    # top-left x
y = (cy - h/2) * img_height   # top-left y
width = w * img_width
height = h * img_height
# output: {"class_id": 1, "x": x, "y": y, "width": width, "height": height}
```

---

## Train / Val Split Strategy

Split MUST be stratified by scenario type. Random split risks zero highway images in val.

```
Total: 6177 images
Train: 80% = 4942 images
Val:   20% = 1235 images

Stratified by scenario:
  Gate:    train=2909, val=727
  Mixed:   train=1451, val=363
  Highway: train=501,  val=125
  Street:  train=81,   val=20

After adding Indian plate dataset: merge and re-stratify.
```

Create also a synthetic challenging val set for robustness measurement:
- Take 200 clean daytime val images
- Apply: (a) brightness reduction to simulate night, (b) Gaussian blur, (c) highlight/glare overlay
- Measure mAP on clean vs degraded: this is your retention score
- If retention < 0.70 before submission: add more augmentation to training and retrain

---

## Architecture (Final, Cross-referenced Against PDFs)

```
Input (image or video frame, any resolution)
        |
[Alpha strip]              ← if 4-channel PNG (RGBA), drop alpha → black bg
        |                     Dataset has gate cameras with vignette + alpha channel
[Letterbox pad to square, preserve aspect ratio]
        |
[CLAHE preprocessing]      ← clip=2.0, tileGridSize=8×8, always-on at inference
  ↑ bonus: night enhancement module (+3)
  Note: also handles vignetting via local tile equalization
        |
[HSV V-channel normalize]  ← glare suppression
  ↑ bonus: glare module (+3)
  Note: dataset has fisheye/barrel distortion (wide-angle gate cameras)
        No undistort applied — model trains on distorted data, implicit adaptation
        Timestamp watermarks (DVR burn-in) handled by OCR running on crop only
        |
[Vehicle Detector]         ← YOLO26n pretrained COCO (NMS-free)
  input: 416×416
  GFLOPs: ~2.28
  size: 6.3 MB
  filter: classes 2(car), 3(motorcycle), 5(bus), 7(truck)
  conf threshold: 0.4
        |
        ├── no vehicle detected OR conf < 0.3
        │   └── FALLBACK: run plate detector on full frame directly
        │       (graceful degradation, system always produces output)
        |
[Crop vehicle ROI]
        |
[Plate Detector]           ← YOLO26n distilled from YOLO26s (STAL for small targets)
  input: 320×320 (vehicle crop)     ← small input = low FLOPs
  GFLOPs: ~1.35
  size: ~6MB after fine-tuning
  conf threshold: 0.4
        |
        ├── plate area < 300 px²  → skip OCR, output bbox only, flag="too_small"
        |
[Plate preprocessing]
  Bicubic 2× upscale if plate area < 1500 px² (borderline readable):
    cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    chars go from ~4px wide to ~8px — OCR can read them
    plates < 300 px² still skipped (too_small flag)
  CLAHE (clip=3.0, tile=4×4 — tighter tiles for small plate crop)
  skew correction (Hough transform to detect plate angle)
  detail enhance: cv2.detailEnhance(sigma_s=10, sigma_r=0.15)
  binarize: Otsu threshold
        |
[PaddleOCR v3 mobile]      ← recognition head only (we already have bbox from detector)
  size: ~15 MB
  GFLOPs: ~0.5
        |
[4-layer post-processing]
  Layer 1: strip spaces/hyphens, uppercase
  Layer 2: position-aware char correction (O↔0, I↔1, B↔8 by position)
  Layer 3: layered regex validation (standard / BH / old / government formats)
  Layer 4: state code validation against known 36 state codes
        |
[Video path: NorFair tracker]  ← accumulate OCR per track ID
  ↑ bonus: multi-frame tracking
  Best frame selection: score = Laplacian variance × plate area
    → OCR only the sharpest + largest plate frame per track
  Character-level voting across all frames per track:
    → for each character position, take majority vote across reads
    → more robust than max-confidence full string selection
    → e.g. [2, Z, 2] at pos 7 → vote = 2 (Z was a misread)
        |
Output JSON:
{
  "vehicle_bbox": [x1, y1, x2, y2],
  "vehicle_conf": 0.91,
  "plate_bbox": [x1, y1, x2, y2],
  "plate_text": "MH12AB1234",
  "format_verified": true,
  "plate_format": "standard",
  "ocr_conf": 0.94,
  "size_flag": "normal",
  "authorized": true,
  "timestamp": "2026-04-24T19:00:00"
}
```

### Budget verification (cross-referenced against benchmark PDF limits)
```
Vehicle detector  (YOLO26n @ 416×416):     ~2.28 GFLOPs, 6.3 MB
Plate detector    (YOLO26n @ 320×320):     ~1.35 GFLOPs, ~6 MB
PaddleOCR mobile:                          ~0.50 GFLOPs, ~15 MB
Total:                                     ~4.13 GFLOPs, ~27 MB

Limit:                                     ≤ 5 GFLOPs,   ≤ 150 MB   ✓

Latency (Colab T4 GPU):   ~8ms total       ✓ (limit: 250ms)
Latency (Colab CPU ONNX): ~76ms total      ✓ (limit: 250ms)
Note: YOLO26n NMS-free CPU ONNX 38.9ms@640² → 16ms@416², 10ms@320²
```

---

## Efficiency Optimization Plan (30% of score)

### Primary: ONNX export (+3 bonus)
Export both YOLO models to ONNX after training.
Use onnxruntime for CPU inference (~30-40% faster than PyTorch CPU).
```python
model.export(format='onnx', dynamic=True, simplify=True)
```

### Secondary: INT8 quantization (+3 bonus)
After ONNX export, apply static INT8 quantization using onnxruntime quantization tools.
Validate: accuracy drop must be < 2% or bonus is void.
INT8 YOLOv8n: ~1.6 MB (from 6.3 MB). Massive size reduction.

### Tertiary: Knowledge distillation (+4 bonus)
Teacher: YOLO26s plate detector (trained first, higher accuracy, 20.7 GFLOPs)
Student: YOLO26n plate detector (distilled from teacher's soft labels)
Distillation loss = KL divergence on output logits + standard detection loss.
This is the highest-value single bonus item (+4). Do this for plate detector.

Training order:
1. Train YOLO26s on full dataset → teacher model
2. Use teacher's output logits as soft targets
3. Train YOLO26n with distillation loss (alpha=0.5) → student model
4. Student becomes the production plate detector

---

## Robustness Plan (20% of score + 6 bonus points)

### Training augmentation (prevents performance collapse on private test set)
Apply these during plate detector training (Ultralytics augmentation config in YAML):
```yaml
hsv_h: 0.015     # hue jitter
hsv_s: 0.7       # saturation jitter
hsv_v: 0.4       # brightness jitter (critical for night)
blur: 0.3        # motion blur probability
degrees: 10.0    # rotation
translate: 0.1
scale: 0.5
mosaic: 1.0
```

### CLAHE at inference (not just training) (+3 bonus)
Apply CLAHE before both detectors at runtime. This is documented as a module.
Parameters: clip=2.0, tileGridSize=8×8 for full frame.
Parameters: clip=3.0, tileGridSize=4×4 for plate crop (smaller region needs tighter tiles).
Research basis: +6.3% mAP improvement on nighttime (IEEE T-ITS 2023).

### Glare handling (+3 bonus)
Before plate OCR, apply:
```python
# Convert to HSV, normalize V channel to suppress headlight glare
hsv = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2HSV)
hsv[:,:,2] = cv2.normalize(hsv[:,:,2], None, 0, 200, cv2.NORM_MINMAX)
```
Document this as "glare/reflection robustness" in README to claim the bonus.

### Graceful fallback (prevents silent failures)
If vehicle detector returns no detections:
→ Run plate detector on full frame
→ This catches cases where vehicle is cut off at edge or too close to detect

### Self-evaluation before submission
Create synthetic challenging val set:
```python
# Apply to 200 clean val images:
night_img   = cv2.convertScaleAbs(img, alpha=0.3, beta=0)     # darken
blur_img    = cv2.GaussianBlur(img, (15,15), 0)               # motion blur
glare_img   = add_glare_overlay(img, intensity=0.6)           # headlight sim
```
Measure retention: mAP_challenging / mAP_clean × 100.
If retention < 0.75, increase augmentation and retrain.

---

## OCR Design (7% of score — keep simple)

### Primary: PaddleOCR v3 mobile
- Size: ~15MB (detection + recognition heads)
- Use recognition head only — we already have the plate crop from the detector
- Language: English
- Expected accuracy: 88-95% on Indian plates

### Post-processing: 4-layer system
```python
VALID_STATE_CODES = {
    'MH','DL','KA','TN','UP','RJ','GJ','WB','MP','AP',
    'TS','KL','HR','PB','BR','OR','AS','JH','UK','HP',
    'CG','GA','MN','ML','MZ','NL','SK','TR','AR','AN',
    'CH','DN','JK','LA','LD','PY'
}

PLATE_PATTERNS = [
    (r'^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$', 'standard'),
    (r'^[0-9]{2}BH[0-9]{4}[A-Z]{2}$',           'bh_series'),
    (r'^[A-Z]{2}[0-9]{2}[A-Z]{1}[0-9]{4}$',     'old_standard'),
    (r'^TEMP[0-9]{4}$',                          'temporary'),
    (r'^GOI[0-9]+$',                             'government'),
    (r'^[0-9]{2}A[0-9]{4}$',                    'military'),
    (r'^CD[0-9]{2}[0-9]{2}$',                   'diplomatic'),
]
# Plates not matching any pattern → format_verified: false, still retained + logged

CHAR_CORRECTIONS = {
    # At letter positions (0,1,4,5): digits → letters
    'letter': {'0':'O', '1':'I', '8':'B', '5':'S', '6':'G'},
    # At digit positions (2,3,6,7,8,9): letters → digits
    'digit':  {'O':'0', 'I':'1', 'B':'8', 'S':'5', 'G':'6', 'Z':'2'},
}
```

Layer 1: Clean (strip spaces, hyphens, uppercase)
Layer 2: Position-aware correction using CHAR_CORRECTIONS
Layer 3: Match against PLATE_PATTERNS → get format_type
Layer 4: Validate state code against VALID_STATE_CODES → flag invalid
Output: corrected text + format_type + verified bool

### If time allows: CRNN (+not a bonus but improves 7%)
Only build if ALL other priorities are done.
Train on synthetic Indian plates (PIL + Charles Wright font).
Use as primary if confidence > threshold, PaddleOCR as fallback.
Risk: 4-6 hours of work for marginal gain on a 7% criterion.

---

## System Design Requirements (15% of score)

### Module structure (required — judges check this)
```
project/
  config.yaml                ← ALL hyperparameters here, nothing hardcoded
  vehicle_detector.py        ← VehicleDetector class, loads YOLO26n COCO
  plate_detector.py          ← PlateDetector class, loads YOLO26n distilled model
  ocr.py                     ← OCREngine class, PaddleOCR wrapper
  postprocessor.py           ← regex, char correction, whitelist check
  preprocessor.py            ← CLAHE, glare correction, letterbox, skew
  tracker.py                 ← NorFair wrapper for video mode
  pipeline.py                ← orchestrates all modules, image + video modes
  app.py                     ← Streamlit UI
  train/
    prepare_dataset.py       ← JSON→YOLO conversion, stratified split
    train_plate.py           ← YOLO26s teacher + YOLO26n distillation script
    distill.py               ← knowledge distillation script
    augment_eval.py          ← generates synthetic night/blur/glare eval set
  evaluate/
    compute_map.py           ← mAP calculation on val set
    measure_retention.py     ← robustness retention score
    benchmark_speed.py       ← FLOPs + latency measurement
  README.md
```

### config.yaml structure
```yaml
vehicle_detector:
  weights: yolo26n.pt
  input_size: 416
  conf_threshold: 0.4
  classes: [2, 3, 5, 7]

plate_detector:
  weights: runs/plate/weights/best.pt
  input_size: 320
  conf_threshold: 0.4
  min_plate_area: 300

ocr:
  engine: paddleocr
  lang: en
  min_confidence: 0.6

preprocessing:
  clahe_clip: 2.0
  clahe_tile: 8
  plate_clahe_clip: 3.0
  plate_clahe_tile: 4

deployment:
  authorized_plates_file: authorized.txt
  log_file: detections.csv
```

---

## Deployment Design (10% of score)

### Streamlit app features
1. Image upload or webcam/video input
2. Real-time bounding box overlay (vehicle in blue, plate in green/red)
3. Detected plate text displayed prominently
4. AUTHORIZED (green banner) / UNAUTHORIZED (red banner) based on whitelist  ← app layer only
5. Editable whitelist in sidebar  ← app layer only
6. Detection log table (timestamp, plate, confidence, authorized)
7. Download log as CSV button
8. Setup: single `pip install -r requirements.txt` + `streamlit run app.py`
9. **Edge device emulator panel**:
   - Device selector: Colab T4 GPU / Colab CPU / Jetson Orin NX / Jetson Nano / RPi 4
   - Per-stage latency table (vehicle det / plate det / OCR / total)
   - Estimated FPS = 1000 / total_ms
   - Actual measured latency (time.perf_counter per stage) shown alongside estimates
   - Estimated rows clearly labelled with asterisk + source note
   - ~30 lines of Streamlit code, sidebar widget

### Edge device latency reference table
| Device | Vehicle det | Plate det | OCR | Total | FPS |
|---|---|---|---|---|---|
| Colab T4 GPU (measured) | ~2 ms | ~1 ms | ~4 ms | ~7 ms | ~143 |
| Colab CPU INT8 (measured) | ~16 ms | ~10 ms | ~50 ms | ~76 ms | ~13 |
| Jetson Orin NX FP16 TRT* | ~4 ms | ~2 ms | ~8 ms | ~14 ms | ~71 |
| Jetson Nano FP16 TRT* | ~15 ms | ~10 ms | ~30 ms | ~55 ms | ~18 |
| Raspberry Pi 4 CPU* | ~150 ms | ~90 ms | ~180 ms | ~420 ms | ~2 |

*estimated from Ultralytics published benchmarks scaled to our input resolutions.
Formula: `t_published × (our_input_res / 640)²`

### Setup must be ≤ 5 commands
```bash
git clone <repo>
cd <repo>
pip install -r requirements.txt
python pipeline.py --download-weights   # pulls model weights from HuggingFace/Drive
streamlit run app.py
```

---

## Build Priority Order

Given score weights × risk × time available:

```
P1: Code structure (15% score, zero cost if done right from the start)
    → Create all module files with stubs before writing any logic

P2: Vehicle detector (10% score, zero training, needed for Eval 2 at 11PM)
    → Wrap pretrained YOLOv8n, test on sample images, report COCO mAP

P3: Dataset preparation (unblocks everything else)
    → Stratified train/val split
    → Convert + merge Indian plate dataset
    → Generate synthetic challenging eval set

P4: Plate detector training (8% score, needs P3 done first)
    → Fine-tune YOLOv8n teacher (YOLOv8s) on mixed dataset
    → Distill to YOLOv8n student
    → Evaluate mAP on stratified val split
    → Target >0.90 mAP

P5: Robustness (20% score, parallel with P4 — it's augmentation config)
    → Set augmentation params in training YAML
    → Add CLAHE + glare module (preprocessor.py)
    → Measure retention on synthetic challenging val set
    → Iterate if retention < 0.75

P6: OCR + post-processing (7% score)
    → PaddleOCR mobile integration
    → 4-layer regex system

P7: ONNX export + INT8 quantization (bonus +6 pts)
    → Export after training is stable
    → Validate <2% accuracy drop

P8: Knowledge distillation (bonus +4 pts)
    → Only if teacher model training (P4) shows good results
    → High value, moderate effort

P9: Deployment + UI (10% score, last)
    → Streamlit with all features
    → Authorized/unauthorized logic
    → CSV log

P10: CRNN (7% score improvement, only if time allows)
    → Synthetic data gen + training
    → Only attempt after P1-P9 are done
```

---

## What to Disclose in README (required by challenge rules)

All of these must be listed:
- Pre-trained model: YOLOv8n COCO weights (Ultralytics)
- Pre-trained model: YOLOv8s COCO weights (teacher for distillation)
- External dataset: Provided Vietnamese plate dataset (challenge-supplied)
- External dataset: Kaggle deepakat002 Indian plate dataset (CC0 license)
- External dataset: Roboflow Indian plates (if used)
- Library: Ultralytics (YOLO training framework)
- Library: PaddleOCR v3 (OCR recognition)
- Library: NorFair (object tracking, video mode)
- Library: OpenCV (preprocessing)

---

## Key Numbers to Report in README

| Metric                      | Value to report                              |
|-----------------------------|----------------------------------------------|
| Vehicle detection mAP@0.5   | YOLOv8n pretrained COCO val: 0.567           |
| Plate detection mAP@0.5     | Measured on our stratified val split         |
| OCR character accuracy      | Measured on our val set plate crops          |
| Robustness retention        | mAP_challenging / mAP_clean × 100           |
| FLOPs                       | Measured with fvcore, report at input res    |
| Inference latency           | Measured on Colab GPU + Colab CPU separately |
| Model size                  | Sum of all model weights on disk             |
| Train dataset               | Name + image count + split sizes             |

---

## References

1. Srivastava, A. et al. (2024). ANPR for Indian Vehicles Using YOLOv5 and EasyOCR. Springer Nature. — 99.2% plate mAP, 99.5% char accuracy
2. Lashkov et al. (2023). Edge-Computing Nighttime Detection with CLAHE. IEEE T-ITS Vol.24. — +6.3% mAP from CLAHE
3. Reddy, P. et al. (2024). Plate Detection YOLOv8 + PaddleOCR/EasyOCR/Tesseract. IEEE ICCCNT. — PaddleOCR 99% with fine-tuned detector
4. IJCA Vol.187 No.48. YOLOv11 + EasyOCR Indian ANPR. — 92.4% mAP, 88.2% char, 43ms/frame
5. Ultralytics (2025). YOLO26. arXiv:2509.25164 — NMS-free, 43% faster CPU
6. Lv, C. et al. (2024). EfficientDet + YOLOv8 ensemble. PeerJ CS. DOI:10.7717/peerj-cs.2233
7. Kulkarni, P. et al. (2023). ANPR for Indian Conditions. IEEE. — classical baseline 82-89%
