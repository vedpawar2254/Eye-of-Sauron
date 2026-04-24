# KnightSight EdgeVision — Problem Context & Research

## What We're Building

Three distinct ML problems chained together:

```
Frame -> [Vehicle Detector] -> [Plate Detector] -> [OCR] -> Plate Text
```

Each stage has different failure modes, different training data needs, and different techniques.
They're independent enough to optimize separately.

Real-world setting: fixed parking gate camera. Vehicle drives up to a barrier.
Not a highway. Not a moving camera. One fixed angle, controlled environment.

---

## The Dataset

- 6177 images, all exactly 472x303 px
- 6177 paired JSON label files
- 6026 images: 1 plate labeled | 151 images: 2 plates labeled
- Only one class: class_id = 1 (license plate bounding box)

Label format:
```json
{ "class_id": 1, "x": 310, "y": 197, "width": 36, "height": 10 }
```
x, y = top-left corner. width, height in pixels. Absolute coordinates (not normalized).

### Critical: This is Vietnamese plates, not Indian
Plate format in images: `51F-630.34`, `51G-394.66`, `66-K1/206.70`
Not the Indian `MH 12 AB 1234` format.

- For plate DETECTION (finding the box): doesn't matter. A plate is a plate visually.
- For OCR (reading text): matters. Need Indian plate data for OCR training/testing.
- Fix: augment with Kaggle Indian plate dataset (deepakat002, CC0, ~97MB, YOLO format).

### What the images show
- Gate bar frequently occludes the plate — model must handle partial visibility
- Nighttime frames exist — dark car, only headlights visible — CLAHE is mandatory
- Plates are mostly horizontal, minimal skew in this fixed-camera setup
- Motorcycles appear — smaller plates, different position, different aspect ratio
- Some images have transparent/black background (camera artifact on motorbike shots)

---

## Stage 1: Vehicle Detection

### What it is
Find where in the frame a vehicle exists. Output = bounding box + class + confidence.

### Why it's almost trivial here
This dataset is a parking gate. The vehicle IS basically the whole frame. Vehicle detection
is harder on highway cameras where vehicles are small/distant/overlapping.

### Approach
Use YOLOv8n pretrained on COCO. No fine-tuning needed.
COCO vehicle classes: car=2, motorcycle=3, bus=5, truck=7.
Filter detections to these class IDs only.

YOLOv8n stats: 3.2 GFLOPs, 6.3MB, ~200-300ms Colab CPU, ~5-8ms Colab T4 GPU.

### No training data needed for this stage
The provided dataset has NO vehicle bounding box labels. Only plate labels.
Pretrained COCO weights handle this.

---

## Stage 2: Plate Detection

### What it is
Within the vehicle crop (or full frame), find the license plate bounding box.

### Why it's hard
- Plate is small: ~5-10% of frame area
- Headlight glare hits plate directly (white plate + white light = washed out)
- Gate bar cuts across the plate (visible in dataset images)
- Night: dark frame, plate only visible by reflective material
- Motorcycles: plate smaller, different aspect ratio, rear-mounted

### Training data
Your 6177-image dataset. Fine-tune YOLOv8n or YOLOv11n on this.
Research SOTA: 99.2% mAP on Indian plates with YOLOv5 (Srivastava et al., 2024).
Minimum threshold to qualify: >=0.85 mAP@0.5.

### Model choice
YOLOv11n outperforms YOLOv8n on this specific task per research (IJCA paper, 2024).
Achieved 92.4% detection mAP on Indian plates vs YOLOv8 baseline.
Both well within 5 GFLOP budget.

YOLO26n (Jan 2026): NMS-free, STAL (small-target-aware label assignment), 43% faster CPU.
Best for edge but very new — less community documentation. Worth considering.

---

## Stage 3: OCR

### What it is
Crop the plate region -> read the alphanumeric characters.
Indian plate format: `MH 12 AB 1234` (state + district + series + number).

### OCR Engine Comparison

| Engine     | Accuracy (best case) | Notes                                          |
|------------|---------------------|------------------------------------------------|
| EasyOCR    | ~88-95%             | Best default for Indian plates, handles low-res |
| PaddleOCR  | ~99%                | Best peak accuracy when detector is fine-tuned  |
| Tesseract  | ~70-85%             | Needs heavy preprocessing. Avoid raw.           |
| TrOCR      | Highest             | ~350MB, too heavy for edge                      |

Recommendation: Start with EasyOCR. Swap to PaddleOCR if accuracy needs pushing.
Research: Srivastava et al. achieved 99.5% character accuracy using EasyOCR on Indian plates.
Minimum threshold: >=0.80 character accuracy.

### Preprocessing before OCR (critical)
1. Crop plate tightly using bounding box
2. CLAHE — especially for night/glare conditions
3. Skew correction — deskew if plate is at an angle
4. Detail enhance: `cv2.detailEnhance(sigma_s=10, sigma_r=0.15)` — sharpens character edges
5. Grayscale conversion
6. Dilate + erode (1x1 kernel) to clean up noise

### Post-processing after OCR (often skipped, very important)
- Regex filter: enforce `[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}` format
- Character disambiguation by position:
  - Positions 1-2: must be letters (state code)
  - Positions 3-4: must be digits (district)
  - Positions 5-6: must be letters (series)
  - Positions 7-10: must be digits (number)
- Common confusions to fix: 0<->O, 1<->I, 8<->B — use position context to resolve

---

## The Nighttime / Robustness Problem

20% of total score. Tested on a private validation set. Formula:
```
Accuracy Retention (%) = (mAP on challenging set) / (mAP on clean set) x 100
```
Minimum: >=70% retention to qualify. >=80% = excellent.

### CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Works on local image tiles, not the whole image globally
- Boosts contrast in dark regions WITHOUT blowing out bright regions (headlights)
- Research (IEEE T-ITS 2023): ~6.3% mAP improvement on nighttime detection
- Apply at INFERENCE TIME (not just training augmentation) — benefits all unseen frames
- Combine with dehazing step to prevent noise artifacts from over-enhancement
- Cost: ~1ms overhead. Near zero. Mandatory.

### Other robustness techniques
- Training augmentation: add blur, brightness jitter, noise, mosaic to training data
- Motion blur: sharpen kernel preprocessing
- Glare: gamma correction + HSV channel normalization
- Confidence thresholding at 0.4 (not 0.5) — partial detections still useful for occluded plates

---

## Full Pipeline Architecture

```
Input Frame (472x303)
        |
[CLAHE preprocessing]       <- ~1ms, +6% night gain
        |
[Vehicle Detector]          <- YOLOv8n pretrained COCO, filter classes 2,3,5,7
        |
[Crop vehicle ROI]
        |
[Plate Detector]            <- YOLOv11n fine-tuned on dataset + Kaggle Indian plates
        |
[Crop plate region]
        |
[CLAHE + skew correction    <- preprocessing for OCR
 + detail enhance]
        |
[EasyOCR]                   <- pragmatic default, good for Indian plates
        |
[Regex post-processing]     <- enforce plate format, fix char confusion
        |
Output JSON:
{
  "vehicle_bbox": [x1, y1, x2, y2],
  "vehicle_confidence": 0.92,
  "plate_bbox": [x1, y1, x2, y2],
  "plate_text": "MH12AB1234",
  "ocr_confidence": 0.88
}
```

### For video input (bonus technique)
- Add NorFair or DeepSORT tracker after vehicle detection
- Assign persistent track IDs to each vehicle
- Accumulate OCR results per track ID across frames
- Keep only highest-confidence read per vehicle
- Eliminates OCR jitter essentially for free
- Source: Tkvmaster/ANPR-System repo pattern

---

## Scoring Breakdown

| Metric                  | Weight | Minimum Threshold                              |
|-------------------------|--------|------------------------------------------------|
| Efficiency (combined)   | 30%    | FLOPs <=5, Latency <=250ms Colab, Size <=150MB |
| Accuracy (combined)     | 25%    | Vehicle mAP >=0.50, Plate mAP >=0.85, OCR >=0.80 |
| Robustness              | 20%    | Accuracy retention >=0.70                      |
| System Design           | 15%    | Modular, documented, reproducible              |
| Deployment & Usability  | 10%    | Working app, structured output, <=5 cmd setup  |

Efficiency is the highest single weight. A fast, small model that meets minimum accuracy
thresholds beats a heavy accurate model.

### Efficiency hard limits
- Full pipeline FLOPs: <=5 GFLOPs
- Inference latency: <=250ms on Colab CPU (excluding pre/postprocessing)
- Total model size: <=150MB on disk

### Reference latencies
- YOLOv8n Colab CPU: ~200-300ms/frame
- YOLOv8n Colab T4 GPU: ~5-8ms/frame
- YOLOv8n Jetson Orin NX FP16: ~10-15ms/frame
- YOLOv11n Jetson Orin NX INT8: ~8-12ms/frame

### Bonus points (up to +20)
- INT8 quantization (FP32->INT8, <2% accuracy loss): +3
- Knowledge distillation (large->small): +4
- TensorRT / ONNX export: +3
- Night/low-light enhancement module: +3
- Glare/reflection robustness (documented): +3
- Real edge device benchmarking (Jetson/Pi): +5
- Clean UI/UX with real-time visualization: +2

---

## Model Selection Reference

| Model     | GFLOPs | Size   | Strengths                                      |
|-----------|--------|--------|------------------------------------------------|
| YOLOv8n   | 3.2    | 6.3MB  | Rock solid, massive community, mature COCO weights |
| YOLOv11n  | ~6.5   | ~5.4MB | Better accuracy on Indian plates, outperforms v8 |
| YOLO26n   | ~3.2   | ~5MB   | NMS-free, STAL for small objects, 43% faster CPU, best edge candidate |

Recommended split:
- Vehicle detection: YOLOv8n pretrained (no training needed)
- Plate detection: YOLOv11n fine-tuned on dataset

YOLO26n is worth exploring if stability allows — STAL architecture specifically helps with
small license plate detection at distance.

---

## Datasets

### Provided dataset (Vietnamese plates)
- 6177 images, 472x303px, plate bounding boxes only
- Use for: plate detector fine-tuning
- Label format: JSON with absolute pixel coords

### Kaggle: deepakat002/indian-vehicle-number-plate-yolo-annotation
- ~97MB, CC0 license, YOLO format, single class: number_plate
- Indian road scenario
- Use for: mixing with above to handle Indian plate formats

### Roboflow: datacluster-labs-agryi/indian-nber-plates-9oobq
- Requires login to access
- Indian number plates
- Use for: supplemental Indian plate training data

---

## Key Research Findings

### Classical vs Deep Learning ANPR
Classical pipeline (Sobel -> Otsu -> morphological close -> contour filter -> Tesseract)
is the old approach. Accuracy ~82-89% on Indian plates (Kulkarni et al., 2023).
Deep learning (YOLO + EasyOCR): 99.2% plate mAP, 99.5% char accuracy (Srivastava et al., 2024).
Do not use classical approach. It breaks on glare, night, non-standard fonts.

### OCR is the weakest link
None of the existing repos fine-tune OCR on Indian plate fonts. Everyone uses off-the-shelf
EasyOCR/PaddleOCR. Fine-tuning OCR specifically on Indian plate characters is the biggest
single accuracy lever left on the table.

### Two-stage cascade is the correct architecture
Running plate detection on vehicle crops (not the full frame) reduces false positives from
non-vehicle regions and handles small plate bounding boxes relative to full image resolution.
This pattern consistently outperforms single-stage full-frame plate detection.

### The gap between minimum bar and SOTA
- Plate detection: minimum 0.85 vs SOTA 0.99 — large headroom
- OCR accuracy: minimum 0.80 vs SOTA 0.99 — large headroom
- This means differentiation happens via efficiency, robustness, and bonus features

---

## Gaps Nobody Has Solved (Opportunities)

1. OCR fine-tuned on Indian plate fonts — everyone uses off-the-shelf, leaving accuracy on table
2. Gate bar occlusion handling — specific to this dataset, not addressed in any paper
3. Dataset mismatch between Vietnamese training data and Indian evaluation plates
4. Regex post-processing layered on top of OCR output — simple but rarely implemented cleanly

---

## References

1. Srivastava, A. et al. (2024). Automatic Number Plate Detection for Indian Vehicles Using YOLOv5 and EasyOCR. SocProS 2023, Springer Nature. — 99.2% plate mAP, 99.5% char accuracy
2. Lv, C. et al. (2024). Vehicle detection and classification using ensemble of EfficientDet and YOLOv8. PeerJ Computer Science. DOI: 10.7717/peerj-cs.2233
3. Lashkov et al. (2023). Edge-Computing-Facilitated Nighttime Vehicle Detection with CLAHE. IEEE T-ITS Vol.24 No.11. — +6.3% mAP from CLAHE+dehazing
4. Reddy, P. et al. (2024). License Plate Detection using YOLOv8 and Performance Evaluation of EasyOCR, PaddleOCR, Tesseract. IEEE ICCCNT 2024. — PaddleOCR 99% with fine-tuned YOLOv8n
5. IJCA Vol.187 No.48. Real-Time Indian Number Plate Recognition with YOLOv11 and EasyOCR. — 92.4% detection mAP, 88.2% char accuracy, 43ms/frame
6. Ultralytics (2025). YOLO26: arXiv:2509.25164 — NMS-free, STAL, 43% faster CPU, 1.7ms T4 GPU
7. Kulkarni, P. et al. (2023). Automatic Number Plate Recognition for Indian Conditions. IEEE/ResearchGate. — classical baseline 82-89%
