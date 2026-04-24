# Model Choices & Reasoning

## Stage 1: Vehicle Detection — YOLO26n (pretrained COCO)

**Why YOLO26n:**

- Pretrained on COCO which contains all required vehicle classes:
car (2), motorcycle (3), bus (5), truck (7)
- Already achieves 0.567 [mAP@0.5](mailto:mAP@0.5) on COCO val — exceeds the 0.50 minimum threshold
with zero additional training
- 5.4 GFLOPs at 640×640. We run it at 416×416 → ~2.28 GFLOPs. Within budget.
- NMS-free architecture: single forward pass, no post-processing bottleneck
- CPU ONNX latency: 38.9ms @ 640×640 → faster at 416×416. T4 TensorRT: 1.7ms.
- 6.3 MB on disk (1.6 MB after INT8 quantization)
- Same Ultralytics API as YOLOv8 — drop-in replacement, trivial ONNX export

**Why not fine-tune it:**
Benchmark minimum for vehicle detection is 0.50 mAP. Pretrained COCO model
already clears this. Training time better spent on plate detector, where
fine-tuning on domain-specific data directly improves an 8% score criterion.

**Why not YOLOv8n:**
YOLO26n is strictly better — same nano size class, higher mAP (40.9 vs 37.3),
NMS-free inference, faster on both GPU and CPU. No reason to use the older model.

---

## Stage 2: Plate Detector — YOLO26n distilled from YOLO26s

### Training strategy: Knowledge Distillation

**Step 1 — Train the teacher: YOLO26s**
YOLO26s (20.7 GFLOPs, 9.5M params) is too heavy for production but achieves higher
accuracy. STAL (Small-Target-Aware Label Assignment) makes it particularly effective
for tiny plates (our dataset: 6.6% plates under 500px²).
Fine-tuned on our mixed dataset: 6177 Vietnamese gate/highway/street images +
Indian plate dataset (Kaggle deepakat002, CC0).

**Step 2 — Distill to student: YOLO26n**
The student (YOLO26n) learns from both hard labels (ground truth bboxes) and soft
targets (teacher's output logits via KL divergence loss). The student inherits the
teacher's learned representations while staying at nano size.

Result: YOLO26n accuracy approaching YOLO26s, at YOLO26n cost.
YOLO26n's STAL assignment also directly improves tiny plate detection — dual benefit.
This earns +4 bonus points and produces the best possible nano-scale plate detector.

**Why not YOLOv8n for plates:**
YOLO26n has STAL (Small-Target-Aware Label Assignment) — directly addresses the
plate detection problem (small, distant plates on highway images). Same nano cost
class, strictly better architecture for this task.

**Input size — 320×320 on vehicle crop (not full frame):**
The plate detector receives a vehicle crop, not a full 640×640 frame.
Vehicle crops in this dataset are naturally small. Running at 320×320 on the crop:

- Plate occupies a larger portion of the detector's visual field → better detection
- ~1.35 GFLOPs per inference (vs 5.4 if run on full frame at 640×640)

**Plate size handling:**
- Area < 300 px²: skip OCR entirely, flag `too_small` (17×17 px — physically unreadable)
- Area 300–1500 px²: bicubic 2× upscale before OCR (`cv2.INTER_LANCZOS4`) — characters go from ~4px to ~8px wide, within OCR readable range
- Area > 1500 px²: direct OCR, no upscaling needed

**Training data composition:**

- 6177 provided images (Vietnamese plates, gate/highway/street scenarios)
- Indian plate dataset (Kaggle, CC0) — bridges Vietnamese→Indian domain gap
- Augmentation: HSV jitter, motion blur, brightness, mosaic, rotation ±10°
- Filtered: removed annotations with area < 300px² (noise, physically undetectable)
- Split: 80% train / 20% val, stratified by scenario type

---

## Stage 3: OCR — PaddleOCR v3 Mobile

**Why PaddleOCR over EasyOCR:**

- EasyOCR English model: ~190 MB total. Pipeline size limit is 150 MB. EasyOCR alone
blows the size budget before adding any detection model.
- PaddleOCR v3 mobile: ~15 MB total (detection + recognition heads).
- Research (IEEE ICCCNT 2024): PaddleOCR achieves 99% character accuracy when paired
with a fine-tuned YOLO plate detector. This is our exact setup.

**Why recognition head only (not full PaddleOCR pipeline):**
PaddleOCR has two components: text detection (finds text regions) + text recognition
(reads characters). We already have a precise plate bounding box from Stage 2. We
only need the recognition head. This halves OCR model size and latency.

**Why not Tesseract:**
Tesseract without preprocessing achieves 70–85% on Indian plates (Kulkarni et al.,
2023). Requires heavy morphological preprocessing, adds fragility. PaddleOCR handles
the same inputs more robustly out of the box.

**Why not TrOCR:**
~350 MB. Exceeds total pipeline size limit alone.

---

## Post-Processing: 4-Layer Validation

Raw OCR output is noisy. Four layers correct it before output:

**Layer 1 — Sanitize**
Strip spaces, hyphens, dots. Uppercase everything.
`"MH - 12 ab 1234"` → `"MH12AB1234"`

**Layer 2 — Position-aware character correction**
OCR confuses visually similar characters. Plate format constrains which positions
must be letters vs digits. Use this to resolve ambiguity:

```
Positions 0-1 (state code):  must be LETTERS  → 0→O, 1→I, 8→B, 5→S
Positions 2-3 (district):    must be DIGITS   → O→0, I→1, B→8, S→5
Positions 4-5 (series):      must be LETTERS  → same as 0-1
Positions 6-9 (number):      must be DIGITS   → same as 2-3
```

**Layer 3 — Format regex matching**
Match against all known Indian plate formats (7 patterns):


| Format       | Pattern                              | Example    |
| ------------ | ------------------------------------ | ---------- |
| Standard     | `[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}` | MH12AB1234 |
| BH Series    | `[0-9]{2}BH[0-9]{4}[A-Z]{2}`         | 24BH1234AA |
| Old standard | `[A-Z]{2}[0-9]{2}[A-Z]{1}[0-9]{4}`   | MH01A1234  |
| Temporary    | `TEMP[0-9]{4}`                       | TEMP1234   |
| Government   | `GOI[0-9]+`                          | GOI1234    |
| Military     | `[0-9]{2}A[0-9]{4}`                  | 00A1234    |
| Diplomatic   | `CD[0-9]{2}[0-9]{2}`                 | CD1234     |


Plates failing all patterns are output as-is with `format_verified: false`.
They are not discarded — an unverified plate read is still useful data.

**Layer 4 — State code validation**
Positions 0-1 must form a valid Indian state/UT code.
All 36 codes are hardcoded (MH, DL, KA, TN, UP, RJ, GJ, WB...).
Invalid state code → flag `state_valid: false` but retain the read.

---

## Budget Summary


| Component             | GFLOPs   | Size (FP32) | Size (INT8) |
| --------------------- | -------- | ----------- | ----------- |
| Vehicle detector 416² | 2.28     | 6.3 MB      | 1.6 MB      |
| Plate detector 320²   | 1.35     | ~6 MB       | ~1.5 MB     |
| PaddleOCR mobile      | 0.50     | 15 MB       | 15 MB       |
| **Total**             | **4.13** | **~27 MB**  | **~18 MB**  |
| **Limit**             | ≤ 5.0    | ≤ 150 MB    | ≤ 150 MB    |


