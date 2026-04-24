# Eval 2 — Vehicle Detection Module

## Module Summary

| Parameter | Value |
|---|---|
| Model | YOLO26s (NMS-free, MuSGD, DFL removed) |
| Weights | `yolo26s.pt` (auto-downloaded via Ultralytics) |
| Input size | 416 × 416 px |
| GFLOPs | 4.81 @ 416 |
| Vehicle classes | car (2), motorcycle (3), bus (5), truck (7) |
| Confidence threshold | 0.40 (production) / 0.001 (mAP eval) |
| Backend options | `pytorch`, `onnx_fp32`, `onnx_int8` |

---

## Accuracy — COCO val2017 (796 vehicle images)

Evaluation protocol: vehicle classes only (car/motorcycle/bus/truck), `conf=0.001`, `iou=0.45`, `imgsz=416`. All 796 COCO val images that contain at least one vehicle.

| Metric | Value |
|---|---|
| **mAP@0.5** | **0.644** ✓ (threshold: 0.50) |
| mAP@0.5:0.95 | 0.463 |
| mAP small | 0.181 |
| mAP medium | 0.440 |
| mAP large | 0.720 |

---

## Efficiency — Latency Benchmark

Protocol: 10 warmup → 100 timed runs, model forward pass only (no pre/post-processing).
Input: random 416×416 tensor. Hardware: Colab T4 GPU.

| Backend | Size (MB) | GFLOPs | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|
| FP32 PyTorch | 19.5 | 4.81 | _fill after re-run_ | _fill_ | _fill_ |
| FP32 ONNX | _fill_ | N/A | _fill_ | _fill_ | _fill_ |
| INT8 ONNX | _fill_ | N/A | _fill_ | _fill_ | _fill_ |

- GFLOPs limit: 5.0 — **4.81 @ 416 ✓**

---

## Bonus Points (+12)

| Bonus | Points | Evidence |
|---|---|---|
| FP32 ONNX export | +3 | `weights/vehicle_detector_fp32.onnx` |
| INT8 static quantization | +3 | `weights/vehicle_detector_int8.onnx` (QDQ, per-channel, 200 cal images) |
| CLAHE preprocessing | +3 | `preprocessor.apply_clahe` — always-on in `preprocess_frame` |
| HSV normalization | +3 | `preprocessor.apply_hsv_normalize` — always-on in `preprocess_frame` |

---

## Preprocessing Pipeline

```
strip_alpha → letterbox(416×416) → CLAHE → HSV normalize
```

| Stage | Detail |
|---|---|
| `strip_alpha` | 4-ch BGRA → 3-ch BGR (simple slice; SOT spec) |
| `letterbox` | Preserve aspect ratio, pad with (114,114,114), scale = min(416/w, 416/h) |
| `apply_clahe` | CLAHE on L channel in LAB space (clip=2.0, tile=8×8); perceptually uniform, no color bleeding |
| `apply_hsv_normalize` | `cv2.NORM_MINMAX(V, 0, 200)` in HSV space; suppresses headlight highlights (ceiling=200, not restretched to 255) |

`preprocess=False` skips CLAHE/HSV — used for clean mAP benchmarking.

---

## Architecture Notes

**YOLO26s:**
- NMS-free: ONNX output is `(1, 300, 6)` — top-300 pre-deduplicated detections per image
- No manual NMS needed on ONNX path → single forward pass, no post-processing bottleneck
- DFL (Distribution Focal Loss) removed → simpler head, faster inference
- MuSGD optimizer → better convergence

**Why YOLO26s over YOLO26n:**
- YOLO26n: 2.28 GFLOPs @ 416, vehicle mAP@0.5 = 0.416 (below 0.50 threshold)
- YOLO26s: 4.81 GFLOPs @ 416 (within 5.0 limit), vehicle mAP@0.5 = 0.644 ✓

---

## Quick Start

```bash
cd eval2/

# Single image (PyTorch, with preprocessing)
python vehicle_detector.py image.jpg --visualize

# ONNX FP32 backend
python vehicle_detector.py image.jpg --backend onnx_fp32

# INT8 backend
python vehicle_detector.py image.jpg --backend onnx_int8

# Export FP32 ONNX
python vehicle_detector.py --export-onnx

# Quantize INT8 (2-5 min)
python vehicle_detector.py --quantize-int8 --calibration-dir ../traindata/images/images

# Speed benchmark (3 backends)
python evaluate/benchmark_speed.py

# mAP — vehicle-only, all 796 images  [REPORTED NUMBER]
python evaluate/compute_map.py

# mAP — all 80 COCO classes
python evaluate/compute_map.py --all-classes
```

---

## Output JSON Format

```json
[
  {
    "vehicle_bbox": [142.3, 87.1, 410.5, 305.8],
    "vehicle_conf": 0.8741,
    "class_id": 2,
    "class_name": "car",
    "timestamp": "2025-01-15T14:32:07.123456+00:00"
  }
]
```

- `vehicle_bbox`: `[x1, y1, x2, y2]` in original image pixels
- `vehicle_conf`: confidence score in [0, 1]
- `class_id`: YOLO 0-indexed (car=2, motorcycle=3, bus=5, truck=7)
- `timestamp`: ISO 8601 UTC

---

## File Layout

```
eval2/
  config.yaml                  — all hyperparameters (single source of truth)
  preprocessor.py              — strip_alpha, letterbox, CLAHE, HSV, unproject_bbox
  vehicle_detector.py          — VehicleDetector class + CLI
  requirements.txt             — pip dependencies
  generate_augmented_test.py   — 7 augmentation types for stress testing
  weights/
    vehicle_detector_fp32.onnx — FP32 ONNX (generated via --export-onnx)
    vehicle_detector_int8.onnx — INT8 ONNX (generated via --quantize-int8)
  evaluate/
    benchmark_speed.py         — latency + model size + GFLOPs
    compute_map.py             — COCO val2017 mAP (vehicle-only default)
    map_results.json           — filled after compute_map.py run
    benchmark_results.json     — filled after benchmark_speed.py run
  outputs/
    *.jpg                      — annotated images from --visualize
  coco/
    val2017/                   — COCO validation images (5000)
    annotations/               — instances_val2017.json
```

---

## Resources

- YOLO26s: Ultralytics (Apache 2.0)
- COCO val2017: Microsoft COCO dataset (CC BY 4.0)
- pycocotools: COCO API
