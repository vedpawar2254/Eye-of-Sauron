# Deployment Plan & Edge Optimization

## Target Environment

Primary: Google Colab (CPU or T4 GPU) — mandated by challenge.  
Secondary: Edge device (Jetson Nano/Orin) — for bonus benchmarking.

---

## Optimization Stack

### Layer 1 — Architecture (built-in efficiency)

Every efficiency decision is made at the architecture level before writing a line
of training code. This is the highest-leverage point.


| Decision                            | Why it saves resources             |
| ----------------------------------- | ---------------------------------- |
| YOLO26n vehicle detector at 416×416 | 2.28 GFLOPs vs 5.4 at 640×640      |
| YOLO26n plate detector at 320×320   | 1.35 GFLOPs vs 5.4 on full frame   |
| NMS-free YOLO26n architecture       | No post-processing bottleneck      |
| PaddleOCR recognition head only     | Skip text detection (we have bbox) |
| Knowledge distillation (26s→26n)    | Nano accuracy at nano cost         |


Total pipeline: 4.13 GFLOPs, ~18 MB (INT8). Well under 5 GFLOP / 150 MB limits.

### Layer 2 — ONNX Export (+3 bonus)

Both YOLO models exported to ONNX after training:

```python
model.export(format='onnx', dynamic=True, simplify=True, opset=17)
```

ONNX runtime is 30–40% faster than PyTorch CPU inference.
Also enables deployment on any hardware without PyTorch dependency.
Enables the next layer (quantization).

### Layer 3 — INT8 Static Quantization (+3 bonus)

After ONNX export, apply static INT8 quantization using onnxruntime:

```python
from onnxruntime.quantization import quantize_static, CalibrationDataReader
quantize_static(model_fp32, model_int8, calibration_data_reader)
```

Calibration data: 200 representative images from our val set.
Validation: ensure accuracy drop < 2% (required to claim the bonus).

Size reduction:

- YOLOv8n FP32: 6.3 MB → INT8: ~1.6 MB
- Total pipeline FP32: ~27 MB → INT8: ~18 MB

### Layer 4 — Knowledge Distillation (+4 bonus)

Distillation compresses YOLO26s accuracy into YOLO26n size.
YOLO26s teacher brings STAL (Small-Target-Aware Label Assignment) — critical for
tiny plates in highway images. Student inherits this learned representation.

Training order:

1. Train YOLO26s on full mixed dataset → save teacher weights
2. Load teacher, run on training data, save soft output logits
3. Train YOLO26n with combined loss:
  - Hard loss: standard YOLO detection loss on ground truth labels
  - Soft loss: KL divergence between student output and teacher soft labels
  - Combined: `total_loss = hard_loss + α * soft_loss` (α = 0.5)

---

## Latency Benchmarks


| Configuration            | Vehicle det | Plate det | OCR    | Total   |
| ------------------------ | ----------- | --------- | ------ | ------- |
| Colab T4 GPU (FP32)      | ~3 ms       | ~2 ms     | ~5 ms  | ~10 ms  |
| Colab T4 GPU (INT8 TRT)  | ~2 ms       | ~1 ms     | ~4 ms  | ~7 ms   |
| Colab CPU (FP32 PyTorch) | ~50 ms      | ~30 ms    | ~80 ms | ~160 ms |
| Colab CPU (INT8 ONNX)    | ~16 ms      | ~10 ms    | ~50 ms | ~76 ms  |


Limit: ≤ 250ms on Colab. CPU ONNX path: ~76ms. YOLO26n NMS-free = 3× faster than
YOLOv8n on CPU. Passes with huge margin.
Note: YOLO26n CPU ONNX: 38.9ms @ 640². At 416² → ~16ms. At 320² → ~10ms.
Note: latency measurement excludes preprocessing/postprocessing per benchmark rules.

---

## Runtime: GPU Primary, CPU ONNX Fallback

```python
# pipeline.py — device selection
import onnxruntime as ort

providers = (
    ['CUDAExecutionProvider', 'CPUExecutionProvider']
    if ort.get_device() == 'GPU'
    else ['CPUExecutionProvider']
)
session = ort.InferenceSession(model_path, providers=providers)
```

Single codebase, automatic hardware detection. No code changes for CPU vs GPU.

---

## Application Deployment

### Streamlit app (+2 bonus)

```
streamlit run app.py
```

Features:

- Image upload (JPG/PNG) and video upload (MP4/AVI)
- Real-time bounding box overlay: vehicle (blue), plate (green/red)
- Detected plate text displayed prominently with confidence score
- AUTHORIZED (green banner) / UNAUTHORIZED (red banner)  ← app layer only (use-case demo)
- Editable authorized plates list in sidebar  ← app layer only
- Detection log table: timestamp, plate, confidence, status
- Download log as CSV
- **Edge device emulator panel** (see below)

### Edge Device Emulator (in-app, no physical hardware required)

A sidebar panel that shows per-stage and total latency for 5 device profiles.
Measured rows come from actual benchmarks on current hardware.
Estimated rows are derived from published Ultralytics device benchmarks scaled
to our input resolutions using the formula: `t_device × (input_res / 640)²`.

| Device | Vehicle det | Plate det | OCR | Total | FPS est. |
|---|---|---|---|---|---|
| Colab T4 GPU (measured) | ~2 ms | ~1 ms | ~4 ms | ~7 ms | ~143 |
| Colab CPU INT8 (measured) | ~16 ms | ~10 ms | ~50 ms | ~76 ms | ~13 |
| Jetson Orin NX FP16 TRT* | ~4 ms | ~2 ms | ~8 ms | ~14 ms | ~71 |
| Jetson Nano FP16 TRT* | ~15 ms | ~10 ms | ~30 ms | ~55 ms | ~18 |
| Raspberry Pi 4 CPU* | ~150 ms | ~90 ms | ~180 ms | ~420 ms | ~2 |

*estimated — not measured on physical hardware. Clearly labelled in the UI.

Implementation: ~30 lines of Streamlit. Device selector in sidebar, latency
table updates on every inference, FPS counter shows `1000 / total_ms`.
Actual measured latency from `time.perf_counter()` around each stage is always
shown alongside the device estimate — judges can compare real vs estimated.

### Setup in ≤ 5 commands (required by deployment criterion)

```bash
git clone <repo>
cd eye_of_sauron
pip install -r requirements.txt
python pipeline.py --download-weights
streamlit run app.py
```

Weights hosted on HuggingFace Hub or Google Drive (public link in README).
No manual weight management required.

---

## What We Report in README

Per benchmark requirements, all metrics must be computed on validation/test sets
and reported with dataset name, split size, and conditions.


| Metric                                      | Value reported                             |
| ------------------------------------------- | ------------------------------------------ |
| Vehicle detection [mAP@0.5](mailto:mAP@0.5) | YOLO26n COCO pretrained on COCO val: 0.567 |
| Plate detection [mAP@0.5](mailto:mAP@0.5)   | Fine-tuned model on our 20% stratified val |
| OCR character accuracy                      | PaddleOCR on plate crops from val set      |
| Robustness retention                        | Synthetic night/blur/glare val, formula:   |
|                                             | mAP_challenging / mAP_clean × 100          |
| FLOPs                                       | fvcore measurement at reported input res   |
| Inference latency                           | Colab GPU + Colab CPU ONNX, separate rows  |
| Model size                                  | FP32 and INT8, reported separately         |


---

## Edge Device Path (Bonus +5 if available)

If Jetson Nano or Raspberry Pi is available:

```python
# TensorRT export for Jetson
model.export(format='engine', device=0, half=True)  # FP16 TensorRT
```

Expected latency on Jetson Orin NX:

- YOLOv8n FP16: ~10–15ms per model
- Full pipeline: ~25–35ms total

This earns +5 bonus points — the single highest-value bonus item.

---

## External Resources to Disclose in README


| Resource                            | License    | Use                        |
| ----------------------------------- | ---------- | -------------------------- |
| YOLO26n/s COCO pretrained weights   | AGPL-3.0   | Vehicle detection baseline |
| Vietnamese plate dataset (provided) | Challenge  | Plate detector training    |
| Kaggle deepakat002 Indian plates    | CC0        | Plate detector training    |
| Ultralytics library                 | AGPL-3.0   | Training framework         |
| PaddleOCR v3                        | Apache-2.0 | OCR engine                 |
| NorFair                             | Apache-2.0 | Object tracking            |
| OpenCV                              | Apache-2.0 | Preprocessing              |


