# Pipeline Architecture

## System Overview

KnightSight EdgeVision is a three-stage vehicle intelligence pipeline designed for
edge deployment. Each stage is an independent, swappable module.

```
INPUT
(image or video frame)
         │
         ▼
┌────────────────────┐
│   PREPROCESSOR     │   Alpha strip → letterbox → CLAHE + glare correction
│   (always-on)      │   applied to every frame before any model sees it
│                    │   Handles: alpha channel PNGs, vignetting, night, glare
└────────────────────┘
         │
         ▼
┌────────────────────┐
│  STAGE 1           │   Locates vehicles in the frame
│  Vehicle Detector  │   YOLOv8n pretrained COCO
│                    │   Output: vehicle bounding boxes + confidence
└────────────────────┘
         │
         ├── no vehicle found → fallback: run Stage 2 on full frame
         │
         ▼
  [Crop vehicle ROI]
         │
         ▼
┌────────────────────┐
│  STAGE 2           │   Locates license plate within vehicle crop
│  Plate Detector    │   YOLOv8n fine-tuned (distilled from YOLOv8s)
│                    │   Output: plate bounding box + confidence
└────────────────────┘
         │
         ├── plate area < 300px² → skip OCR, flag as "too_small"
         │
         ▼
  [Crop + preprocess plate]
         │
         ▼
┌────────────────────┐
│  STAGE 3           │   Reads alphanumeric characters from plate crop
│  OCR Engine        │   PaddleOCR v3 mobile
│                    │   Output: raw character string + confidence
└────────────────────┘
         │
         ▼
┌────────────────────┐
│  POST-PROCESSOR    │   Cleans, corrects, validates plate text
│                    │   4-layer system (see Model Choices doc)
└────────────────────┘
         │
         ▼
┌────────────────────┐   (video input only)
│  TRACKER           │   NorFair IoU tracker
│  (video mode)      │   Best frame: score = Laplacian variance × plate area
│                    │   OCR only the sharpest+largest frame per track
│                    │   Character-level voting across frames per position
│                    │   (majority vote beats max-confidence string)
└────────────────────┘
         │
         ▼
┌────────────────────┐
│  OUTPUT            │
│  {                 │
│    vehicle_bbox,   │
│    vehicle_conf,   │
│    plate_bbox,     │
│    plate_text,     │
│    format_verified,│
│    ocr_conf,       │
│    authorized,     │
│    timestamp       │
│  }                 │
└────────────────────┘
         │
         ▼
┌────────────────────┐
│  STREAMLIT APP     │   AUTHORIZED (green) / UNAUTHORIZED (red)  [app layer only]
│                    │   Editable whitelist, detection log, CSV export  [use-case demo]
│                    │   Edge device emulator: 5 device profiles,
│                    │   per-stage latency, estimated FPS
└────────────────────┘
```

## Why Three Separate Stages

Each stage solves a fundamentally different problem:

- **Stage 1** — object detection at scene level (large objects, COCO-trained)
- **Stage 2** — object detection at detail level (small objects, domain-specific)
- **Stage 3** — sequence recognition (characters, not objects)

Combining these into one model would require a single architecture to simultaneously
handle large-scale scene understanding and fine-grained character recognition.
That is a harder optimization problem than three focused models. Modular also means:
each component can be independently improved, replaced, or benchmarked.

## Graceful Degradation

The pipeline never silently fails. If Stage 1 finds no vehicle (extreme darkness,
vehicle too close, cut off at frame edge), Stage 2 runs on the full frame directly.
This ensures the system always produces output, even on hard inputs.
