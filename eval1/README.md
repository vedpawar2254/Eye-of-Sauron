# Evaluation 1 — System Design Pitch
# 7:00 PM Day 1 | Duration: 5–10 minutes

## Deliverables

| File                          | Covers                                          |
|-------------------------------|-------------------------------------------------|
| 01_pipeline_architecture.md   | High-level pipeline block diagram               |
| 02_model_choices.md           | Model selection rationale + budget math         |
| 03_real_world_strategy.md     | Night / blur / glare / occlusion strategy       |
| 04_deployment_plan.md         | Edge optimization + ONNX + quantization + app   |

## Pitch Flow (suggested 8 minutes)

1. Problem statement (1 min)
   — What KnightSight actually needs: access control, not just detection
   — Why it's hard: edge compute, night, glare, Indian plates

2. Pipeline walkthrough (2 min)
   — Three independent stages, why modular
   — Graceful fallback design

3. Model choices (2 min)
   — Why each model, FLOPs budget, size budget
   — Knowledge distillation as differentiator

4. Real-world strategy (2 min)
   — CLAHE + HSV normalization at inference
   — Augmentation during training
   — Self-evaluation loop before submission

5. Deployment (1 min)
   — ONNX + INT8, GPU primary / CPU fallback
   — Streamlit: AUTHORIZED / UNAUTHORIZED + CSV log  (app layer only — use-case demo)
   — 5-command setup

## Key Numbers to Have Ready

- Total pipeline: 4.13 GFLOPs, ~18 MB (INT8), ~76ms CPU ONNX
- Limits: 5 GFLOPs, 150 MB, 250ms
- Vehicle detection mAP baseline: 0.567 (COCO pretrained, zero training)
- Bonus points targeted: +18 out of +20
