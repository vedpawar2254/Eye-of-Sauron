# Real-World Challenge Strategy

## The Four Conditions We're Tested On

The private validation set (20% of score) contains:
- Night / low light
- Motion blur
- Headlight glare
- Occlusion (partial plate/vehicle visibility)

Our strategy operates at two levels:
1. **Training time** — augmentation teaches the model to handle degraded inputs
2. **Inference time** — preprocessing corrects degraded inputs before any model sees them

---

## Night / Low Light

### What breaks
Plate reflective material appears dim. Vehicle body becomes indistinguishable from
background. Feature extraction in CNNs depends on contrast — low contrast = missed detections.

### Dataset reality
6.5% of our training data (403 / 6177 images) is nighttime (mean brightness < 60).
A model trained on this distribution without intervention will perform poorly on night.

### Fix 1 — CLAHE at inference (always-on)

CLAHE (Contrast Limited Adaptive Histogram Equalization) operates on local image tiles,
not the whole image globally. This means it boosts contrast in dark regions without
blowing out already-bright regions (headlights).

Parameters:
- Full frame (before vehicle detector): `clip=2.0, tileGridSize=8×8`
- Plate crop (before OCR): `clip=3.0, tileGridSize=4×4` (tighter tiles for small region)

Applied at EVERY inference call, not just during training.
Research basis: +6.3% mAP improvement on nighttime vehicle detection (Lashkov et al.,
IEEE T-ITS 2023), validated on an IoT edge device at inference time.

### Fix 2 — Brightness augmentation during training

```yaml
# In Ultralytics training config:
hsv_v: 0.4      # random brightness jitter ±40%
```

This forces the plate detector to learn from images at 60% and 140% of normal
brightness. Night images become training data effectively.

---

## Motion Blur

### What breaks
Fast-moving vehicles smear pixel edges. YOLO relies on sharp edges for feature
extraction. Blurred plates = failed OCR (characters merge or become indistinct).

### Fix 1 — Blur augmentation during training

```yaml
blur: 0.3       # 30% of training images get random motion/Gaussian blur
```

The model learns that blurry plates are still plates.

### Fix 2 — Detail enhance before OCR

`cv2.detailEnhance(sigma_s=10, sigma_r=0.15)` applied to plate crops before OCR.
This is an edge-preserving smoothing filter that sharpens character boundaries.
Research source: Tkvmaster/ANPR-System — empirically shown to improve PaddleOCR
accuracy on blurred plate crops.

### Fix 3 — Confidence threshold at 0.4 (not 0.5)

Blurred plates are still plates. Lowering the plate detection confidence threshold
from 0.5 to 0.4 recovers partial detections that would otherwise be discarded.
Tradeoff: slightly more false positives — mitigated by the 4-layer post-processing
validation that rejects nonsensical OCR reads.

---

## Headlight Glare

### What breaks
Direct headlight reflection on white license plates creates overexposed regions.
White plate + white glare = plate "disappears" into a bright blob. OCR fails.

### Fix 1 — HSV V-channel normalization (always-on)

Before vehicle detection, normalize the Value channel in HSV space:

```python
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
hsv[:, :, 2] = cv2.normalize(hsv[:, :, 2], None, 0, 200, cv2.NORM_MINMAX)
frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
```

This compresses the brightness range — overexposed headlight regions are pulled down,
dark regions are pulled up — without affecting hue or saturation.

### Fix 2 — Histogram augmentation during training

```yaml
hsv_h: 0.015    # hue jitter
hsv_s: 0.7      # saturation jitter (wide range)
hsv_v: 0.4      # value/brightness jitter
```

High saturation jitter teaches the model to handle the desaturation effect that
glare causes on colored vehicle surfaces.

### Fix 3 — Plate-level CLAHE with higher clip

On the plate crop specifically, CLAHE with `clip=3.0` (higher than full-frame 2.0)
aggressively recovers contrast within the plate region after glare is suppressed
by HSV normalization.

---

## Occlusion

### What breaks
Gate bar cuts across the plate (common in our training data).
Partial vehicle at frame edges confuses the vehicle detector.
Vehicles partially behind pillars or other vehicles.

### Fix 1 — Graceful fallback when vehicle detection fails

If the vehicle detector returns no bounding box (vehicle too occluded or cut off):
→ Run plate detector on the full frame directly
→ System always produces output, never silently fails

### Fix 2 — Mosaic augmentation during training

```yaml
mosaic: 1.0     # combine 4 training images into one mosaic
```

Mosaic training forces the plate detector to detect plates in partial/cropped
contexts — exactly what happens when a gate bar occludes part of the vehicle crop.

### Fix 3 — Confidence threshold at 0.4

Partial plates (50% visible) have lower confidence scores. Threshold at 0.4 instead
of 0.5 recovers these detections. The 4-layer post-processor then validates whether
the partial OCR read is usable.

---

## Self-Evaluation Before Submission

We build our own synthetic challenging validation set to measure robustness retention
before the private test set scores us:

```python
# Applied to 200 clean daytime val images:
night_img = cv2.convertScaleAbs(img, alpha=0.3, beta=0)     # simulate night
blur_img  = cv2.GaussianBlur(img, (15, 15), 0)              # simulate motion blur
glare_img = add_circular_highlight(img, center, radius, intensity=0.6)  # simulate glare
```

Retention score = mAP on synthetic challenging set / mAP on clean set × 100.
Target: ≥ 0.80 retention (excellent robustness tier).
If below 0.75: increase augmentation parameters → retrain → re-measure.

---

---

## Camera Distortion Artifacts

### What we observed in the dataset

Gate cameras commonly use wide-angle lenses. Several dataset images show:
- **Barrel/fisheye distortion** — straight edges bow outward, vehicle geometry warped
- **Vignetting** — dark or transparent border around the frame (some images are RGBA PNGs)
- **Timestamp watermark** — DVR systems burn in "DD/MM/YYYY HH:MM:SS" text at the frame bottom

### Fix 1 — Alpha channel stripping (always-on, first step in preprocessor)

```python
if img.shape[2] == 4:
    img = img[:, :, :3]  # drop alpha channel before any processing
```

RGBA images cause CLAHE and OpenCV color conversions to fail or produce corrupted output.
This runs before letterbox, before CLAHE, before everything.

### Fix 2 — Fisheye distortion: train on distorted data (implicit fix)

We do NOT apply `cv2.undistort`. Why:
- Undistortion requires camera calibration matrix (intrinsics) — we don't have it
- Our training data **is** the distorted images. The model learns plate detection in
  the distorted coordinate frame and is already calibrated to this visual context.
- Undistorting at inference without training on undistorted data would hurt performance.

This is the correct engineering decision: align inference preprocessing with training data distribution.

### Fix 3 — Vignetting: CLAHE tile structure handles it naturally

CLAHE operates on local 8×8 tiles. Dark vignette borders are small relative to tile size
and get locally equalized without affecting the bright central region. No explicit crop needed.

### Fix 4 — Timestamp watermark: OCR runs on plate crop only

The timestamp text appears in the lower portion of the full frame. Because OCR (Stage 3)
runs exclusively on the plate bounding box crop from Stage 2, the timestamp is never
in the OCR input — it sits outside the plate region. No special handling required.

---

## Summary

| Challenge          | Training fix              | Inference fix                         |
|--------------------|---------------------------|---------------------------------------|
| Night              | `hsv_v: 0.4` augmentation| CLAHE (clip=2.0) always-on            |
| Motion blur        | `blur: 0.3` augmentation  | `cv2.detailEnhance` on plate crop     |
| Glare              | `hsv_s: 0.7` augmentation| HSV V-channel normalization           |
| Occlusion          | Mosaic augmentation       | Graceful fallback + conf=0.4          |
| Alpha channel PNG  | (not a training issue)    | Strip alpha before preprocessor       |
| Fisheye distortion | Train on distorted data   | No undistort (no calibration matrix)  |
| Timestamp overlay  | (not a training issue)    | OCR on crop only — timestamp outside  |
