"""
preprocessor.py — Image preprocessing pipeline for vehicle detection.

Pipeline order: strip_alpha → letterbox → apply_clahe → apply_hsv_normalize

CLAHE operates on the L channel in LAB space (perceptually uniform, no color bleeding).
Alpha strip must run first — OpenCV CLAHE/HSV fail silently on 4-channel input.
"""

import cv2
import numpy as np

# Module-level CLAHE cache — avoids allocating a new object on every call (video: 120/sec)
_clahe_cache: dict = {}


def _get_clahe(clip: float, tile: int) -> cv2.CLAHE:
    key = (clip, tile)
    if key not in _clahe_cache:
        _clahe_cache[key] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return _clahe_cache[key]


def strip_alpha(img: np.ndarray) -> np.ndarray:
    """Drop alpha channel from 4-channel BGRA image, returning BGR.

    Matches SOT spec (CONTEXT.md:183): simple channel slice, not compositing.
    If image is already 3-channel (or 1-channel), returns it unchanged.
    """
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[:, :, :3]
    return img


def letterbox(
    img: np.ndarray,
    size: int,
    pad_color: tuple = (114, 114, 114),
) -> tuple:
    """Resize image to square while preserving aspect ratio, padding with pad_color.

    Returns:
        (padded_img, scale, (pad_w, pad_h))
        scale: factor applied to original dimensions
        pad_w, pad_h: pixels of padding added to left/top sides
    """
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    padded = np.full((size, size, 3), pad_color, dtype=np.uint8)
    pad_w = (size - new_w) // 2
    pad_h = (size - new_h) // 2
    padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

    return padded, scale, (pad_w, pad_h)


def apply_clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Apply CLAHE to the L channel in LAB color space.

    Uses LAB (not YCrCb) for perceptually uniform enhancement without color bleeding.

    Args:
        img: BGR image (uint8)
        clip: CLAHE clip limit
        tile: grid tile size (tile x tile)

    Returns:
        BGR image with enhanced luminance
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_enhanced = _get_clahe(clip, tile).apply(l)
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def apply_hsv_normalize(img: np.ndarray, v_max: int = 200) -> np.ndarray:
    """Normalize the V (Value) channel in HSV space to [0, v_max].

    Scales V channel into [0, v_max] via NORM_MINMAX, suppressing headlight
    highlights by keeping the output ceiling at v_max (default 200).

    This matches SOT intent: headlight suppression without restretching to 255.
    Divergence note: an earlier implementation clipped at v_max then normalized
    to [0, 255], which partially undid the suppression. This version is correct.

    Args:
        img: BGR image (uint8)
        v_max: output ceiling for V channel (suppresses highlights above this level)

    Returns:
        BGR image with suppressed highlights
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_norm = cv2.normalize(v, None, 0, v_max, cv2.NORM_MINMAX).astype(np.uint8)
    hsv_norm = cv2.merge([h, s, v_norm])
    return cv2.cvtColor(hsv_norm, cv2.COLOR_HSV2BGR)


def preprocess_frame(
    img: np.ndarray,
    size: int = 416,
    clahe_clip: float = 2.0,
    clahe_tile: int = 8,
    hsv_v_max: int = 200,
) -> tuple:
    """Full preprocessing pipeline: strip_alpha → letterbox → CLAHE → HSV normalize.

    Args:
        img: Input image (any channel count)
        size: Target square size
        clahe_clip: CLAHE clip limit
        clahe_tile: CLAHE tile grid size
        hsv_v_max: HSV V-channel clip max

    Returns:
        (processed_img, scale, (pad_w, pad_h))
    """
    img = strip_alpha(img)
    img, scale, pad = letterbox(img, size)
    img = apply_clahe(img, clip=clahe_clip, tile=clahe_tile)
    img = apply_hsv_normalize(img, v_max=hsv_v_max)
    return img, scale, pad


def unproject_bbox(
    bbox_lb: list,
    scale: float,
    pad: tuple,
) -> list:
    """Convert bounding box from letterboxed coordinates to original image coordinates.

    Args:
        bbox_lb: [x1, y1, x2, y2] in letterboxed image pixels
        scale: scale factor used during letterboxing
        pad: (pad_w, pad_h) pixels added to left/top

    Returns:
        [x1, y1, x2, y2] in original image pixels (float)
    """
    pad_w, pad_h = pad
    x1_lb, y1_lb, x2_lb, y2_lb = bbox_lb
    x1 = (x1_lb - pad_w) / scale
    y1 = (y1_lb - pad_h) / scale
    x2 = (x2_lb - pad_w) / scale
    y2 = (y2_lb - pad_h) / scale
    return [x1, y1, x2, y2]


def preprocess_plate_crop(
    img: np.ndarray,
    clahe_clip: float = 3.0,
    clahe_tile: int = 4,
) -> np.ndarray:
    """Preprocessing stub for plate crops (Eval 3).

    Values default to config spec (preprocessing.plate_clahe_clip/tile).
    Pass values read from config.yaml to keep config as single source of truth.

    Args:
        img: BGR (or BGRA) plate crop
        clahe_clip: CLAHE clip limit (config: preprocessing.plate_clahe_clip)
        clahe_tile: CLAHE tile size  (config: preprocessing.plate_clahe_tile)

    Returns:
        Enhanced BGR image
    """
    img = strip_alpha(img)
    img = apply_clahe(img, clip=clahe_clip, tile=clahe_tile)
    return img
