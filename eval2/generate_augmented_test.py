"""
generate_augmented_test.py — Generate hard-case augmented test images.

Picks N source images from traindata, applies 7 augmentation types that stress-test
the preprocessing pipeline and vehicle detector. Saves to traindata/augmented_test/.

Augmentation types (each saved as a separate image):
  night        — severe brightness reduction, simulate night driving
  glare        — overexposed white ellipse (headlight blast)
  blur         — heavy motion blur (fast-moving vehicle / shaky cam)
  rain         — diagonal streak overlay
  fog          — additive white haze
  low_contrast — gamma compression, washed-out appearance
  rgba         — 4-channel PNG with alpha vignette (tests strip_alpha)

Usage:
  cd eval2/
  python generate_augmented_test.py
  python generate_augmented_test.py --n 20 --source ../traindata/images/images
  python generate_augmented_test.py --out ../traindata/augmented_test
"""

import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np


# ------------------------------------------------------------------
# Augmentation functions
# ------------------------------------------------------------------

def aug_night(img: np.ndarray, seed: int = 0) -> np.ndarray:
    """Severe brightness drop + slight blue tint. Simulates night driving."""
    rng = np.random.default_rng(seed)
    factor = rng.uniform(0.12, 0.25)   # 12–25% brightness
    dark = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    # Add slight blue cast (night sky ambient)
    dark[:, :, 0] = np.clip(dark[:, :, 0].astype(int) + 15, 0, 255)  # boost B channel
    return dark


def aug_glare(img: np.ndarray, seed: int = 0) -> np.ndarray:
    """Overexposed elliptical glare blob. Simulates oncoming headlight."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = img.shape[:2]
    cx = int(rng.uniform(0.2, 0.8) * w)
    cy = int(rng.uniform(0.2, 0.6) * h)
    rx = int(rng.uniform(0.05, 0.15) * w)
    ry = int(rng.uniform(0.05, 0.12) * h)

    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
    # Gaussian falloff from center
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=rx // 2, sigmaY=ry // 2)
    mask = np.clip(mask / mask.max(), 0, 1)

    # Blend toward white (255,255,255) using mask intensity
    white = np.full_like(out, 255, dtype=np.float32)
    blend = rng.uniform(0.75, 1.0)
    out_f = out.astype(np.float32)
    out_f = out_f + mask[:, :, None] * (white - out_f) * blend
    return np.clip(out_f, 0, 255).astype(np.uint8)


def aug_blur(img: np.ndarray, seed: int = 0) -> np.ndarray:
    """Horizontal motion blur. Simulates fast-moving vehicle or camera shake."""
    rng = np.random.default_rng(seed)
    length = int(rng.uniform(20, 45))
    angle = rng.uniform(-10, 10)

    # Build motion blur kernel
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0 / length
    # Rotate kernel to simulate angle
    M = cv2.getRotationMatrix2D((length // 2, length // 2), angle, 1)
    kernel = cv2.warpAffine(kernel, M, (length, length))
    kernel /= kernel.sum() + 1e-6
    return cv2.filter2D(img, -1, kernel)


def aug_rain(img: np.ndarray, seed: int = 0) -> np.ndarray:
    """Diagonal white streaks overlay. Simulates rain on lens."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    n_streaks = int(rng.uniform(400, 800))

    # Pre-generate all coords at once (no Python loop for math)
    x1s = rng.integers(0, w, n_streaks)
    y1s = rng.integers(0, h, n_streaks)
    lengths = rng.integers(10, 40, n_streaks)
    angles = np.deg2rad(rng.uniform(70, 80, n_streaks))
    x2s = np.clip((x1s + lengths * np.cos(angles)).astype(int), 0, w - 1)
    y2s = np.clip((y1s + lengths * np.sin(angles)).astype(int), 0, h - 1)
    alpha = rng.uniform(0.4, 0.9)

    # Draw all streaks on one canvas, blend once
    rain_layer = np.zeros_like(img)
    for i in range(n_streaks):
        cv2.line(rain_layer, (int(x1s[i]), int(y1s[i])), (int(x2s[i]), int(y2s[i])), (200, 200, 210), 1)

    return cv2.addWeighted(rain_layer, alpha, img, 1 - alpha, 0)


def aug_fog(img: np.ndarray, seed: int = 0) -> np.ndarray:
    """Additive white haze. Simulates foggy/dusty conditions."""
    rng = np.random.default_rng(seed)
    fog_intensity = rng.uniform(0.4, 0.65)
    fog_layer = np.full_like(img, 220, dtype=np.float32)
    out = img.astype(np.float32) * (1 - fog_intensity) + fog_layer * fog_intensity
    return np.clip(out, 0, 255).astype(np.uint8)


def aug_low_contrast(img: np.ndarray, seed: int = 0) -> np.ndarray:
    """Gamma compression + reduced dynamic range. Simulates washed-out / overcast."""
    rng = np.random.default_rng(seed)
    gamma = rng.uniform(0.35, 0.55)    # <1 = brighter midtones, compressed highlights
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)], dtype=np.uint8)
    gamma_img = cv2.LUT(img, table)
    # Compress to [30, 220] range (reduce contrast)
    lo, hi = 30, 220
    out = ((gamma_img.astype(np.float32) / 255.0) * (hi - lo) + lo).astype(np.uint8)
    return out


def aug_rgba(img: np.ndarray, seed: int = 0) -> np.ndarray:
    """Add alpha channel with vignette falloff. Returns RGBA (4-channel) image.

    Tests strip_alpha() — edges go semi-transparent with alpha fade.
    """
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    # Circular vignette alpha
    Y, X = np.ogrid[:h, :w]
    cx, cy = w / 2, h / 2
    dist = np.sqrt(((X - cx) / (w / 2)) ** 2 + ((Y - cy) / (h / 2)) ** 2)
    alpha = np.clip(1.0 - rng.uniform(0.6, 0.9) * dist, 0, 1)
    alpha_ch = (alpha * 255).astype(np.uint8)
    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha_ch
    return rgba


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

AUGMENTATIONS = {
    "night":        aug_night,
    "glare":        aug_glare,
    "blur":         aug_blur,
    "rain":         aug_rain,
    "fog":          aug_fog,
    "low_contrast": aug_low_contrast,
    "rgba":         aug_rgba,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="../traindata/images/images",
                   help="Source image directory")
    p.add_argument("--out", default="../traindata/augmented_test",
                   help="Output directory")
    p.add_argument("--n", type=int, default=10,
                   help="Number of source images to augment")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--types", nargs="+", default=list(AUGMENTATIONS.keys()),
                   choices=list(AUGMENTATIONS.keys()),
                   help="Which augmentation types to generate")
    args = p.parse_args()

    src_dir = Path(args.source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_imgs = sorted(src_dir.glob("*.jpg")) + sorted(src_dir.glob("*.png"))
    if not all_imgs:
        print(f"ERROR: No images found in {src_dir}")
        return

    rng = random.Random(args.seed)
    selected = rng.sample(all_imgs, min(args.n, len(all_imgs)))
    print(f"Source: {src_dir}  ({len(all_imgs)} images total, using {len(selected)})")
    print(f"Output: {out_dir}")
    print(f"Types:  {args.types}")
    print()

    generated = []
    for i, src_path in enumerate(selected):
        img = cv2.imread(str(src_path))
        if img is None:
            print(f"  SKIP (unreadable): {src_path.name}")
            continue

        stem = src_path.stem
        for aug_name in args.types:
            fn = AUGMENTATIONS[aug_name]
            aug_img = fn(img, seed=args.seed + i)

            if aug_name == "rgba":
                out_name = f"{stem}__{aug_name}.png"
                out_path = out_dir / out_name
                cv2.imwrite(str(out_path), aug_img)
            else:
                out_name = f"{stem}__{aug_name}.jpg"
                out_path = out_dir / out_name
                cv2.imwrite(str(out_path), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

            generated.append(str(out_path))
            print(f"  [{i+1:2d}/{len(selected)}] {aug_name:<14} → {out_name}")

    print(f"\nDone. {len(generated)} augmented images saved to {out_dir}/")
    return generated


if __name__ == "__main__":
    main()
