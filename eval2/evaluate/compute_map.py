"""
compute_map.py — Compute vehicle detection mAP on COCO val2017.

Why COCO val: traindata has plate labels only (class_id=1), no vehicle ground truth.
COCO val2017 is the standard YOLO mAP benchmark.

COCO download (run in Colab notebook, not here):
  !mkdir -p coco
  !wget -q http://images.cocodataset.org/zips/val2017.zip -O coco/val2017.zip
  !wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip -O coco/ann.zip
  !cd coco && unzip -q val2017.zip && unzip -q ann.zip && rm *.zip

Usage:
  cd eval2/
  python evaluate/compute_map.py
  python evaluate/compute_map.py --max-images 500 --backend pytorch
  python evaluate/compute_map.py --backend onnx_fp32
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))


# YOLO 0-indexed → COCO 1-indexed vehicle category IDs
YOLO_TO_COCO_CAT = {2: 3, 3: 4, 5: 6, 7: 8}
COCO_VEHICLE_CAT_IDS = list(YOLO_TO_COCO_CAT.values())  # [3, 4, 6, 8]


def load_coco_annotations(ann_file: str, vehicle_cat_ids: list) -> tuple:
    """Load COCO annotations, filter to vehicle categories.

    Returns:
        (coco_gt, image_ids_with_vehicles)
        coco_gt: pycocotools COCO object
        image_ids_with_vehicles: sorted list of image IDs that have ≥1 vehicle annotation
    """
    from pycocotools.coco import COCO
    coco_gt = COCO(ann_file)

    ann_ids = coco_gt.getAnnIds(catIds=vehicle_cat_ids)
    anns = coco_gt.loadAnns(ann_ids)
    img_ids = sorted({a["image_id"] for a in anns})
    print(f"COCO val: {len(img_ids)} images with vehicle annotations")
    return coco_gt, img_ids


def run_detection(
    detector,
    img_dir: str,
    coco_gt,
    img_ids: list,
    max_images: int,
    preprocess: bool = True,
) -> list:
    """Run detector on COCO images, return COCO-format results.

    Result format per detection:
      {image_id, category_id, bbox: [x, y, w, h], score}

    Note: bbox must be [x1, y1, width, height], NOT [x1, y1, x2, y2].
    YOLO→COCO category_id mapping: {2:3, 3:4, 5:6, 7:8}

    preprocess=False: skips CLAHE/HSV — reproduces Ultralytics published 0.567 mAP@0.5.
    preprocess=True (default): real production pipeline with CLAHE+HSV applied.
    """
    import cv2

    results = []
    selected = img_ids[:max_images]

    for img_id in tqdm(selected, desc="Detecting"):
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = os.path.join(img_dir, img_info["file_name"])

        img = cv2.imread(img_path)
        if img is None:
            continue

        detections = detector.detect(img, preprocess=preprocess)

        for d in detections:
            coco_cat_id = YOLO_TO_COCO_CAT.get(d.class_id)
            if coco_cat_id is None:
                continue

            x1, y1, x2, y2 = d.vehicle_bbox
            w = x2 - x1
            h = y2 - y1

            results.append({
                "image_id": img_id,
                "category_id": coco_cat_id,
                "bbox": [x1, y1, w, h],
                "score": round(d.vehicle_conf, 4),
            })

    return results


def evaluate_map(coco_gt, dt_results: list, cat_ids: list) -> tuple:
    """Run COCOeval once; return (overall_dict, per_class_dict).

    Per-class AP@0.5 extracted from evaluator.precision array — no extra eval cycles.
    precision shape: (T, R, K, A, M)
      T=IoU thresholds, R=recall points, K=categories, A=area ranges, M=max dets
    Index [0, :, i, 0, 2] = IoU@0.5, all recall, cat i, all areas, maxDet=100
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cat_name_map = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}

    if not dt_results:
        print("WARNING: No detections — mAP will be 0")
        overall = {"mAP_50": 0.0, "mAP_50_95": 0.0}
        per_class = {cat_name_map[cid]: 0.0 for cid in cat_ids if cid in cat_name_map}
        return overall, per_class

    coco_dt = coco_gt.loadRes(dt_results)
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.catIds = cat_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # stats[0] = mAP@0.5:0.95, stats[1] = mAP@0.5
    overall = {
        "mAP_50_95": float(evaluator.stats[0]),
        "mAP_50": float(evaluator.stats[1]),
        "mAP_small": float(evaluator.stats[3]),
        "mAP_medium": float(evaluator.stats[4]),
        "mAP_large": float(evaluator.stats[5]),
    }

    # Extract per-class AP@0.5 from already-computed precision array (no re-eval)
    per_class = {}
    for i, cid in enumerate(cat_ids):
        cat_name = cat_name_map.get(cid, str(cid))
        prec = evaluator.eval["precision"][0, :, i, 0, 2]  # IoU@0.5, all recall, area=all, maxDet=100
        valid = prec[prec > -1]
        per_class[cat_name] = float(np.mean(valid)) if valid.size > 0 else 0.0

    return overall, per_class


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--backend", default="pytorch",
                   choices=["pytorch", "onnx_fp32", "onnx_int8"])
    p.add_argument("--max-images", type=int, default=500,
                   help="Limit number of images (500 for quick eval, 5000 for full)")
    p.add_argument("--no-preprocess", action="store_true",
                   help="Skip CLAHE/HSV — reproduces Ultralytics published 0.567 baseline")
    args = p.parse_args()

    config_path = args.config
    if not os.path.exists(config_path):
        config_path = os.path.join(Path(__file__).parent.parent, "config.yaml")

    with open(config_path) as f:
        full_cfg = yaml.safe_load(f)

    coco_cfg = full_cfg["coco"]
    img_dir = coco_cfg["val_images_dir"]
    ann_file = coco_cfg["annotations_file"]
    vehicle_cat_ids = coco_cfg["vehicle_cat_ids"]

    # Resolve paths relative to eval2/ root
    root = str(Path(__file__).parent.parent)
    if not os.path.isabs(img_dir):
        img_dir = os.path.join(root, img_dir)
    if not os.path.isabs(ann_file):
        ann_file = os.path.join(root, ann_file)

    if not os.path.exists(ann_file):
        print(f"ERROR: Annotation file not found: {ann_file}")
        print("Download COCO val2017 first (see docstring at top of this file).")
        sys.exit(1)

    if not os.path.exists(img_dir):
        print(f"ERROR: Image directory not found: {img_dir}")
        sys.exit(1)

    from vehicle_detector import VehicleDetector
    print(f"Loading detector (backend={args.backend})...")
    detector = VehicleDetector(config_path=config_path, backend=args.backend)

    coco_gt, img_ids = load_coco_annotations(ann_file, vehicle_cat_ids)

    preprocess = not args.no_preprocess
    print(f"Running on {min(args.max_images, len(img_ids))} images (preprocess={preprocess})...")
    dt_results = run_detection(detector, img_dir, coco_gt, img_ids, args.max_images, preprocess=preprocess)
    print(f"Total detections: {len(dt_results)}")

    print("\n--- Overall mAP ---")
    overall, per_cls = evaluate_map(coco_gt, dt_results, vehicle_cat_ids)

    print("\n--- Per-class AP@0.5 ---")
    for name, ap in per_cls.items():
        print(f"  {name:<15} {ap:.4f}")

    output = {
        "backend": args.backend,
        "preprocessed": preprocess,
        "num_images": min(args.max_images, len(img_ids)),
        "num_detections": len(dt_results),
        "overall": overall,
        "per_class_ap50": per_cls,
    }

    out_path = os.path.join(Path(__file__).parent, "map_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {out_path}")
    print(f"\nmAP@0.5       : {overall['mAP_50']:.4f}")
    print(f"mAP@0.5:0.95  : {overall['mAP_50_95']:.4f}")


if __name__ == "__main__":
    main()
