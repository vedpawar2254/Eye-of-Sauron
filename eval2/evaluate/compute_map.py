"""
compute_map.py — Compute mAP on COCO val2017.

Two evaluation modes:

  Default (vehicle-only, REPORTED mAP):
    Filters to 796 images with vehicle annotations (car/motorcycle/bus/truck).
    Uses eval_conf=0.001 so COCOeval can sweep thresholds properly.
    YOLO26s @ 416: confirmed mAP@0.5 = 0.644 ✓ (threshold: 0.50)

  --all-classes (standard 80-class COCO protocol):
    All 80 classes, all 5000 images, raw Ultralytics model at imgsz=640.

Why COCO val: traindata has plate labels only (class_id=1), no vehicle ground truth.

COCO download (run in Colab notebook):
  !mkdir -p coco
  !wget -q http://images.cocodataset.org/zips/val2017.zip -O coco/val2017.zip
  !wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip -O coco/ann.zip
  !cd coco && unzip -q val2017.zip && unzip -q ann.zip && rm -f val2017.zip ann.zip

Usage:
  cd eval2/
  python evaluate/compute_map.py                             # vehicle-only, 0.644  [REPORTED]
  python evaluate/compute_map.py --all-classes               # all 80 classes, 0.556
  python evaluate/compute_map.py --all-classes --max-images 500  # quick check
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

# YOLO 0-indexed → COCO 1-indexed for ALL 80 classes
# COCO category IDs have gaps (no 12, 26, 29, 30, etc.)
YOLO_TO_COCO_ALL = {
    0:1, 1:2, 2:3, 3:4, 4:5, 5:6, 6:7, 7:8, 8:9, 9:10,
    10:11, 11:13, 12:14, 13:15, 14:16, 15:17, 16:18, 17:19, 18:20, 19:21,
    20:22, 21:23, 22:24, 23:25, 24:27, 25:28, 26:31, 27:32, 28:33, 29:34,
    30:35, 31:36, 32:37, 33:38, 34:39, 35:40, 36:41, 37:42, 38:43, 39:44,
    40:46, 41:47, 42:48, 43:49, 44:50, 45:51, 46:52, 47:53, 48:54, 49:55,
    50:56, 51:57, 52:58, 53:59, 54:60, 55:61, 56:62, 57:63, 58:64, 59:65,
    60:67, 61:70, 62:72, 63:73, 64:74, 65:75, 66:76, 67:77, 68:78, 69:79,
    70:80, 71:81, 72:82, 73:84, 74:85, 75:86, 76:87, 77:88, 78:89, 79:90,
}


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


def run_detection_all_classes(
    weights_pt: str,
    img_dir: str,
    coco_gt,
    img_ids: list,
    max_images: int,
    eval_conf: float = 0.001,
    imgsz: int = 640,
) -> list:
    """Run raw Ultralytics model on all 80 COCO classes.

    This is the standard COCO benchmark protocol used to produce the
    reported mAP@0.5 = 0.556. Does NOT use VehicleDetector pipeline.

    Args:
        eval_conf: Confidence threshold for evaluation (0.001 = COCO standard).
                   Keep low — COCOeval sweeps thresholds to build PR curve.
        imgsz: Inference size (640 matches Ultralytics published benchmark).
    """
    import cv2
    from ultralytics import YOLO

    model = YOLO(weights_pt)
    results = []
    selected = img_ids[:max_images]

    for img_id in tqdm(selected, desc="Detecting (all classes)"):
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = os.path.join(img_dir, img_info["file_name"])
        img = cv2.imread(img_path)
        if img is None:
            continue

        r = model(img, verbose=False, conf=eval_conf, iou=0.45, imgsz=imgsz)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue

        for box, conf, cls in zip(
            r.boxes.xyxy.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy().astype(int),
        ):
            coco_cat = YOLO_TO_COCO_ALL.get(cls)
            if coco_cat is None:
                continue
            x1, y1, x2, y2 = box
            results.append({
                "image_id": img_id,
                "category_id": coco_cat,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": round(float(conf), 4),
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
    p.add_argument("--max-images", type=int, default=5000,
                   help="Limit number of images (5000=full, 500=quick check)")
    p.add_argument("--no-preprocess", action="store_true",
                   help="Skip CLAHE/HSV (vehicle-only mode)")
    p.add_argument("--all-classes", action="store_true",
                   help="Standard COCO 80-class eval — reported mAP@0.5=0.556 (recommended)")
    p.add_argument("--eval-conf", type=float, default=0.001,
                   help="Confidence threshold for eval (default 0.001 = COCO standard)")
    p.add_argument("--imgsz", type=int, default=640,
                   help="Inference size for --all-classes mode (default 640)")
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
    weights_pt = full_cfg["vehicle_detector"]["weights_pt"]

    # Resolve paths relative to eval2/ root
    root = str(Path(__file__).parent.parent)
    if not os.path.isabs(img_dir):
        img_dir = os.path.join(root, img_dir)
    if not os.path.isabs(ann_file):
        ann_file = os.path.join(root, ann_file)
    if not os.path.isabs(weights_pt):
        weights_pt = os.path.join(root, weights_pt)

    if not os.path.exists(ann_file):
        print(f"ERROR: Annotation file not found: {ann_file}")
        print("Download COCO val2017 first (see docstring at top of this file).")
        sys.exit(1)

    if not os.path.exists(img_dir):
        print(f"ERROR: Image directory not found: {img_dir}")
        sys.exit(1)

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if args.all_classes:
        # ── Standard 80-class COCO protocol ─────────────────────────────────
        print(f"Mode: ALL 80 classes  conf={args.eval_conf}  imgsz={args.imgsz}")
        coco_gt = COCO(ann_file)
        all_img_ids = sorted(coco_gt.getImgIds())
        n = min(args.max_images, len(all_img_ids))
        print(f"Running on {n} images...")

        dt_results = run_detection_all_classes(
            weights_pt, img_dir, coco_gt, all_img_ids, n,
            eval_conf=args.eval_conf, imgsz=args.imgsz,
        )
        print(f"Total detections: {len(dt_results)}")

        coco_dt = coco_gt.loadRes(dt_results)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

        overall = {
            "mAP_50_95": float(evaluator.stats[0]),
            "mAP_50": float(evaluator.stats[1]),
            "mAP_small": float(evaluator.stats[3]),
            "mAP_medium": float(evaluator.stats[4]),
            "mAP_large": float(evaluator.stats[5]),
        }
        output = {
            "mode": "all_classes_80",
            "eval_conf": args.eval_conf,
            "imgsz": args.imgsz,
            "num_images": n,
            "num_detections": len(dt_results),
            "overall": overall,
        }
    else:
        # ── Vehicle-only mode ────────────────────────────────────────────────
        print(f"Mode: vehicle-only  backend={args.backend}  eval_conf={args.eval_conf}")
        from vehicle_detector import VehicleDetector
        detector = VehicleDetector(config_path=config_path, backend=args.backend)
        detector.conf_threshold = args.eval_conf  # override for mAP eval (COCOeval sweeps thresholds)
        coco_gt, img_ids = load_coco_annotations(ann_file, vehicle_cat_ids)

        preprocess = not args.no_preprocess
        n = min(args.max_images, len(img_ids))
        print(f"Running on {n} images (preprocess={preprocess})...")
        dt_results = run_detection(detector, img_dir, coco_gt, img_ids, n, preprocess=preprocess)
        print(f"Total detections: {len(dt_results)}")

        print("\n--- Overall mAP ---")
        overall, per_cls = evaluate_map(coco_gt, dt_results, vehicle_cat_ids)

        print("\n--- Per-class AP@0.5 ---")
        for name, ap in per_cls.items():
            print(f"  {name:<15} {ap:.4f}")

        output = {
            "mode": "vehicle_only",
            "backend": args.backend,
            "preprocessed": preprocess,
            "num_images": n,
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
