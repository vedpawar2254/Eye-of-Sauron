"""
vehicle_detector.py — YOLO26s-based vehicle detection module.

Supports three backends:
  pytorch    — Ultralytics YOLO26s (default, auto-downloads weights)
  onnx_fp32  — FP32 ONNX (generated via --export-onnx)
  onnx_int8  — INT8 ONNX (generated via --quantize-int8)

CLI usage:
  python vehicle_detector.py image.jpg --visualize
  python vehicle_detector.py image.jpg --backend onnx_int8
  python vehicle_detector.py --export-onnx
  python vehicle_detector.py --quantize-int8 --calibration-dir ../traindata/images/images
  python vehicle_detector.py image.jpg --output-json out.json
  python vehicle_detector.py video.mp4 --output-json frames.json
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml

from preprocessor import (
    apply_clahe,
    apply_hsv_normalize,
    letterbox,
    preprocess_frame,
    strip_alpha,
    unproject_bbox,
)

# YOLO 0-indexed class IDs → human names
COCO_VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Draw colors per class: BGR
DRAW_COLORS = {
    "car": (255, 0, 0),        # blue
    "motorcycle": (0, 255, 255),  # yellow
    "bus": (0, 255, 0),        # green
    "truck": (0, 0, 255),      # red
}


@dataclass
class Detection:
    vehicle_bbox: List[float]   # [x1, y1, x2, y2] in original image pixels
    vehicle_conf: float
    class_id: int
    class_name: str
    timestamp: str              # ISO 8601 UTC


class VehicleDetector:
    """YOLO26s vehicle detector supporting PyTorch and ONNX backends."""

    COCO_VEHICLE_CLASSES = COCO_VEHICLE_CLASSES

    def __init__(self, config_path: str = "config.yaml", backend: str = "pytorch"):
        """
        Args:
            config_path: Path to config.yaml
            backend: One of 'pytorch', 'onnx_fp32', 'onnx_int8'
        """
        with open(config_path) as f:
            full_cfg = yaml.safe_load(f)

        self.cfg = full_cfg["vehicle_detector"]
        self.pre_cfg = full_cfg["preprocessing"]
        self.input_size = self.cfg["input_size"]
        self.conf_threshold = self.cfg["conf_threshold"]
        self.iou_threshold = self.cfg["iou_threshold"]
        self.backend = backend

        self._model = None
        self._session = None
        self._input_name = None

        if backend == "pytorch":
            self._load_pytorch()
        elif backend == "onnx_fp32":
            path = self.cfg["weights_onnx"]
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"FP32 ONNX model not found at '{path}'. "
                    "Run: python vehicle_detector.py --export-onnx"
                )
            self._load_onnx(path)
        elif backend == "onnx_int8":
            path = self.cfg["weights_int8"]
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"INT8 ONNX model not found at '{path}'. "
                    "Run: python vehicle_detector.py --quantize-int8"
                )
            self._load_onnx(path)
        else:
            raise ValueError(f"Unknown backend '{backend}'. Choose: pytorch, onnx_fp32, onnx_int8")

    # ------------------------------------------------------------------
    # Backend loading
    # ------------------------------------------------------------------

    def _load_pytorch(self):
        from ultralytics import YOLO
        self._model = YOLO(self.cfg["weights_pt"])
        dummy = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        self._model(dummy, verbose=False)  # warmup

    def _load_onnx(self, model_path: str):
        import onnxruntime as ort
        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        self._session = ort.InferenceSession(model_path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _infer_pytorch(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run PyTorch inference. Returns (boxes_xyxy_lb, confs, class_ids)."""
        results = self._model(
            img_bgr,
            verbose=False,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=list(COCO_VEHICLE_CLASSES.keys()),
            imgsz=self.input_size,
        )
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

        boxes = r.boxes.xyxy.cpu().numpy()   # already in input-image pixels
        confs = r.boxes.conf.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        return boxes, confs, cls_ids

    def _infer_onnx(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run ONNX inference for YOLO26s NMS-free output.

        YOLO26s default export outputs (1, 300, 6): top-300 detections already
        deduplicated by the model — no NMS needed. This is the architecture
        advantage cited in eval1: "single forward pass, no post-processing bottleneck."

        Output columns: [x1, y1, x2, y2, conf, class_id] in input image pixels.
        iou_threshold is NOT used here (PyTorch path only).

        Returns: (boxes_xyxy, confs, class_ids) filtered to vehicle classes + conf threshold.
        """
        inp = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[np.newaxis]  # (1, 3, H, W)

        outputs = self._session.run(None, {self._input_name: inp})
        pred = outputs[0][0]  # (300, 6): x1,y1,x2,y2,conf,class_id

        confs = pred[:, 4]
        cls_ids = pred[:, 5].astype(int)

        mask = (confs >= self.conf_threshold) & np.isin(cls_ids, list(COCO_VEHICLE_CLASSES.keys()))
        if not np.any(mask):
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

        return pred[mask, :4], confs[mask], cls_ids[mask]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, img: np.ndarray, preprocess: bool = True) -> List[Detection]:
        """Detect vehicles in a single image.

        Args:
            img: BGR image (or RGBA — alpha stripped automatically)
            preprocess: If True, runs full CLAHE+HSV pipeline. If False, only
                        strips alpha and letterboxes.

        Returns:
            List of Detection, sorted by confidence descending.
        """
        orig_h, orig_w = img.shape[:2]

        if preprocess:
            processed, scale, pad = preprocess_frame(
                img,
                size=self.input_size,
                clahe_clip=self.pre_cfg["clahe_clip"],
                clahe_tile=self.pre_cfg["clahe_tile"],
                hsv_v_max=self.pre_cfg["hsv_v_max"],
            )
        else:
            img_stripped = strip_alpha(img)
            processed, scale, pad = letterbox(img_stripped, self.input_size)

        if self.backend == "pytorch":
            raw_boxes, raw_confs, raw_classes = self._infer_pytorch(processed)
        else:
            raw_boxes, raw_confs, raw_classes = self._infer_onnx(processed)

        timestamp = datetime.now(timezone.utc).isoformat()
        detections = []

        for bbox_lb, conf, cls_id in zip(raw_boxes, raw_confs, raw_classes):
            cls_id = int(cls_id)
            if cls_id not in COCO_VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = unproject_bbox(bbox_lb.tolist(), scale, pad)
            x1 = max(0.0, x1)
            y1 = max(0.0, y1)
            x2 = min(float(orig_w), x2)
            y2 = min(float(orig_h), y2)

            detections.append(Detection(
                vehicle_bbox=[x1, y1, x2, y2],
                vehicle_conf=float(conf),
                class_id=cls_id,
                class_name=COCO_VEHICLE_CLASSES[cls_id],
                timestamp=timestamp,
            ))

        return sorted(detections, key=lambda d: d.vehicle_conf, reverse=True)

    def detect_video_frame(self, frame: np.ndarray, frame_id: int = 0) -> List[Detection]:
        """Detect vehicles in a video frame.

        frame_id is reserved for the Eval 3 NorFair tracker — it will be used
        to associate detections across frames. Not used in Eval 2.
        """
        return self.detect(frame)

    def export_onnx(self, output_path: Optional[str] = None) -> str:
        """Export PyTorch model to FP32 ONNX.

        Args:
            output_path: Override destination path. Defaults to config weights_onnx.

        Returns:
            Path to the exported ONNX file.
        """
        if self.backend != "pytorch":
            raise RuntimeError("ONNX export requires pytorch backend.")

        dest = output_path or self.cfg["weights_onnx"]
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)

        exported = self._model.export(
            format="onnx",
            dynamic=True,       # variable batch size; matches SOT spec
            simplify=True,
            opset=17,
            imgsz=self.input_size,
        )
        # Ultralytics saves next to the .pt file; move to desired path
        if str(exported) != dest:
            import shutil
            shutil.move(str(exported), dest)

        size_mb = os.path.getsize(dest) / 1e6
        print(f"ONNX FP32 exported → {dest} ({size_mb:.1f} MB)")
        return dest

    def quantize_int8(
        self,
        fp32_path: str,
        int8_path: str,
        calibration_dir: str,
        n: int = 200,
    ) -> str:
        """Quantize FP32 ONNX to INT8 using static quantization.

        Args:
            fp32_path: Path to FP32 ONNX model
            int8_path: Destination path for INT8 ONNX model
            calibration_dir: Directory of calibration images
            n: Number of calibration images

        Returns:
            Path to INT8 ONNX model.
        """
        from onnxruntime.quantization import (
            CalibrationDataReader,
            QuantFormat,
            QuantType,
            quantize_static,
        )

        class _CalibReader(CalibrationDataReader):
            def __init__(self_, img_paths, size, pre_cfg, input_name):
                self_._paths = img_paths
                self_._size = size
                self_._pre_cfg = pre_cfg
                self_._input_name = input_name
                self_._idx = 0

            def get_next(self_):
                if self_._idx >= len(self_._paths):
                    return None
                path = self_._paths[self_._idx]
                self_._idx += 1
                img = cv2.imread(str(path))
                if img is None:
                    return self_.get_next()
                processed, _, _ = preprocess_frame(
                    img,
                    size=self_._size,
                    clahe_clip=self_._pre_cfg["clahe_clip"],
                    clahe_tile=self_._pre_cfg["clahe_tile"],
                    hsv_v_max=self_._pre_cfg["hsv_v_max"],
                )
                inp = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                inp = np.transpose(inp, (2, 0, 1))[np.newaxis]
                return {self_._input_name: inp}

        img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        all_imgs = [
            p for p in Path(calibration_dir).rglob("*")
            if p.suffix.lower() in img_exts
        ][:n]

        if not all_imgs:
            raise FileNotFoundError(f"No images found in calibration dir: {calibration_dir}")

        print(f"Calibrating with {len(all_imgs)} images...")

        import onnxruntime as ort
        tmp_session = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
        input_name = tmp_session.get_inputs()[0].name
        del tmp_session

        reader = _CalibReader(all_imgs, self.input_size, self.pre_cfg, input_name)
        os.makedirs(os.path.dirname(int8_path) or ".", exist_ok=True)

        quantize_static(
            model_input=fp32_path,
            model_output=int8_path,
            calibration_data_reader=reader,
            weight_type=QuantType.QInt8,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            reduce_range=False,
        )

        size_mb = os.path.getsize(int8_path) / 1e6
        print(f"INT8 ONNX exported → {int8_path} ({size_mb:.1f} MB)")
        return int8_path

    @staticmethod
    def to_json(detections: List[Detection], indent: int = 2) -> str:
        """Serialize detections to JSON string."""
        return json.dumps(
            [
                {
                    "vehicle_bbox": d.vehicle_bbox,
                    "vehicle_conf": round(d.vehicle_conf, 4),
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "timestamp": d.timestamp,
                }
                for d in detections
            ],
            indent=indent,
        )


# ------------------------------------------------------------------
# Visualization
# ------------------------------------------------------------------

def draw_detections(img: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels on image. Returns annotated copy."""
    out = img.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d.vehicle_bbox]
        color = DRAW_COLORS.get(d.class_name, (128, 128, 128))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{d.class_name} {d.vehicle_conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(out, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="YOLO26n Vehicle Detector")
    p.add_argument("input", nargs="?", help="Image or video path")
    p.add_argument("--backend", default="pytorch",
                   choices=["pytorch", "onnx_fp32", "onnx_int8"])
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--visualize", action="store_true",
                   help="Save annotated image to outputs/")
    p.add_argument("--output-json", help="Write detection JSON to this file")
    p.add_argument("--export-onnx", action="store_true",
                   help="Export PyTorch model to FP32 ONNX then exit")
    p.add_argument("--quantize-int8", action="store_true",
                   help="Quantize FP32 ONNX to INT8 then exit")
    p.add_argument("--calibration-dir", default="../traindata/images/images",
                   help="Image directory for INT8 calibration")
    return p.parse_args()


def process_image(detector: VehicleDetector, path: str, args) -> List[Detection]:
    img = cv2.imread(path)
    if img is None:
        print(f"ERROR: Cannot read image: {path}", file=sys.stderr)
        sys.exit(1)

    detections = detector.detect(img)
    print(f"Detected {len(detections)} vehicle(s) in {path}")

    if args.visualize:
        os.makedirs("outputs", exist_ok=True)
        annotated = draw_detections(img, detections)
        out_name = os.path.join("outputs", os.path.basename(path))
        cv2.imwrite(out_name, annotated)
        print(f"Saved annotated image → {out_name}")

    return detections


def process_video(detector: VehicleDetector, path: str, args) -> List[dict]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {path}", file=sys.stderr)
        sys.exit(1)

    all_results = []
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        dets = detector.detect_video_frame(frame, frame_id)
        frame_result = {
            "frame_id": frame_id,
            "detections": json.loads(VehicleDetector.to_json(dets)),
        }
        all_results.append(frame_result)
        frame_id += 1

    cap.release()
    print(f"Processed {frame_id} frames from {path}")
    return all_results


def main():
    args = parse_args()

    # Export / quantize modes (no input image needed)
    if args.export_onnx:
        detector = VehicleDetector(config_path=args.config, backend="pytorch")
        detector.export_onnx()
        return

    if args.quantize_int8:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        fp32_path = cfg["vehicle_detector"]["weights_onnx"]
        int8_path = cfg["vehicle_detector"]["weights_int8"]
        n = cfg["benchmark"]["calibration_images"]
        detector = VehicleDetector(config_path=args.config, backend="pytorch")
        detector.quantize_int8(fp32_path, int8_path, args.calibration_dir, n=n)
        return

    if not args.input:
        print("ERROR: Provide an input image/video or use --export-onnx / --quantize-int8",
              file=sys.stderr)
        sys.exit(1)

    detector = VehicleDetector(config_path=args.config, backend=args.backend)

    # Detect whether input is video or image
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    ext = Path(args.input).suffix.lower()

    if ext in video_exts:
        results = process_video(detector, args.input, args)
        if args.output_json:
            with open(args.output_json, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Saved frame JSON → {args.output_json}")
        else:
            print(json.dumps(results[:3], indent=2), "... (first 3 frames)")
    else:
        detections = process_image(detector, args.input, args)
        json_str = VehicleDetector.to_json(detections)
        if args.output_json:
            with open(args.output_json, "w") as f:
                f.write(json_str)
            print(f"Saved JSON → {args.output_json}")
        else:
            print(json_str)


if __name__ == "__main__":
    main()
