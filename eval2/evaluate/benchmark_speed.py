"""
benchmark_speed.py — Latency, size, and FLOPs benchmarks for vehicle detector.

Measures ONLY model forward pass (no preprocessing/postprocessing).
Protocol: 10 warmup runs → 100 timed runs → report mean, P50, P95.

Three backends benchmarked:
  1. FP32 PyTorch
  2. FP32 ONNX
  3. INT8 ONNX

Usage:
  cd eval2/
  python evaluate/benchmark_speed.py
  python evaluate/benchmark_speed.py --config config.yaml
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))


def make_dummy_input(input_size: int):
    """Prepare a dummy input tensor (outside timer)."""
    dummy_bgr = np.random.randint(0, 255, (input_size, input_size, 3), dtype=np.uint8)
    inp = cv2.cvtColor(dummy_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(inp, (2, 0, 1))[np.newaxis]  # (1, 3, H, W)
    return inp


def timed_runs(fn, warmup: int, n: int):
    """Run fn() warmup times (discarded) then n times (timed).

    Returns list of latencies in milliseconds.
    """
    for _ in range(warmup):
        fn()

    latencies = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        latencies.append((time.perf_counter() - t0) * 1000)
    return latencies


def stats(latencies):
    arr = np.array(latencies)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def model_size_mb(path: str) -> float:
    if not os.path.exists(path):
        return -1.0
    return os.path.getsize(path) / 1e6


def measure_flops(model, input_size: int) -> float:
    """Measure GFLOPs for PyTorch model using fvcore."""
    try:
        import torch
        from fvcore.nn import FlopCountAnalysis
        dummy = torch.zeros(1, 3, input_size, input_size)
        flops = FlopCountAnalysis(model.model.eval(), dummy)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        return flops.total() / 1e9
    except Exception as e:
        print(f"  [FLOPs] Skipped: {e}")
        return -1.0


def benchmark_pytorch(cfg: dict, bench_cfg: dict, input_size: int) -> dict:
    print("\n[1/3] Benchmarking FP32 PyTorch...")
    from ultralytics import YOLO
    model = YOLO(cfg["weights_pt"])

    # Warmup with full model call to settle memory
    dummy_bgr = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    model(dummy_bgr, verbose=False)

    inp = make_dummy_input(input_size)

    import torch
    inp_tensor = torch.from_numpy(inp)

    def forward():
        with torch.no_grad():
            model.model(inp_tensor)
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # GPU ops are async; sync before stopping timer

    latencies = timed_runs(forward, bench_cfg["warmup_runs"], bench_cfg["timed_runs"])
    s = stats(latencies)

    gflops = measure_flops(model, input_size)
    weights_path = cfg["weights_pt"]
    size_mb = model_size_mb(weights_path) if os.path.exists(weights_path) else -1.0

    result = {
        "backend": "FP32 PyTorch",
        "model_size_mb": round(size_mb, 2),
        "gflops": round(gflops, 3),
        **{k: round(v, 2) for k, v in s.items()},
    }
    print(f"  Mean: {s['mean_ms']:.2f}ms  P50: {s['p50_ms']:.2f}ms  P95: {s['p95_ms']:.2f}ms")
    print(f"  Size: {size_mb:.1f} MB  GFLOPs: {gflops:.3f}")
    return result


def benchmark_onnx(label: str, model_path: str, bench_cfg: dict, input_size: int) -> dict:
    print(f"\n[{label}] Benchmarking {label}...")
    import onnxruntime as ort

    if not os.path.exists(model_path):
        print(f"  SKIP — model not found: {model_path}")
        return {"backend": label, "skipped": True, "reason": f"model not found: {model_path}"}

    available = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(model_path, providers=providers)
    input_name = session.get_inputs()[0].name

    inp = make_dummy_input(input_size)

    def forward():
        session.run(None, {input_name: inp})

    latencies = timed_runs(forward, bench_cfg["warmup_runs"], bench_cfg["timed_runs"])
    s = stats(latencies)
    size_mb = model_size_mb(model_path)

    result = {
        "backend": label,
        "model_size_mb": round(size_mb, 2),
        "gflops": "N/A",
        **{k: round(v, 2) for k, v in s.items()},
    }
    print(f"  Mean: {s['mean_ms']:.2f}ms  P50: {s['p50_ms']:.2f}ms  P95: {s['p95_ms']:.2f}ms")
    print(f"  Size: {size_mb:.1f} MB")
    return result


def print_table(results: list):
    header = f"{'Backend':<20} {'Size(MB)':>9} {'GFLOPs':>8} {'Mean(ms)':>10} {'P50(ms)':>8} {'P95(ms)':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for r in results:
        if r.get("skipped"):
            print(f"{r['backend']:<20} {'SKIPPED'}")
            continue
        print(
            f"{r['backend']:<20} "
            f"{r['model_size_mb']:>9.2f} "
            f"{str(r['gflops']):>8} "
            f"{r['mean_ms']:>10.2f} "
            f"{r['p50_ms']:>8.2f} "
            f"{r['p95_ms']:>8.2f}"
        )
    print("=" * len(header))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()

    # Run from eval2/ root
    config_path = args.config
    if not os.path.exists(config_path):
        config_path = os.path.join(Path(__file__).parent.parent, "config.yaml")

    with open(config_path) as f:
        full_cfg = yaml.safe_load(f)

    cfg = full_cfg["vehicle_detector"]
    bench_cfg = full_cfg["benchmark"]
    input_size = cfg["input_size"]

    results = []

    results.append(benchmark_pytorch(cfg, bench_cfg, input_size))
    results.append(benchmark_onnx("FP32 ONNX", cfg["weights_onnx"], bench_cfg, input_size))
    results.append(benchmark_onnx("INT8 ONNX", cfg["weights_int8"], bench_cfg, input_size))

    print_table(results)

    out_path = os.path.join(Path(__file__).parent, "benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
