"""
scripts/benchmark.py
─────────────────────
Benchmarks the full pipeline on a video file or synthetic frames.

Outputs
───────
• Per-stage latency breakdown (detection / tracking / drawing)
• GPU memory usage (if CUDA)
• Throughput (FPS) at different resolutions
• Model inference speed at different batch sizes

Usage
─────
    python scripts/benchmark.py
    python scripts/benchmark.py --source path/to/video.mp4 --frames 500
    python scripts/benchmark.py --device cpu --resolutions 320 640 1280
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Make project root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import Config
from utils.logger import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SafeGuard AI — Pipeline Benchmark")
    p.add_argument("--source",      type=str,  default=None,        help="Video source (file or RTSP). Defaults to synthetic frames.")
    p.add_argument("--frames",      type=int,  default=200,         help="Number of frames to benchmark")
    p.add_argument("--device",      type=str,  default="auto",      help="Device: auto | cpu | cuda | mps")
    p.add_argument("--resolutions", nargs="+", type=int, default=[640], help="List of imgsz values to test")
    p.add_argument("--no-tracking", action="store_true",            help="Skip tracking stage")
    return p.parse_args()


def print_header(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def benchmark_resolution(
    detector,
    tracker,
    frames: list[np.ndarray],
    imgsz: int,
    include_tracking: bool,
) -> dict:
    """Run benchmark for a single resolution and return timing stats."""
    import os
    detector._imgsz = imgsz

    det_times, track_times, total_times = [], [], []

    for frame in frames:
        t0 = time.perf_counter()
        det_result = detector.detect(frame)
        t1 = time.perf_counter()

        if include_tracking and tracker:
            tracker.update(det_result, frame)
        t2 = time.perf_counter()

        det_ms   = (t1 - t0) * 1000
        track_ms = (t2 - t1) * 1000

        det_times.append(det_ms)
        track_times.append(track_ms)
        total_times.append(det_ms + track_ms)

    def stats(vals):
        arr = sorted(vals)
        return {
            "min":  round(min(arr), 2),
            "avg":  round(sum(arr) / len(arr), 2),
            "p95":  round(arr[int(len(arr) * 0.95)], 2),
            "max":  round(max(arr), 2),
        }

    avg_total = sum(total_times) / len(total_times)
    fps       = 1000.0 / avg_total if avg_total > 0 else 0

    return {
        "imgsz":    imgsz,
        "fps":      round(fps, 1),
        "detection":  stats(det_times),
        "tracking":   stats(track_times),
        "total":      stats(total_times),
    }


def get_gpu_memory_mb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / 1024 / 1024
    except ImportError:
        pass
    return 0.0


def load_frames(source: str | None, n: int, size: tuple = (640, 640)) -> list[np.ndarray]:
    """Load N frames from a video source, or generate synthetic frames."""
    if source is None:
        print(f"  Generating {n} synthetic BGR frames ({size[0]}x{size[1]}) …")
        rng = np.random.default_rng(42)
        return [rng.integers(0, 256, (*size, 3), dtype=np.uint8) for _ in range(n)]

    frames = []
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"  ⚠️  Cannot open {source} — using synthetic frames instead")
        return load_frames(None, n, size)

    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop
            continue
        frames.append(cv2.resize(frame, size))

    cap.release()
    print(f"  Loaded {n} frames from {source}")
    return frames


def main() -> None:
    args = parse_args()

    # Bootstrap
    cfg_path = Path(__file__).parent.parent / "configs" / "config.yaml"
    Config.get(str(cfg_path))
    if args.device != "auto":
        import os
        os.environ["SAFETY_MODEL__DEVICE"] = args.device
    setup_logging()

    print_header("SafeGuard AI — Pipeline Benchmark")
    print(f"  Frames  : {args.frames}")
    print(f"  Device  : {args.device}")
    print(f"  Sizes   : {args.resolutions}")
    print(f"  Tracking: {'disabled' if args.no_tracking else 'enabled'}")

    # Load components
    print_header("Loading Model")
    try:
        from detection.detector import Detector
        from tracking.tracker  import Tracker

        detector = Detector()
        tracker  = Tracker() if not args.no_tracking else None
        print(f"  ✅ Model loaded on {detector.device}")
    except Exception as exc:
        print(f"  ❌ Failed to load model: {exc}")
        print("  → Make sure model weights exist in models/ directory")
        return

    # Load frames
    print_header("Loading Frames")
    frames = load_frames(args.source, args.frames)

    # Warm up
    print_header("Warming Up (5 frames)")
    for f in frames[:5]:
        detector.detect(f)
    print("  ✅ Warm-up complete")

    # Benchmark each resolution
    print_header("Benchmark Results")
    results = []

    for imgsz in args.resolutions:
        print(f"\n  Testing imgsz={imgsz} …", end="", flush=True)
        if tracker:
            tracker.reset()

        result = benchmark_resolution(
            detector, tracker, frames, imgsz, not args.no_tracking
        )
        results.append(result)

        mem = get_gpu_memory_mb()
        print(f" {result['fps']:.1f} FPS | {result['total']['avg']:.1f}ms avg"
              + (f" | GPU: {mem:.0f}MB" if mem > 0 else ""))

    # Summary table
    print_header("Detailed Breakdown (ms)")
    header = f"{'imgsz':>6}  {'FPS':>6}  {'det avg':>8}  {'det p95':>8}  {'trk avg':>8}  {'total avg':>10}"
    print(f"  {header}")
    print(f"  {'─'*60}")
    for r in results:
        row = (
            f"{r['imgsz']:>6}  "
            f"{r['fps']:>6.1f}  "
            f"{r['detection']['avg']:>8.1f}  "
            f"{r['detection']['p95']:>8.1f}  "
            f"{r['tracking']['avg']:>8.1f}  "
            f"{r['total']['avg']:>10.1f}"
        )
        print(f"  {row}")

    # Recommendations
    print_header("Recommendations")
    best = max(results, key=lambda r: r["fps"])
    if best["fps"] >= 25:
        print(f"  ✅ imgsz={best['imgsz']} delivers {best['fps']} FPS — suitable for real-time use")
    elif best["fps"] >= 10:
        print(f"  ⚠️  imgsz={best['imgsz']} delivers {best['fps']} FPS — consider smaller model or GPU upgrade")
    else:
        print(f"  ❌ Max FPS is {best['fps']} — not suitable for real-time. Use yolov12n.pt or add GPU.")

    print(f"\n  Model avg inference: {detector.avg_inference_ms:.1f}ms over {detector.frame_count} frames")
    print()


if __name__ == "__main__":
    main()
