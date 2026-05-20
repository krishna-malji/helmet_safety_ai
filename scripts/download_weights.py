"""
scripts/download_weights.py
────────────────────────────
Downloads YOLOv12 model weights and the DeepSORT Re-ID model.

Usage
─────
    python scripts/download_weights.py               # download yolov12x (default)
    python scripts/download_weights.py --model nano  # lighter model
    python scripts/download_weights.py --all         # all variants

Available models
────────────────
    nano   → yolov12n.pt   (~6MB,  ~80 FPS on GPU)
    small  → yolov12s.pt   (~22MB, ~60 FPS)
    medium → yolov12m.pt   (~50MB, ~40 FPS)
    large  → yolov12l.pt   (~83MB, ~30 FPS)
    xlarge → yolov12x.pt   (~110MB,~22 FPS)  ← recommended for accuracy
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

# ── Model registry ────────────────────────────────────────────
# These are the Ultralytics COCO-pretrained base weights.
# For PPE detection, you still need to fine-tune on a PPE dataset.
# See README.md for fine-tuning instructions.

YOLO_MODELS = {
    "nano":   ("yolov12n.pt", "https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12n.pt"),
    "small":  ("yolov12s.pt", "https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12s.pt"),
    "medium": ("yolov12m.pt", "https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12m.pt"),
    "large":  ("yolov12l.pt", "https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12l.pt"),
    "xlarge": ("yolov12x.pt", "https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12x.pt"),
}

# MobileNet ReID model for DeepSORT
REID_MODEL = (
    "deepsort_reid.pt",
    "https://github.com/levan92/deep_sort_realtime/releases/download/v1.3.2/mobilenet_v2_pretrained.pt",
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download SafeGuard AI model weights")
    p.add_argument(
        "--model",
        choices=list(YOLO_MODELS.keys()),
        default="xlarge",
        help="YOLO model variant to download (default: xlarge)",
    )
    p.add_argument("--all",    action="store_true", help="Download all YOLO variants")
    p.add_argument("--no-reid", action="store_true", help="Skip Re-ID model download")
    p.add_argument("--force",  action="store_true", help="Overwrite existing files")
    return p.parse_args()


def download(url: str, dest: Path, force: bool = False) -> bool:
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / 1024 / 1024
        print(f"  ✓  {dest.name} already exists ({size_mb:.1f} MB) — skipping. Use --force to re-download.")
        return True

    print(f"  ↓  Downloading {dest.name} …")
    print(f"     URL: {url}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        def progress(count, block_size, total):
            if total > 0:
                pct = min(100, int(count * block_size / total * 100))
                bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
                sys.stdout.write(f"\r     [{bar}] {pct}%")
                sys.stdout.flush()

        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print()  # newline after progress bar

        size_mb = dest.stat().st_size / 1024 / 1024
        print(f"  ✅  {dest.name} downloaded ({size_mb:.1f} MB)")
        return True

    except Exception as exc:
        print(f"\n  ❌  Failed to download {dest.name}: {exc}")
        if dest.exists():
            dest.unlink()
        return False


def main() -> None:
    args = parse_args()

    print("\n⛑️  SafeGuard AI — Model Weight Downloader")
    print(f"   Destination: {MODELS_DIR}\n")

    success_count = 0
    total = 0

    # YOLO weights
    models_to_get = list(YOLO_MODELS.items()) if args.all else [(args.model, YOLO_MODELS[args.model])]

    for variant, (filename, url) in models_to_get:
        total += 1
        dest = MODELS_DIR / filename
        if download(url, dest, force=args.force):
            success_count += 1

    # ReID weights
    if not args.no_reid:
        total += 1
        filename, url = REID_MODEL
        dest = MODELS_DIR / filename
        if download(url, dest, force=args.force):
            success_count += 1

    # Summary
    print(f"\n{'─' * 50}")
    print(f"  Downloaded {success_count}/{total} files\n")

    if success_count == total:
        print("  ✅ All weights ready. You can now run:")
        print("     python main.py --dashboard\n")
        print("  ⚠️  Note: These are COCO-pretrained base weights.")
        print("     For best PPE detection, fine-tune on a PPE dataset first.")
        print("     See README.md → Custom Training section.\n")
    else:
        print("  ⚠️  Some downloads failed. Check your internet connection.")
        print("     You can also manually place weights in the models/ folder.\n")


if __name__ == "__main__":
    main()
