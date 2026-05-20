"""
scripts/draw_zones.py
──────────────────────
Standalone tool for drawing and saving safety zones interactively.

Opens a video frame (or webcam snapshot) and lets you draw polygon
zones with your mouse. Saves to configs/zones.json on exit.

Usage
─────
    python scripts/draw_zones.py                    # use first webcam
    python scripts/draw_zones.py --source video.mp4
    python scripts/draw_zones.py --source rtsp://...
    python scripts/draw_zones.py --load configs/zones.json   # edit existing zones
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.config import Config


def main() -> None:
    p = argparse.ArgumentParser(description="SafeGuard AI — Interactive Zone Editor")
    p.add_argument("--source", type=str, default=0,     help="Camera source")
    p.add_argument("--load",   type=str, default=None,  help="Load existing zones.json")
    p.add_argument("--output", type=str, default="configs/zones.json", help="Save path")
    args = p.parse_args()

    Config.get()

    from safety.zone_manager import ZoneManager

    zm = ZoneManager(zone_file=args.load)

    try:
        source = int(args.source)
    except (TypeError, ValueError):
        source = args.source

    print("\n🗺️  SafeGuard AI — Zone Editor")
    print("  Left click  → Add vertex")
    print("  Right click → Finish zone")
    print("  R → Reset current polygon")
    print("  S → Save zones")
    print("  Q → Quit\n")

    zm.run_zone_editor(source=source)

    if zm.zones:
        zm.save_to_file(args.output)
        print(f"\n✅ Saved {len(zm.zones)} zones to {args.output}")
        for name, zone in zm.zones.items():
            print(f"   • {name}: {len(zone.polygon)} vertices")


if __name__ == "__main__":
    main()
