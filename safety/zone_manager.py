"""
safety/zone_manager.py
───────────────────────
Manages spatial safety zones on the camera plane.

Features
────────
• Polygon-based zone definitions loaded from config
• Interactive zone editor (draw zones with mouse clicks on a live frame)
• Point-in-polygon worker assignment
• Per-zone compliance statistics
• Zone heatmap generation (violation density over time)
• Export / import zone definitions as JSON
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from utils.config import Config

logger = logging.getLogger(__name__)


# ── Zone dataclass ────────────────────────────────────────────

@dataclass
class Zone:
    """A named polygon zone with its PPE rules and runtime stats."""
    name:        str
    polygon:     list[list[int]]           # [[x,y], ...]
    required_ppe: list[str]                # config PPE keys
    color_bgr:   tuple = (57, 255, 20)     # display color

    # Runtime stats (reset on each session)
    worker_count:    int   = 0
    violation_count: int   = 0
    violation_frames: int  = 0
    total_frames:    int   = 0

    @property
    def compliance_rate(self) -> float:
        if self.total_frames == 0:
            return 1.0
        return 1.0 - (self.violation_frames / self.total_frames)

    @property
    def np_polygon(self) -> np.ndarray:
        return np.array(self.polygon, dtype=np.int32)

    def contains_point(self, x: int, y: int) -> bool:
        """Point-in-polygon test using shared geometry utility."""
        from utils.geometry import point_in_polygon
        if len(self.polygon) < 3:
            return False
        return point_in_polygon(x, y, self.polygon)

    def centroid(self) -> tuple[int, int]:
        pts = np.array(self.polygon)
        return int(pts[:, 0].mean()), int(pts[:, 1].mean())


# ── Zone Manager ──────────────────────────────────────────────

class ZoneManager:
    """
    Loads, renders, and manages spatial zones.

    Usage
    -----
    >>> zm = ZoneManager()
    >>> zone_name = zm.find_zone(cx, cy)
    >>> zm.draw_zones(frame)
    """

    def __init__(self, zone_file: Optional[str] = None) -> None:
        self._cfg   = Config.get()
        self._zones: dict[str, Zone] = {}
        self._heatmap: Optional[np.ndarray] = None

        if zone_file and Path(zone_file).exists():
            self.load_from_file(zone_file)
        else:
            self._load_from_config()

        logger.info("ZoneManager loaded %d zones", len(self._zones))

    # ── Setup ────────────────────────────────────────────────

    def _load_from_config(self) -> None:
        safety = self._cfg["safety"]
        zones_cfg = safety.get("zones", {})
        colors_cycle = [
            (57, 255, 20), (0, 215, 255), (255, 144, 30),
            (180, 0, 255), (0, 140, 255), (255, 255, 0),
        ]
        for i, (name, data) in enumerate(zones_cfg.items()):
            poly = data.get("polygon")
            if not poly:
                continue
            self._zones[name] = Zone(
                name=name,
                polygon=poly,
                required_ppe=data.get("required", safety.get("required_ppe", [])),
                color_bgr=colors_cycle[i % len(colors_cycle)],
            )

    # ── Public API ───────────────────────────────────────────

    def find_zone(self, x: int, y: int) -> str:
        """Return the name of the zone containing point (x, y), or 'general'."""
        for name, zone in self._zones.items():
            if zone.contains_point(x, y):
                return name
        return "general"

    def required_ppe_for_point(self, x: int, y: int) -> list[str]:
        """Return required PPE list for wherever this point falls."""
        name = self.find_zone(x, y)
        if name in self._zones:
            return self._zones[name].required_ppe
        return self._cfg["safety"].get("required_ppe", [])

    def update_stats(self, zone_name: str, has_violation: bool) -> None:
        if zone_name in self._zones:
            z = self._zones[zone_name]
            z.total_frames += 1
            if has_violation:
                z.violation_frames += 1

    def record_violation(self, zone_name: str) -> None:
        if zone_name in self._zones:
            self._zones[zone_name].violation_count += 1

    @property
    def zones(self) -> dict[str, Zone]:
        return dict(self._zones)

    def stats(self) -> list[dict]:
        return [
            {
                "name":           z.name,
                "workers":        z.worker_count,
                "violations":     z.violation_count,
                "compliance_rate": f"{z.compliance_rate:.1%}",
            }
            for z in self._zones.values()
        ]

    # ── Drawing ──────────────────────────────────────────────

    def draw_zones(
        self,
        frame: np.ndarray,
        alpha: float = 0.08,
        show_labels: bool = True,
    ) -> np.ndarray:
        """Overlay all zone polygons on `frame` (in-place)."""
        overlay = frame.copy()
        for zone in self._zones.values():
            pts = zone.np_polygon
            cv2.fillPoly(overlay, [pts], zone.color_bgr)
            cv2.polylines(frame, [pts], isClosed=True, color=zone.color_bgr, thickness=2)

        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        if show_labels:
            for zone in self._zones.values():
                cx, cy = zone.centroid()
                text = f"{zone.name.upper()} | {zone.compliance_rate:.0%}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(frame, (cx - tw // 2 - 4, cy - th - 4), (cx + tw // 2 + 4, cy + 4),
                              (10, 20, 30), -1)
                cv2.putText(frame, text, (cx - tw // 2, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, zone.color_bgr, 1, cv2.LINE_AA)

        return frame

    def draw_heatmap(self, frame: np.ndarray, violation_points: list[tuple[int, int]]) -> np.ndarray:
        """Overlay a violation density heatmap."""
        h, w = frame.shape[:2]
        if self._heatmap is None or self._heatmap.shape[:2] != (h, w):
            self._heatmap = np.zeros((h, w), dtype=np.float32)

        for x, y in violation_points:
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(self._heatmap, (x, y), 30, 1.0, -1)

        # Decay over time
        self._heatmap *= 0.995

        # Normalize and colorize
        norm = cv2.normalize(self._heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

        # Blend only where there's heat
        mask = norm > 10
        frame[mask] = cv2.addWeighted(frame, 0.5, heatmap_colored, 0.5, 0)[mask]
        return frame

    # ── Interactive Zone Editor ──────────────────────────────

    def run_zone_editor(self, source: int | str = 0) -> None:
        """
        Interactive zone editor — draw polygons on a live frame with your mouse.

        Controls
        ────────
        Left click  : Add point to current polygon
        Right click : Finish current zone (prompts for name)
        R           : Reset current polygon
        S           : Save zones to configs/zones.json
        Q           : Quit editor
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            logger.error("Cannot open source for zone editor: %s", source)
            return

        current_points: list[tuple[int, int]] = []
        zone_name_input = ["zone_1"]

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                current_points.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and len(current_points) >= 3:
                name = zone_name_input[0]
                self._zones[name] = Zone(
                    name=name,
                    polygon=list(current_points),
                    required_ppe=self._cfg["safety"].get("required_ppe", []),
                )
                logger.info("Zone '%s' saved with %d points", name, len(current_points))
                current_points.clear()
                zone_name_input[0] = f"zone_{len(self._zones) + 1}"

        cv2.namedWindow("Zone Editor")
        cv2.setMouseCallback("Zone Editor", mouse_callback)

        print("\n🗺️  Zone Editor Controls:")
        print("  Left click  → Add vertex to current zone")
        print("  Right click → Finish zone (min 3 points)")
        print("  R           → Reset current polygon")
        print("  S           → Save zones")
        print("  Q           → Quit\n")

        ok, bg_frame = cap.read()
        if ok:
            bg = bg_frame.copy()
        else:
            bg = np.zeros((720, 1280, 3), dtype=np.uint8)

        while True:
            frame = bg.copy()
            self.draw_zones(frame)

            # Draw in-progress polygon
            if current_points:
                for pt in current_points:
                    cv2.circle(frame, pt, 5, (0, 255, 255), -1)
                for i in range(1, len(current_points)):
                    cv2.line(frame, current_points[i-1], current_points[i], (0, 255, 255), 2)
                # Closing line preview
                cv2.line(frame, current_points[-1], current_points[0], (0, 255, 255), 1)

            cv2.putText(frame, f"Drawing: {zone_name_input[0]} | Points: {len(current_points)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("Zone Editor", frame)

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                current_points.clear()
            elif key == ord("s"):
                self.save_to_file("configs/zones.json")
                print("✅ Zones saved to configs/zones.json")
            elif key == ord("n"):
                ok, bg_frame = cap.read()
                if ok:
                    bg = bg_frame.copy()

        cap.release()
        cv2.destroyAllWindows()

    # ── Persistence ──────────────────────────────────────────

    def save_to_file(self, path: str) -> None:
        data = {
            name: {
                "polygon":     zone.polygon,
                "required_ppe": zone.required_ppe,
            }
            for name, zone in self._zones.items()
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Zones saved to %s", path)

    def load_from_file(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        self._zones.clear()
        for name, info in data.items():
            self._zones[name] = Zone(
                name=name,
                polygon=info["polygon"],
                required_ppe=info.get("required_ppe", []),
            )
        logger.info("Loaded %d zones from %s", len(self._zones), path)
