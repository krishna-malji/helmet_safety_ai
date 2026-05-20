"""
utils/drawing.py
───────────────
OpenCV drawing utilities for annotating safety monitoring frames.
Keeps rendering logic completely decoupled from detection/tracking logic.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

from safety.compliance_checker import ComplianceReport, ComplianceStatus
from tracking.tracker import TrackedWorker
from utils.config import Config

STATUS_COLOR_MAP = {
    ComplianceStatus.COMPLIANT: "compliant",
    ComplianceStatus.WARNING: "partial",
    ComplianceStatus.VIOLATION: "violation",
}

PPE_LABEL_MAP = {
    "helmet": "Helmet",
    "safety_vest": "Safety Vest",
    "gloves": "Gloves",
    "safety_boots": "Safety Boots",
    "face_shield": "Face Shield",
    "ear_protection": "Ear Protection",
}


def _colors() -> dict:
    c = Config.get()["drawing"]["colors"]
    return {k: tuple(v) for k, v in c.items()}


def annotate_frame(
    frame: np.ndarray,
    workers: dict,
    reports: list,
    fps: float = 0.0,
    cam_name: str = "",
    inference_ms: float = 0.0,
) -> np.ndarray:
    cfg = Config.get()["drawing"]
    colors = _colors()
    report_map = {r.track_id: r for r in reports}

    for tid, worker in workers.items():
        report = report_map.get(tid)
        status = report.status if report else ComplianceStatus.COMPLIANT
        col_key = STATUS_COLOR_MAP.get(status, "person")
        color = colors.get(col_key, (200, 200, 200))

        x1, y1, x2, y2 = [int(v) for v in worker.bbox]

        thickness = cfg.get("bbox_thickness", 2)
        _draw_rounded_bbox(frame, x1, y1, x2, y2, color, thickness)

        if cfg.get("show_gear_tags") and report:
            _draw_ppe_indicators(frame, worker, report, x1, y1, colors)

    if cfg.get("show_fps"):
        _draw_hud(frame, fps, cam_name, inference_ms, len(workers), reports)

    return frame


def _draw_rounded_bbox(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    color: tuple, thickness: int = 2,
) -> None:
    corner = max(12, min(int(min(x2 - x1, y2 - y1) * 0.2), 40))

    cv2.line(frame, (x1 + corner, y1), (x2 - corner, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1 + corner), (x2, y2 - corner), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2 - corner, y2), (x1 + corner, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2 - corner), (x1, y1 + corner), color, thickness, cv2.LINE_AA)

    cv2.circle(frame, (x1 + corner, y1 + corner), 4, color, -1)
    cv2.circle(frame, (x2 - corner, y1 + corner), 4, color, -1)
    cv2.circle(frame, (x2 - corner, y2 - corner), 4, color, -1)
    cv2.circle(frame, (x1 + corner, y2 - corner), 4, color, -1)


def _draw_trail(frame: np.ndarray, trail: deque, color: tuple) -> None:
    pts = list(trail)
    if len(pts) < 2:
        return
    for i in range(1, len(pts)):
        alpha = (i / len(pts)) * 0.7
        c = tuple(int(v * alpha + 255 * (1 - alpha)) for v in color)
        cv2.line(frame, pts[i - 1], pts[i], c, 2, cv2.LINE_AA)


def _draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    rx1 = x
    ry1 = max(0, y - th - 2 * pad)

    overlay = frame.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx1 + tw + 2 * pad, ry1 + th + 2 * pad), color, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, text, (x + pad, y - pad), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _draw_ppe_indicators(
    frame: np.ndarray,
    worker,
    report,
    x: int,
    y_top: int,
    colors: dict,
) -> None:
    helmet_present = bool(worker.ppe.get("helmet") and worker.ppe["helmet"].present)
    vest_present = bool(worker.ppe.get("safety_vest") and worker.ppe["safety_vest"].present)

    status_str = f"helmet: {'t' if helmet_present else 'f'}  vest: {'t' if vest_present else 'f'}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1

    (tw, th), _ = cv2.getTextSize(status_str, font, scale, thickness)
    pad = 4

    bg_y1 = y_top - th - pad * 2 - 5
    bg_y2 = y_top - 5

    cv2.rectangle(frame, (x, bg_y1), (x + tw + pad * 2, bg_y2), (40, 40, 40), -1)
    cv2.rectangle(frame, (x, bg_y1), (x + tw + pad * 2, bg_y2), (200, 200, 200), 1)

    text_color = (150, 255, 150) if (helmet_present and vest_present) else (100, 200, 255)
    cv2.putText(frame, status_str, (x + pad, bg_y2 - pad), font, scale, text_color, thickness, cv2.LINE_AA)


def _draw_violation_indicator(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    missing: list[str],
) -> None:
    pulse = 0.1 + 0.08 * abs(np.sin(time.time() * 3))
    overlay = frame.copy()

    points = np.array([
        [x1, y1], [x2, y1], [x2, y2], [x1, y2]
    ], dtype=np.int32)
    cv2.fillPoly(overlay, [points], (0, 30, 100))
    cv2.addWeighted(overlay, pulse, frame, 1 - pulse, 0, frame)

    missing_labels = [PPE_LABEL_MAP.get(m, m.replace("_", " ").title()) for m in missing]
    missing_text = "Missing: " + " | ".join(missing_labels)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    (tw, th), _ = cv2.getTextSize(missing_text, font, scale, 1)

    ry1 = y2 + 5
    ry2 = ry1 + th + 10
    h_frame, w_frame = frame.shape[:2]
    if ry2 > h_frame:
        ry1 = y1 - th - 10
        ry2 = y1 - 5

    rx2 = min(x1 + tw + 15, w_frame)
    cv2.rectangle(frame, (x1, ry1), (rx2, ry2), (0, 0, 140), -1)
    cv2.putText(frame, missing_text, (x1 + 5, ry2 - 4), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_hud(
    frame: np.ndarray,
    fps: float,
    cam_name: str,
    inference_ms: float,
    worker_count: int,
    reports: list[ComplianceReport],
) -> None:
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 36), (10, 15, 25), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    violations = sum(1 for r in reports if r.status == ComplianceStatus.VIOLATION)
    compliant = sum(1 for r in reports if r.status == ComplianceStatus.COMPLIANT)
    warning = sum(1 for r in reports if r.status == ComplianceStatus.WARNING)

    segments = [
        (" SafeGuard AI", (150, 200, 255)),
        (f"  {cam_name or 'LIVE'}", (130, 200, 130)),
        (f"  FPS:{fps:4.1f}", (150, 230, 150)),
        (f"  INF:{inference_ms:.0f}ms", (150, 230, 150)),
        (f"  W:{worker_count}", (200, 200, 240)),
        (f"  OK:{compliant}", (50, 220, 160)),
        (f"  WARN:{warning}", (60, 200, 250)),
        (f"  VIOL:{violations}", (36, 100, 250) if violations > 0 else (130, 130, 130)),
    ]

    x_cursor = 8
    for text, col in segments:
        cv2.putText(frame, text, (x_cursor, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        x_cursor += tw + 2

    wm = "SafeGuard AI | Real-time PPE Compliance"
    (wm_w, wm_h), _ = cv2.getTextSize(wm, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
    cv2.putText(frame, wm, (max(0, w - wm_w - 8), h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 100, 80), 1, cv2.LINE_AA)


def save_snapshot(frame: np.ndarray, path: str) -> None:
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
