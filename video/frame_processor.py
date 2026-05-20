"""
video/frame_processor.py
─────────────────────────
Pre- and post-processing utilities for raw camera frames.

Responsibilities
────────────────
• Resize / letterbox frames for model input
• Brightness/contrast normalisation (handles dark CCTV footage)
• Night-mode enhancement (CLAHE)
• Motion blur detection (skip blurry frames)
• Frame differencing (skip static/duplicate frames)
• JPEG compression for dashboard streaming
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ProcessedFrame:
    """Output of FrameProcessor.process()."""
    original:   np.ndarray        # raw frame as captured
    display:    np.ndarray        # frame for annotation/display
    skipped:    bool  = False     # True if the frame should not be inferred
    skip_reason: str = ""         # e.g., "blurry", "static", "dark"
    brightness: float = 0.0       # mean luminance [0-255]
    blur_score: float = 0.0       # Laplacian variance — higher = sharper


class FrameProcessor:
    """
    Applies a configurable preprocessing chain to raw BGR frames.

    Usage
    -----
    >>> fp = FrameProcessor()
    >>> result = fp.process(frame)
    >>> if not result.skipped:
    ...     run_detection(result.display)
    """

    def __init__(
        self,
        target_size:     Optional[tuple[int, int]] = None,   # (w, h) or None
        enhance_night:   bool  = False,
        skip_blur:       bool  = True,
        blur_threshold:  float = 80.0,   # Laplacian variance below this = blurry
        skip_static:     bool  = True,
        static_threshold: float = 1.5,   # mean pixel diff below this = static frame
        auto_brightness: bool  = False,
    ) -> None:
        self._target_size      = target_size
        self._enhance_night    = enhance_night
        self._skip_blur        = skip_blur
        self._blur_threshold   = blur_threshold
        self._skip_static      = skip_static
        self._static_threshold = static_threshold
        self._auto_brightness  = auto_brightness

        self._prev_gray:  Optional[np.ndarray] = None
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

        self._frames_processed: int = 0
        self._frames_skipped:   int = 0

    # ── Main entry point ─────────────────────────────────────

    def process(self, frame: np.ndarray) -> ProcessedFrame:
        """
        Run the full preprocessing chain on a single BGR frame.

        Returns ProcessedFrame — check `.skipped` before running inference.
        """
        self._frames_processed += 1

        # ── Blur detection (runs on original resolution for accuracy)
        blur_score  = self._laplacian_variance(frame)
        if self._skip_blur and blur_score < self._blur_threshold:
            return ProcessedFrame(
                original=frame, display=frame,
                skipped=True, skip_reason="blurry",
                blur_score=blur_score,
            )

        # ── Static frame detection
        if self._skip_static:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self._is_static(gray):
                self._prev_gray = gray
                return ProcessedFrame(
                    original=frame, display=frame,
                    skipped=True, skip_reason="static",
                    blur_score=blur_score,
                )
            self._prev_gray = gray

        # ── Resize / letterbox
        display = self._resize(frame) if self._target_size else frame.copy()

        # ── Brightness stats
        brightness = float(cv2.cvtColor(display, cv2.COLOR_BGR2GRAY).mean())

        # ── Night enhancement
        if self._enhance_night and brightness < 80:
            display = self._apply_clahe(display)

        # ── Auto brightness correction
        if self._auto_brightness:
            display = self._auto_adjust_brightness(display, brightness)

        self._frames_skipped += int(False)  # update if we add more skip paths
        return ProcessedFrame(
            original=frame,
            display=display,
            skipped=False,
            brightness=brightness,
            blur_score=blur_score,
        )

    # ── Transforms ───────────────────────────────────────────

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        """Letterbox resize — preserves aspect ratio with grey padding."""
        target_w, target_h = self._target_size
        h, w = frame.shape[:2]

        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to target
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        pad_x  = (target_w - new_w) // 2
        pad_y  = (target_h - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        return canvas

    def _apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        """Apply CLAHE to the L channel in LAB colour space."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self._clahe.apply(l)
        merged = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    def _auto_adjust_brightness(frame: np.ndarray, current: float) -> np.ndarray:
        """Simple gamma correction to pull brightness towards 128."""
        target   = 128.0
        if current < 10:
            return frame
        gamma    = np.log(target / 255) / np.log(current / 255)
        gamma    = float(np.clip(gamma, 0.5, 3.0))
        lut      = np.array([((i / 255) ** (1 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(frame, lut)

    # ── Quality checks ───────────────────────────────────────

    @staticmethod
    def _laplacian_variance(frame: np.ndarray) -> float:
        """Laplacian variance — higher means sharper. <80 usually means blurry."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _is_static(self, gray: np.ndarray) -> bool:
        """Returns True if this frame is nearly identical to the previous."""
        if self._prev_gray is None:
            return False
        if gray.shape != self._prev_gray.shape:
            return False
        diff = cv2.absdiff(gray, self._prev_gray)
        return float(diff.mean()) < self._static_threshold

    # ── Streaming helpers ────────────────────────────────────

    @staticmethod
    def encode_jpeg(frame: np.ndarray, quality: int = 75) -> bytes:
        """Encode a frame to JPEG bytes for dashboard streaming."""
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()

    @staticmethod
    def decode_jpeg(data: bytes) -> np.ndarray:
        buf = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)

    # ── Stats ────────────────────────────────────────────────

    @property
    def stats(self) -> dict:
        skip_rate = (
            self._frames_skipped / self._frames_processed
            if self._frames_processed > 0 else 0.0
        )
        return {
            "processed": self._frames_processed,
            "skipped":   self._frames_skipped,
            "skip_rate": f"{skip_rate:.1%}",
        }
