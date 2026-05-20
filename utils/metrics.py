"""
utils/metrics.py
────────────────
Tracks real-time pipeline performance and compliance metrics over time.

Provides
────────
• Rolling FPS with smoothing
• Per-frame inference/tracking latency histograms
• Compliance time-series (for dashboard charts)
• Shift-level summary (violations per hour, top offenders)
• CSV export of the full session metrics
"""

from __future__ import annotations

import csv
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── Frame-level snapshot ──────────────────────────────────────

@dataclass
class FrameMetrics:
    timestamp:      float
    frame_idx:      int
    inference_ms:   float
    tracking_ms:    float
    total_ms:       float
    worker_count:   int
    compliant:      int
    warning:        int
    violation:      int
    fps:            float

    @property
    def compliance_rate(self) -> float:
        if self.worker_count == 0:
            return 1.0
        return self.compliant / self.worker_count


# ── Metrics Engine ────────────────────────────────────────────

class MetricsTracker:
    """
    Collects per-frame metrics and exposes rolling statistics.

    Usage
    -----
    >>> mt = MetricsTracker()
    >>> mt.record(inference_ms=12.4, tracking_ms=3.1, ...)
    >>> print(mt.summary())
    """

    def __init__(self, window: int = 300) -> None:
        """
        Parameters
        ----------
        window : number of recent frames to use for rolling stats (default 300 ≈ 10s @ 30fps)
        """
        self._window   = window
        self._history: deque[FrameMetrics] = deque(maxlen=window)
        self._max_history = 100_000  # cap to prevent OOM in long sessions
        self._all:     list[FrameMetrics]  = []      # full session history

        self._frame_idx:    int   = 0
        self._session_start: float = time.time()

        # FPS tracking
        self._fps_timestamps: deque[float] = deque(maxlen=120)

        logger.debug("MetricsTracker initialised (window=%d)", window)

    # ── Recording ────────────────────────────────────────────

    def record(
        self,
        inference_ms:  float,
        tracking_ms:   float,
        worker_count:  int,
        compliant:     int,
        warning:       int,
        violation:     int,
    ) -> FrameMetrics:
        """Record metrics for one processed frame."""
        now = time.time()
        self._fps_timestamps.append(now)
        self._frame_idx += 1

        fps = self._compute_fps()

        fm = FrameMetrics(
            timestamp=now,
            frame_idx=self._frame_idx,
            inference_ms=round(inference_ms, 2),
            tracking_ms=round(tracking_ms, 2),
            total_ms=round(inference_ms + tracking_ms, 2),
            worker_count=worker_count,
            compliant=compliant,
            warning=warning,
            violation=violation,
            fps=round(fps, 2),
        )

        self._history.append(fm)
        if len(self._all) < self._max_history:
            self._all.append(fm)
        return fm

    # ── Rolling stats ────────────────────────────────────────

    @property
    def fps(self) -> float:
        return self._compute_fps()

    @property
    def avg_inference_ms(self) -> float:
        if not self._history:
            return 0.0
        return round(sum(f.inference_ms for f in self._history) / len(self._history), 2)

    @property
    def p95_inference_ms(self) -> float:
        if not self._history:
            return 0.0
        vals = sorted(f.inference_ms for f in self._history)
        idx  = max(0, int(len(vals) * 0.95) - 1)
        return vals[idx]

    @property
    def avg_compliance_rate(self) -> float:
        if not self._history:
            return 1.0
        rates = [f.compliance_rate for f in self._history if f.worker_count > 0]
        return round(sum(rates) / len(rates), 4) if rates else 1.0

    @property
    def total_violations(self) -> int:
        return sum(f.violation for f in self._all)

    @property
    def total_frames(self) -> int:
        return self._frame_idx

    @property
    def uptime_seconds(self) -> float:
        return round(time.time() - self._session_start, 1)

    # ── Time-series (for dashboard charts) ───────────────────

    def compliance_series(self, last_n: int = 60) -> list[dict]:
        """
        Returns a list of {time, rate} dicts for the last N frames.
        Suitable for a line chart in the dashboard.
        """
        frames = list(self._history)[-last_n:]
        return [
            {
                "time": round(f.timestamp - self._session_start, 1),
                "rate": round(f.compliance_rate * 100, 1),
                "fps":  f.fps,
            }
            for f in frames
        ]

    def latency_series(self, last_n: int = 60) -> list[dict]:
        frames = list(self._history)[-last_n:]
        return [
            {
                "time":         round(f.timestamp - self._session_start, 1),
                "inference_ms": f.inference_ms,
                "total_ms":     f.total_ms,
            }
            for f in frames
        ]

    # ── Summary ──────────────────────────────────────────────

    def summary(self) -> dict:
        uptime = self.uptime_seconds
        h, m, s = int(uptime // 3600), int((uptime % 3600) // 60), int(uptime % 60)

        return {
            "uptime":              f"{h:02d}:{m:02d}:{s:02d}",
            "total_frames":        self._frame_idx,
            "avg_fps":             round(self.fps, 1),
            "avg_inference_ms":    self.avg_inference_ms,
            "p95_inference_ms":    self.p95_inference_ms,
            "avg_compliance_rate": f"{self.avg_compliance_rate:.1%}",
            "total_violations":    self.total_violations,
        }

    def violations_per_hour(self) -> float:
        elapsed_hours = self.uptime_seconds / 3600
        if elapsed_hours < 1e-6:
            return 0.0
        return round(self.total_violations / elapsed_hours, 1)

    # ── CSV Export ───────────────────────────────────────────

    def export_csv(self, path: str = "exports/metrics_session.csv") -> str:
        """Write full session metrics to a CSV file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        fields = [
            "timestamp", "frame_idx", "fps",
            "inference_ms", "tracking_ms", "total_ms",
            "worker_count", "compliant", "warning", "violation",
            "compliance_rate",
        ]
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for fm in self._all:
                writer.writerow({
                    "timestamp":       round(fm.timestamp - self._session_start, 3),
                    "frame_idx":       fm.frame_idx,
                    "fps":             fm.fps,
                    "inference_ms":    fm.inference_ms,
                    "tracking_ms":     fm.tracking_ms,
                    "total_ms":        fm.total_ms,
                    "worker_count":    fm.worker_count,
                    "compliant":       fm.compliant,
                    "warning":         fm.warning,
                    "violation":       fm.violation,
                    "compliance_rate": round(fm.compliance_rate, 4),
                })

        logger.info("Metrics exported to %s (%d rows)", out, len(self._all))
        return str(out)

    # ── Internal ─────────────────────────────────────────────

    def _compute_fps(self) -> float:
        if len(self._fps_timestamps) < 2:
            return 0.0
        span = self._fps_timestamps[-1] - self._fps_timestamps[0]
        if span <= 0:
            return 0.0
        return (len(self._fps_timestamps) - 1) / span
