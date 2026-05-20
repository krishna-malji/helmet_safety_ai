"""
utils/state.py
─────────────
Global application state singleton.
Shared between the background processing pipeline (main.py) and
the Streamlit real-time dashboard (dashboard/app.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


_DASHBOARD_STATE_INSTANCE: Optional["DashboardState"] = None


@dataclass
class DashboardState:
    """Thread-safe container shared between pipeline and dashboard."""
    frame_bgr:          Optional[np.ndarray] = None
    worker_summaries:   list[dict] = field(default_factory=list)
    alerts:             list[dict] = field(default_factory=list)
    compliance_summary: dict = field(default_factory=dict)
    camera_status:      dict = field(default_factory=dict)
    pipeline_fps:       float = 0.0
    inference_ms:       float = 0.0
    uptime_start:       float = field(default_factory=time.time)
    frame_count:        int = 0
    total_violations:   int = 0


def get_dashboard_state() -> DashboardState:
    """Returns the global singleton instance."""
    global _DASHBOARD_STATE_INSTANCE
    if _DASHBOARD_STATE_INSTANCE is None:
        _DASHBOARD_STATE_INSTANCE = DashboardState()
    return _DASHBOARD_STATE_INSTANCE
