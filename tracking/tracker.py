"""
tracking/tracker.py
───────────────────
DeepSORT-based multi-object tracker.

Responsibilities
────────────────
• Maintain persistent worker identities across frames
• Associate PPE detections to the nearest tracked worker
• Maintain per-worker PPE state history (for grace-period logic)
• Expose TrackedWorker objects consumed by compliance_checker
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from detection.classes import (
    ClassID,
    Detection,
    PPE_PRESENT_CLASSES,
    PPE_ABSENT_CLASSES,
    CONFIG_KEY_TO_CLASS,
    CLASS_TO_CONFIG_KEY,
    PPE_PAIRS_REVERSE,
)
from utils.config import Config
from utils.geometry import compute_ioa, point_in_polygon, expand_bbox_up

logger = logging.getLogger(__name__)


# ── Worker state model ───────────────────────────────────────

@dataclass
class PPEState:
    """Per-gear detected state with history for smoothing."""
    present:        bool  = False
    confidence:     float = 0.0
    frames_missing: int   = 0
    frames_present: int   = 0
    last_seen_ts:   float = field(default_factory=time.time)

    def update(self, detected: bool, confidence: float = 0.0) -> None:
        if detected:
            self.present        = True
            self.confidence     = confidence
            self.frames_present += 1
            self.frames_missing = 0
            self.last_seen_ts   = time.time()
        else:
            self.frames_missing += 1
            # Only flip to "missing" after threshold frames
            cfg = Config.get()
            threshold = cfg["safety"].get("missing_frames_threshold", 5)
            if self.frames_missing >= threshold:
                self.present    = False
                self.confidence = 0.0


@dataclass
class TrackedWorker:
    """
    Represents a single tracked person with their full PPE state.

    Attributes
    ----------
    track_id    : unique integer assigned by DeepSORT
    bbox        : current [x1, y1, x2, y2] in pixels
    confidence  : detection confidence for the person bounding box
    ppe         : dict mapping config PPE key → PPEState
    first_seen  : unix timestamp when track was confirmed
    last_seen   : unix timestamp of most recent detection
    trail       : recent center points for trajectory drawing
    zone        : zone name if spatial zones are configured
    """
    track_id:   int
    bbox:       list[float]
    confidence: float      = 0.0
    ppe:        dict[str, PPEState] = field(default_factory=dict)
    first_seen: float      = field(default_factory=time.time)
    last_seen:  float      = field(default_factory=time.time)
    trail:      deque      = field(default_factory=lambda: deque(maxlen=30))
    zone:       str        = "general"

    def __post_init__(self) -> None:
        # Ensure all PPE keys are initialised
        for key in CONFIG_KEY_TO_CLASS:
            if key not in self.ppe:
                self.ppe[key] = PPEState()

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return int((x1 + x2) / 2), int((y1 + y2) / 2)

    @property
    def is_compliant(self) -> bool:
        """True if all required PPE for the worker's zone are present."""
        cfg = Config.get()
        required = cfg.required_ppe_for_zone(self.zone)
        return all(self.ppe.get(key, PPEState()).present for key in required)

    @property
    def missing_ppe(self) -> list[str]:
        cfg = Config.get()
        required = cfg.required_ppe_for_zone(self.zone)
        return [key for key in required if not self.ppe.get(key, PPEState()).present]

    @property
    def overall_confidence(self) -> float:
        present = [s.confidence for s in self.ppe.values() if s.present]
        return round(float(np.mean(present)) if present else self.confidence, 3)

    def update_bbox(self, bbox: list[float], confidence: float) -> None:
        self.bbox       = bbox
        self.confidence = confidence
        self.last_seen  = time.time()
        self.trail.append(self.center)

    def update_zone(self, zones_config: dict) -> None:
        """Check which polygon zone this worker is standing in."""
        cx, cy = self.center
        for zone_name, zone_data in zones_config.items():
            poly = zone_data.get("polygon")
            if poly and point_in_polygon(cx, cy, poly):
                self.zone = zone_name
                return
        self.zone = "general"


# ── Tracker ──────────────────────────────────────────────────

class Tracker:
    """
    Wraps deep_sort_realtime.DeepSort and maintains TrackedWorker state.

    Usage
    -----
    >>> tracker = Tracker()
    >>> workers = tracker.update(detection_result, frame)
    """

    def __init__(self) -> None:
        self._cfg = Config.get()
        self._ds  = self._build_deepsort()
        self._workers: dict[int, TrackedWorker] = {}    # track_id → TrackedWorker
        self._frame_idx: int = 0
        logger.info("DeepSORT tracker initialised")

    # ── Public ───────────────────────────────────────────────

    def update(
        self,
        detection_result,       # DetectionResult from detector.py
        frame: np.ndarray,
    ) -> dict[int, TrackedWorker]:
        """
        Update tracker with the latest detection result.

        Returns
        -------
        dict mapping track_id → TrackedWorker (all currently active tracks)
        """
        self._frame_idx += 1

        # ── 1. Update person tracks ──────────────────────────
        ds_input = _detections_to_deepsort_input(detection_result.persons)

        try:
            tracks = self._ds.update_tracks(ds_input, frame=frame)
        except Exception as exc:
            logger.error("DeepSORT update failed: %s", exc)
            return self._workers

        active_ids: set[int] = set()

        for track in tracks:
            if not track.is_confirmed():
                continue

            tid  = int(track.track_id)
            bbox = track.to_ltrb().tolist()   # [x1, y1, x2, y2]
            conf = float(getattr(track, "det_conf", 0.9) or 0.9)
            active_ids.add(tid)

            if tid not in self._workers:
                self._workers[tid] = TrackedWorker(track_id=tid, bbox=bbox, confidence=conf)
                logger.debug("New worker track: ID %d", tid)
            else:
                self._workers[tid].update_bbox(bbox, conf)

            # Update zone assignment
            zones = self._cfg["safety"].get("zones", {})
            if zones:
                self._workers[tid].update_zone(zones)

        # ── 2. Remove stale tracks ────────────────────────────
        stale = [tid for tid in self._workers if tid not in active_ids]
        for tid in stale:
            del self._workers[tid]

        # ── 3. Associate PPE detections to workers ────────────
        self._associate_ppe(detection_result.ppe)

        return self._workers

    @property
    def active_workers(self) -> dict[int, TrackedWorker]:
        return dict(self._workers)

    @property
    def worker_count(self) -> int:
        return len(self._workers)

    def reset(self) -> None:
        """Clear all tracks (e.g., on scene change)."""
        self._workers.clear()
        self._ds = self._build_deepsort()
        logger.info("Tracker reset")

    # ── PPE association ──────────────────────────────────────

    def _associate_ppe(self, ppe_detections: list[Detection]) -> None:
        """
        For each worker, find overlapping PPE bboxes and update their state.

        Strategy
        ─────────
        1. For each PPE detection, find the worker whose bbox overlaps the most.
        2. Update that worker's PPEState.
        3. Any worker with no PPE detection of a given type → update as missing.
        """
        if not self._workers:
            return

        cfg_safety = self._cfg["safety"]
        ioa_threshold = cfg_safety.get("helmet_head_iou_threshold", 0.30)

        # Which PPE types were seen this frame?
        ppe_seen_per_worker: dict[int, dict[str, tuple[bool, float]]] = {
            tid: {} for tid in self._workers
        }

        for ppe_det in ppe_detections:
            best_tid:  Optional[int]   = None
            best_ioa:  float           = ioa_threshold

            for tid, worker in self._workers.items():
                # Expand worker bbox upwards for helmet (helmet is above torso)
                search_box = expand_bbox_up(worker.bbox, factor=0.30)
                ioa_val = compute_ioa(ppe_det.bbox, search_box)
                if ioa_val > best_ioa:
                    best_ioa = ioa_val
                    best_tid = tid

            if best_tid is None:
                continue

            # Map ClassID → config PPE key
            cls = ClassID(ppe_det.class_id)

            # If it's an "absent" class, resolve to its PPE key via pair map
            ppe_key_cls = PPE_PAIRS_REVERSE.get(cls, cls)

            if ppe_key_cls not in CLASS_TO_CONFIG_KEY:
                continue
            ppe_key = CLASS_TO_CONFIG_KEY[ppe_key_cls]

            is_present = ppe_det.class_id in PPE_PRESENT_CLASSES
            ppe_seen_per_worker[best_tid][ppe_key] = (is_present, ppe_det.confidence)

        # Update PPE states for all workers
        for tid, worker in self._workers.items():
            for ppe_key in list(CONFIG_KEY_TO_CLASS.keys()):
                if ppe_key in ppe_seen_per_worker.get(tid, {}):
                    present, conf = ppe_seen_per_worker[tid][ppe_key]
                    worker.ppe[ppe_key].update(present, conf)
                else:
                    worker.ppe[ppe_key].update(False)

    # ── Build DeepSORT ────────────────────────────────────────

    def _build_deepsort(self):
        from deep_sort_realtime.deepsort_tracker import DeepSort

        t_cfg = self._cfg["tracker"]
        return DeepSort(
            max_age=t_cfg.get("max_age", 30),
            n_init=t_cfg.get("n_init", 3),
            max_cosine_distance=t_cfg.get("max_cosine_distance", 0.3),
            nn_budget=t_cfg.get("nn_budget", 100),
            embedder=t_cfg.get("embedder", "mobilenet"),
            half=t_cfg.get("embedder_gpu", True),
            bgr=True,
            embedder_gpu=t_cfg.get("embedder_gpu", True),
        )


# ── Helpers ───────────────────────────────────────────────────

def _detections_to_deepsort_input(persons: list[Detection]) -> list:
    """Convert list[Detection] → deep_sort_realtime input format."""
    result = []
    for det in persons:
        x1, y1, x2, y2 = det.bbox
        w, h = x2 - x1, y2 - y1
        result.append(([x1, y1, w, h], det.confidence, det.class_id))
    return result
