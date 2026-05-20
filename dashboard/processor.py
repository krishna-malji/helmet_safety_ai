"""
dashboard/processor.py
──────────────────────
Provides a stateful `SafeGuardEngine` singleton that initializes YOLO, DeepSORT,
and zone rules precisely once. Streamlit then uses this engine to process images,
videos, and live streams synchronously on user demand.

BUG FIX (image upload mode):
  Previously, mock TrackedWorker objects were created then _associate_ppe was
  called by temporarily swapping the tracker's internal _workers dict then
  restoring it — causing PPE associations to be discarded.  The result was that
  any person with a helmet was still evaluated as missing a helmet (VIOLATION).

  Fix: Use a standalone _associate_ppe_to_workers() helper that directly mutates
  the mock workers without touching Tracker's private state at all.
"""

from __future__ import annotations

import logging
import time
from typing import NamedTuple, Optional

import cv2
import numpy as np

from utils.config import Config
from detection.detector import Detector
from detection.classes import (
    ClassID,
    PPE_PRESENT_CLASSES,
    PPE_ABSENT_CLASSES,
    CLASS_TO_CONFIG_KEY,
    PPE_PAIRS_REVERSE,
    CONFIG_KEY_TO_CLASS,
)
from tracking.tracker import Tracker, TrackedWorker, PPEState
from safety.compliance_checker import ComplianceChecker
from safety.zone_manager import ZoneManager
from safety.vision_tracker import VisionTracker
from video.frame_processor import FrameProcessor
from utils.drawing import annotate_frame
from utils.metrics import MetricsTracker
from utils.geometry import compute_ioa, expand_bbox_up


logger = logging.getLogger(__name__)


class ProcessingResult(NamedTuple):
    annotated_bgr: np.ndarray
    raw_bgr: np.ndarray
    workers: dict
    reports: list
    summary: dict
    fps: float
    inference_ms: float


# ── Standalone PPE association helper ────────────────────────────────────────

def _associate_ppe_to_workers(
    workers: dict[int, TrackedWorker],
    ppe_detections: list,
    ioa_threshold: float = 0.20,
) -> None:
    """
    Associate PPE detections to mock workers by IoA overlap.

    This is a self-contained version of Tracker._associate_ppe() that does NOT
    rely on any Tracker internal state, making it safe to call for image mode
    where workers are temporary mock objects.

    Key fix: after calling this, each worker's PPEState.present will correctly
    reflect whether that PPE item was detected on them — eliminating the false
    violation bug where a helmeted person was flagged as missing their helmet.
    """
    if not workers or not ppe_detections:
        # No PPE detected → mark everything as missing for all workers
        for worker in workers.values():
            for key in list(CONFIG_KEY_TO_CLASS.keys()):
                worker.ppe[key].update(False)
        return

    # Track which PPE was seen for each worker this frame
    ppe_seen_per_worker: dict[int, dict[str, tuple[bool, float]]] = {
        tid: {} for tid in workers
    }

    for ppe_det in ppe_detections:
        best_tid: Optional[int] = None
        best_ioa: float = ioa_threshold  # must exceed this to associate

        for tid, worker in workers.items():
            # Expand the worker bbox upward so helmets (above torso) are matched
            search_box = expand_bbox_up(worker.bbox, factor=0.30)
            ioa_val = compute_ioa(ppe_det.bbox, search_box)
            if ioa_val > best_ioa:
                best_ioa = ioa_val
                best_tid = tid

        if best_tid is None:
            continue

        cls = ClassID(ppe_det.class_id)

        # If it's an "absent" class (NO_HELMET etc.), resolve to its positive pair
        ppe_key_cls = PPE_PAIRS_REVERSE.get(cls, cls)
        if ppe_key_cls not in CLASS_TO_CONFIG_KEY:
            continue

        ppe_key = CLASS_TO_CONFIG_KEY[ppe_key_cls]
        is_present = ppe_det.class_id in PPE_PRESENT_CLASSES

        # Keep the highest-confidence result if multiple detections of same type
        existing = ppe_seen_per_worker[best_tid].get(ppe_key)
        if existing is None or ppe_det.confidence > existing[1]:
            ppe_seen_per_worker[best_tid][ppe_key] = (is_present, ppe_det.confidence)

    # Apply updates — present if detected as present, absent otherwise
    for tid, worker in workers.items():
        for ppe_key in list(CONFIG_KEY_TO_CLASS.keys()):
            seen = ppe_seen_per_worker.get(tid, {}).get(ppe_key)
            if seen is not None:
                present, conf = seen
                worker.ppe[ppe_key].update(present, conf)
            else:
                # Not detected at all this frame → mark missing
                # We use update(False) once — for a single image this is definitive
                worker.ppe[ppe_key].update(False)


# ── Engine Singleton ──────────────────────────────────────────────────────────

class SafeGuardEngine:
    """Singleton wrapper to retain expensive AI model objects in Streamlit memory."""

    _instance = None

    def __init__(self):
        if SafeGuardEngine._instance is not None:
            raise Exception("SafeGuardEngine is a singleton!")

        logger.info("Initializing UI SafeGuardEngine...")
        self.cfg = Config.get()
        self.detector = Detector()
        self.tracker = Tracker()
        self.zone_mgr = ZoneManager()
        self.metrics = MetricsTracker()
        self.vision_tracker = VisionTracker(interval_seconds=5.0)

        # For live/video modes, skip blurry/static frames for speed.
        # For image mode we use a separate no-skip path.
        self.preprocessor = FrameProcessor(
            skip_blur=False,
            skip_static=False,
            enhance_night=False,
        )

        def _on_alert(alert):
            logger.warning("Engine Alert: %s", alert.message)

        self.checker = ComplianceChecker(alert_callback=_on_alert, camera_id=0)
        self.fps_ts = time.time()
        self.fps_counter = 0
        self.current_fps = 0.0

        SafeGuardEngine._instance = self

    @classmethod
    def get(cls) -> "SafeGuardEngine":
        if cls._instance is None:
            cls()
        return cls._instance

    # ── Frame Processing ──────────────────────────────────────────────────────

    def process_frame(
        self,
        raw_frame_bgr: np.ndarray,
        apply_tracking: bool = True,
    ) -> ProcessingResult:
        """
        Process a single OpenCV BGR frame through the full AI pipeline.

        apply_tracking=True  → used for live camera / video (DeepSORT active)
        apply_tracking=False → used for single image uploads (no tracker state)
        """
        # 1. Preprocess
        preprocessed = self.preprocessor.process(raw_frame_bgr)
        frame = preprocessed.display if not preprocessed.skipped else raw_frame_bgr.copy()

        # Run background async Gemini check if doing live tracking
        if apply_tracking and hasattr(self, 'vision_tracker'):
            self.vision_tracker.analyze_async(raw_frame_bgr)

        # 2. Detect
        det_result = self.detector.detect(frame)

        # 3. Track or mock
        workers: dict[int, TrackedWorker] = {}

        if apply_tracking:
            # Full DeepSORT tracking — tracker internally handles PPE association
            workers = self.tracker.update(det_result, frame)
        else:
            # ── IMAGE MODE: create mock workers without polluting tracker state ──
            # Build a temporary dict of TrackedWorker from detected persons
            for i, person_det in enumerate(det_result.persons):
                w = TrackedWorker(
                    track_id=i,
                    bbox=person_det.bbox,
                    confidence=person_det.confidence,
                )
                workers[i] = w

            # Associate PPE detections to the mock workers using IoA
            # This is the critical fix: PPEState.present is correctly set here
            ioa_thr = self.cfg["safety"].get("helmet_head_iou_threshold", 0.20)
            _associate_ppe_to_workers(workers, det_result.ppe, ioa_threshold=ioa_thr)

        # 4. Zone assignment
        for worker in workers.values():
            cx, cy = worker.center
            worker.zone = self.zone_mgr.find_zone(cx, cy)

        # 5. Compliance evaluation
        reports = self.checker.evaluate(workers)
        summary = self.checker.compliance_summary(reports)

        # 6. Annotate frame
        annotated = annotate_frame(
            frame.copy(),
            workers,
            reports,
            fps=self.current_fps,
            cam_name="UI Input",
            inference_ms=det_result.inference_ms,
        )
        self.zone_mgr.draw_zones(annotated, show_labels=True)

        # 7. FPS tracking
        self.fps_counter += 1
        elapsed = time.time() - self.fps_ts
        if elapsed >= 1.0:
            self.current_fps = self.fps_counter / elapsed
            self.fps_counter = 0
            self.fps_ts = time.time()

        return ProcessingResult(
            annotated_bgr=annotated,
            raw_bgr=raw_frame_bgr,
            workers=workers,
            reports=reports,
            summary=summary,
            fps=self.current_fps,
            inference_ms=det_result.inference_ms,
        )
