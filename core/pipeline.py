"""
core/pipeline.py
────────────────
Unified processing pipeline for SafeGuard AI.

Eliminates the duplicate detection → association → compliance → annotation
logic that previously lived in both ``main.py`` (broken point-in-box PPE
association using a fragile ``SimpleWorker`` dataclass) and
``dashboard/processor.py`` (correct IoA-based association but tightly
coupled to the Streamlit singleton engine).

All callers — CLI, dashboard, REST API — should instantiate a
``ProcessingPipeline`` and call ``process_frame()`` or ``process_image()``.

This class is **not** a singleton; callers are responsible for reusing a
single instance where appropriate (e.g. via ``@st.cache_resource`` in
Streamlit or a module-level variable in the CLI entry-point).
"""

from __future__ import annotations

import logging
import time
from typing import NamedTuple, Optional

import numpy as np

from detection.detector import Detector, DetectionResult
from detection.classes import (
    ClassID,
    PPE_PRESENT_CLASSES,
    PPE_ABSENT_CLASSES,
    CLASS_TO_CONFIG_KEY,
    PPE_PAIRS_REVERSE,
    CONFIG_KEY_TO_CLASS,
)
from tracking.tracker import Tracker, TrackedWorker, PPEState
from safety.compliance_checker import ComplianceChecker, ComplianceReport, Alert
from safety.zone_manager import ZoneManager
from alerts.alert_manager import AlertManager
from utils.config import Config
from utils.drawing import annotate_frame
from utils.metrics import MetricsTracker
from utils.geometry import compute_ioa, expand_bbox_up
from video.frame_processor import FrameProcessor

logger = logging.getLogger(__name__)


# ── Result container ──────────────────────────────────────────

class PipelineResult(NamedTuple):
    """Structured output from a single ``process_frame`` call."""
    annotated_bgr: np.ndarray
    raw_bgr:       np.ndarray
    workers:       dict                 # dict[int, TrackedWorker]
    reports:       list                 # list[ComplianceReport]
    summary:       dict
    fps:           float
    inference_ms:  float
    det_result:    DetectionResult


# ── PPE association (image mode) ──────────────────────────────

def _associate_ppe_to_workers(
    workers: dict[int, TrackedWorker],
    ppe_detections: list,
    ioa_threshold: float = 0.20,
) -> None:
    """
    Associate PPE detections to workers by IoA overlap.

    This is a standalone version of ``Tracker._associate_ppe()`` that does
    **not** rely on any Tracker internal state, making it safe to call for
    image mode where workers are temporary mock objects.

    For each PPE detection the worker whose (upward-expanded) bounding box
    yields the highest IoA is selected.  The highest-confidence detection
    wins when multiple detections of the same PPE type compete for a single
    worker.  Workers with no matching PPE detection are marked as missing.
    """
    if not workers or not ppe_detections:
        for worker in workers.values():
            for key in list(CONFIG_KEY_TO_CLASS.keys()):
                worker.ppe[key].update(False)
        return

    ppe_seen_per_worker: dict[int, dict[str, tuple[bool, float]]] = {
        tid: {} for tid in workers
    }

    for ppe_det in ppe_detections:
        best_tid: Optional[int] = None
        best_ioa: float = ioa_threshold

        for tid, worker in workers.items():
            search_box = expand_bbox_up(worker.bbox, factor=0.30)
            ioa_val = compute_ioa(ppe_det.bbox, search_box)
            if ioa_val > best_ioa:
                best_ioa = ioa_val
                best_tid = tid

        if best_tid is None:
            continue

        cls = ClassID(ppe_det.class_id)
        ppe_key_cls = PPE_PAIRS_REVERSE.get(cls, cls)
        if ppe_key_cls not in CLASS_TO_CONFIG_KEY:
            continue

        ppe_key = CLASS_TO_CONFIG_KEY[ppe_key_cls]
        is_present = ppe_det.class_id in PPE_PRESENT_CLASSES

        existing = ppe_seen_per_worker[best_tid].get(ppe_key)
        if existing is None or ppe_det.confidence > existing[1]:
            ppe_seen_per_worker[best_tid][ppe_key] = (is_present, ppe_det.confidence)

    for tid, worker in workers.items():
        for ppe_key in list(CONFIG_KEY_TO_CLASS.keys()):
            seen = ppe_seen_per_worker.get(tid, {}).get(ppe_key)
            if seen is not None:
                present, conf = seen
                worker.ppe[ppe_key].update(present, conf)
            else:
                worker.ppe[ppe_key].update(False)


# ── Unified Pipeline ─────────────────────────────────────────

class ProcessingPipeline:
    """
    End-to-end safety monitoring pipeline.

    Wraps detector, tracker, zone manager, compliance checker, alert
    manager, metrics tracker, and frame preprocessor into a single
    coherent processing path.

    Parameters
    ----------
    config : Config
        Application configuration (already loaded).
    alert_callback : optional
        Custom callback invoked on every fired alert.  When *None* the
        ``AlertManager.send`` method is used.
    camera_id : int
        Identifier forwarded to the compliance checker for alert tagging.
    cam_name : str
        Human-readable camera label shown on the HUD overlay.
    skip_blur : bool
        Whether the frame preprocessor should drop blurry frames.
    skip_static : bool
        Whether the frame preprocessor should drop static/duplicate frames.
    enhance_night : bool
        Enable CLAHE night-mode enhancement in the preprocessor.
    """

    def __init__(
        self,
        config: Config,
        *,
        alert_callback: Optional[object] = None,
        camera_id: int = 0,
        cam_name: str = "CAM-01",
        skip_blur: bool = False,
        skip_static: bool = False,
        enhance_night: bool = False,
    ) -> None:
        self._cfg = config
        self._cam_name = cam_name
        self._camera_id = camera_id

        # ── Components ────────────────────────────────────────
        self._detector = Detector()
        self._tracker = Tracker()
        self._zone_mgr = ZoneManager()
        self._metrics = MetricsTracker()
        self._alert_mgr = AlertManager()

        def _on_alert(alert: Alert) -> None:
            if alert_callback is not None:
                alert_callback(alert)
            else:
                self._alert_mgr.send(alert)

        self._checker = ComplianceChecker(
            alert_callback=_on_alert,
            camera_id=camera_id,
        )

        self._preprocessor = FrameProcessor(
            skip_blur=skip_blur,
            skip_static=skip_static,
            enhance_night=enhance_night,
        )

        # ── FPS state ─────────────────────────────────────────
        self._fps_ts = time.time()
        self._fps_counter = 0
        self._current_fps = 0.0

        logger.info(
            "ProcessingPipeline initialised | cam=%s | camera_id=%d",
            cam_name, camera_id,
        )

    # ── Construction helpers ──────────────────────────────────

    @classmethod
    def from_config(
        cls,
        config_path: Optional[str] = None,
        **kwargs,
    ) -> ProcessingPipeline:
        """
        Convenience factory that loads a :class:`Config` and forwards it.

        Parameters
        ----------
        config_path : optional
            Path to ``config.yaml``.  When *None* the default location is
            used via ``Config.get()``.
        **kwargs
            Forwarded verbatim to ``ProcessingPipeline.__init__``.
        """
        cfg = Config.get(config_path) if config_path else Config.get()
        return cls(config=cfg, **kwargs)

    # ── Public API ────────────────────────────────────────────

    def process_frame(
        self,
        frame: np.ndarray,
        use_tracking: bool = True,
    ) -> PipelineResult:
        """
        Run a single BGR frame through the full AI pipeline.

        Parameters
        ----------
        frame : np.ndarray
            Raw BGR image (HxWx3, ``uint8``).
        use_tracking : bool
            ``True``  → DeepSORT tracking with persistent identities.
            ``False`` → single-image mode with temporary worker objects.

        Returns
        -------
        PipelineResult
        """
        raw_bgr = frame

        # 1. Preprocess
        preprocessed = self._preprocessor.process(frame)
        display = preprocessed.display if not preprocessed.skipped else frame.copy()

        # 2. Detect
        t_det = time.perf_counter()
        det_result = self._detector.detect(display)
        det_ms = (time.perf_counter() - t_det) * 1000

        # 3. Track or build mock workers
        workers: dict[int, TrackedWorker] = {}

        if use_tracking:
            workers = self._tracker.update(det_result, display)
        else:
            for i, person_det in enumerate(det_result.persons):
                workers[i] = TrackedWorker(
                    track_id=i,
                    bbox=person_det.bbox,
                    confidence=person_det.confidence,
                )

            ioa_thr = self._cfg["safety"].get("helmet_head_iou_threshold", 0.20)
            _associate_ppe_to_workers(workers, det_result.ppe, ioa_threshold=ioa_thr)

        # 4. Zone assignment
        for worker in workers.values():
            cx, cy = worker.center
            worker.zone = self._zone_mgr.find_zone(cx, cy)

        # 5. Compliance evaluation
        reports = self._checker.evaluate(workers)
        self._checker.check_hazards(det_result.hazards, self._camera_id)
        summary = self._checker.compliance_summary(reports)

        # 6. Metrics
        self._metrics.record(
            inference_ms=det_ms,
            tracking_ms=0,
            worker_count=summary.get("total", 0),
            compliant=summary.get("compliant", 0),
            warning=summary.get("warning", 0),
            violation=summary.get("violation", 0),
        )

        # 7. Annotate
        annotated = annotate_frame(
            display.copy(),
            workers,
            reports,
            fps=self._current_fps,
            cam_name=self._cam_name,
            inference_ms=det_result.inference_ms,
        )
        self._zone_mgr.draw_zones(annotated, show_labels=True)

        # 8. FPS tracking
        self._fps_counter += 1
        elapsed = time.time() - self._fps_ts
        if elapsed >= 1.0:
            self._current_fps = self._fps_counter / elapsed
            self._fps_counter = 0
            self._fps_ts = time.time()

        return PipelineResult(
            annotated_bgr=annotated,
            raw_bgr=raw_bgr,
            workers=workers,
            reports=reports,
            summary=summary,
            fps=self._current_fps,
            inference_ms=det_result.inference_ms,
            det_result=det_result,
        )

    def process_image(self, frame: np.ndarray) -> PipelineResult:
        """Convenience wrapper: runs ``process_frame`` with tracking disabled."""
        return self.process_frame(frame, use_tracking=False)

    # ── Accessors ─────────────────────────────────────────────

    @property
    def detector(self) -> Detector:
        return self._detector

    @property
    def tracker(self) -> Tracker:
        return self._tracker

    @property
    def zone_manager(self) -> ZoneManager:
        return self._zone_mgr

    @property
    def compliance_checker(self) -> ComplianceChecker:
        return self._checker

    @property
    def alert_manager(self) -> AlertManager:
        return self._alert_mgr

    @property
    def metrics(self) -> MetricsTracker:
        return self._metrics

    @property
    def preprocessor(self) -> FrameProcessor:
        return self._preprocessor

    @property
    def fps(self) -> float:
        return self._current_fps

    @property
    def alert_history(self) -> list[Alert]:
        return self._checker.alert_history

    @property
    def config(self) -> Config:
        return self._cfg

    # ── Lifecycle ─────────────────────────────────────────────

    def reset_tracker(self) -> None:
        """Clear all DeepSORT tracks (e.g. on scene change)."""
        self._tracker.reset()
        logger.info("Tracker reset via pipeline")

    def release(self) -> None:
        """Free GPU memory and flush metrics."""
        self._detector.release()
        logger.info("ProcessingPipeline released")

    def cleanup(self) -> None:
        """Full shutdown: release model, export metrics."""
        self.release()
        try:
            self._metrics.export_csv()
        except Exception as exc:
            logger.warning("Metrics export failed during cleanup: %s", exc)
        logger.info("ProcessingPipeline cleanup complete")
