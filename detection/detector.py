"""
detection/detector.py
─────────────────────
YOLOv12 inference wrapper.

Responsibilities
────────────────
• Load and warm-up the YOLO model once at startup
• Run inference on a single frame → list[Detection]
• Filter by class and confidence threshold
• Separate person detections from PPE detections
• Expose utility for GPU memory management
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from detection.classes import (
    HAZARD_CLASSES,
    PPE_CLASSES,
    PERSON_CLASSES,
    ClassID,
    Detection,
)
from utils.config import Config

logger = logging.getLogger(__name__)


class DetectionResult(NamedTuple):
    """Structured output from a single inference call."""
    persons:    list[Detection]   # detected persons (for tracking)
    ppe:        list[Detection]   # detected PPE items (present or absent)
    hazards:    list[Detection]   # forklift / restricted-area detections
    raw_all:    list[Detection]   # every detection above threshold
    inference_ms: float           # GPU/CPU inference time in milliseconds


class Detector:
    """
    YOLOv12 object detector.

    Parameters
    ----------
    config_path : optional path to config.yaml (defaults to standard location)
    """

    def __init__(self, config_path: str | None = None) -> None:
        self._cfg = Config.get(config_path) if config_path else Config.get()
        self._model = None
        self._device: str = ""
        self._half: bool = False
        self._imgsz: int = 640
        self._conf: float = 0.45
        self._iou: float = 0.50

        self._frame_count: int = 0
        self._total_inference_ms: float = 0.0

        self._load_model()

    # ── Setup ────────────────────────────────────────────────

    def _load_model(self) -> None:
        """Load YOLO weights and warm up the model."""
        from ultralytics import YOLO

        model_cfg = self._cfg["model"]
        weights = Path(model_cfg["weights"])

        if not weights.exists():
            raise FileNotFoundError(
                f"Model weights not found: {weights}\n"
                "Download from: https://github.com/sunsmarterjie/yolov12/releases\n"
                "Or train a custom model with: python train.py"
            )

        import torch

        if self._cfg.model_device() == "auto":
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self._cfg.model_device()

        if self._device == "cpu":
            # Optimize CPU threads for PyTorch to prevent throttling
            import os
            threads = os.cpu_count() or 4
            torch.set_num_threads(max(1, threads // 2))

        self._half   = model_cfg.get("half_precision", True) and self._device != "cpu"
        self._imgsz  = model_cfg.get("imgsz", 640)
        self._conf   = model_cfg.get("conf_threshold", 0.45)
        self._iou    = model_cfg.get("iou_threshold", 0.50)

        logger.info("Loading YOLOv12 weights from %s …", weights)
        self._model = YOLO(str(weights))
        self._model.to(self._device)

        if self._half:
            self._model.model.half()

        # Warm-up passes (avoid cold-start latency on first real frame)
        warmup_n = model_cfg.get("warmup_iterations", 3)
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        for _ in range(warmup_n):
            self._infer_raw(dummy)

        logger.info(
            "YOLOv12 ready | device=%s | half=%s | imgsz=%d | conf=%.2f",
            self._device, self._half, self._imgsz, self._conf,
        )

    # ── Public API ───────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """
        Run inference on a single BGR frame.

        Parameters
        ----------
        frame : np.ndarray  HxWx3, BGR (OpenCV format)

        Returns
        -------
        DetectionResult with categorised lists of Detection objects
        """
        t0 = time.perf_counter()
        raw_results = self._infer_raw(frame)
        inference_ms = (time.perf_counter() - t0) * 1000

        self._frame_count += 1
        self._total_inference_ms += inference_ms

        detections = self._parse_results(raw_results, frame.shape)
        persons  = [d for d in detections if d.class_id in PERSON_CLASSES]
        ppe      = [d for d in detections if d.class_id in PPE_CLASSES]
        hazards  = [d for d in detections if d.class_id in HAZARD_CLASSES]

        return DetectionResult(
            persons=persons,
            ppe=ppe,
            hazards=hazards,
            raw_all=detections,
            inference_ms=round(inference_ms, 2),
        )

    def detect_batch(self, frames: list[np.ndarray]) -> list[DetectionResult]:
        """Run inference on a batch of frames (useful for multi-camera)."""
        return [self.detect(f) for f in frames]

    # ── Stats ────────────────────────────────────────────────

    @property
    def avg_inference_ms(self) -> float:
        if self._frame_count == 0:
            return 0.0
        return round(self._total_inference_ms / self._frame_count, 2)

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def device(self) -> str:
        return self._device

    # ── Internal ─────────────────────────────────────────────

    def _infer_raw(self, frame: np.ndarray):
        """Run YOLO inference and return raw Results object."""
        return self._model.predict(
            source=frame,
            conf=self._conf,
            iou=self._iou,
            imgsz=self._imgsz,
            half=self._half,
            device=self._device,
            verbose=False,
            stream=False,
        )

    def _parse_results(self, raw_results, frame_shape: tuple) -> list[Detection]:
        """Convert ultralytics Results → list[Detection]."""
        detections: list[Detection] = []

        for result in raw_results:
            if result.boxes is None:
                continue
            boxes = result.boxes.cpu()
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                conf  = float(boxes.conf[i])
                cls   = int(boxes.cls[i])

                # Clip to frame boundaries
                h, w = frame_shape[:2]
                x1 = max(0.0, min(x1, w))
                y1 = max(0.0, min(y1, h))
                x2 = max(0.0, min(x2, w))
                y2 = max(0.0, min(y2, h))

                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append(
                    Detection(
                        bbox=[x1, y1, x2, y2],
                        confidence=conf,
                        class_id=cls,
                    )
                )

        return detections

    def release(self) -> None:
        """Free GPU memory."""
        try:
            import torch
            del self._model
            self._model = None
            if self._device.startswith("cuda"):
                torch.cuda.empty_cache()
            logger.info("Detector released GPU resources")
        except Exception as exc:
            logger.warning("Error releasing detector: %s", exc)
