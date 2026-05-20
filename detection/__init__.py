"""Detection module — YOLOv12 inference and class definitions."""

from detection.classes import ClassID, Detection, CLASS_NAMES, PPE_CLASSES, PERSON_CLASSES
from detection.detector import Detector, DetectionResult

__all__ = ["ClassID", "Detection", "CLASS_NAMES", "PPE_CLASSES", "PERSON_CLASSES", "Detector", "DetectionResult"]
