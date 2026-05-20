"""
detection/classes.py
────────────────────
Canonical class labels and semantic groupings for the YOLOv12 model.

The model is trained on a custom dataset that detects both workers (persons)
and the PPE they are (or aren't) wearing, allowing direct head-gear association.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum

from utils.geometry import compute_iou as _compute_iou


# ── Class IDs ────────────────────────────────────────────────
# Must match the order in your model's data.yaml

class ClassID(IntEnum):
    PERSON            = 0
    HELMET            = 1
    NO_HELMET         = 2   # bare head / hair visible
    SAFETY_VEST       = 3
    NO_SAFETY_VEST    = 4
    PHONE             = 5   # distraction hazard
    FIRE              = 6   # fire hazard
    SHARP_OBJECT      = 7   # sharp object hazard
    GLOVES            = 8
    NO_GLOVES         = 9
    SAFETY_BOOTS      = 10
    NO_SAFETY_BOOTS   = 11
    FACE_SHIELD       = 12
    EAR_PROTECTION    = 13
    FORKLIFT          = 14  # hazard object
    RESTRICTED_AREA   = 15  # zone marker (painted floor)


# ── Human-readable names ──────────────────────────────────────
CLASS_NAMES: dict[int, str] = {cls.value: cls.name.replace("_", " ").title() for cls in ClassID}

# Alias: model output index → ClassID
ID_TO_CLASS: dict[int, ClassID] = {cls.value: cls for cls in ClassID}


# ── Semantic groupings ────────────────────────────────────────

#: Classes that represent a detected person
PERSON_CLASSES: frozenset[int] = frozenset({ClassID.PERSON})

#: PPE present — positive detections
PPE_PRESENT_CLASSES: frozenset[int] = frozenset({
    ClassID.HELMET,
    ClassID.SAFETY_VEST,
    ClassID.GLOVES,
    ClassID.SAFETY_BOOTS,
    ClassID.FACE_SHIELD,
    ClassID.EAR_PROTECTION,
})

#: PPE absent — head/body without PPE
PPE_ABSENT_CLASSES: frozenset[int] = frozenset({
    ClassID.NO_HELMET,
    ClassID.NO_SAFETY_VEST,
    ClassID.NO_GLOVES,
    ClassID.NO_SAFETY_BOOTS,
})

#: All PPE-related classes
PPE_CLASSES: frozenset[int] = PPE_PRESENT_CLASSES | PPE_ABSENT_CLASSES

#: Hazard / environmental objects (not PPE, not person)
HAZARD_CLASSES: frozenset[int] = frozenset({
    ClassID.FORKLIFT,
    ClassID.RESTRICTED_AREA,
    ClassID.PHONE,
    ClassID.FIRE,
    ClassID.SHARP_OBJECT,
})

#: All classes to run tracking on (persons only)
TRACKABLE_CLASSES: frozenset[int] = PERSON_CLASSES


# ── PPE pairing: present_class ↔ absent_class ────────────────

PPE_PAIRS: dict[ClassID, ClassID] = {
    ClassID.HELMET:         ClassID.NO_HELMET,
    ClassID.SAFETY_VEST:    ClassID.NO_SAFETY_VEST,
    ClassID.GLOVES:         ClassID.NO_GLOVES,
    ClassID.SAFETY_BOOTS:   ClassID.NO_SAFETY_BOOTS,
}

# Reverse: absent → present
PPE_PAIRS_REVERSE: dict[ClassID, ClassID] = {v: k for k, v in PPE_PAIRS.items()}

#: Maps config key (from config.yaml) → ClassID
CONFIG_KEY_TO_CLASS: dict[str, ClassID] = {
    "helmet":        ClassID.HELMET,
    "safety_vest":   ClassID.SAFETY_VEST,
    "gloves":        ClassID.GLOVES,
    "safety_boots":  ClassID.SAFETY_BOOTS,
    "face_shield":   ClassID.FACE_SHIELD,
    "ear_protection":ClassID.EAR_PROTECTION,
}

#: Maps ClassID → config key
CLASS_TO_CONFIG_KEY: dict[ClassID, str] = {v: k for k, v in CONFIG_KEY_TO_CLASS.items()}

# ── Detection dataclass ───────────────────────────────────────

@dataclass
class Detection:
    """
    Single raw detection from the model (before tracking).

    Attributes
    ----------
    bbox        : [x1, y1, x2, y2] absolute pixel coords
    confidence  : float in [0, 1]
    class_id    : ClassID integer
    class_name  : human-readable label
    """
    bbox:       list[float]         # [x1, y1, x2, y2]
    confidence: float
    class_id:   int
    class_name: str = field(init=False)

    def __post_init__(self) -> None:
        self.class_name = CLASS_NAMES.get(self.class_id, f"class_{self.class_id}")

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox
        return int(x1), int(y1), int(x2), int(y2)

    @property
    def xywh(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox
        return int(x1), int(y1), int(x2 - x1), int(y2 - y1)

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return int((x1 + x2) / 2), int((y1 + y2) / 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def iou(self, other: "Detection") -> float:
        """Intersection-over-Union with another Detection."""
        return _compute_iou(self.bbox, other.bbox)

    def is_ppe_present(self) -> bool:
        return self.class_id in PPE_PRESENT_CLASSES

    def is_ppe_absent(self) -> bool:
        return self.class_id in PPE_ABSENT_CLASSES

    def is_person(self) -> bool:
        return self.class_id in PERSON_CLASSES
