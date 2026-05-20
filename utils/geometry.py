"""
utils/geometry.py
─────────────────
Shared geometric primitives used by tracking, zone management, and drawing.
"""

from __future__ import annotations


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Intersection-over-Union for two [x1, y1, x2, y2] bounding boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0

    union_area = (
        (xa2 - xa1) * (ya2 - ya1)
        + (xb2 - xb1) * (yb2 - yb1)
        - inter_area
    )
    return inter_area / union_area if union_area > 0 else 0.0


def compute_ioa(box_a: list[float], box_b: list[float]) -> float:
    """Intersection-over-Area for two [x1, y1, x2, y2] bounding boxes.
       Calculates what percentage of box_a is inside box_b."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0

    area_a = (xa2 - xa1) * (ya2 - ya1)
    return inter_area / area_a if area_a > 0 else 0.0


def point_in_polygon(x: int, y: int, polygon: list[list[int]]) -> bool:
    """Ray-casting algorithm for point-in-polygon test."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi
        ):
            inside = not inside
        j = i
    return inside


def expand_bbox_up(bbox: list[float], factor: float = 0.35) -> list[float]:
    """Extend a bbox upward by `factor` fraction of its height (for helmet search)."""
    x1, y1, x2, y2 = bbox
    height = y2 - y1
    return [x1, max(0.0, y1 - height * factor), x2, y2]
