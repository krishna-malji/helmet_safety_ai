"""
tests/test_compliance.py
────────────────────────
Unit tests for detection classes, PPE association logic, and compliance checking.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from detection.classes import (
    ClassID, Detection, _compute_iou,
    PPE_PRESENT_CLASSES, PPE_ABSENT_CLASSES,
)
from tracking.tracker import TrackedWorker, PPEState
from safety.compliance_checker import ComplianceChecker, ComplianceStatus


# ── Detection Tests ───────────────────────────────────────────

class TestDetection:
    def test_basic_creation(self):
        d = Detection(bbox=[10, 20, 100, 200], confidence=0.9, class_id=ClassID.HELMET)
        assert d.class_name == "Helmet"
        assert d.confidence == 0.9

    def test_xyxy(self):
        d = Detection(bbox=[10.5, 20.3, 100.7, 200.1], confidence=0.8, class_id=0)
        assert d.xyxy == (10, 20, 100, 200)

    def test_xywh(self):
        d = Detection(bbox=[10, 20, 110, 120], confidence=0.8, class_id=0)
        x, y, w, h = d.xywh
        assert w == 100 and h == 100

    def test_center(self):
        d = Detection(bbox=[0, 0, 100, 100], confidence=0.8, class_id=0)
        assert d.center == (50, 50)

    def test_area(self):
        d = Detection(bbox=[0, 0, 10, 20], confidence=0.8, class_id=0)
        assert d.area == 200.0

    def test_is_person(self):
        person = Detection(bbox=[0,0,1,1], confidence=0.9, class_id=ClassID.PERSON)
        helmet = Detection(bbox=[0,0,1,1], confidence=0.9, class_id=ClassID.HELMET)
        assert person.is_person()
        assert not helmet.is_person()

    def test_is_ppe_present(self):
        d = Detection(bbox=[0,0,1,1], confidence=0.9, class_id=ClassID.HELMET)
        assert d.is_ppe_present()
        assert not d.is_ppe_absent()

    def test_is_ppe_absent(self):
        d = Detection(bbox=[0,0,1,1], confidence=0.9, class_id=ClassID.NO_HELMET)
        assert d.is_ppe_absent()
        assert not d.is_ppe_present()


# ── IoU Tests ─────────────────────────────────────────────────

class TestIoU:
    def test_perfect_overlap(self):
        box = [0, 0, 10, 10]
        assert _compute_iou(box, box) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _compute_iou([0, 0, 5, 5], [10, 10, 20, 20]) == pytest.approx(0.0)

    def test_partial_overlap(self):
        # Boxes share a 5x5 region; union = 75
        iou = _compute_iou([0, 0, 10, 10], [5, 5, 15, 15])
        assert 0.1 < iou < 0.2

    def test_contained(self):
        outer = [0, 0, 20, 20]
        inner = [5, 5, 15, 15]
        iou = _compute_iou(outer, inner)
        assert iou == pytest.approx(100 / 400, rel=1e-2)


# ── TrackedWorker Tests ───────────────────────────────────────

class TestTrackedWorker:
    def _make_worker(self, **ppe_overrides):
        w = TrackedWorker(track_id=1, bbox=[0, 0, 100, 200])
        for key, present in ppe_overrides.items():
            w.ppe[key].present = present
        return w

    def test_fully_compliant(self, monkeypatch):
        """Patch config so only helmet + safety_vest are required."""
        from utils.config import Config
        cfg = Config.get()
        monkeypatch.setitem(cfg._data["safety"], "required_ppe", ["helmet", "safety_vest"])
        monkeypatch.setitem(cfg._data["safety"], "zones", {})

        w = self._make_worker(helmet=True, safety_vest=True)
        assert w.is_compliant

    def test_missing_helmet(self, monkeypatch):
        from utils.config import Config
        cfg = Config.get()
        monkeypatch.setitem(cfg._data["safety"], "required_ppe", ["helmet", "safety_vest"])
        monkeypatch.setitem(cfg._data["safety"], "zones", {})

        w = self._make_worker(helmet=False, safety_vest=True)
        assert not w.is_compliant
        assert "helmet" in w.missing_ppe


# ── PPEState Tests ────────────────────────────────────────────

class TestPPEState:
    def test_present_after_detection(self):
        s = PPEState()
        s.update(True, 0.95)
        assert s.present
        assert s.confidence == pytest.approx(0.95)

    def test_not_missing_before_threshold(self):
        """Should not flip to missing until missing_frames_threshold frames pass."""
        s = PPEState()
        s.update(True, 0.9)   # was present
        for _ in range(2):    # fewer than threshold of 3
            s.update(False)
        assert s.present      # still considered present within grace window

    def test_missing_after_threshold(self):
        s = PPEState()
        s.update(True, 0.9)
        for _ in range(10):   # exceed threshold
            s.update(False)
        assert not s.present


# ── ComplianceChecker Tests ───────────────────────────────────

class TestComplianceChecker:
    def _make_workers(self, configs: list[dict]) -> dict:
        workers = {}
        for i, cfg_item in enumerate(configs):
            w = TrackedWorker(track_id=i, bbox=[0, 0, 100, 200])
            for key, present in cfg_item.items():
                w.ppe[key].present = present
            workers[i] = w
        return workers

    def test_all_compliant(self, monkeypatch):
        from utils.config import Config
        cfg = Config.get()
        monkeypatch.setitem(cfg._data["safety"], "required_ppe", ["helmet"])
        monkeypatch.setitem(cfg._data["safety"], "optional_ppe", [])
        monkeypatch.setitem(cfg._data["safety"], "zones", {})

        checker  = ComplianceChecker()
        workers  = self._make_workers([{"helmet": True}, {"helmet": True}])
        reports  = checker.evaluate(workers)
        summary  = checker.compliance_summary(reports)

        assert summary["compliant"] == 2
        assert summary["violation"] == 0
        assert summary["rate"]      == pytest.approx(1.0)

    def test_violation_detected(self, monkeypatch):
        from utils.config import Config
        cfg = Config.get()
        monkeypatch.setitem(cfg._data["safety"], "required_ppe", ["helmet"])
        monkeypatch.setitem(cfg._data["safety"], "zones", {})

        checker  = ComplianceChecker()
        workers  = self._make_workers([{"helmet": False}])
        reports  = checker.evaluate(workers)

        assert reports[0].status == ComplianceStatus.VIOLATION
        assert "helmet" in reports[0].missing_ppe

    def test_summary_rates(self, monkeypatch):
        from utils.config import Config
        cfg = Config.get()
        monkeypatch.setitem(cfg._data["safety"], "required_ppe", ["helmet"])
        monkeypatch.setitem(cfg._data["safety"], "optional_ppe", [])
        monkeypatch.setitem(cfg._data["safety"], "zones", {})

        checker = ComplianceChecker()
        workers = self._make_workers([
            {"helmet": True},
            {"helmet": False},
            {"helmet": False},
        ])
        reports = checker.evaluate(workers)
        summary = checker.compliance_summary(reports)

        assert summary["total"]     == 3
        assert summary["violation"] == 2
        assert summary["rate"]      == pytest.approx(1 / 3, rel=1e-2)
