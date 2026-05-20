"""
tests/test_zone_manager.py
──────────────────────────
Tests for ZoneManager polygon logic and spatial assignment.
"""

import sys
import json
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from safety.zone_manager import Zone, ZoneManager


class TestZone:
    def _make_zone(self) -> Zone:
        # Simple 100x100 square at origin
        return Zone(
            name="test",
            polygon=[[0, 0], [100, 0], [100, 100], [0, 100]],
            required_ppe=["helmet"],
        )

    def test_contains_point_inside(self):
        z = self._make_zone()
        assert z.contains_point(50, 50)

    def test_contains_point_outside(self):
        z = self._make_zone()
        assert not z.contains_point(150, 150)

    def test_contains_point_on_boundary(self):
        z = self._make_zone()
        # Boundary behaviour is implementation-defined; just check it doesn't crash
        _ = z.contains_point(0, 0)
        _ = z.contains_point(100, 100)

    def test_centroid(self):
        z = self._make_zone()
        cx, cy = z.centroid()
        assert cx == 50 and cy == 50

    def test_np_polygon_shape(self):
        z = self._make_zone()
        arr = z.np_polygon
        assert arr.shape == (4, 2)
        assert arr.dtype == np.int32

    def test_compliance_rate_no_frames(self):
        z = self._make_zone()
        assert z.compliance_rate == 1.0

    def test_compliance_rate_with_violations(self):
        z = self._make_zone()
        z.total_frames     = 10
        z.violation_frames = 3
        assert z.compliance_rate == pytest.approx(0.7)


class TestZoneManagerSpatial:
    def _make_manager_with_zones(self) -> ZoneManager:
        zm = ZoneManager.__new__(ZoneManager)
        zm._zones = {}
        zm._heatmap = None
        from utils.config import Config
        zm._cfg = Config.get()

        zm._zones["welding"] = Zone(
            name="welding",
            polygon=[[0, 0], [200, 0], [200, 200], [0, 200]],
            required_ppe=["helmet", "safety_vest", "gloves"],
        )
        zm._zones["storage"] = Zone(
            name="storage",
            polygon=[[300, 0], [500, 0], [500, 300], [300, 300]],
            required_ppe=["helmet"],
        )
        return zm

    def test_find_zone_welding(self):
        zm = self._make_manager_with_zones()
        assert zm.find_zone(100, 100) == "welding"

    def test_find_zone_storage(self):
        zm = self._make_manager_with_zones()
        assert zm.find_zone(400, 150) == "storage"

    def test_find_zone_general(self):
        zm = self._make_manager_with_zones()
        assert zm.find_zone(700, 700) == "general"

    def test_required_ppe_welding(self):
        zm = self._make_manager_with_zones()
        ppe = zm.required_ppe_for_point(100, 100)
        assert "gloves" in ppe
        assert "helmet" in ppe

    def test_required_ppe_outside_zones(self):
        zm = self._make_manager_with_zones()
        # Outside all zones → returns default from config (mock config)
        zm._cfg = {"safety": {"required_ppe": ["helmet"]}}
        ppe = zm.required_ppe_for_point(700, 700)
        assert "helmet" in ppe


class TestZoneManagerPersistence:
    def test_save_and_load(self):
        zm = ZoneManager.__new__(ZoneManager)
        zm._cfg = None
        zm._heatmap = None
        zm._zones = {
            "alpha": Zone(
                name="alpha",
                polygon=[[0, 0], [50, 0], [50, 50], [0, 50]],
                required_ppe=["helmet"],
            )
        }

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name

        zm.save_to_file(path)

        # Load into a fresh manager
        zm2 = ZoneManager.__new__(ZoneManager)
        zm2._zones = {}
        zm2._cfg = None
        zm2._heatmap = None
        zm2.load_from_file(path)

        assert "alpha" in zm2._zones
        assert zm2._zones["alpha"].polygon == [[0, 0], [50, 0], [50, 50], [0, 50]]
        assert zm2._zones["alpha"].required_ppe == ["helmet"]

    def test_stats_output(self):
        zm = ZoneManager.__new__(ZoneManager)
        zm._cfg = None
        zm._heatmap = None
        zm._zones = {
            "z1": Zone("z1", [[0, 0], [10, 0], [10, 10], [0, 10]], ["helmet"]),
        }
        zm._zones["z1"].total_frames     = 100
        zm._zones["z1"].violation_frames = 20
        zm._zones["z1"].violation_count  = 5

        stats = zm.stats()
        assert len(stats) == 1
        assert stats[0]["name"] == "z1"
        assert stats[0]["violations"] == 5
        assert "80.0%" in stats[0]["compliance_rate"]
