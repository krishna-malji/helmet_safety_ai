"""
tests/conftest.py
─────────────────
Shared pytest fixtures for SafeGuard AI test suite.
"""

import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from utils.config import Config
from tracking.tracker import TrackedWorker, PPEState


@pytest.fixture(autouse=True)
def _reset_singletons():
    """Reset Config and DashboardState singletons between tests to avoid state leakage."""
    Config._instance = None
    import utils.state as state_module
    state_module._DASHBOARD_STATE_INSTANCE = None
    yield
    Config._instance = None
    state_module._DASHBOARD_STATE_INSTANCE = None


@pytest.fixture
def config():
    """Return a Config instance loaded from the default config.yaml."""
    return Config.get()


@pytest.fixture
def sample_worker():
    """Create a basic TrackedWorker for testing."""
    def _factory(track_id: int = 1, bbox=None, **ppe_overrides):
        w = TrackedWorker(
            track_id=track_id,
            bbox=bbox or [0, 0, 100, 200],
        )
        for key, present in ppe_overrides.items():
            w.ppe[key].present = present
        return w
    return _factory
