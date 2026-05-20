"""
tests/test_metrics.py
──────────────────────
Tests for MetricsTracker.
"""

import sys
import csv
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import pytest

from utils.metrics import MetricsTracker


def record_n(mt: MetricsTracker, n: int, **kwargs) -> None:
    defaults = dict(
        inference_ms=10.0, tracking_ms=2.0,
        worker_count=4, compliant=3, warning=1, violation=0,
    )
    defaults.update(kwargs)
    for _ in range(n):
        mt.record(**defaults)


class TestMetricsTracker:
    def test_initial_state(self):
        mt = MetricsTracker()
        assert mt.total_frames == 0
        assert mt.total_violations == 0
        assert mt.avg_compliance_rate == 1.0

    def test_record_increments_frame_count(self):
        mt = MetricsTracker()
        record_n(mt, 5)
        assert mt.total_frames == 5

    def test_avg_inference_ms(self):
        mt = MetricsTracker()
        mt.record(inference_ms=10.0, tracking_ms=2.0, worker_count=1, compliant=1, warning=0, violation=0)
        mt.record(inference_ms=20.0, tracking_ms=2.0, worker_count=1, compliant=1, warning=0, violation=0)
        assert mt.avg_inference_ms == pytest.approx(15.0, rel=1e-3)

    def test_violation_count(self):
        mt = MetricsTracker()
        record_n(mt, 3, violation=2)
        assert mt.total_violations == 6

    def test_compliance_rate_all_compliant(self):
        mt = MetricsTracker()
        record_n(mt, 10, worker_count=4, compliant=4, warning=0, violation=0)
        assert mt.avg_compliance_rate == pytest.approx(1.0)

    def test_compliance_rate_partial(self):
        mt = MetricsTracker()
        record_n(mt, 10, worker_count=4, compliant=2, warning=1, violation=1)
        assert mt.avg_compliance_rate == pytest.approx(0.5, rel=0.01)

    def test_compliance_series_length(self):
        mt = MetricsTracker()
        record_n(mt, 30)
        series = mt.compliance_series(last_n=20)
        assert len(series) == 20

    def test_compliance_series_keys(self):
        mt = MetricsTracker()
        record_n(mt, 5)
        series = mt.compliance_series()
        assert all("time" in s and "rate" in s for s in series)

    def test_p95_inference(self):
        mt = MetricsTracker()
        # 99 frames at 10ms, 1 frame at 100ms
        for _ in range(99):
            mt.record(inference_ms=10.0, tracking_ms=1.0, worker_count=1, compliant=1, warning=0, violation=0)
        mt.record(inference_ms=100.0, tracking_ms=1.0, worker_count=1, compliant=1, warning=0, violation=0)
        # p95 should still be close to 10ms
        assert mt.p95_inference_ms < 50.0

    def test_window_rolling(self):
        mt = MetricsTracker(window=10)
        record_n(mt, 20, inference_ms=5.0)
        # window of 10 frames, all at 5ms → avg should be 5ms
        assert mt.avg_inference_ms == pytest.approx(5.0, rel=1e-3)
        # total_frames should still be 20 (full history)
        assert mt.total_frames == 20

    def test_summary_keys(self):
        mt = MetricsTracker()
        record_n(mt, 5)
        s = mt.summary()
        for key in ["uptime", "total_frames", "avg_fps", "avg_inference_ms",
                    "p95_inference_ms", "avg_compliance_rate", "total_violations"]:
            assert key in s, f"Missing key: {key}"

    def test_csv_export(self):
        mt = MetricsTracker()
        record_n(mt, 10)
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
            path = f.name

        mt.export_csv(path)
        with open(path) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 10
        assert "inference_ms" in rows[0]
        assert "compliance_rate" in rows[0]

    def test_violations_per_hour_zero(self):
        mt = MetricsTracker()
        record_n(mt, 5, violation=0)
        assert mt.violations_per_hour() == 0.0
