"""
safety/compliance_checker.py
─────────────────────────────
Evaluates every TrackedWorker's PPE state and fires alerts when a
violation is confirmed (respecting per-worker cooldown and grace period).

Outputs
───────
• ComplianceReport per worker per frame
• Fires Alert objects to the AlertManager
• Logs violations to violations.log
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from detection.detector import DetectionResult
from tracking.tracker import TrackedWorker
from utils.config import Config
from utils.logger import get_violation_logger

logger = logging.getLogger(__name__)
vlogger = get_violation_logger()


# ── Enums / dataclasses ──────────────────────────────────────

class ComplianceStatus(Enum):
    COMPLIANT = auto()    # all required PPE present
    WARNING   = auto()    # some optional PPE missing
    VIOLATION = auto()    # required PPE missing


@dataclass
class ComplianceReport:
    """Per-worker per-frame compliance summary."""
    track_id:       int
    status:         ComplianceStatus
    missing_ppe:    list[str]         # config keys of missing required PPE
    present_ppe:    list[str]         # config keys of detected PPE
    zone:           str
    confidence:     float
    timestamp:      float             = field(default_factory=time.time)
    alert_fired:    bool              = False

    @property
    def is_violation(self) -> bool:
        return self.status == ComplianceStatus.VIOLATION

    @property
    def status_label(self) -> str:
        return self.status.name.capitalize()

    def __str__(self) -> str:
        return (
            f"Worker #{self.track_id} [{self.zone}] → {self.status.name} | "
            f"Missing: {self.missing_ppe or 'none'} | "
            f"Conf: {self.confidence:.2f}"
        )


@dataclass
class Alert:
    """A fired safety alert."""
    track_id:    int
    worker_name: str               # "Worker #<id>" or resolved name
    missing_ppe: list[str]
    zone:        str
    severity:    str               # "critical" | "warning"
    timestamp:   float             = field(default_factory=time.time)
    camera_id:   Optional[int]     = None
    snapshot_path: Optional[str]   = None
    alert_type:  str = "ppe"        # "ppe" | "hazard"

    @property
    def message(self) -> str:
        if self.alert_type == "hazard":
            return f"{self.worker_name} in {self.zone}: {', '.join(self.missing_ppe)}"
        items = ", ".join(self.missing_ppe).replace("_", " ").title()
        return f"{self.worker_name} in {self.zone}: missing {items}"

    @property
    def time_str(self) -> str:
        return time.strftime("%H:%M:%S", time.localtime(self.timestamp))


# ── ComplianceChecker ─────────────────────────────────────────

class ComplianceChecker:
    """
    Stateful compliance evaluator for a stream of tracked workers.

    Usage
    -----
    >>> checker = ComplianceChecker()
    >>> reports = checker.evaluate(workers_dict)
    >>> for report in reports:
    ...     print(report)
    """

    def __init__(
        self,
        alert_callback: Optional[Callable[[Alert], None]] = None,
        camera_id: Optional[int] = None,
    ) -> None:
        self._cfg           = Config.get()
        self._alert_cb      = alert_callback or self._default_alert_handler
        self._camera_id     = camera_id

        self._last_alert_ts: dict[int, float] = {}
        self._violation_streak: dict[int, int] = {}
        self._violation_start: dict[int, float] = {}
        self._alert_history: list[Alert] = []
        self._max_history    = self._cfg["dashboard"].get("max_alerts_display", 50)
        self._total_violations:  int = 0
        self._total_alerts_fired: int = 0
        self._last_hazard_alert: float = 0.0

        logger.info(
            "ComplianceChecker ready | grace=%ds | cooldown=%ds",
            self._cfg["safety"].get("grace_period_seconds", 3),
            self._cfg["alerts"].get("cooldown_seconds", 30),
        )

    # ── Public ───────────────────────────────────────────────

    def evaluate(
        self,
        workers: dict,
    ) -> list[ComplianceReport]:
        """
        Evaluate all currently tracked workers.

        Parameters
        ----------
        workers : dict[track_id → TrackedWorker]

        Returns
        -------
        list[ComplianceReport], one per worker
        """
        reports: list[ComplianceReport] = []

        for tid, worker in workers.items():
            report = self._evaluate_worker(worker)
            reports.append(report)

            if report.is_violation:
                self._total_violations += 1
                self._handle_violation(worker, report)

        # Clean up streaks and violation start times for workers no longer tracked
        active = set(workers.keys())
        stale  = [k for k in self._violation_streak if k not in active]
        for k in stale:
            del self._violation_streak[k]
            if k in self._violation_start:
                del self._violation_start[k]

        return reports

    @property
    def alert_history(self) -> list[Alert]:
        return list(self._alert_history)

    @property
    def stats(self) -> dict:
        return {
            "total_violations":   self._total_violations,
            "total_alerts_fired": self._total_alerts_fired,
        }

    # ── Internal evaluation ──────────────────────────────────

    def _evaluate_worker(self, worker) -> ComplianceReport:
        required = set(self._cfg.required_ppe_for_zone(worker.zone))
        optional = set(self._cfg["safety"].get("optional_ppe", []))

        present  = [k for k, s in worker.ppe.items() if s.present]
        missing_required = [k for k in required if not worker.ppe.get(k, None) or not worker.ppe[k].present]
        missing_optional = [k for k in optional if not worker.ppe.get(k, None) or not worker.ppe[k].present]

        if missing_required:
            status = ComplianceStatus.VIOLATION
        elif missing_optional:
            status = ComplianceStatus.WARNING
        else:
            status = ComplianceStatus.COMPLIANT

        return ComplianceReport(
            track_id=worker.track_id,
            status=status,
            missing_ppe=missing_required,
            present_ppe=present,
            zone=worker.zone,
            confidence=worker.overall_confidence,
        )

    def _handle_violation(
        self,
        worker: TrackedWorker,
        report: ComplianceReport,
    ) -> None:
        tid = worker.track_id

        # Track when violation started
        if tid not in self._violation_start:
            self._violation_start[tid] = time.time()

        # Grace period: use actual elapsed time instead of frame count
        grace_seconds = self._cfg["safety"].get("grace_period_seconds", 3)
        elapsed = time.time() - self._violation_start[tid]

        if elapsed < grace_seconds:
            return

        # Cooldown: don't re-alert the same worker too quickly
        cooldown = self._cfg["alerts"].get("cooldown_seconds", 30)
        last_ts  = self._last_alert_ts.get(tid, 0.0)
        if time.time() - last_ts < cooldown:
            return

        # Fire the alert
        alert = Alert(
            track_id=tid,
            worker_name=f"Worker #{tid}",
            missing_ppe=report.missing_ppe,
            zone=report.zone,
            severity="critical" if report.missing_ppe else "warning",
            camera_id=self._camera_id,
        )

        self._last_alert_ts[tid] = time.time()
        self._total_alerts_fired += 1
        report.alert_fired = True

        # Log
        vlogger.warning(
            "VIOLATION | cam=%s | %s | missing=%s",
            self._camera_id, str(report), report.missing_ppe,
        )

        # Store in history
        self._alert_history.append(alert)
        if len(self._alert_history) > self._max_history:
            self._alert_history.pop(0)

        # Invoke callback
        try:
            self._alert_cb(alert)
        except Exception as exc:
            logger.error("Alert callback raised: %s", exc)

    def check_hazards(self, hazards: list, camera_id: int = 0) -> None:
        """Check for hazard objects (phone, fire, sharp objects) and fire alerts immediately."""
        if not hazards:
            return

        cooldown = self._cfg["alerts"].get("cooldown_seconds", 5)
        now = time.time()
        if now - self._last_hazard_alert < cooldown:
            return

        hazard_messages = []
        for hazard in hazards:
            class_name = hazard.class_name.lower()
            if "phone" in class_name:
                hazard_messages.append("Worker distracted by phone")
            elif "fire" in class_name:
                hazard_messages.append("Fire detected!")
            elif "sharp" in class_name:
                hazard_messages.append("Sharp object detected!")

        if hazard_messages:
            self._last_hazard_alert = now
            for msg in hazard_messages:
                alert = Alert(
                    track_id=-1,
                    worker_name="HAZARD",
                    missing_ppe=[msg],
                    zone="view",
                    severity="critical",
                    camera_id=camera_id,
                    alert_type="hazard",
                )
                self._alert_history.append(alert)
                if len(self._alert_history) > self._max_history:
                    self._alert_history.pop(0)
                try:
                    self._alert_cb(alert)
                except Exception as exc:
                    logger.error("Hazard alert callback raised: %s", exc)
                vlogger.critical("HAZARD | cam=%s | %s", camera_id, msg)

    # ── Summary stats ────────────────────────────────────────

    def compliance_summary(
        self,
        reports: list[ComplianceReport],
    ) -> dict:
        if not reports:
            return {"total": 0, "compliant": 0, "warning": 0, "violation": 0, "rate": 1.0}

        total     = len(reports)
        compliant = sum(1 for r in reports if r.status == ComplianceStatus.COMPLIANT)
        warning   = sum(1 for r in reports if r.status == ComplianceStatus.WARNING)
        violation = sum(1 for r in reports if r.status == ComplianceStatus.VIOLATION)

        return {
            "total":      total,
            "compliant":  compliant,
            "warning":    warning,
            "violation":  violation,
            "rate":       round(compliant / total, 4),
        }

    # ── Default alert handler ────────────────────────────────

    @staticmethod
    def _default_alert_handler(alert: Alert) -> None:
        logger.warning("🚨 ALERT: %s", alert.message)
