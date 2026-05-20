"""
alerts/alert_manager.py
────────────────────────
Routes Alert objects to every enabled notification channel:
  • Console / log
  • Email (SMTP)
  • Slack / generic webhook
  • Sound buzzer (Raspberry Pi GPIO)

Each channel is tried independently so a failure in one does not block others.
"""

from __future__ import annotations

import json
import logging
import smtplib
import threading
import time
import urllib.request
from email.mime.text import MIMEText
from typing import Optional

from safety.compliance_checker import Alert
from utils.config import Config

logger = logging.getLogger(__name__)


class AlertManager:
    """
    Dispatch alerts to all configured channels in a background thread.

    Usage
    -----
    >>> am = AlertManager()
    >>> am.send(alert)
    """

    def __init__(self) -> None:
        self._cfg = Config.get()
        self._channels = self._cfg["alerts"].get("channels", {})
        self._queue: list[Alert] = []
        self._lock = threading.Lock()
        logger.info(
            "AlertManager ready | channels: %s",
            [ch for ch, v in self._channels.items() if v is True or (isinstance(v, dict) and v.get("enabled"))],
        )

    # ── Public ────────────────────────────────────────────────

    def send(self, alert: Alert, snapshot_path: Optional[str] = None) -> None:
        """Non-blocking: dispatch alert in background thread."""
        alert.snapshot_path = snapshot_path
        t = threading.Thread(target=self._dispatch, args=(alert,), daemon=True)
        t.start()

    # ── Dispatch ──────────────────────────────────────────────

    def _dispatch(self, alert: Alert) -> None:
        if self._channels.get("console"):
            self._send_console(alert)

        if self._channels.get("log_file"):
            self._send_log(alert)

        email_cfg = self._channels.get("email", {})
        if isinstance(email_cfg, dict) and email_cfg.get("enabled"):
            self._send_email(alert, email_cfg)

        webhook_cfg = self._channels.get("webhook", {})
        if isinstance(webhook_cfg, dict) and webhook_cfg.get("enabled"):
            self._send_webhook(alert, webhook_cfg)

        buzzer_cfg = self._channels.get("buzzer", {})
        if isinstance(buzzer_cfg, dict) and buzzer_cfg.get("enabled"):
            self._trigger_buzzer(buzzer_cfg)

    # ── Channels ──────────────────────────────────────────────

    @staticmethod
    def _send_console(alert: Alert) -> None:
        severity_icon = "🚨" if alert.severity == "critical" else "⚠️"
        cam_label = f"CAM-{alert.camera_id:02d}" if alert.camera_id is not None else "N/A"
        print(
            f"\n{severity_icon}  [{alert.time_str}] SAFETY VIOLATION\n"
            f"   Worker  : {alert.worker_name}\n"
            f"   Zone    : {alert.zone}\n"
            f"   Missing : {', '.join(alert.missing_ppe)}\n"
            f"   Camera  : {cam_label}\n"
        )

    @staticmethod
    def _send_log(alert: Alert) -> None:
        from utils.logger import get_violation_logger
        vlog = get_violation_logger()
        vlog.warning(
            "ALERT | %s | zone=%s | missing=%s | cam=%s",
            alert.worker_name, alert.zone,
            alert.missing_ppe, alert.camera_id,
        )

    def _send_email(self, alert: Alert, cfg: dict) -> None:
        try:
            body = (
                f"Safety Violation Detected\n\n"
                f"Worker  : {alert.worker_name}\n"
                f"Zone    : {alert.zone}\n"
                f"Missing : {', '.join(alert.missing_ppe)}\n"
                f"Camera  : {f'CAM-{alert.camera_id:02d}' if alert.camera_id is not None else 'N/A'}\n"
                f"Time    : {alert.time_str}\n"
                f"Severity: {alert.severity.upper()}\n"
            )
            msg = MIMEText(body)
            msg["Subject"] = f"[SafeGuard AI] {alert.severity.upper()} – {alert.worker_name}"
            msg["From"]    = cfg["sender"]
            msg["To"]      = ", ".join(cfg["recipients"])

            with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as smtp:
                smtp.starttls()
                smtp.login(cfg.get("username", cfg["sender"]), cfg.get("password", ""))
                smtp.send_message(msg)

            logger.info("Email alert sent for Worker #%d", alert.track_id)
        except Exception as exc:
            logger.error("Email alert failed: %s", exc)

    def _send_webhook(self, alert: Alert, cfg: dict) -> None:
        try:
            payload = {
                "text": f"*SafeGuard AI Alert* :helmet_with_white_cross:\n{alert.message}",
                "attachments": [
                    {
                        "color": "#ff4444" if alert.severity == "critical" else "#ffd700",
                        "fields": [
                            {"title": "Worker",   "value": alert.worker_name, "short": True},
                            {"title": "Zone",     "value": alert.zone,        "short": True},
                            {"title": "Missing",  "value": ", ".join(alert.missing_ppe), "short": False},
                            {"title": "Camera",   "value": f"CAM-{alert.camera_id:02d}" if alert.camera_id is not None else "N/A", "short": True},
                            {"title": "Time",     "value": alert.time_str,    "short": True},
                        ],
                    }
                ],
            }
            data   = json.dumps(payload).encode("utf-8")
            req    = urllib.request.Request(
                cfg["url"],
                data=data,
                headers={"Content-Type": "application/json"},
                method=cfg.get("method", "POST"),
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status not in (200, 204):
                    logger.warning("Webhook returned status %d", resp.status)
                else:
                    logger.info("Webhook alert sent for Worker #%d", alert.track_id)
        except Exception as exc:
            logger.error("Webhook alert failed: %s", exc)

    @staticmethod
    def _trigger_buzzer(cfg: dict) -> None:
        try:
            import RPi.GPIO as GPIO   # only available on Raspberry Pi
            pin = cfg.get("gpio_pin", 17)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.HIGH)
            time.sleep(0.5)
            GPIO.output(pin, GPIO.LOW)
            GPIO.cleanup(pin)
        except ImportError:
            logger.debug("RPi.GPIO not available – skipping buzzer")
        except Exception as exc:
            logger.error("Buzzer trigger failed: %s", exc)
