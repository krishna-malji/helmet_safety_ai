"""
utils/logger.py
───────────────
Configures the root logger and exposes a factory function.
Call `setup_logging()` once at startup (in main.py).
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from utils.config import Config


def setup_logging() -> None:
    """
    Configure root logger using settings from config.yaml.
    Should be called exactly once at application startup.
    """
    cfg = Config.get()
    log_cfg = cfg["logging"]

    level = getattr(logging, cfg["app"].get("log_level", "INFO").upper(), logging.INFO)
    fmt = log_cfg.get("format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)
    root.addHandler(console)

    # Rotating file handler — system log
    _add_file_handler(root, log_cfg["system_log"], formatter, log_cfg)

    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("deep_sort_realtime").setLevel(logging.WARNING)
    logging.info("Logging initialised (level=%s)", logging.getLevelName(level))


def get_violation_logger() -> logging.Logger:
    """Returns a dedicated logger that writes only to violations.log."""
    cfg = Config.get()
    log_cfg = cfg["logging"]

    vlogger = logging.getLogger("violations")
    if not vlogger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        _add_file_handler(vlogger, log_cfg["violation_log"], fmt, log_cfg)
        vlogger.propagate = False  # don't bubble up to root
    return vlogger


def get_metrics_logger() -> logging.Logger:
    """Returns a dedicated logger for performance metrics."""
    cfg = Config.get()
    log_cfg = cfg["logging"]

    mlogger = logging.getLogger("metrics")
    if not mlogger.handlers:
        fmt = logging.Formatter("%(asctime)s,%(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        _add_file_handler(mlogger, log_cfg["metrics_log"], fmt, log_cfg)
        mlogger.propagate = False
    return mlogger


# ── Internal ─────────────────────────────────────────────────

def _add_file_handler(
    logger_obj: logging.Logger,
    path_str: str,
    formatter: logging.Formatter,
    log_cfg: dict,
) -> None:
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path,
        maxBytes=log_cfg.get("max_bytes", 10_485_760),
        backupCount=log_cfg.get("backup_count", 5),
        encoding="utf-8",
    )
    handler.setFormatter(formatter)
    logger_obj.addHandler(handler)
