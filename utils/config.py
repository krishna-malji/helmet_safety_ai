"""
utils/config.py
──────────────
Loads, validates, and provides global access to the YAML config.
Supports runtime hot-reload and environment-variable overrides.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"


class Config:
    """
    Singleton config manager.

    Usage
    -----
    >>> from utils.config import Config
    >>> cfg = Config.get()
    >>> cfg.model.conf_threshold
    0.45
    >>> cfg["model"]["conf_threshold"]
    0.45
    """

    _instance: Optional["Config"] = None

    def __init__(self, path: str | Path = _DEFAULT_CONFIG_PATH) -> None:
        self._path = Path(path)
        self._data: dict[str, Any] = {}
        self._load()

    # ── Singleton ────────────────────────────────────────────

    @classmethod
    def get(cls, path: str | Path = _DEFAULT_CONFIG_PATH) -> "Config":
        if cls._instance is None:
            cls._instance = cls(path)
        return cls._instance

    @classmethod
    def reload(cls) -> "Config":
        """Force reload config from disk (e.g., after a hot-edit)."""
        if cls._instance is not None:
            cls._instance._load()
            logger.info("Config hot-reloaded from %s", cls._instance._path)
        return cls._instance

    # ── Loading ──────────────────────────────────────────────

    def _load(self) -> None:
        if not self._path.exists():
            raise FileNotFoundError(f"Config file not found: {self._path}")

        with self._path.open("r") as f:
            data = yaml.safe_load(f) or {}

        # Environment variable overrides (e.g., SAFETY_MODEL__DEVICE=cuda)
        self._apply_env_overrides(data)
        self._data = data
        logger.debug("Config loaded from %s", self._path)

    def _apply_env_overrides(self, data: dict) -> None:
        """
        Override any config key via environment variables.
        Convention: SAFETY_<SECTION>__<KEY>=value
        Example:    SAFETY_MODEL__DEVICE=cuda  →  data["model"]["device"] = "cuda"
        """
        prefix = "SAFETY_"
        for key, value in os.environ.items():
            if not key.startswith(prefix):
                continue
            parts = key[len(prefix):].lower().split("__")
            d = data
            try:
                for part in parts[:-1]:
                    d = d.setdefault(part, {})
                d[parts[-1]] = _cast_env_value(value)
                logger.debug("Env override applied: %s = %s", key, value)
            except Exception as exc:
                logger.warning("Failed to apply env override %s: %s", key, exc)

    # ── Access ───────────────────────────────────────────────

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __getattr__(self, key: str) -> Any:
        if key.startswith("_"):
            raise AttributeError(key)
        try:
            value = self._data[key]
            return _DictWrapper(value) if isinstance(value, dict) else value
        except KeyError:
            raise AttributeError(f"Config has no section '{key}'")

    def get_value(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def as_dict(self) -> dict:
        return dict(self._data)

    # ── Helpers ──────────────────────────────────────────────

    def model_device(self) -> str:
        """Resolve 'auto' to the best available device."""
        device = self._data["model"].get("device", "auto")
        if device != "auto":
            return device

        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def required_ppe_for_zone(self, zone_name: str | None = None) -> list[str]:
        """Return the list of required PPE for a given zone (falls back to global)."""
        safety = self._data.get("safety", {})
        zones = safety.get("zones", {})
        if zone_name and zone_name in zones:
            return zones[zone_name].get("required", safety.get("required_ppe", []))
        return safety.get("required_ppe", [])


# ── Internal helpers ─────────────────────────────────────────

class _DictWrapper:
    """Allows dot-access on nested config dicts."""

    def __init__(self, data: dict) -> None:
        object.__setattr__(self, "_data", data)

    def __getattr__(self, key: str) -> Any:
        try:
            value = object.__getattribute__(self, "_data")[key]
            return _DictWrapper(value) if isinstance(value, dict) else value
        except KeyError:
            raise AttributeError(f"Config key '{key}' not found")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def __repr__(self) -> str:
        return repr(self._data)


def _cast_env_value(value: str) -> Any:
    """Try to cast env string to bool/int/float, else keep as str."""
    if value.lower() in ("true", "yes", "1"):
        return True
    if value.lower() in ("false", "no", "0"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
