"""
core/schemas.py
───────────────
Pydantic v2 validation models for the SafeGuard AI YAML configuration.

Replaces fragile dict-access with typed, validated configuration objects.
Supports environment-variable overrides with the ``SAFETY_`` prefix convention
(e.g. ``SAFETY_MODEL__DEVICE=cuda``).

Usage
-----
>>> from core.schemas import load_config
>>> cfg = load_config("configs/config.yaml")
>>> cfg.model.conf_threshold
0.45
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# ─────────────────────────────────────────────────────────────
#  Leaf / nested models (alphabetical by config section)
# ─────────────────────────────────────────────────────────────


class AppSection(BaseModel):
    """Top-level ``app:`` section."""

    model_config = {"extra": "allow"}

    name: str = "SafeGuard AI"
    version: str = "3.0.0"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


# ── Model ────────────────────────────────────────────────────


class ModelSection(BaseModel):
    """``model:`` – YOLO + ReID weights and inference parameters."""

    model_config = {"extra": "allow"}

    weights: str = "models/yolov12x.pt"
    reid_weights: str = "models/deepsort_reid.pt"
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    imgsz: int = Field(default=320, ge=32)
    conf_threshold: float = Field(default=0.45, ge=0.1, le=0.99)
    iou_threshold: float = Field(default=0.50, ge=0.1, le=0.99)
    half_precision: bool = True
    warmup_iterations: int = Field(default=3, ge=0)

    @field_validator("imgsz")
    @classmethod
    def _imgsz_must_be_positive(cls, v: int) -> int:
        if v < 32:
            raise ValueError("imgsz must be >= 32")
        return v


# ── Tracker ──────────────────────────────────────────────────


class TrackerSection(BaseModel):
    """``tracker:`` – DeepSORT hyper-parameters."""

    model_config = {"extra": "allow"}

    max_age: int = Field(default=30, ge=1)
    n_init: int = Field(default=3, ge=1)
    max_cosine_distance: float = Field(default=0.3, ge=0.0, le=1.0)
    nn_budget: int = Field(default=100, ge=1)
    embedder: Literal["mobilenet", "torchreid", "clip"] = "mobilenet"
    embedder_gpu: bool = True


# ── Safety ───────────────────────────────────────────────────


class ZoneConfig(BaseModel):
    """A single zone within ``safety.zones``."""

    model_config = {"extra": "allow"}

    required: List[str] = Field(default_factory=lambda: ["helmet", "safety_vest", "safety_boots", "gloves"])
    polygon: Optional[List[Tuple[int, int]]] = None


class SafetySection(BaseModel):
    """``safety:`` – PPE rules, grace periods, zone definitions."""

    model_config = {"extra": "allow"}

    required_ppe: List[str] = Field(default_factory=lambda: ["helmet", "safety_vest"])
    grace_period_seconds: int = Field(default=5, ge=0)
    missing_frames_threshold: int = Field(default=3, ge=1)
    helmet_head_iou_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    zones: dict[str, ZoneConfig] = Field(default_factory=lambda: {
        "general": ZoneConfig(),
    })


# ── Camera ───────────────────────────────────────────────────


class CameraSourceConfig(BaseModel):
    """A single camera / video source entry."""

    model_config = {"extra": "allow"}

    id: int = 0
    name: str = "Main Floor Webcam"
    source: Union[int, str] = 0
    fps_target: int = Field(default=30, ge=1)
    resolution: Tuple[int, int] = (1280, 720)

    @field_validator("resolution")
    @classmethod
    def _resolution_positive(cls, v: Tuple[int, int]) -> Tuple[int, int]:
        if v[0] <= 0 or v[1] <= 0:
            raise ValueError("resolution width and height must be > 0")
        return v


class CameraSection(BaseModel):
    """``camera:`` – source list and reconnection settings."""

    model_config = {"extra": "allow"}

    sources: List[CameraSourceConfig] = Field(default_factory=lambda: [CameraSourceConfig()])
    reconnect_delay: int = Field(default=5, ge=1)
    buffer_size: int = Field(default=1, ge=1)


# ── Alerts ───────────────────────────────────────────────────


class EmailChannelConfig(BaseModel):
    """``alerts.channels.email``"""

    model_config = {"extra": "allow"}

    enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = Field(default=587, ge=1, le=65535)
    sender: str = "safety@yourcompany.com"
    recipients: List[str] = Field(default_factory=lambda: ["supervisor@yourcompany.com"])


class WebhookChannelConfig(BaseModel):
    """``alerts.channels.webhook``"""

    model_config = {"extra": "allow"}

    enabled: bool = False
    url: str = "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"
    method: Literal["POST", "GET", "PUT"] = "POST"


class BuzzerChannelConfig(BaseModel):
    """``alerts.channels.buzzer``"""

    model_config = {"extra": "allow"}

    enabled: bool = False
    gpio_pin: int = Field(default=17, ge=0)


class AlertChannelsConfig(BaseModel):
    """``alerts.channels``"""

    model_config = {"extra": "allow"}

    console: bool = True
    log_file: bool = True
    email: EmailChannelConfig = Field(default_factory=EmailChannelConfig)
    webhook: WebhookChannelConfig = Field(default_factory=WebhookChannelConfig)
    buzzer: BuzzerChannelConfig = Field(default_factory=BuzzerChannelConfig)


class AlertsSection(BaseModel):
    """``alerts:`` – cooldowns and notification channels."""

    model_config = {"extra": "allow"}

    cooldown_seconds: int = Field(default=5, ge=0)
    channels: AlertChannelsConfig = Field(default_factory=AlertChannelsConfig)


# ── Logging ──────────────────────────────────────────────────


class LoggingSection(BaseModel):
    """``logging:`` – log file paths and rotation settings."""

    model_config = {"extra": "allow"}

    violation_log: str = "logs/violations.log"
    system_log: str = "logs/system.log"
    metrics_log: str = "logs/metrics.log"
    max_bytes: int = Field(default=10_485_760, ge=1024)
    backup_count: int = Field(default=5, ge=0)
    format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


# ── Dashboard ────────────────────────────────────────────────


class VideoWriterConfig(BaseModel):
    """``dashboard.video_writer``"""

    model_config = {"extra": "allow"}

    enabled: bool = False
    output_dir: str = "exports/recordings/"
    codec: str = "mp4v"
    fps: int = Field(default=20, ge=1)


class DashboardSection(BaseModel):
    """``dashboard:`` – Streamlit host, ports, export paths."""

    model_config = {"extra": "allow"}

    host: str = "0.0.0.0"
    port: int = Field(default=8501, ge=1, le=65535)
    update_interval_ms: int = Field(default=50, ge=10)
    max_alerts_display: int = Field(default=30, ge=1)
    export_dir: str = "exports/"
    snapshot_dir: str = "exports/snapshots/"
    video_writer: VideoWriterConfig = Field(default_factory=VideoWriterConfig)


# ── Drawing / Visualization ──────────────────────────────────

# BGR colour triple
BGRColor = Tuple[int, int, int]


class DrawingColorsConfig(BaseModel):
    """``drawing.colors`` – BGR colour map for overlays."""

    model_config = {"extra": "allow"}

    compliant: BGRColor = (32, 211, 160)
    partial: BGRColor = (36, 191, 251)
    violation: BGRColor = (36, 100, 250)
    helmet: BGRColor = (32, 211, 160)
    no_helmet: BGRColor = (36, 100, 250)
    vest: BGRColor = (32, 211, 160)
    no_vest: BGRColor = (36, 100, 250)
    person: BGRColor = (200, 200, 200)
    zone_safe: BGRColor = (32, 211, 160)
    zone_warn: BGRColor = (0, 165, 255)

    @field_validator("*", mode="before")
    @classmethod
    def _coerce_list_to_tuple(cls, v: Any) -> Any:
        """YAML lists arrive as Python lists; coerce to tuples."""
        if isinstance(v, list):
            return tuple(v)
        return v


class DrawingSection(BaseModel):
    """``drawing:`` – annotation style, toggles, colours."""

    model_config = {"extra": "allow"}

    bbox_thickness: int = Field(default=2, ge=1)
    font_scale: float = Field(default=0.55, gt=0.0)
    font_thickness: int = Field(default=1, ge=1)
    show_confidence: bool = True
    show_track_id: bool = True
    show_gear_tags: bool = True
    show_zone_overlay: bool = True
    show_fps: bool = True
    trail_length: int = Field(default=30, ge=0)
    colors: DrawingColorsConfig = Field(default_factory=DrawingColorsConfig)


# ─────────────────────────────────────────────────────────────
#  Root config
# ─────────────────────────────────────────────────────────────


class AppConfig(BaseModel):
    """
    Root configuration object that mirrors ``configs/config.yaml``.

    Every section is optional and falls back to sensible defaults so the
    application can boot even with a minimal (or empty) YAML file.
    """

    model_config = {"extra": "allow"}

    app: AppSection = Field(default_factory=AppSection)
    model: ModelSection = Field(default_factory=ModelSection)
    tracker: TrackerSection = Field(default_factory=TrackerSection)
    safety: SafetySection = Field(default_factory=SafetySection)
    camera: CameraSection = Field(default_factory=CameraSection)
    alerts: AlertsSection = Field(default_factory=AlertsSection)
    logging: LoggingSection = Field(default_factory=LoggingSection)
    dashboard: DashboardSection = Field(default_factory=DashboardSection)
    drawing: DrawingSection = Field(default_factory=DrawingSection)

    # ── convenience helpers ──────────────────────────────────

    def resolve_device(self) -> str:
        """Resolve ``model.device = 'auto'`` to the best available backend."""
        device = self.model.device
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
        """Return required PPE for *zone_name*, falling back to the global list."""
        if zone_name and zone_name in self.safety.zones:
            return self.safety.zones[zone_name].required
        return self.safety.required_ppe


# ─────────────────────────────────────────────────────────────
#  Loader helpers
# ─────────────────────────────────────────────────────────────

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"


def _cast_env_value(value: str) -> Any:
    """Attempt to cast an environment-variable string to a Python literal."""
    low = value.lower()
    if low in ("true", "yes", "1"):
        return True
    if low in ("false", "no", "0"):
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


def _apply_env_overrides(data: dict[str, Any]) -> None:
    """
    Override any config key via environment variables.

    Convention::

        SAFETY_<SECTION>__<KEY>=value

    Example::

        SAFETY_MODEL__DEVICE=cuda  →  data["model"]["device"] = "cuda"

    Nested keys are separated by double underscores (``__``).
    """
    prefix = "SAFETY_"
    for key, value in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix) :].lower().split("__")
        target = data
        try:
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = _cast_env_value(value)
        except Exception:
            # Silently skip malformed overrides; the validator will catch
            # truly invalid values downstream.
            pass


def load_config(path: str | Path | None = None) -> AppConfig:
    """
    Load a YAML configuration file, apply ``SAFETY_*`` environment-variable
    overrides, validate with Pydantic, and return a fully-typed
    :class:`AppConfig`.

    Parameters
    ----------
    path:
        Path to the YAML config file.  Defaults to
        ``<project_root>/configs/config.yaml``.

    Returns
    -------
    AppConfig
        Validated, immutable configuration object.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist on disk.
    pydantic.ValidationError
        If the YAML content fails schema validation.
    """
    config_path = Path(path) if path is not None else _DEFAULT_CONFIG_PATH

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    _apply_env_overrides(raw)

    return AppConfig.model_validate(raw)
