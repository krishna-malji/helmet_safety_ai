# 🏗️ SafeGuard AI — Architecture Document

> **Version:** 3.0.0  
> **Last Updated:** 2025  
> **Status:** Active Development  
> **Classification:** Internal — Engineering Reference

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [System Architecture Overview](#2-system-architecture-overview)
3. [Module Deep Dive](#3-module-deep-dive)
4. [Data Flow Pipeline](#4-data-flow-pipeline)
5. [Design Patterns & Principles](#5-design-patterns--principles)
6. [Current Strengths](#6-current-strengths)
7. [Technical Debt & Gaps](#7-technical-debt--gaps)
8. [Industry-Level Roadmap](#8-industry-level-roadmap)
9. [Performance Optimization Plan](#9-performance-optimization-plan)
10. [Security & Compliance](#10-security--compliance)
11. [Scalability Blueprint](#11-scalability-blueprint)
12. [Testing Strategy](#12-testing-strategy)
13. [CI/CD & DevOps Plan](#13-cicd--devops-plan)
14. [API & Integration Layer](#14-api--integration-layer)
15. [Monitoring & Observability](#15-monitoring--observability)
16. [Deployment Architecture](#16-deployment-architecture)
17. [Cost Analysis & ROI](#17-cost-analysis--roi)
18. [Implementation Phases](#18-implementation-phases)

---

## 1. Executive Summary

SafeGuard AI is a real-time industrial PPE (Personal Protective Equipment) compliance monitoring system built on top of YOLOv12 object detection, DeepSORT multi-object tracking, and a Streamlit-based live dashboard. The system ingests live CCTV/webcam feeds, detects workers and their PPE status (helmets, safety vests, gloves, boots, face shields, ear protection), tracks individuals across frames, evaluates compliance against configurable zone-based rules, and dispatches multi-channel alerts (console, email, Slack, GPIO buzzer) when violations are detected.

### Core Capabilities

| Capability | Implementation | Status |
|---|---|---|
| Object Detection | YOLOv12 (Ultralytics API) | ✅ Complete |
| Multi-Object Tracking | DeepSORT with MobileNetV2 Re-ID | ✅ Complete |
| PPE Compliance Rules | Zone-based configurable engine | ✅ Complete |
| Multi-Camera Support | Thread-safe CameraManager | ✅ Complete |
| Live Dashboard | Streamlit with real-time video | ✅ Complete |
| Alert System | Console, Email, Webhook, Buzzer | ✅ Complete |
| Vision AI (Gemini) | Async hazard scanning with TTS | ✅ Complete |
| Shift Reports | CSV, HTML, JSON export | ✅ Complete |
| Zone Management | Polygon-based interactive editor | ✅ Complete |
| Benchmarking | Multi-resolution pipeline profiler | ✅ Complete |

### Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Detection | YOLOv12 + PyTorch 2.2+ | Real-time object detection |
| Tracking | deep-sort-realtime + MobileNetV2 | Persistent identity tracking |
| Vision | OpenCV 4.9 | Frame capture, preprocessing, annotation |
| AI Fallback | Google Gemini 2.0 Flash | Async hazard verification |
| Dashboard | Streamlit + Plotly | Real-time monitoring UI |
| Config | PyYAML + env overrides | Centralized configuration |
| Alerts | SMTP + Webhooks + GPIO | Multi-channel notifications |
| Audio | pyttsx3 | Text-to-speech danger warnings |
| Logging | Python logging + RotatingFileHandler | Structured rotating logs |

---

## 2. System Architecture Overview

### High-Level Component Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SafeGuard AI System                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌───────────────┐    ┌──────────────────┐     │
│  │  Video Input  │───▶│  Frame Proc.  │───▶│   YOLOv12        │     │
│  │              │    │               │    │   Detector       │     │
│  │ • Webcam     │    │ • Resize      │    │                  │     │
│  │ • RTSP       │    │ • CLAHE       │    │ • Person det.    │     │
│  │ • Video File │    │ • Blur check  │    │ • PPE det.       │     │
│  │ • Multi-cam  │    │ • Static skip │    │ • Hazard det.    │     │
│  └──────────────┘    └───────────────┘    └────────┬─────────┘     │
│                                                     │               │
│                                                     ▼               │
│  ┌──────────────┐    ┌───────────────┐    ┌──────────────────┐     │
│  │  Exports     │◀───│  Compliance   │◀───│   DeepSORT       │     │
│  │              │    │  Engine       │    │   Tracker        │     │
│  │ • CSV        │    │               │    │                  │     │
│  │ • HTML       │    │ • PPE rules   │    │ • Person IDs     │     │
│  │ • JSON       │    │ • Grace period│    │ • PPE assoc.     │     │
│  │ • Snapshots  │    │ • Zone rules  │    │ • Trail history  │     │
│  └──────────────┘    └───────┬───────┘    └──────────────────┘     │
│                               │                                     │
│                               ▼                                     │
│  ┌──────────────┐    ┌───────────────┐    ┌──────────────────┐     │
│  │  Dashboard   │◀───│  Alert        │    │  Vision Tracker  │     │
│  │  (Streamlit) │    │  Manager      │    │  (Gemini AI)     │     │
│  │              │    │               │    │                  │     │
│  │ • Live video │    │ • Console     │    │ • Async scan     │     │
│  │ • KPIs       │    │ • Email       │    │ • TTS warnings   │     │
│  │ • Alerts     │    │ • Webhook     │    │ • Model fallback │     │
│  │ • Controls   │    │ • Buzzer      │    │ • Incident log   │     │
│  └──────────────┘    └───────────────┘    └──────────────────┘     │
│                                                                     │
├─────────────────────────────────────────────────────────────────────┤
│  Infrastructure: Config (YAML) │ Logging (Rotating) │ Metrics      │
│                  Zone Manager  │ Geometry Utils      │ State Mgmt   │
└─────────────────────────────────────────────────────────────────────┘
```

### Directory Structure & Responsibilities

```
helmet_safety_ai/
├── main.py                          # Entry point — CLI args, pipeline orchestrator
├── configs/
│   └── config.yaml                  # Central YAML config (model, tracker, safety, alerts)
├── detection/
│   ├── __init__.py                  # Public exports: ClassID, Detection, Detector
│   ├── classes.py                   # Class IDs, semantic groups, Detection dataclass
│   └── detector.py                  # YOLOv12 inference wrapper, GPU management
├── tracking/
│   ├── __init__.py                  # Public exports: Tracker, TrackedWorker, PPEState
│   └── tracker.py                   # DeepSORT wrapper, PPE association, worker state
├── safety/
│   ├── __init__.py                  # Public exports: ComplianceChecker, ZoneManager
│   ├── compliance_checker.py        # PPE rules engine, grace period, alert firing
│   ├── zone_manager.py              # Polygon zones, interactive editor, heatmap
│   └── vision_tracker.py            # Gemini AI async hazard scanner + TTS
├── alerts/
│   ├── __init__.py                  # Public exports: AlertManager
│   └── alert_manager.py             # Console, email, webhook, buzzer dispatcher
├── video/
│   ├── __init__.py                  # Public exports: Camera, CameraManager, FrameProcessor
│   ├── camera.py                    # Thread-safe capture, reconnect, multi-camera
│   └── frame_processor.py           # Blur/static detection, CLAHE, letterbox resize
├── dashboard/
│   ├── __init__.py
│   ├── app.py                       # Streamlit UI — live video, KPIs, alerts
│   └── processor.py                 # SafeGuardEngine singleton for Streamlit
├── utils/
│   ├── __init__.py                  # Public exports: Config, MetricsTracker, geometry
│   ├── config.py                    # Singleton YAML loader with env overrides
│   ├── drawing.py                   # OpenCV HUD, bounding boxes, PPE indicators
│   ├── geometry.py                  # IoU, IoA, point-in-polygon, bbox expansion
│   ├── logger.py                    # Rotating file handlers, violation logger
│   ├── metrics.py                   # Rolling FPS, latency histograms, CSV export
│   └── state.py                     # DashboardState singleton (shared memory)
├── exports/
│   ├── __init__.py                  # Public exports: ReportGenerator
│   ├── report_generator.py          # CSV, HTML, JSON shift reports
│   ├── recordings/                  # Annotated video output
│   ├── reports/                     # Generated shift reports
│   └── snapshots/                   # Auto-saved violation frames
├── scripts/
│   ├── benchmark.py                 # Multi-resolution pipeline profiler
│   ├── download_weights.py          # One-command model weight downloader
│   └── draw_zones.py                # Interactive polygon zone editor
├── tests/
│   ├── conftest.py                  # Shared fixtures, singleton reset
│   ├── test_compliance.py           # Detection, IoU, TrackedWorker, ComplianceChecker
│   ├── test_frame_processor.py      # Preprocessing pipeline tests
│   ├── test_metrics.py              # MetricsTracker tests
│   └── test_zone_manager.py         # Zone polygon, spatial assignment, persistence
├── models/                          # Model weights (.pt files)
├── logs/                            # Rotating log files
└── requirements.txt                 # Python dependencies
```

---

## 3. Module Deep Dive

### 3.1 Detection Module (`detection/`)

**Purpose:** Wraps YOLOv12 inference and defines the canonical class taxonomy.

#### `classes.py` — Class Taxonomy

Defines 16 detection classes organized into semantic groups:

| Group | Classes | Purpose |
|---|---|---|
| **Person** | `PERSON` (0) | Tracking target |
| **PPE Present** | `HELMET` (1), `SAFETY_VEST` (3), `GLOVES` (8), `SAFETY_BOOTS` (10), `FACE_SHIELD` (12), `EAR_PROTECTION` (13) | Positive PPE detection |
| **PPE Absent** | `NO_HELMET` (2), `NO_SAFETY_VEST` (4), `NO_GLOVES` (9), `NO_SAFETY_BOOTS` (11) | Negative PPE detection |
| **Hazards** | `PHONE` (5), `FIRE` (6), `SHARP_OBJECT` (7), `FORKLIFT` (14), `RESTRICTED_AREA` (15) | Environmental hazards |

Key data structures:
- `Detection` dataclass — bbox, confidence, class_id with computed properties (center, area, IoU)
- `PPE_PAIRS` — bidirectional mapping between present/absent class pairs
- `CONFIG_KEY_TO_CLASS` — maps config YAML keys to ClassID enums

#### `detector.py` — YOLOv12 Inference

- **Singleton model loading** with warm-up passes to avoid cold-start latency
- **Auto device selection** (CUDA → MPS → CPU) with half-precision on GPU
- **Result parsing** clips bounding boxes to frame boundaries, filters degenerate boxes
- **Returns** `DetectionResult` NamedTuple: persons, ppe, hazards, raw_all, inference_ms
- **GPU memory management** via explicit `release()` method

### 3.2 Tracking Module (`tracking/`)

**Purpose:** Maintains persistent worker identities across frames and associates PPE detections to tracked individuals.

#### Core Data Model

```
TrackedWorker
├── track_id: int (DeepSORT assigned)
├── bbox: [x1, y1, x2, y2]
├── confidence: float
├── ppe: dict[str, PPEState]
│   ├── helmet → PPEState(present, confidence, frames_missing, frames_present)
│   ├── safety_vest → PPEState(...)
│   ├── gloves → PPEState(...)
│   ├── safety_boots → PPEState(...)
│   ├── face_shield → PPEState(...)
│   └── ear_protection → PPEState(...)
├── trail: deque[tuple] (last 30 center points)
├── zone: str
├── first_seen / last_seen: float
└── computed: center, is_compliant, missing_ppe, overall_confidence
```

#### PPE Association Strategy

1. For each PPE detection, find the worker whose expanded bbox (expanded upward 30% for helmets) has the highest IoA overlap
2. IoA must exceed `helmet_head_iou_threshold` (default 0.30)
3. Map detected class to config PPE key via `PPE_PAIRS_REVERSE` and `CLASS_TO_CONFIG_KEY`
4. Update `PPEState` — present items reset `frames_missing`, absent items increment it
5. PPE is only marked "missing" after `missing_frames_threshold` consecutive absent frames (temporal smoothing)

### 3.3 Safety Module (`safety/`)

#### `compliance_checker.py` — Rules Engine

Stateful evaluator with per-worker violation tracking:

- **Zone-based rules**: Different zones can require different PPE sets
- **Grace period**: Violations only fire after `grace_period_seconds` of continuous non-compliance (real-time based, not frame-count based)
- **Alert cooldown**: Same worker won't trigger repeated alerts within `cooldown_seconds`
- **Hazard detection**: Immediate alerts for fire, phone use, sharp objects
- **Alert history**: Bounded ring buffer (`max_alerts_display`) for dashboard consumption
- **Compliance summary**: Per-frame stats (total, compliant, warning, violation, rate)

#### `zone_manager.py` — Spatial Zones

- Polygon-based zone definitions loaded from config or JSON file
- Ray-casting point-in-polygon test for worker assignment
- Interactive mouse-based zone editor with OpenCV GUI
- Per-zone compliance statistics and violation heatmap generation
- JSON import/export for zone persistence

#### `vision_tracker.py` — Gemini AI Fallback

Asynchronous secondary verification layer:

- Runs every 5 seconds alongside the main YOLO pipeline
- Sends compressed frame to Google Gemini 2.0 Flash for hazard analysis
- Model fallback chain: `2.0-flash` → `2.0-flash-lite` → `2.5-flash` → `2.5-pro`
- Rate limit handling with 429 detection and automatic model rotation
- TTS audio warnings via pyttsx3 with repeat-alert worker thread
- Danger state requires `SAFE_THRESHOLD` (3) consecutive safe readings to clear
- Persists status to `exports/status.json` for external consumption

### 3.4 Video Module (`video/`)

#### `camera.py` — Multi-Camera Manager

- **Camera class**: Thread-safe OpenCV VideoCapture with background reader thread
  - Always-fresh frame (no pipeline stalls)
  - Automatic reconnect with exponential backoff (up to 60s)
  - Platform-specific handling (DSHOW backend on Windows)
  - Optional VideoWriter for recording annotated output
- **CameraManager**: Constructs and manages multiple Camera instances from config
  - `read_all()` returns latest frame from each camera
  - Status reporting (connected, FPS, frame count)

#### `frame_processor.py` — Preprocessing Pipeline

- Blur detection via Laplacian variance (skip blurry frames)
- Static frame detection via pixel differencing (skip duplicate frames)
- Letterbox resize preserving aspect ratio
- CLAHE night-mode enhancement on LAB color space
- Auto gamma correction for brightness normalization
- JPEG encode/decode helpers for dashboard streaming

### 3.5 Alerts Module (`alerts/`)

**Non-blocking multi-channel alert dispatcher:**

| Channel | Implementation | Config Key |
|---|---|---|
| Console | Formatted print with severity icons | `channels.console` |
| Log File | Dedicated violation logger | `channels.log_file` |
| Email | SMTP with TLS, HTML body | `channels.email` |
| Webhook | JSON POST (Slack-compatible) | `channels.webhook` |
| Buzzer | Raspberry Pi GPIO pulse | `channels.buzzer` |

Each alert is dispatched in a background thread. Channel failures are independent — one failing doesn't block others.

### 3.6 Dashboard Module (`dashboard/`)

#### `app.py` — Streamlit UI

- Custom dark-theme CSS with Inter + JetBrains Mono fonts
- Three input modes: Live Camera, Upload Video, Upload Image
- Real-time KPI row: Workers, Compliance Rate, Compliant, Warnings, Violations, Inference Time
- Per-worker detail cards with PPE status indicators
- Alert log panel with bounded history
- Sidebar controls: camera selection, confidence threshold, frame skip, device info

#### `processor.py` — SafeGuardEngine Singleton

- Retains expensive model objects in Streamlit memory across reruns
- Separate code paths for tracking mode (video/live) vs. image mode
- Standalone `_associate_ppe_to_workers()` helper for image mode (avoids polluting tracker state)
- Integrates VisionTracker for live mode

### 3.7 Utils Module (`utils/`)

| File | Purpose | Key Features |
|---|---|---|
| `config.py` | Singleton YAML config | Dot-access, env overrides (`SAFETY_MODEL__DEVICE`), hot-reload |
| `geometry.py` | Geometric primitives | IoU, IoA, point-in-polygon, bbox expansion |
| `drawing.py` | OpenCV annotation | Rounded bboxes, PPE indicators, HUD overlay, violation pulses |
| `metrics.py` | Performance tracking | Rolling window stats, time-series, P95 latency, CSV export |
| `logger.py` | Log configuration | Rotating file handlers, dedicated violation/metrics loggers |
| `state.py` | Dashboard state | Thread-safe singleton shared between pipeline and UI |

### 3.8 Exports Module (`exports/`)

Generates shift-end compliance reports:

- **CSV**: Flat violation log (machine-readable, Excel-importable)
- **HTML**: Styled report with KPI cards, violation table, PPE breakdown, zone breakdown
- **JSON**: Structured data with summary stats, per-alert details, violation counts

### 3.9 Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `download_weights.py` | Downloads YOLOv12 weights (nano → xlarge) + DeepSORT Re-ID model |
| `draw_zones.py` | Interactive polygon zone editor with save/load |
| `benchmark.py` | Multi-resolution pipeline profiler with latency breakdown |

---

## 4. Data Flow Pipeline

### Frame Processing Pipeline (Per Frame)

```
┌─────────┐     ┌────────────┐     ┌───────────┐     ┌────────────┐
│ Camera   │────▶│ Preprocess │────▶│ YOLOv12   │────▶│ DeepSORT   │
│ .read()  │     │ (optional) │     │ .detect() │     │ .update()  │
└─────────┘     └────────────┘     └───────────┘     └─────┬──────┘
                                                           │
                      ┌────────────────────────────────────┘
                      │
                      ▼
┌─────────────┐     ┌──────────────┐     ┌───────────────┐
│ Zone        │────▶│ Compliance   │────▶│ Alert         │
│ Assignment  │     │ Evaluation   │     │ Dispatch      │
└─────────────┘     └──────┬───────┘     └───────────────┘
                           │
                           ▼
┌──────────────┐     ┌──────────────┐     ┌───────────────┐
│ Annotate     │────▶│ Display /    │     │ Metrics       │
│ Frame        │     │ Record       │     │ Recording     │
└──────────────┘     └──────────────┘     └───────────────┘
```

### Detailed Step-by-Step

1. **Camera Read** → `CameraManager.read_all()` returns latest frame from background thread
2. **Detection** → `Detector.detect(frame)` runs YOLOv12 inference → `DetectionResult`
3. **Person-PPE Association** → `_associate_person_ppe()` (main.py) or `Tracker.update()` (dashboard)
4. **Zone Assignment** → `ZoneManager.find_zone(cx, cy)` for each worker's center point
5. **Compliance Evaluation** → `ComplianceChecker.evaluate(workers)` → list of `ComplianceReport`
6. **Hazard Check** → `ComplianceChecker.check_hazards()` for immediate hazard alerts
7. **Alert Firing** → If violation confirmed past grace period and cooldown → `AlertManager.send()`
8. **Annotation** → `annotate_frame()` draws bboxes, PPE indicators, HUD overlay
9. **Zone Overlay** → `ZoneManager.draw_zones()` renders zone polygons
10. **Snapshot** → On violation alert: `save_snapshot()` to `exports/snapshots/`
11. **Display** → `cv2.imshow()` (CLI) or `st.image()` (dashboard)
12. **Metrics** → `MetricsTracker.record()` logs frame-level performance data
13. **Async Vision** → `VisionTracker.analyze_async()` sends frame to Gemini every 5s

### Data Flow: main.py vs. dashboard/processor.py

| Aspect | main.py (CLI mode) | dashboard/processor.py (Streamlit) |
|---|---|---|
| Tracking | Uses `SimpleWorker` dataclass (simplified) | Uses full `TrackedWorker` via DeepSORT |
| PPE Association | Manual `_associate_person_ppe()` | `Tracker._associate_ppe()` or standalone helper |
| Image Mode | Not supported | `_associate_ppe_to_workers()` standalone function |
| State Sharing | `DashboardState` singleton | `SafeGuardEngine` singleton |
| Camera | `CameraManager` (background threads) | Direct `cv2.VideoCapture` per session |

---

## 5. Design Patterns & Principles

### Patterns Used

| Pattern | Where | Purpose |
|---|---|---|
| **Singleton** | `Config`, `SafeGuardEngine`, `DashboardState` | Share expensive objects across modules |
| **Observer/Callback** | `ComplianceChecker → alert_callback` | Decouple violation detection from alert dispatch |
| **Strategy** | PPE association (IoA vs IoU), alert channels | Pluggable algorithms |
| **Template Method** | `ReportGenerator.generate_all()` → `to_csv/html/json` | Common workflow, varying output format |
| **Producer-Consumer** | Camera background thread → main loop `read()` | Non-blocking frame capture |
| **Builder** | `_build_deepsort()`, `_build_cameras()` | Encapsulate complex construction |
| **Ring Buffer** | `alert_history`, `MetricsTracker._history` | Bounded memory for time-series data |
| **Facade** | `SafeGuardEngine.process_frame()` | Single entry point for full pipeline |

### SOLID Principles Adherence

| Principle | Assessment |
|---|---|
| **Single Responsibility** | ✅ Good — each module handles one concern (detection, tracking, compliance, alerts) |
| **Open/Closed** | ⚠️ Partial — alert channels are extensible but compliance rules are hardcoded |
| **Liskov Substitution** | ⚠️ Partial — `SimpleWorker` (main.py) and `TrackedWorker` are not interchangeable |
| **Interface Segregation** | ⚠️ Partial — no formal interfaces/protocols defined |
| **Dependency Inversion** | ❌ Weak — modules import concrete classes, no DI container |

---

## 6. Current Strengths

### ✅ Architecture
- **Clean module separation** — detection, tracking, safety, alerts, video, dashboard, utils are well-isolated
- **Configurable via YAML** — all major parameters externalized with environment variable overrides
- **Multi-camera support** — thread-safe camera management with automatic reconnect
- **Dual execution modes** — CLI pipeline (`main.py`) and Streamlit dashboard with shared engine

### ✅ Detection & Tracking
- **16-class taxonomy** with positive/negative PPE pairing (helmet ↔ no_helmet)
- **Temporal smoothing** via `missing_frames_threshold` prevents false positives from single-frame noise
- **IoA-based PPE association** with upward bbox expansion for helmet detection
- **Grace period + cooldown** prevents alert fatigue

### ✅ Robustness
- **Automatic reconnect** with exponential backoff for RTSP streams
- **Frame quality gating** — skips blurry and static frames to save compute
- **Model fallback chain** for Gemini Vision (4 models deep)
- **Platform-specific handling** (Windows DSHOW camera backend)
- **GPU memory cleanup** on shutdown

### ✅ Observability
- **Rotating log files** with separate violation and metrics loggers
- **Real-time metrics** — FPS, P95 latency, compliance time-series, CSV export
- **Shift reports** in three formats with KPI summaries and violation breakdowns
- **Violation snapshots** auto-saved on alert

### ✅ Developer Experience
- **Good test coverage** for core logic (compliance, frame processing, metrics, zone management)
- **Shared fixtures** in conftest.py with singleton reset between tests
- **Benchmark tool** for profiling across different resolutions and devices
- **One-command model downloader** with progress bars

---

## 7. Technical Debt & Gaps

### 🔴 Critical Issues

#### 7.1 Duplicate Pipeline Logic
`main.py` uses a `SimpleWorker` dataclass and manual `_associate_person_ppe()` method with hardcoded class IDs (1, 2, 3, 4), while `dashboard/processor.py` uses the full `TrackedWorker` with proper IoA-based association. This duplication means:
- Bug fixes in one path don't propagate to the other
- `SimpleWorker` uses `type('obj', (object,), {...})()` to create ad-hoc objects — fragile and untestable
- PPE association logic in main.py checks if PPE center is inside person center (point-in-box) rather than IoA overlap

**Fix:** Refactor `main.py` to use `TrackedWorker` and the standalone `_associate_ppe_to_workers()` helper from `processor.py`, or extract a shared pipeline class.

#### 7.2 No Authentication on Dashboard
The Streamlit dashboard runs on `0.0.0.0:8501` with no authentication. In an industrial setting, this is a security risk — anyone on the network can view live camera feeds and modify detection settings.

#### 7.3 No Database Layer
All data is ephemeral — violation history, worker tracking, and metrics are lost when the process restarts. There is no persistent storage for:
- Historical violation records
- Worker identification/profiles
- Long-term compliance trends
- Audit trails

### 🟡 Moderate Issues

#### 7.4 DashboardState Thread Safety
`utils/state.py` uses a plain dataclass as shared state between pipeline and dashboard threads. There is no locking mechanism — `frame_bgr` (a numpy array) can be read while being written, causing tearing artifacts or crashes.

#### 7.5 No Model Versioning
Model weights are loaded from a static path (`models/yolov12x.pt`). There's no model registry, A/B testing support, or rollback capability.

#### 7.6 Hardcoded Email Credentials
SMTP credentials are stored in plain text in `config.yaml`. No secrets management.

#### 7.7 No Rate Limiting on Gemini API
The VisionTracker handles 429 errors reactively but has no proactive rate limiting or token budget tracking.

#### 7.8 Missing Integration Tests
Tests only cover unit-level logic. No integration tests for the full pipeline (camera → detection → tracking → compliance → alert).

### 🟢 Minor Issues

#### 7.9 Inconsistent Error Handling
Some modules use broad `except Exception` catches that swallow errors silently. Others let exceptions propagate.

#### 7.10 No Type Checking in CI
No `mypy` or `pyright` configuration. Type hints are used but not enforced.

#### 7.11 No API Layer
No REST/gRPC API for external integration. Everything goes through Streamlit or direct Python imports.

#### 7.12 Config Validation
`config.py` loads YAML without schema validation. Invalid config values cause runtime errors deep in the pipeline rather than at startup.

---

## 8. Industry-Level Roadmap

### Phase 1: Foundation Hardening (Weeks 1–3)

> **Goal:** Fix critical issues and establish production-grade infrastructure.

#### 8.1 Unified Pipeline Architecture

Extract a single `ProcessingPipeline` class that both `main.py` and `dashboard/processor.py` consume:

```python
# pipeline/core.py
class ProcessingPipeline:
    def __init__(self, config: Config):
        self.detector = Detector(config)
        self.tracker = Tracker(config)
        self.zone_mgr = ZoneManager(config)
        self.checker = ComplianceChecker(config)
        self.metrics = MetricsTracker()
    
    def process_frame(self, frame: np.ndarray, use_tracking: bool = True) -> PipelineResult:
        """Single entry point for all frame processing."""
        ...
```

#### 8.2 Database Integration

Add a persistence layer for historical data:

```
Recommended: PostgreSQL + TimescaleDB for time-series metrics
Alternative: SQLite for single-node deployments

Schema:
├── workers (id, first_seen, last_seen, total_violations)
├── violations (id, worker_id, zone, missing_ppe, timestamp, snapshot_path, camera_id)
├── shifts (id, start_time, end_time, compliance_rate, total_workers, total_violations)
├── metrics (timestamp, fps, inference_ms, worker_count, compliance_rate)  [hypertable]
└── camera_events (id, camera_id, event_type, timestamp)
```

#### 8.3 Config Schema Validation

Add Pydantic models for config validation at startup:

```python
class ModelConfig(BaseModel):
    weights: Path
    device: Literal["auto", "cpu", "cuda", "mps"]
    imgsz: int = Field(ge=32, le=1280)
    conf_threshold: float = Field(ge=0.1, le=0.99)
    iou_threshold: float = Field(ge=0.1, le=0.99)
    half_precision: bool = True
```

#### 8.4 Thread-Safe State Management

Replace plain `DashboardState` with a proper thread-safe implementation:

```python
import threading

class ThreadSafeDashboardState:
    def __init__(self):
        self._lock = threading.RLock()
        self._frame_bgr = None
        ...
    
    @property
    def frame_bgr(self):
        with self._lock:
            return self._frame_bgr.copy() if self._frame_bgr is not None else None
```

---

### Phase 2: Production Features (Weeks 4–8)

> **Goal:** Add features required for real industrial deployment.

#### 8.5 REST API Layer

Add a FastAPI service alongside (or replacing) Streamlit:

```
GET  /api/v1/status                    → System health & metrics
GET  /api/v1/cameras                   → Camera list & status
GET  /api/v1/cameras/{id}/stream       → MJPEG stream
GET  /api/v1/workers                   → Current tracked workers
GET  /api/v1/violations                → Violation history (paginated)
GET  /api/v1/violations/{id}/snapshot  → Violation snapshot image
GET  /api/v1/compliance/summary        → Compliance statistics
GET  /api/v1/reports/shift             → Generate shift report
POST /api/v1/zones                     → Create/update zone
POST /api/v1/config                    → Update runtime config
WS   /api/v1/ws/events                 → Real-time event stream
```

#### 8.6 Authentication & Authorization

- JWT-based authentication for API endpoints
- Role-based access control (RBAC): `admin`, `supervisor`, `viewer`
- API key authentication for webhook integrations
- Streamlit session-based auth with ldap/SSO support

#### 8.7 Worker Identity Management

Replace anonymous track IDs with persistent worker profiles:

- Face recognition or badge scanning for identification
- Worker database with violation history per individual
- Shift assignment tracking
- Privacy-compliant (configurable face blurring, data retention policies)

#### 8.8 Advanced Alerting

- **Escalation chains**: violation → supervisor → safety officer → plant manager
- **Alert deduplication**: group repeated violations for same worker/zone
- **Scheduled reports**: daily/weekly compliance summaries via email
- **SMS alerts** via Twilio (dependency already in requirements.txt)
- **PagerDuty / Opsgenie** integration for critical hazards

#### 8.9 Multi-Camera Orchestration

- Camera health monitoring with automatic failover
- Cross-camera worker re-identification
- Camera-specific zone configurations
- Pan-tilt-zoom (PTZ) camera control for zoom-on-violation

---

### Phase 3: Intelligence & Scale (Weeks 9–16)

> **Goal:** Add advanced AI features and horizontal scalability.

#### 8.10 Model Training Pipeline

Build an end-to-end MLOps pipeline:

```
Data Collection → Annotation → Training → Evaluation → Deployment
     │                │            │           │            │
  Auto-capture   CVAT/Label    YOLOv12     mAP/recall   Canary deploy
  of edge cases  Studio        fine-tune   per class    with rollback
```

- **Active learning**: Auto-capture low-confidence frames for human review
- **Model registry**: MLflow or Weights & Biases for versioning
- **A/B testing**: Run two models in parallel, compare metrics
- **Continuous training**: Nightly retraining on newly annotated data

#### 8.11 Edge Deployment

- **TensorRT optimization** for NVIDIA Jetson (10x inference speedup)
- **ONNX export** for cross-platform deployment
- **Quantization** (INT8) for edge devices with minimal accuracy loss
- **Model distillation**: Train a smaller student model from the xlarge teacher

#### 8.12 Horizontal Scaling

```
                    ┌─────────────┐
                    │  Load       │
                    │  Balancer   │
                    └──────┬──────┘
              ┌────────────┼────────────┐
              ▼            ▼            ▼
     ┌──────────────┐ ┌──────────┐ ┌──────────┐
     │ Inference    │ │ Inference│ │ Inference│
     │ Worker 1    │ │ Worker 2 │ │ Worker N │
     │ (GPU node)  │ │ (GPU)    │ │ (GPU)    │
     └──────┬──────┘ └────┬─────┘ └────┬─────┘
            └──────────────┼───────────┘
                           ▼
              ┌────────────────────────┐
              │  Message Queue         │
              │  (Redis / RabbitMQ)    │
              └────────────┬───────────┘
              ┌────────────┼────────────┐
              ▼            ▼            ▼
     ┌──────────────┐ ┌──────────┐ ┌──────────┐
     │ Compliance   │ │ Alert    │ │ Report   │
     │ Service      │ │ Service  │ │ Service  │
     └──────────────┘ └──────────┘ └──────────┘
```

- **Camera ingestion service**: Decoupled from inference (stream frames via Redis)
- **Inference workers**: Horizontally scalable GPU pods processing frame queues
- **Event bus**: Pub/sub for violations, alerts, and metrics
- **Microservice decomposition**: Separate compliance, alerting, and reporting services

#### 8.13 Analytics & Business Intelligence

- **Compliance dashboards**: Grafana dashboards with PostgreSQL/TimescaleDB
- **Trend analysis**: Weekly/monthly compliance trends by zone, shift, team
- **Predictive analytics**: Predict high-risk periods based on historical data
- **Anomaly detection**: Flag unusual patterns (e.g., sudden compliance drop)
- **Executive reports**: Auto-generated PDF reports with charts and recommendations

---

## 9. Performance Optimization Plan

### Current Bottlenecks

| Stage | Typical Latency | Bottleneck |
|---|---|---|
| Camera Read | ~1ms | Non-blocking (background thread) |
| YOLOv12 Inference | 15–80ms | **Primary bottleneck** — GPU-dependent |
| DeepSORT Update | 3–10ms | Re-ID embedding computation |
| Compliance Check | <1ms | Negligible |
| Frame Annotation | 1–3ms | OpenCV drawing operations |
| Dashboard Render | 5–20ms | JPEG encoding + Streamlit rerun |

### Optimization Strategies

#### 9.1 Inference Optimization

| Technique | Expected Speedup | Complexity |
|---|---|---|
| TensorRT conversion | 2–5× | Medium |
| INT8 quantization | 1.5–2× | Low |
| Half-precision (FP16) | 1.3–1.5× (already enabled) | ✅ Done |
| Smaller model (n/s vs. x) | 2–4× | Config change |
| Frame skip (process every Nth) | N× | ✅ Done (dashboard) |
| Resolution reduction (640→320) | 2–3× | ✅ Done (imgsz=320) |
| Batch inference (multi-camera) | 1.3–1.5× | Medium |

#### 9.2 Tracking Optimization

- Replace MobileNetV2 Re-ID with OSNet-x0.25 (faster, better accuracy)
- Implement a lightweight IOU-only tracker for high-FPS scenarios
- Track only every 3rd frame; interpolate positions between

#### 9.3 Pipeline Optimization

- **Async pipeline**: Detection and tracking run in parallel using producer-consumer queues
- **Frame buffer pool**: Pre-allocate numpy arrays to reduce GC pressure
- **GPU-accelerated preprocessing**: Use NVIDIA DALI for decode + resize on GPU
- **Zero-copy frame sharing**: Use shared memory between camera thread and inference

#### 9.4 Dashboard Optimization

- Replace Streamlit with a WebSocket-based React dashboard for lower latency
- Server-side JPEG encoding with turbojpeg (3–5× faster than OpenCV)
- Implement adaptive quality: reduce JPEG quality when FPS drops
- Use WebRTC for sub-100ms live video streaming

### Target Performance Profile

| Metric | Current | Target (GPU) | Target (Edge) |
|---|---|---|---|
| Inference FPS | 20–30 | 50–60 | 25–30 |
| End-to-end latency | 40–80ms | 15–25ms | 30–50ms |
| Multi-camera | 1–2 streams | 8–16 streams | 2–4 streams |
| GPU memory | 2–4 GB | 1–2 GB | 0.5–1 GB |
| CPU usage | 60–80% | 30–40% | 50–70% |

---

## 10. Security & Compliance

### 10.1 Data Security

| Area | Current State | Target State |
|---|---|---|
| Video feeds | Unencrypted | TLS for RTSP, encrypted storage |
| Config secrets | Plain text YAML | Vault/env-based secrets management |
| API access | None (no API) | JWT + API keys + RBAC |
| Dashboard | No auth | SSO / LDAP integration |
| Data at rest | Unencrypted | AES-256 encryption for snapshots |
| Audit trail | Violation log only | Full audit log with user actions |

### 10.2 Privacy Compliance (GDPR / CCPA)

- **Face blurring**: Optional face anonymization in recorded footage
- **Data retention**: Configurable auto-deletion of snapshots and recordings
- **Consent management**: Worker opt-in/opt-out for facial tracking
- **Right to erasure**: API endpoint to delete all data for a specific worker
- **Data minimization**: Only store PPE compliance data, not raw video long-term
- **Access logging**: Track who viewed what footage and when

### 10.3 Industrial Safety Standards

| Standard | Relevance | Implementation |
|---|---|---|
| ISO 45001 | Occupational H&S | Compliance reporting aligned with ISO requirements |
| OSHA 1926 | Construction safety | PPE requirements mapped to OSHA categories |
| EN 166 | Eye protection | Face shield detection class |
| EN 397 | Industrial helmets | Helmet detection with confidence thresholds |
| IEC 62443 | Industrial cybersecurity | Network segmentation, encrypted communications |

---

## 11. Scalability Blueprint

### 11.1 Single-Site Deployment (Current)

```
[Camera 1] ──┐
[Camera 2] ──┼──▶ [Single Server] ──▶ [Dashboard]
[Camera N] ──┘      GPU + CPU          Streamlit
```

- Suitable for: 1–4 cameras, single building
- Hardware: 1× GPU workstation (RTX 3060+)
- Limitations: Single point of failure, no redundancy

### 11.2 Multi-Site Deployment (Target)

```
Site A                          Site B
├── Edge Device (Jetson)        ├── Edge Device (Jetson)
│   ├── Cameras 1-4             │   ├── Cameras 1-4
│   ├── Local inference         │   ├── Local inference
│   └── Local alerts            │   └── Local alerts
│                               │
└───────────── VPN ─────────────┘
                │
         ┌──────┴──────┐
         │  Cloud Hub   │
         │             │
         │  • Aggregation
         │  • Analytics │
         │  • Reporting │
         │  • Dashboard │
         │  • Model Mgmt│
         └─────────────┘
```

### 11.3 Kubernetes Deployment (Enterprise)

```yaml
# Proposed k8s architecture
namespace: safeguard-ai

deployments:
  - camera-ingestion:     # Reads RTSP, pushes frames to Redis
      replicas: 1 per camera group
      resources: 1 CPU, 1GB RAM
  
  - inference-worker:     # GPU pods running YOLOv12
      replicas: auto-scaled (1 per 4 cameras)
      resources: 1 GPU, 4 CPU, 8GB RAM
      gpu: nvidia.com/gpu: 1
  
  - compliance-engine:    # Stateless compliance evaluation
      replicas: 2
      resources: 1 CPU, 512MB RAM
  
  - alert-service:        # Alert dispatch + deduplication
      replicas: 2
      resources: 1 CPU, 512MB RAM
  
  - api-gateway:          # FastAPI + WebSocket
      replicas: 2
      resources: 1 CPU, 1GB RAM
  
  - dashboard:            # React/Streamlit frontend
      replicas: 2
      resources: 1 CPU, 512MB RAM

statefulsets:
  - postgresql:           # Violations, workers, audit logs
  - redis:                # Frame queue, pub/sub, caching
  - minio:                # Snapshot/recording object storage

cronjobs:
  - report-generator:     # Daily shift reports
  - data-cleanup:         # Retention policy enforcement
  - model-sync:           # Pull latest model from registry
```

---

## 12. Testing Strategy

### Current Test Coverage

| Module | Tests | Coverage |
|---|---|---|
| `detection/classes.py` | ✅ Detection, IoU, class helpers | Good |
| `tracking/tracker.py` | ✅ TrackedWorker, PPEState | Partial |
| `safety/compliance_checker.py` | ✅ Compliance evaluation, summary | Good |
| `safety/zone_manager.py` | ✅ Zone spatial, persistence, stats | Good |
| `video/frame_processor.py` | ✅ Preprocessing, blur, static | Good |
| `utils/metrics.py` | ✅ MetricsTracker, CSV export | Good |
| `video/camera.py` | ❌ No tests | Gap |
| `alerts/alert_manager.py` | ❌ No tests | Gap |
| `dashboard/processor.py` | ❌ No tests | Gap |
| `utils/config.py` | ❌ No tests | Gap |
| `utils/drawing.py` | ❌ No tests | Gap |
| `main.py` pipeline | ❌ No integration tests | Gap |

### Target Test Pyramid

```
            ╱╲
           ╱  ╲        E2E Tests (5%)
          ╱ E2E╲       Full pipeline with real camera/video
         ╱──────╲
        ╱        ╲     Integration Tests (20%)
       ╱ Integr.  ╲    Multi-module workflows
      ╱────────────╲
     ╱              ╲   Unit Tests (75%)
    ╱    Unit Tests  ╲  Individual functions & classes
   ╱──────────────────╲
```

### Recommended Test Additions

#### Unit Tests (Priority: High)
```
tests/
├── test_config.py              # Config loading, env overrides, validation
├── test_alert_manager.py       # Channel dispatch (mocked SMTP, webhook)
├── test_drawing.py             # Annotation rendering (output shape, no crash)
├── test_geometry.py            # IoA, expand_bbox_up, edge cases
├── test_detection_classes.py   # PPE pairing, semantic groupings
└── test_report_generator.py    # CSV/HTML/JSON output validation
```

#### Integration Tests (Priority: Medium)
```
tests/integration/
├── test_pipeline_video.py      # Full pipeline on a short test video
├── test_pipeline_image.py      # Single-image processing end-to-end
├── test_camera_reconnect.py    # Camera disconnect/reconnect simulation
└── test_alert_flow.py          # Violation → compliance → alert → log
```

#### Performance Tests (Priority: Medium)
```
tests/performance/
├── test_inference_latency.py   # Inference time within SLA
├── test_memory_usage.py        # No memory leaks over 1000 frames
└── test_throughput.py          # FPS meets target at given resolution
```

---

## 13. CI/CD & DevOps Plan

### Proposed CI Pipeline

```yaml
# .github/workflows/ci.yml
name: SafeGuard AI CI

on: [push, pull_request]

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install ruff mypy
      - run: ruff check .                    # Linting
      - run: mypy --strict detection/ safety/ utils/  # Type checking

  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -r requirements.txt
      - run: pytest tests/ -v --cov=. --cov-report=xml
      - uses: codecov/codecov-action@v4       # Coverage reporting

  security:
    runs-on: ubuntu-latest
    steps:
      - run: pip install bandit safety
      - run: bandit -r . -x tests/           # Security linting
      - run: safety check -r requirements.txt # Dependency vulnerabilities

  build:
    needs: [lint, test, security]
    runs-on: ubuntu-latest
    steps:
      - run: docker build -t safeguard-ai:${{ github.sha }} .
      - run: docker push registry/safeguard-ai:${{ github.sha }}
```

### Proposed Dockerfile

```dockerfile
# Multi-stage build for minimal image size
FROM nvidia/cuda:12.1-runtime-ubuntu22.04 AS base

RUN apt-get update && apt-get install -y \
    python3.11 python3-pip libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Health check
HEALTHCHECK --interval=30s --timeout=10s \
  CMD python -c "from utils.config import Config; Config.get()" || exit 1

ENTRYPOINT ["python", "main.py"]
CMD ["--headless", "--dashboard"]
```

### Environment Strategy

| Environment | Purpose | GPU | Cameras |
|---|---|---|---|
| `dev` | Local development | Optional | Webcam / test video |
| `staging` | Pre-production testing | Yes | Simulated RTSP feeds |
| `production` | Live deployment | Yes | Real CCTV cameras |
| `edge` | On-premises edge device | Jetson | Direct camera connections |

---

## 14. API & Integration Layer

### Proposed FastAPI Service Architecture

```python
# api/main.py (proposed)
from fastapi import FastAPI, WebSocket, Depends
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="SafeGuard AI API",
    version="3.0.0",
    description="Industrial PPE Compliance Monitoring API",
)

# Endpoints
@app.get("/api/v1/health")
@app.get("/api/v1/cameras")
@app.get("/api/v1/cameras/{camera_id}/snapshot")
@app.get("/api/v1/workers")
@app.get("/api/v1/violations")
@app.get("/api/v1/compliance/summary")
@app.post("/api/v1/zones")
@app.websocket("/api/v1/ws/events")
```

### External Integration Points

| System | Protocol | Purpose |
|---|---|---|
| SCADA/PLC | Modbus TCP | Trigger machine shutdown on critical hazard |
| ERP (SAP) | REST API | Sync worker profiles and shift schedules |
| Access Control | RFID/NFC | Worker identification at zone entry |
| BMS (Building) | BACnet | Environmental sensor correlation |
| Incident Mgmt | REST (ServiceNow) | Auto-create incident tickets |
| BI Platform | JDBC/ODBC | Power BI / Tableau dashboards |
| Cloud Storage | S3 / Azure Blob | Archive recordings and snapshots |

---

## 15. Monitoring & Observability

### Proposed Observability Stack

```
┌───────────────────────────────────────────────┐
│                 Grafana                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │ System   │  │ Pipeline │  │ Business │    │
│  │ Metrics  │  │ Metrics  │  │ Metrics  │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘    │
│       │             │             │           │
└───────┼─────────────┼─────────────┼───────────┘
        │             │             │
   Prometheus    TimescaleDB    PostgreSQL
        │             │             │
   node_exporter  MetricsTracker  ComplianceDB
   gpu_exporter   (enhanced)      ViolationsDB
   process_exp.
```

### Key Metrics to Track

#### System Metrics
- CPU/GPU utilization per process
- GPU memory usage and temperature
- Network bandwidth (camera streams)
- Disk I/O (recording writes)

#### Pipeline Metrics
- Inference latency (avg, P50, P95, P99)
- Tracking update latency
- End-to-end frame processing time
- Frame drop rate
- Model confidence distribution

#### Business Metrics
- Compliance rate by zone, shift, time-of-day
- Violations per hour trending
- Alert response time (time from alert to compliance)
- Worker recidivism rate (repeat offenders)
- System uptime / availability SLA

### Alerting Rules (Operational)

| Alert | Condition | Severity |
|---|---|---|
| Camera Offline | No frames for >30s | Warning |
| GPU OOM | GPU memory >90% | Critical |
| Inference Slow | P95 latency >100ms | Warning |
| Pipeline Crash | Process exit code ≠ 0 | Critical |
| Model Drift | Confidence mean drops >10% | Warning |
| Disk Full | <5% free space | Critical |

---

## 16. Deployment Architecture

### Single-Site Production Deployment

```
┌─────────────────────────────────────────────────────────┐
│  Industrial Site Network (VLAN isolated)                │
│                                                         │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐      │
│  │ CAM-01  │ │ CAM-02  │ │ CAM-03  │ │ CAM-04  │      │
│  │ (RTSP)  │ │ (RTSP)  │ │ (RTSP)  │ │ (RTSP)  │      │
│  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘      │
│       └───────────┼───────────┼───────────┘            │
│                   │ PoE Switch│                         │
│                   ▼           ▼                         │
│          ┌─────────────────────────┐                   │
│          │  SafeGuard AI Server    │                   │
│          │                         │                   │
│          │  • RTX 4090 GPU         │                   │
│          │  • 32GB RAM             │                   │
│          │  • 1TB NVMe SSD         │                   │
│          │  • Ubuntu 22.04         │                   │
│          │                         │                   │
│          │  Services:              │                   │
│          │  ├── safeguard-pipeline  │                   │
│          │  ├── safeguard-dashboard │                   │
│          │  ├── safeguard-api      │                   │
│          │  ├── postgresql         │                   │
│          │  ├── redis              │                   │
│          │  └── nginx (reverse proxy)                  │
│          └─────────────┬───────────┘                   │
│                        │                               │
│           ┌────────────┴───────────┐                   │
│           │  Industrial Display    │                   │
│           │  (Dashboard on TV)     │                   │
│           └────────────────────────┘                   │
│                                                         │
└─────────────────────────┬───────────────────────────────┘
                          │ VPN / Firewall
                          ▼
                 ┌────────────────┐
                 │  Corporate     │
                 │  Network       │
                 │  (Reporting)   │
                 └────────────────┘
```

### Hardware Recommendations

| Component | Minimum | Recommended | Enterprise |
|---|---|---|---|
| GPU | RTX 3060 (12GB) | RTX 4080 (16GB) | A100 (40GB) |
| CPU | i7-12700 (12C) | i9-13900 (24C) | Xeon W (32C) |
| RAM | 16 GB | 32 GB | 64 GB |
| Storage | 512GB SSD | 1TB NVMe + 4TB HDD | NVMe RAID + NAS |
| Network | 1 Gbps | 2.5 Gbps | 10 Gbps |
| Cameras | 2–4 | 4–8 | 16–64 |
| Edge (per site) | Jetson Orin Nano | Jetson AGX Orin | Multi-GPU server |

---

## 17. Cost Analysis & ROI

### Implementation Costs (Estimated)

| Item | One-Time Cost | Monthly Cost |
|---|---|---|
| GPU Server (RTX 4080) | $3,000–5,000 | — |
| IP Cameras (4×) | $800–2,000 | — |
| Network Switch (PoE) | $200–500 | — |
| Cloud services (optional) | — | $200–500 |
| Development (Phase 1–3) | 400–600 eng hours | — |
| Gemini API (Vision Tracker) | — | $50–200 |
| **Total** | **$4,000–7,500** | **$250–700** |

### ROI Justification

| Benefit | Estimated Annual Value |
|---|---|
| Reduced workplace injuries (insurance) | $50,000–200,000 |
| OSHA fine avoidance | $15,000–150,000 per incident |
| Reduced manual safety auditor hours | $30,000–60,000 |
| Lower workers' compensation claims | $20,000–100,000 |
| Improved compliance documentation | $10,000–30,000 |
| **Total Annual Benefit** | **$125,000–540,000** |

**Estimated payback period: 1–3 months**

---

## 18. Implementation Phases

### Phase 1: Foundation (Weeks 1–3) — "Make It Solid"

| # | Task | Priority | Effort |
|---|---|---|---|
| 1.1 | Unify `main.py` and `processor.py` pipeline logic | 🔴 Critical | 3 days |
| 1.2 | Add Pydantic config schema validation | 🔴 Critical | 2 days |
| 1.3 | Implement thread-safe `DashboardState` | 🔴 Critical | 1 day |
| 1.4 | Add PostgreSQL persistence layer | 🔴 Critical | 5 days |
| 1.5 | Secrets management (env vars / Vault) | 🟡 High | 2 days |
| 1.6 | Add missing unit tests (config, alerts, drawing) | 🟡 High | 3 days |
| 1.7 | Setup CI pipeline (GitHub Actions) | 🟡 High | 2 days |
| 1.8 | Add `ruff` linting + `mypy` type checking | 🟡 High | 1 day |
| 1.9 | Dockerize the application | 🟡 High | 2 days |

### Phase 2: Production (Weeks 4–8) — "Make It Real"

| # | Task | Priority | Effort |
|---|---|---|---|
| 2.1 | FastAPI REST API layer | 🔴 Critical | 5 days |
| 2.2 | JWT authentication + RBAC | 🔴 Critical | 3 days |
| 2.3 | WebSocket real-time event stream | 🟡 High | 3 days |
| 2.4 | SMS alerts via Twilio | 🟡 High | 1 day |
| 2.5 | Alert escalation chains | 🟡 High | 3 days |
| 2.6 | Integration tests (full pipeline) | 🟡 High | 4 days |
| 2.7 | Camera health monitoring | 🟡 High | 2 days |
| 2.8 | Data retention + privacy policies | 🟢 Medium | 3 days |
| 2.9 | Grafana monitoring dashboards | 🟢 Medium | 3 days |

### Phase 3: Intelligence (Weeks 9–16) — "Make It Smart"

| # | Task | Priority | Effort |
|---|---|---|---|
| 3.1 | TensorRT model optimization | 🟡 High | 5 days |
| 3.2 | Active learning pipeline | 🟡 High | 8 days |
| 3.3 | Model registry + A/B testing | 🟡 High | 5 days |
| 3.4 | Worker identity management | 🟢 Medium | 8 days |
| 3.5 | Cross-camera re-identification | 🟢 Medium | 5 days |
| 3.6 | Predictive compliance analytics | 🟢 Medium | 5 days |
| 3.7 | React dashboard replacement | 🟢 Medium | 10 days |
| 3.8 | Kubernetes deployment manifests | 🟢 Medium | 5 days |
| 3.9 | Edge deployment (Jetson support) | 🟢 Medium | 8 days |

---

## Appendix A: Configuration Reference

```yaml
# configs/config.yaml — Full key reference
app:
  name: str           # Application name
  version: str        # Semantic version
  debug: bool         # Enable debug logging
  log_level: str      # DEBUG | INFO | WARNING | ERROR

model:
  weights: path       # Path to .pt model weights
  reid_weights: path  # Path to DeepSORT Re-ID weights
  device: str         # auto | cpu | cuda | mps
  imgsz: int          # Inference resolution (32–1280)
  conf_threshold: float  # Detection confidence (0.1–0.99)
  iou_threshold: float   # NMS IoU threshold (0.1–0.99)
  half_precision: bool   # FP16 on GPU
  warmup_iterations: int # Cold-start warm-up frames

tracker:
  max_age: int           # Frames before track removal
  n_init: int            # Frames to confirm new track
  max_cosine_distance: float  # Re-ID matching threshold
  nn_budget: int         # Nearest-neighbor gallery size
  embedder: str          # mobilenet | torchreid | clip
  embedder_gpu: bool     # GPU for Re-ID embedding

safety:
  required_ppe: list[str]           # Global PPE requirements
  grace_period_seconds: int         # Seconds before violation fires
  missing_frames_threshold: int     # Consecutive absent frames
  helmet_head_iou_threshold: float  # PPE-person association IoA
  zones:
    <zone_name>:
      required: list[str]   # Zone-specific PPE requirements
      polygon: list[list[int]]  # [[x,y], ...] or null

camera:
  sources:
    - id: int
      name: str
      source: int | str    # Device index, file path, or RTSP URL
      fps_target: int
      resolution: [width, height]
  reconnect_delay: int     # Seconds between reconnect attempts
  buffer_size: int         # Frame buffer depth

alerts:
  cooldown_seconds: int    # Per-worker alert cooldown
  channels:
    console: bool
    log_file: bool
    email: {enabled, smtp_host, smtp_port, sender, recipients}
    webhook: {enabled, url, method}
    buzzer: {enabled, gpio_pin}

dashboard:
  host: str
  port: int
  update_interval_ms: int
  max_alerts_display: int
  export_dir: str
  snapshot_dir: str
  video_writer: {enabled, output_dir, codec, fps}

drawing:
  bbox_thickness: int
  font_scale: float
  show_confidence: bool
  show_track_id: bool
  show_gear_tags: bool
  show_zone_overlay: bool
  show_fps: bool
  trail_length: int
  colors: {compliant, partial, violation, helmet, ...}

logging:
  violation_log: path
  system_log: path
  metrics_log: path
  max_bytes: int
  backup_count: int
  format: str
```

## Appendix B: Environment Variable Override Reference

```bash
# Convention: SAFETY_<SECTION>__<KEY>=<VALUE>

# Model settings
export SAFETY_MODEL__DEVICE=cuda
export SAFETY_MODEL__CONF_THRESHOLD=0.5
export SAFETY_MODEL__IMGSZ=640
export SAFETY_MODEL__HALF_PRECISION=true

# Safety rules
export SAFETY_SAFETY__GRACE_PERIOD_SECONDS=10
export SAFETY_SAFETY__MISSING_FRAMES_THRESHOLD=5

# Alerts
export SAFETY_ALERTS__COOLDOWN_SECONDS=60

# Dashboard
export SAFETY_DASHBOARD__PORT=8080

# App settings
export SAFETY_APP__LOG_LEVEL=DEBUG
export SAFETY_APP__DEBUG=true
```

## Appendix C: Class ID Quick Reference

| ID | Class | Group | Config Key |
|---|---|---|---|
| 0 | PERSON | Person | — |
| 1 | HELMET | PPE Present | `helmet` |
| 2 | NO_HELMET | PPE Absent | `helmet` (negated) |
| 3 | SAFETY_VEST | PPE Present | `safety_vest` |
| 4 | NO_SAFETY_VEST | PPE Absent | `safety_vest` (negated) |
| 5 | PHONE | Hazard | — |
| 6 | FIRE | Hazard | — |
| 7 | SHARP_OBJECT | Hazard | — |
| 8 | GLOVES | PPE Present | `gloves` |
| 9 | NO_GLOVES | PPE Absent | `gloves` (negated) |
| 10 | SAFETY_BOOTS | PPE Present | `safety_boots` |
| 11 | NO_SAFETY_BOOTS | PPE Absent | `safety_boots` (negated) |
| 12 | FACE_SHIELD | PPE Present | `face_shield` |
| 13 | EAR_PROTECTION | PPE Present | `ear_protection` |
| 14 | FORKLIFT | Hazard | — |
| 15 | RESTRICTED_AREA | Hazard | — |

---

> **Document maintained by:** Engineering Team  
> **Review cadence:** Monthly  
> **Next review:** TBD
