# ⛑️ SafeGuard AI — Industrial PPE Detection System

Real-time AI-powered safety monitoring that detects whether industrial workers
are wearing mandatory PPE (helmets, vests, gloves, boots) using live CCTV feeds.

---

## Architecture

```
main.py
  │
  ├─ video/camera.py          Thread-safe multi-camera manager
  │    └─ frame_processor.py   Blur/static detection, preprocessing
  │
  ├─ detection/detector.py    YOLOv12 inference (GPU/CPU/MPS)
  │     └─ classes.py         Class IDs, Detection dataclass
  │
  ├─ tracking/tracker.py      DeepSORT person tracking + PPE association
  │
  ├─ safety/
  │     ├─ compliance_checker.py   PPE rules engine + alert firing
  │     └─ zone_manager.py         Polygon zones + interactive editor
  │
  ├─ alerts/alert_manager.py  Multi-channel notifications (email, Slack, buzzer)
  │
  ├─ utils/
  │     ├─ config.py          YAML config loader (singleton, env overrides)
  │     ├─ geometry.py        Shared geometric primitives (IoU, point-in-polygon)
  │     ├─ drawing.py         OpenCV annotation & HUD rendering
  │     ├─ metrics.py         Real-time pipeline metrics tracker
  │     └─ logger.py          Rotating log setup
  │
  ├─ exports/
  │     └─ report_generator.py CSV, HTML, JSON shift reports
  │
  └─ dashboard/app.py         Streamlit live monitoring dashboard
```

---

## Requirements

| Requirement | Minimum        |
|-------------|----------------|
| Python      | 3.10+          |
| GPU         | NVIDIA (CUDA 11.8+) recommended; CPU works at ~5-10 FPS |
| RAM         | 8 GB min, 16 GB recommended |
| Storage     | 2 GB free (model weights + recordings) |

---

## Quick Start

### Windows Setup

```bash
# 1. Clone / extract to your project directory
cd D:\helmet_safety_ai

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download model weights
python scripts/download_weights.py --model xlarge

# 5. Run on webcam
python main.py

# 6. Run with live dashboard
python main.py --dashboard
# → Open http://localhost:8501

# 7. Run on a video file
python main.py --source path\to\video.mp4 --dashboard

# 8. Headless mode (server, no GUI window)
python main.py --headless --dashboard
```

### Linux / macOS

```bash
git clone https://github.com/yourorg/helmet_safety_ai
cd helmet_safety_ai
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/download_weights.py --model xlarge
python main.py --dashboard
```

---

## Configuration

All settings live in `configs/config.yaml`. Key sections:

| Section   | What it controls |
|-----------|-----------------|
| `model`   | Weights path, confidence, IoU, device |
| `tracker` | DeepSORT max_age, cosine distance, embedder |
| `safety`  | Required PPE per zone, grace period, thresholds |
| `camera`  | Sources (webcam / RTSP / file), resolution, FPS |
| `alerts`  | Email, Slack webhook, buzzer channels |
| `drawing` | Colors, trail length, HUD elements |

### Environment variable overrides

Any config key can be overridden without editing the YAML:

```bash
SAFETY_MODEL__DEVICE=cuda
SAFETY_MODEL__CONF_THRESHOLD=0.5
SAFETY_ALERTS__COOLDOWN_SECONDS=60
```

---

## CLI Options

```
python main.py [OPTIONS]

  --source PATH     Camera source (int, file path, or RTSP URL)
  --config PATH     Custom config YAML
  --dashboard       Launch Streamlit dashboard
  --headless        No OpenCV window (server mode)
  --record          Save annotated video to exports/recordings/
  --device DEVICE   Force inference device (cpu / cuda / mps)
  --conf FLOAT      Detection confidence threshold
  --no-track        Disable DeepSORT (detection-only mode)
```

---

## Custom Training

The system works best with a model trained on your specific workplace.
A recommended dataset structure (YOLO format):

```
dataset/
  images/train/  images/val/
  labels/train/  labels/val/
  data.yaml          ← class names must match detection/classes.py ClassID
```

```bash
yolo train model=yolov12x.pt data=dataset/data.yaml epochs=100 imgsz=640
```

---

## Running Tests

```bash
pytest tests/ -v --cov=.
```

---

## Tech Stack

| Component      | Technology |
|---------------|------------|
| Detection      | YOLOv12 (Ultralytics API) |
| Tracking       | DeepSORT (deep-sort-realtime) |
| Re-ID Embedder | MobileNetV2 / TorchReID |
| Vision         | OpenCV 4.9 |
| Dashboard      | Streamlit |
| Config         | PyYAML |
| Deep Learning  | PyTorch 2.2+ |

---

## Project Structure

```
helmet_safety_ai/
├── main.py                     Entry point & pipeline orchestrator
├── configs/
│   └── config.yaml             Central configuration
├── models/
│   ├── yolov12x.pt             YOLOv12 weights (add yours here)
│   └── deepsort_reid.pt        Re-ID model weights
├── detection/
│   ├── detector.py             YOLOv12 inference wrapper
│   └── classes.py              Class IDs, Detection dataclass
├── tracking/
│   └── tracker.py              DeepSORT + TrackedWorker state
├── safety/
│   ├── compliance_checker.py   PPE rules + alert engine
│   └── zone_manager.py         Polygon zones + interactive editor
├── alerts/
│   └── alert_manager.py        Email / Slack / buzzer dispatcher
├── video/
│   ├── camera.py               Thread-safe multi-camera manager
│   └── frame_processor.py      Blur/static detection, preprocessing
├── dashboard/
│   └── app.py                  Streamlit monitoring dashboard
├── utils/
│   ├── config.py               YAML config singleton
│   ├── geometry.py             Shared geometric primitives
│   ├── drawing.py              OpenCV annotation utilities
│   ├── metrics.py              Real-time pipeline metrics
│   └── logger.py               Rotating log configuration
├── exports/
│   ├── report_generator.py     CSV, HTML, JSON shift reports
│   ├── snapshots/              Auto-saved violation frames
│   ├── recordings/             Recorded video output
│   └── reports/                Generated shift reports
├── scripts/
│   ├── download_weights.py     One-command weight downloader
│   ├── draw_zones.py           Interactive zone drawing tool
│   └── benchmark.py            Pipeline performance benchmarker
├── tests/
│   ├── conftest.py             Shared pytest fixtures
│   ├── test_compliance.py      Compliance & detection tests
│   ├── test_frame_processor.py Frame preprocessing tests
│   ├── test_metrics.py         Metrics tracker tests
│   └── test_zone_manager.py    Zone management tests
├── logs/                       Auto-created on first run
└── requirements.txt            Python dependencies
```

---

## License

MIT License — See LICENSE for details.
