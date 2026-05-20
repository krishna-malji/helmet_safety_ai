import streamlit as st
import time
import sys
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils.config import Config
from dashboard.processor import SafeGuardEngine

st.set_page_config(
    page_title="SafeGuard AI",
    page_icon="⛑️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

GLOBAL_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-primary: #0a0e17;
    --bg-secondary: #111827;
    --bg-card: #1a2234;
    --bg-card-hover: #1f2940;
    --border: #2a3a5c;
    --border-glow: #4a6fff;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --accent-brand: #6366f1;
    --accent-green: #22c55e;
    --accent-red: #ef4444;
    --accent-yellow: #eab308;
    --accent-blue: #3b82f6;
    --accent-purple: #a855f7;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg-primary);
    color: var(--text-primary);
}

.stApp { background: var(--bg-primary); }

[data-testid="stSidebar"] {
    background: var(--bg-secondary);
    border-right: 1px solid var(--border);
}

/* Header */
.header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1rem 2rem;
    background: linear-gradient(180deg, var(--bg-secondary) 0%, transparent 100%);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 100;
}
.logo { display: flex; align-items: center; gap: 12px; }
.logo-icon { font-size: 2rem; }
.logo-text { font-size: 1.5rem; font-weight: 800; letter-spacing: -0.02em; background: linear-gradient(135deg, var(--accent-brand), var(--accent-purple)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.logo-sub { font-size: 0.7rem; color: var(--text-muted); letter-spacing: 0.05em; text-transform: uppercase; }

.status-badge {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 16px;
    background: rgba(34, 197, 94, 0.1);
    border: 1px solid rgba(34, 197, 94, 0.3);
    border-radius: 100px;
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--accent-green);
}
.status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent-green); animation: pulse 2s infinite; }
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }

/* Main Content */
.main-content { padding: 2rem; max-width: 1800px; margin: 0 auto; }

/* KPI Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent-brand), var(--accent-purple));
}
.kpi-card:hover { border-color: var(--border-glow); transform: translateY(-2px); }
.kpi-icon { font-size: 1.5rem; margin-bottom: 0.75rem; }
.kpi-label { font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.5rem; }
.kpi-value { font-size: 2rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; color: var(--text-primary); }
.kpi-trend { font-size: 0.75rem; margin-top: 0.5rem; }
.kpi-trend.up { color: var(--accent-green); }
.kpi-trend.down { color: var(--accent-red); }

/* Video Container */
.video-container {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    margin-bottom: 1.5rem;
}
.video-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1rem 1.5rem;
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border);
}
.video-title { font-size: 1rem; font-weight: 600; display: flex; align-items: center; gap: 8px; }
.video-badge { font-size: 0.7rem; padding: 4px 10px; border-radius: 100px; font-weight: 600; letter-spacing: 0.05em; }
.badge-live { background: rgba(34, 197, 94, 0.1); color: var(--accent-green); border: 1px solid rgba(34, 197, 94, 0.3); }
.badge-static { background: rgba(59, 130, 246, 0.1); color: var(--accent-blue); border: 1px solid rgba(59, 130, 246, 0.3); }
.badge-processing { background: rgba(168, 85, 247, 0.1); color: var(--accent-purple); border: 1px solid rgba(168, 85, 247, 0.3); }

.video-placeholder {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 500px;
    background: linear-gradient(135deg, var(--bg-secondary) 0%, var(--bg-card) 100%);
    color: var(--text-muted);
    gap: 1rem;
}
.video-placeholder-icon { font-size: 4rem; opacity: 0.3; }

/* Control Buttons */
.control-group { display: flex; gap: 0.75rem; margin-bottom: 1rem; }
.btn { padding: 0.75rem 1.5rem; border-radius: 12px; font-weight: 600; font-size: 0.9rem; border: none; cursor: pointer; transition: all 0.2s ease; display: flex; align-items: center; gap: 8px; }
.btn-primary { background: linear-gradient(135deg, var(--accent-brand), var(--accent-purple)); color: white; }
.btn-primary:hover { transform: translateY(-2px); box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4); }
.btn-secondary { background: var(--bg-card); color: var(--text-primary); border: 1px solid var(--border); }
.btn-secondary:hover { border-color: var(--border-glow); background: var(--bg-card-hover); }
.btn-danger { background: rgba(239, 68, 68, 0.1); color: var(--accent-red); border: 1px solid rgba(239, 68, 68, 0.3); }
.btn-danger:hover { background: rgba(239, 68, 68, 0.2); }

/* Stats Cards */
.stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-top: 1rem; }
.stat-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 1rem; text-align: center; }
.stat-value { font-size: 1.5rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
.stat-label { font-size: 0.7rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.25rem; }

/* Alert Panel */
.alert-panel { background: var(--bg-card); border: 1px solid var(--border); border-radius: 16px; padding: 1.5rem; max-height: 400px; overflow-y: auto; }
.alert-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 1rem; }
.alert-title { font-size: 1rem; font-weight: 600; display: flex; align-items: center; gap: 8px; }
.alert-count { background: rgba(239, 68, 68, 0.1); color: var(--accent-red); padding: 4px 12px; border-radius: 100px; font-size: 0.8rem; font-weight: 600; }
.alert-item { display: flex; align-items: flex-start; gap: 12px; padding: 1rem; background: rgba(239, 68, 68, 0.05); border: 1px solid rgba(239, 68, 68, 0.15); border-radius: 12px; margin-bottom: 0.75rem; transition: all 0.2s ease; }
.alert-item:hover { background: rgba(239, 68, 68, 0.1); border-color: rgba(239, 68, 68, 0.3); }
.alert-icon { font-size: 1.25rem; flex-shrink: 0; }
.alert-content { flex: 1; }
.alert-msg { font-weight: 500; margin-bottom: 0.25rem; }
.alert-meta { font-size: 0.75rem; color: var(--text-muted); }

/* Worker Details */
.worker-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 1.25rem; margin-bottom: 0.75rem; }
.worker-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.75rem; }
.worker-id { font-weight: 600; font-size: 1rem; }
.worker-zone { font-size: 0.75rem; color: var(--text-muted); }
.worker-status { padding: 4px 12px; border-radius: 100px; font-size: 0.75rem; font-weight: 600; }
.status-ok { background: rgba(34, 197, 94, 0.1); color: var(--accent-green); }
.status-warn { background: rgba(234, 179, 8, 0.1); color: var(--accent-yellow); }
.status-viol { background: rgba(239, 68, 68, 0.1); color: var(--accent-red); }

.ppe-grid { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.ppe-item { padding: 4px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 500; }
.ppe-present { background: rgba(34, 197, 94, 0.1); color: var(--accent-green); border: 1px solid rgba(34, 197, 94, 0.3); }
.ppe-missing { background: rgba(239, 68, 68, 0.1); color: var(--accent-red); border: 1px solid rgba(239, 68, 68, 0.3); }

/* Sidebar */
.sidebar-section { margin-bottom: 1.5rem; }
.sidebar-title { font-size: 0.7rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.75rem; font-weight: 600; }

/* Upload Areas */
.upload-area { border: 2px dashed var(--border); border-radius: 16px; padding: 2rem; text-align: center; transition: all 0.3s ease; cursor: pointer; }
.upload-area:hover { border-color: var(--border-glow); background: rgba(74, 111, 255, 0.05); }
.upload-icon { font-size: 3rem; margin-bottom: 1rem; opacity: 0.5; }
.upload-text { color: var(--text-secondary); margin-bottom: 0.5rem; }
.upload-hint { font-size: 0.75rem; color: var(--text-muted); }

/* Progress Bar */
.stProgress .st-bo { background: var(--accent-brand) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-card); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--border-glow); }

/* Animations */
@keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
.fade-in { animation: fadeIn 0.5s ease forwards; }

/* Grid Layout */
.grid-2 { display: grid; grid-template-columns: 2fr 1fr; gap: 1.5rem; }
.grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem; }
@media (max-width: 1200px) {
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
}
"""

st.markdown(f"<style>{GLOBAL_CSS}</style>", unsafe_allow_html=True)


if "page" not in st.session_state:
    st.session_state.page = "dashboard"
if "engine" not in st.session_state:
    st.session_state.engine = None
if "input_mode" not in st.session_state:
    st.session_state.input_mode = "Live Camera"
if "selected_cam_idx" not in st.session_state:
    st.session_state.selected_cam_idx = 0
if "alert_log" not in st.session_state:
    st.session_state.alert_log = []


def _init_engine():
    if st.session_state.engine is None:
        with st.spinner("Initializing AI engine..."):
            st.session_state.engine = SafeGuardEngine.get()


def _frame_to_jpeg(frame_bgr: np.ndarray, quality: int = 80) -> bytes:
    _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def _get_camera_options() -> list[dict]:
    try:
        cfg = Config.get()
        return cfg["camera"]["sources"]
    except Exception:
        return [{"id": 0, "name": "Default Webcam", "source": 0}]


def _render_kpi_row(result):
    if result is None:
        cols = st.columns(6)
        labels = ["Workers", "Compliance", "Compliant", "Warnings", "Violations", "Inference"]
        values = ["--", "--", "--", "--", "--", "--"]
        for col, label, value in zip(cols, labels, values):
            with col:
                st.metric(label=label, value=value)
        return

    summary = result.summary if result else {}
    total = summary.get("total", 0)
    rate = summary.get("rate", 1.0)
    compl = summary.get("compliant", 0)
    warn = summary.get("warning", 0)
    viol = summary.get("violation", 0)
    inf_ms = f"{result.inference_ms:.0f}ms"

    cols = st.columns(6)
    metrics = [
        ("Workers Detected", str(total), "👷"),
        ("Compliance Rate", f"{rate:.0%}", "📋"),
        ("Compliant", str(compl), "✅"),
        ("Warnings", str(warn), "⚠️"),
        ("Violations", str(viol), "🚨"),
        ("Inference Time", inf_ms, "⚡"),
    ]
    for col, (label, value, icon) in zip(cols, metrics):
        with col:
            st.metric(label=label, value=value)


def _render_worker_details(workers: dict, reports: list):
    if not workers:
        st.info("No workers detected in this frame.")
        return

    from safety.compliance_checker import ComplianceStatus
    report_map = {r.track_id: r for r in reports}

    for cid, w in workers.items():
        report = report_map.get(cid)
        if report is None:
            continue

        status = report.status.name.lower()
        status_class = {"compliant": "status-ok", "warning": "status-warn", "violation": "status-viol"}.get(status, "")
        status_icon = {"compliant": "✅", "warning": "⚠️", "violation": "🚨"}.get(status, "❓")

        zone = str(getattr(w, 'zone', 'general')).replace('_', ' ').title()

        with st.container():
            st.markdown(f"""
            <div class="worker-card fade-in">
                <div class="worker-header">
                    <div>
                        <div class="worker-id">{status_icon} Worker #{cid}</div>
                        <div class="worker-zone">Zone: {zone}</div>
                    </div>
                    <span class="worker-status {status_class}">{status.upper()}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                conf = report.confidence
                st.progress(min(conf, 1.0), text=f"Detection Confidence: {conf:.0%}")

            with col2:
                ppe = getattr(w, 'ppe', {})
                ppe_html = '<div class="ppe-grid">'
                for k, v in ppe.items():
                    present = v.present if hasattr(v, 'present') else bool(v)
                    label = k.replace('_', ' ').title()
                    cls = "ppe-present" if present else "ppe-missing"
                    icon = "✓" if present else "✗"
                    ppe_html += f'<span class="ppe-item {cls}">{icon} {label}</span>'
                ppe_html += '</div>'
                st.markdown(ppe_html, unsafe_allow_html=True)

            missing = report.missing_ppe
            if missing:
                missing_labels = ", ".join(m.replace('_', ' ').title() for m in missing)
                st.error(f"**Safety Violation** — Missing: **{missing_labels}**")

                alert_entry = {
                    "time": time.strftime("%H:%M:%S"),
                    "worker": f"Worker #{cid}",
                    "missing": missing_labels,
                    "zone": zone,
                }
                existing = [a for a in st.session_state.alert_log if a["worker"] == alert_entry["worker"]]
                if not existing or existing[-1]["missing"] != missing_labels:
                    st.session_state.alert_log.insert(0, alert_entry)
                    st.session_state.alert_log = st.session_state.alert_log[:30]

        st.markdown("")


def _render_alert_log():
    logs = st.session_state.alert_log

    st.markdown(f"""
    <div class="alert-panel">
        <div class="alert-header">
            <span class="alert-title">🔔 Recent Safety Alerts</span>
            <span class="alert-count">{len(logs)}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not logs:
        st.info("No alerts recorded this session.")
    else:
        for a in logs[:15]:
            st.markdown(f"""
            <div class="alert-item">
                <span class="alert-icon">🚨</span>
                <div class="alert-content">
                    <div class="alert-msg">{a['worker']} — Missing **{a['missing']}**</div>
                    <div class="alert-meta">Zone: {a['zone']} · {a['time']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# Header
st.markdown("""
<div class="header">
    <div class="logo">
        <span class="logo-icon">⛑️</span>
        <div>
            <div class="logo-text">SafeGuard AI</div>
            <div class="logo-sub">PPE Compliance Monitoring</div>
        </div>
    </div>
    <div class="status-badge">
        <span class="status-dot"></span>
        System Online
    </div>
</div>
""", unsafe_allow_html=True)

_init_engine()
engine = st.session_state.engine
cam_sources = _get_camera_options()

# Main Layout
st.markdown('<div class="main-content">', unsafe_allow_html=True)

# Sidebar Controls
with st.sidebar:
    st.markdown("### ⚙️ Controls")

    mode = st.radio("Input Mode", ["Live Camera", "Upload Video", "Upload Image"], 
                     index=["Live Camera", "Upload Video", "Upload Image"].index(st.session_state.input_mode))

    if mode != st.session_state.input_mode:
        st.session_state.input_mode = mode
        st.rerun()

    st.markdown('<div class="sidebar-section"></div>', unsafe_allow_html=True)

    if mode == "Live Camera":
        st.markdown("#### 🎥 Camera")
        cam_names = [c.get("name", f"Camera {c['id']}") for c in cam_sources]
        cam_idx = st.selectbox("Select Camera", range(len(cam_names)), 
                               index=min(st.session_state.selected_cam_idx, len(cam_names)-1),
                               format_func=lambda i: cam_names[i])
        st.session_state.selected_cam_idx = cam_idx
        selected_source = cam_sources[cam_idx]["source"]
    else:
        selected_source = 0

    st.markdown('<div class="sidebar-section"></div>', unsafe_allow_html=True)

    st.markdown("#### 🎯 Detection Settings")
    cfg = Config.get()
    conf_thr = st.slider("Confidence Threshold", 0.10, 0.95, 
                         float(cfg["model"].get("conf_threshold", 0.45)), 0.05)
    cfg["model"]["conf_threshold"] = conf_thr

    frame_skip = st.slider("Frame Skip", 1, 4, 1, 
                          help="Process every Nth frame for better performance")

    st.markdown('<div class="sidebar-section"></div>', unsafe_allow_html=True)

    st.markdown("#### 🖥️ System")
    device = cfg["model"].get("device", "auto")
    st.markdown(f"**Device:** `{device}`")

    if st.button("🔄 Reinitialize Engine", use_container_width=True):
        st.session_state.engine = None
        SafeGuardEngine._instance = None
        st.rerun()

    if st.button("🗑️ Clear Alerts", use_container_width=True):
        st.session_state.alert_log = []
        st.rerun()

# Main Content Area
col_main, col_sidebar = st.columns([3, 1])

with col_main:
    mode_badge_class = {"Live Camera": "badge-live", "Upload Video": "badge-processing", "Upload Image": "badge-static"}
    badge_class = mode_badge_class.get(mode, "badge-static")

    st.markdown(f"""
    <div class="video-container">
        <div class="video-header">
            <span class="video-title">
                {"📷" if mode == "Upload Image" else "🎬" if mode == "Upload Video" else "📡"}
                {mode}
            </span>
            <span class="video-badge {badge_class}">● {mode.upper()}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    video_placeholder = st.empty()

    # Image Upload Mode
    if mode == "Upload Image":
        uploaded = st.file_uploader("Upload a worksite image", 
                                   type=["jpg", "jpeg", "png", "webp", "bmp"],
                                   label_visibility="collapsed")

        if uploaded:
            image_pil = Image.open(uploaded).convert("RGB")
            frame_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

            with st.spinner("Running AI detection..."):
                res = engine.process_frame(frame_bgr, apply_tracking=False)

            frame_rgb = cv2.cvtColor(res.annotated_bgr, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, use_container_width=True, channels="RGB")

            st.markdown('<div class="stats-row">', unsafe_allow_html=True)
            _render_kpi_row(res)
            st.markdown('</div>', unsafe_allow_html=True)

            _render_worker_details(res.workers, res.reports)
        else:
            video_placeholder.markdown("""
            <div class="video-placeholder">
                <div class="video-placeholder-icon">📷</div>
                <div style="font-size: 1.1rem;">Upload a worksite image to begin analysis</div>
                <div class="upload-hint">Supported formats: JPG, PNG, WebP, BMP</div>
            </div>
            """, unsafe_allow_html=True)

    # Video Upload Mode
    elif mode == "Upload Video":
        video_file = st.file_uploader("Upload a worksite video",
                                     type=["mp4", "avi", "mov", "mkv"],
                                     label_visibility="collapsed")

        if video_file:
            col1, col2 = st.columns([1, 1])
            run_video = col1.button("▶ Start Processing", type="primary", use_container_width=True)
            stop_video = col2.button("⏹ Stop", use_container_width=True)

            if run_video:
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(video_file.read())
                tfile.close()

                cap = cv2.VideoCapture(tfile.name)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                frame_idx = 0

                prog = st.progress(0.0, text="Processing video...")

                try:
                    while cap.isOpened() and not stop_video:
                        ret, raw_frame = cap.read()
                        if not ret:
                            st.success("✅ Video processing complete!")
                            break

                        frame_idx += 1
                        if frame_idx % frame_skip != 0:
                            continue

                        res = engine.process_frame(raw_frame, apply_tracking=True)
                        jpeg = _frame_to_jpeg(res.annotated_bgr, quality=75)
                        video_placeholder.image(jpeg, use_container_width=True, channels="BGR")

                        _render_kpi_row(res)

                        if total_frames > 0:
                            prog.progress(min(frame_idx / total_frames, 1.0),
                                         text=f"Frame {frame_idx}/{total_frames}")
                finally:
                    cap.release()
                    prog.empty()
                    try:
                        os.unlink(tfile.name)
                    except OSError:
                        pass
        else:
            video_placeholder.markdown("""
            <div class="video-placeholder">
                <div class="video-placeholder-icon">🎬</div>
                <div style="font-size: 1.1rem;">Upload a worksite video to begin analysis</div>
                <div class="upload-hint">Supported formats: MP4, AVI, MOV, MKV</div>
            </div>
            """, unsafe_allow_html=True)

    # Live Camera Mode
    else:
        col1, col2, col3 = st.columns([1, 1, 2])
        run_cam = col1.button("▶ Start Feed", type="primary", use_container_width=True)
        stop_cam = col2.button("⏹ Stop Feed", use_container_width=True)

        if run_cam:
            if isinstance(selected_source, int) and sys.platform.startswith("win"):
                cap = cv2.VideoCapture(selected_source, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(selected_source)
            else:
                cap = cv2.VideoCapture(selected_source)

            if not cap.isOpened():
                st.error(f"Failed to open camera source: {selected_source}")
            else:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                frame_counter = 0
                fps_start = time.time()
                display_fps = 0.0
                last_res = None

                try:
                    while cap.isOpened() and not stop_cam:
                        ret, raw_frame = cap.read()
                        if not ret or raw_frame is None:
                            st.error("Camera disconnected")
                            break

                        frame_counter += 1

                        if frame_counter % frame_skip == 0:
                            res = engine.process_frame(raw_frame, apply_tracking=True)
                            last_res = res
                            jpeg_bytes = _frame_to_jpeg(res.annotated_bgr, quality=82)
                            video_placeholder.image(jpeg_bytes, channels="BGR", use_container_width=True)
                            _render_kpi_row(res)

                        elapsed = time.time() - fps_start
                        if elapsed >= 1.0:
                            display_fps = frame_counter / elapsed
                            frame_counter = 0
                            fps_start = time.time()

                        if last_res:
                            st.markdown(f"""
                            <div style="display: flex; gap: 2rem; font-size: 0.85rem; color: var(--text-muted); margin-top: 0.5rem;">
                                <span>FPS: <code>{display_fps:.1f}</code></span>
                                <span>Inference: <code>{last_res.inference_ms:.0f}ms</code></span>
                                <span>Workers: <code>{len(last_res.workers)}</code></span>
                            </div>
                            """, unsafe_allow_html=True)
                finally:
                    cap.release()
        else:
            video_placeholder.markdown("""
            <div class="video-placeholder">
                <div class="video-placeholder-icon">📹</div>
                <div style="font-size: 1.1rem;">Click Start Feed to begin monitoring</div>
                <div class="upload-hint">Select camera from sidebar if you have multiple cameras</div>
            </div>
            """, unsafe_allow_html=True)

with col_sidebar:
    _render_alert_log()

st.markdown('</div>', unsafe_allow_html=True)
