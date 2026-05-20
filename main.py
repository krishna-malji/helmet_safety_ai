"""
main.py
───────
SafeGuard AI — Entry Point
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.config import Config
from utils.logger import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SafeGuard AI — Real-time industrial PPE detection")
    p.add_argument("--source", type=str, default=None)
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--dashboard", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--no-track", action="store_true", dest="no_track")
    return p.parse_args()


def apply_arg_overrides(args: argparse.Namespace) -> None:
    if args.device:
        os.environ["SAFETY_MODEL__DEVICE"] = args.device
    if args.conf:
        os.environ["SAFETY_MODEL__CONF_THRESHOLD"] = str(args.conf)
    if args.source is not None:
        cfg = Config.get()
        try:
            src = int(args.source)
        except (TypeError, ValueError):
            src = args.source
        cfg["camera"]["sources"][0]["source"] = src


@dataclass
class SimpleWorker:
    track_id: int
    bbox: list
    ppe: dict = field(default_factory=dict)
    center: tuple = (0, 0)
    zone: str = "general"
    overall_confidence: float = 1.0


class SafetyPipeline:

    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args
        self._cfg = Config.get()
        self._running = False
        self._logger = logging.getLogger(self.__class__.__name__)
        self._init_components()

    def _init_components(self) -> None:
        from video.camera import CameraManager
        from video.frame_processor import FrameProcessor
        from detection.detector import Detector
        from safety.compliance_checker import ComplianceChecker
        from safety.zone_manager import ZoneManager
        from alerts.alert_manager import AlertManager
        from utils.metrics import MetricsTracker
        from exports.report_generator import ReportGenerator

        self._cameras = CameraManager()
        self._detector = Detector()
        self._zone_mgr = ZoneManager()
        self._metrics = MetricsTracker()
        self._report_gen = ReportGenerator()
        self._next_worker_id = 0

        def _on_alert(alert):
            self._alert_mgr.send(alert)

        self._checker = ComplianceChecker(alert_callback=_on_alert, camera_id=0)
        self._alert_mgr = AlertManager()

        vid_cfg = self._cfg["dashboard"].get("video_writer", {})
        if vid_cfg.get("enabled", False):
            out_dir = Path(vid_cfg.get("output_dir", "exports/recordings/"))
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            for cam_id, cam in self._cameras.cameras.items():
                out_path = str(out_dir / f"recording_cam{cam_id}_{ts}.mp4")
                cam.start_recording(out_path)

        self._logger.info("All pipeline components initialised")

    def _associate_person_ppe(self, det_result) -> dict[int, SimpleWorker]:
        workers = {}
        
        for person in det_result.persons:
            worker_id = self._next_worker_id
            self._next_worker_id += 1
            
            x1, y1, x2, y2 = person.bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            ppe_state = {}
            
            for ppe in det_result.ppe:
                px1, py1, px2, py2 = ppe.bbox
                pxc = (px1 + px2) / 2
                pyc = (py1 + py2) / 2
                
                if px1 <= cx <= px2 and py1 <= cy <= py2:
                    if ppe.class_id in [1, 3]:
                        if ppe.class_id == 1:
                            ppe_state["helmet"] = type('obj', (object,), {'present': True, 'confidence': ppe.confidence})()
                        elif ppe.class_id == 3:
                            ppe_state["safety_vest"] = type('obj', (object,), {'present': True, 'confidence': ppe.confidence})()
            
            for ppe in det_result.ppe:
                if ppe.class_id in [2, 4]:
                    if ppe.class_id == 2 and "helmet" not in ppe_state:
                        ppe_state["helmet"] = type('obj', (object,), {'present': False, 'confidence': ppe.confidence})()
                    elif ppe.class_id == 4 and "safety_vest" not in ppe_state:
                        ppe_state["safety_vest"] = type('obj', (object,), {'present': False, 'confidence': ppe.confidence})()
            
            if "helmet" not in ppe_state:
                ppe_state["helmet"] = type('obj', (object,), {'present': False, 'confidence': 0.0})()
            if "safety_vest" not in ppe_state:
                ppe_state["safety_vest"] = type('obj', (object,), {'present': False, 'confidence': 0.0})()
            
            workers[worker_id] = SimpleWorker(
                track_id=worker_id,
                bbox=person.bbox,
                ppe=ppe_state,
                center=(cx, cy),
                overall_confidence=person.confidence,
            )
        
        return workers

    def run(self) -> None:
        self._cameras.start_all()
        self._running = True

        def _shutdown(sig, frame):
            self._logger.info("Shutdown signal received")
            self._running = False

        try:
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, _shutdown)
                signal.signal(signal.SIGTERM, _shutdown)
        except Exception as e:
            self._logger.warning(f"Signal registration failed: {e}")

        fps_counter = 0
        fps_ts = time.time()
        current_fps = 0.0

        from utils.drawing import annotate_frame, save_snapshot
        from utils.state import get_dashboard_state

        dash_state = get_dashboard_state()
        dash_state.uptime_start = time.time()

        try:
            while self._running:
                frames = self._cameras.read_all()
                cam_id = list(frames.keys())[0] if frames else None

                if cam_id is None or frames[cam_id] is None:
                    time.sleep(0.01)
                    continue

                raw_frame = frames[cam_id]
                frame = raw_frame

                t_det = time.perf_counter()
                det_result = self._detector.detect(frame)
                det_ms = (time.perf_counter() - t_det) * 1000

                workers = self._associate_person_ppe(det_result)

                for worker in workers.values():
                    cx, cy = worker.center
                    worker.zone = self._zone_mgr.find_zone(cx, cy)

                reports = self._checker.evaluate(workers)
                self._checker.check_hazards(det_result.hazards, cam_id or 0)
                summary = self._checker.compliance_summary(reports)

                self._metrics.record(
                    inference_ms=det_ms,
                    tracking_ms=0,
                    worker_count=summary.get("total", 0),
                    compliant=summary.get("compliant", 0),
                    warning=summary.get("warning", 0),
                    violation=summary.get("violation", 0),
                )

                annotated = annotate_frame(
                    frame, workers, reports,
                    fps=current_fps,
                    cam_name=self._cfg["camera"]["sources"][0].get("name", "CAM-01"),
                    inference_ms=det_result.inference_ms,
                )

                self._zone_mgr.draw_zones(annotated, show_labels=True)

                for r in reports:
                    if r.alert_fired:
                        ts = time.strftime("%Y%m%d_%H%M%S")
                        snap = str(ROOT / "exports" / "snapshots" / f"viol_{r.track_id}_{ts}.jpg")
                        save_snapshot(annotated, snap)

                dash_state.frame_bgr = annotated
                dash_state.compliance_summary = summary
                dash_state.pipeline_fps = current_fps
                dash_state.inference_ms = det_result.inference_ms
                dash_state.frame_count += 1
                dash_state.camera_status = self._cameras.status()

                if cam_id is not None:
                    cam_instance = self._cameras.cameras.get(cam_id)
                    if cam_instance:
                        cam_instance.write_frame(annotated)

                if not self._args.headless:
                    try:
                        cv2.imshow("SafeGuard AI", annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            self._running = False
                    except cv2.error:
                        pass

                fps_counter += 1
                elapsed = time.time() - fps_ts
                if elapsed >= 1.0:
                    current_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_ts = time.time()

        except Exception as exc:
            self._logger.exception("Pipeline crashed: %s", exc)
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        self._logger.info("Shutting down")
        self._cameras.stop_all()
        self._detector.release()

        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

        try:
            alerts = self._checker.alert_history
            paths = self._report_gen.generate_all(alerts=alerts, metrics=self._metrics)
            self._logger.info("Shift reports saved: %s", paths)
            self._metrics.export_csv()
        except Exception as exc:
            self._logger.warning("Report generation failed: %s", exc)

        self._logger.info("Shutdown complete")


def main() -> None:
    args = parse_args()
    Config.get(args.config or ROOT / "configs" / "config.yaml")
    apply_arg_overrides(args)
    setup_logging()

    logger = logging.getLogger("main")
    logger.info("SafeGuard AI v%s starting...", Config.get()["app"]["version"])

    if args.dashboard:
        logger.info("Transferring execution to Streamlit Dashboard...")
        cfg = Config.get()
        host = cfg["dashboard"].get("host", "0.0.0.0")
        port = cfg["dashboard"].get("port", 8501)

        os.execv(sys.executable, [
            sys.executable, "-m", "streamlit", "run",
            str(ROOT / "dashboard" / "app.py"),
            "--server.address", host,
            "--server.port", str(port)
        ])

    try:
        pipeline = SafetyPipeline(args)
        pipeline.run()
    finally:
        pass


if __name__ == "__main__":
    main()
