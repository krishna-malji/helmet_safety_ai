"""
video/camera.py
───────────────
Thread-safe camera / video-file capture with automatic reconnect.

Features
────────
• OpenCV VideoCapture wrapper with configurable resolution and FPS
• Background reader thread → always-fresh frame, no blocking
• Automatic reconnect on RTSP disconnect
• Multi-camera manager (CameraManager) for parallel streams
• Optional frame recorder (VideoWriter)
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from utils.config import Config

logger = logging.getLogger(__name__)


# ── Single Camera ─────────────────────────────────────────────

class Camera:
    """
    Thread-safe wrapper around cv2.VideoCapture.

    Opens the capture in a background thread so that `read()` always
    returns the most recent frame without introducing pipeline stalls.
    """

    def __init__(
        self,
        source: int | str,
        camera_id: int   = 0,
        name:     str   = "Camera",
        fps_target: int = 30,
        resolution: tuple[int, int] = (1280, 720),
        reconnect_delay: int = 5,
    ) -> None:
        self.source          = source
        self.camera_id       = camera_id
        self.name            = name
        self._fps_target     = fps_target
        self._resolution     = resolution
        self._reconnect_delay = reconnect_delay

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray]     = None
        self._ret:   bool                     = False
        self._lock   = threading.Lock()
        self._stop   = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Stats
        self._frame_count: int   = 0
        self._fps:         float = 0.0
        self._connected:   bool  = False

        # Video recorder
        self._writer: Optional[cv2.VideoWriter] = None

    # ── Public API ────────────────────────────────────────────

    def start(self) -> "Camera":
        """Open capture and start background reader thread."""
        self._open()
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        logger.info("[%s] Started (source=%s)", self.name, self.source)
        return self

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        """
        Returns the most recent frame without blocking.

        Returns
        -------
        (success, frame_bgr)
        """
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ret, self._frame.copy()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self._release()
        logger.info("[%s] Stopped", self.name)

    def start_recording(self, output_path: str) -> None:
        """Begin writing annotated frames to a video file."""
        cfg = Config.get()["dashboard"]["video_writer"]
        w, h = self._resolution
        fourcc = cv2.VideoWriter_fourcc(*cfg.get("codec", "mp4v"))
        fps    = cfg.get("fps", 20)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self._writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        logger.info("[%s] Recording to %s", self.name, output_path)

    def write_frame(self, frame: np.ndarray) -> None:
        """Write a frame to the recording (if active)."""
        if self._writer and self._writer.isOpened():
            self._writer.write(frame)

    def stop_recording(self) -> None:
        if self._writer:
            self._writer.release()
            self._writer = None

    # ── Properties ────────────────────────────────────────────

    @property
    def fps(self) -> float:
        return round(self._fps, 1)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def resolution(self) -> tuple[int, int]:
        return self._resolution

    # ── Background thread ─────────────────────────────────────

    def _reader_loop(self) -> None:
        t_last  = time.time()
        fps_count = 0
        consecutive_failures = 0
        max_backoff = 60

        while not self._stop.is_set():
            if not self._cap or not self._cap.isOpened():
                consecutive_failures += 1
                backoff = min(self._reconnect_delay * (2 ** min(consecutive_failures - 1, 3)), max_backoff)
                logger.warning("[%s] Disconnected – retrying in %.1fs", self.name, backoff)
                time.sleep(backoff)
                self._open()
                continue

            ret, frame = self._cap.read()

            if not ret or frame is None:
                consecutive_failures += 1
                self._connected = False
                if consecutive_failures <= 3:
                    time.sleep(0.01)
                continue

            consecutive_failures = 0
            self._connected = True
            self._frame_count += 1
            fps_count += 1

            with self._lock:
                self._ret   = ret
                self._frame = frame

            now = time.time()
            if now - t_last >= 1.0:
                self._fps   = fps_count / (now - t_last)
                fps_count   = 0
                t_last      = now

    def _open(self) -> None:
        self._release()
        import sys
        
        # If source is 0 and on Windows, prioritize DSHOW to prevent black screen lockups
        if self.source == 0 and sys.platform.startswith('win'):
            self._cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(0) # Ultimate fallback
        else:
            self._cap = cv2.VideoCapture(self.source)

        if self._cap.isOpened():
            w, h = self._resolution
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self._cap.set(cv2.CAP_PROP_FPS,          self._fps_target)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE,   Config.get()["camera"].get("buffer_size", 10))
            self._connected = True
            logger.info("[%s] Connected | %dx%d @ %dfps", self.name, w, h, self._fps_target)
        else:
            self._connected = False
            logger.error("[%s] Failed to open source: %s", self.name, self.source)

    def _release(self) -> None:
        if self._cap:
            self._cap.release()
            self._cap = None
        self.stop_recording()


# ── Multi-Camera Manager ──────────────────────────────────────

class CameraManager:
    """
    Manages multiple Camera instances defined in config.yaml.

    Usage
    -----
    >>> mgr = CameraManager()
    >>> mgr.start_all()
    >>> frames = mgr.read_all()   # dict[camera_id → frame]
    >>> mgr.stop_all()
    """

    def __init__(self) -> None:
        self._cfg     = Config.get()
        self._cameras: dict[int, Camera] = {}
        self._build_cameras()

    def _build_cameras(self) -> None:
        for cam_cfg in self._cfg["camera"]["sources"]:
            cam = Camera(
                source          = cam_cfg["source"],
                camera_id       = cam_cfg["id"],
                name            = cam_cfg.get("name", f"CAM-{cam_cfg['id']:02d}"),
                fps_target      = cam_cfg.get("fps_target", 30),
                resolution      = tuple(cam_cfg.get("resolution", [1280, 720])),
                reconnect_delay = self._cfg["camera"].get("reconnect_delay", 5),
            )
            self._cameras[cam_cfg["id"]] = cam

    def start_all(self) -> None:
        for cam in self._cameras.values():
            cam.start()

    def stop_all(self) -> None:
        for cam in self._cameras.values():
            cam.stop()

    def read_all(self) -> dict[int, Optional[np.ndarray]]:
        """Returns {camera_id: frame} for all cameras."""
        frames = {}
        for cid, cam in self._cameras.items():
            ok, frame = cam.read()
            frames[cid] = frame if ok else None
        return frames

    def read(self, camera_id: int) -> tuple[bool, Optional[np.ndarray]]:
        cam = self._cameras.get(camera_id)
        if not cam:
            return False, None
        return cam.read()

    @property
    def cameras(self) -> dict[int, Camera]:
        return dict(self._cameras)

    @property
    def active_count(self) -> int:
        return sum(1 for c in self._cameras.values() if c.is_connected)

    def status(self) -> dict:
        return {
            cid: {
                "name":      cam.name,
                "connected": cam.is_connected,
                "fps":       cam.fps,
                "frames":    cam.frame_count,
            }
            for cid, cam in self._cameras.items()
        }
