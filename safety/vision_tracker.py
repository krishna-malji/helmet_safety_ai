"""
safety/vision_tracker.py
────────────────────────
Asynchronous Gemini Vision AI checker designed to run silently
alongside the high-speed YOLO tracking pipeline.

Key behaviours
--------------
* Scans a frame every SCAN_INTERVAL seconds (default 5s).
* On first DANGER → speaks immediately + sets danger-active flag.
* While danger-active → _repeat_alert_worker re-speaks every REPEAT_INTERVAL (4s).
* Danger is only cleared after SAFE_THRESHOLD consecutive SAFE readings,
  preventing a single misclassified frame from silencing the alarm.
* Primary model: gemini-2.0-flash (fastest free-tier, ~30 RPM).
* Fallback chain: 2.0-flash-lite → 2.5-flash → 2.5-pro.
"""

import json
import logging
import os
import threading
import queue
import time
from datetime import datetime
import cv2
import numpy as np
import pyttsx3
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pathlib import Path

logger = logging.getLogger(__name__)

# ─── How many consecutive SAFE readings before we silence the alarm ───────────
SAFE_THRESHOLD = 3

# ─── Hazard prompt ────────────────────────────────────────────────────────────
HAZARD_PROMPT = (
    "You are an industrial safety AI monitoring a live camera feed.\n"
    "Detect ANY of these hazards:\n"
    " - Fire or flames\n"
    " - Smoke or explosion\n"
    " - Knife, blade or sharp weapon\n"
    " - Gun or firearm\n"
    " - Any dangerous weapon (bat, rod, sword)\n"
    " - Blood or visible injury\n"
    " - Chemical spill or hazardous liquid\n"
    " - Person missing helmet, safety vest or gloves\n"
    " - Unsafe machinery or live electrical risk\n\n"
    "Rules:\n"
    "1. Output ONLY valid JSON — no markdown, no extra text.\n"
    "2. Format EXACTLY: "
    '{"status":"SAFE","issue":""} '
    "or "
    '{"status":"DANGER","issue":"6-word summary of hazard"}\n'
    "3. If ANY hazard is visible: status MUST be DANGER."
)


class VisionTracker:
    SCAN_INTERVAL   = 5.0   # seconds between Gemini calls
    REPEAT_INTERVAL = 4.0   # seconds between repeated audio warnings

    def __init__(self, interval_seconds: float = 5.0):
        # Always use the faster built-in default; ignore caller overrides > 5s
        self.interval_seconds = min(interval_seconds, self.SCAN_INTERVAL)
        self.last_analysis_time = 0.0
        self.is_analyzing = False
        self._lock = threading.Lock()

        # ── Danger state ──────────────────────────────────────────────────────
        self._danger_active    = False
        self._last_issue       = ""
        self._safe_count       = 0   # consecutive SAFE readings since last DANGER
        self._last_spoken_time = 0.0

        # ── Load API key ──────────────────────────────────────────────────────
        root_env      = Path(__file__).parent.parent / ".env"
        hackathon_env = Path(__file__).parent.parent / "visionTracker AI" / "Gemini-3-hackathon" / ".env"
        if root_env.exists():
            load_dotenv(dotenv_path=root_env, override=True)
        elif hackathon_env.exists():
            load_dotenv(dotenv_path=hackathon_env, override=True)
        else:
            load_dotenv(override=True)

        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            logger.warning("VISION TRACKER: No API key found — audio alerts disabled.")
            self.client = None
        else:
            self.client = genai.Client(api_key=self.api_key)
            logger.info("VISION TRACKER: Ready.")

        # Primary: gemini-2.0-flash has ~30 RPM on free tier — much better
        self.models_to_try = [
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
        ]
        self.current_model_idx = 0

        # ── Audio queue (Windows COM-safe long-lived thread) ──────────────────
        self.audio_queue: queue.Queue[str | None] = queue.Queue(maxsize=2)
        self._audio_thread = threading.Thread(target=self._audio_worker, daemon=True)
        self._audio_thread.start()

        # ── Repeat-alert thread ───────────────────────────────────────────────
        self._repeat_thread = threading.Thread(target=self._repeat_alert_worker, daemon=True)
        self._repeat_thread.start()

        logger.info("VISION TRACKER: Threads started. Scan every %.0fs, repeat every %.0fs.",
                    self.interval_seconds, self.REPEAT_INTERVAL)

    # ─────────────────────────────────────────────────────────────────────────
    # Audio worker
    # ─────────────────────────────────────────────────────────────────────────
    def _audio_worker(self) -> None:
        """Long-lived pyttsx3 thread — avoids Windows COM re-init overhead."""
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass

        engine = None
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 150)
            # Prefer a natural voice if available
            for v in engine.getProperty("voices"):
                if "zira" in v.name.lower() or "david" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break

            while True:
                text = self.audio_queue.get()
                if text is None:
                    break
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as exc:
                    logger.error("TTS playback error: %s", exc)
        except Exception as exc:
            logger.error("TTS init error: %s", exc)
        finally:
            try:
                import pythoncom
                pythoncom.CoUninitialize()
            except ImportError:
                pass

    # ─────────────────────────────────────────────────────────────────────────
    # Repeat-alert worker
    # ─────────────────────────────────────────────────────────────────────────
    def _repeat_alert_worker(self) -> None:
        """
        Fires every second, re-speaks the active warning every REPEAT_INTERVAL
        seconds as long as _danger_active is True.
        The alarm does NOT stop until SAFE_THRESHOLD consecutive SAFE API
        responses have been received — so a single misclassified frame
        cannot silence it.
        """
        while True:
            time.sleep(1)
            if self._danger_active and self._last_issue:
                now = time.time()
                if now - self._last_spoken_time >= self.REPEAT_INTERVAL:
                    self._enqueue_speech(f"Warning! {self._last_issue}. Please evacuate immediately.")
                    self._last_spoken_time = now

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────
    def analyze_async(self, frame: np.ndarray) -> None:
        """Called each frame from the pipeline — rate-limited by interval_seconds."""
        if not self.client:
            return

        now = time.time()
        if now - self.last_analysis_time < self.interval_seconds:
            return

        with self._lock:
            if self.is_analyzing:
                return
            self.is_analyzing = True
            self.last_analysis_time = now

        threading.Thread(
            target=self._perform_analysis,
            args=(frame.copy(),),
            daemon=True
        ).start()

    # ─────────────────────────────────────────────────────────────────────────
    # Gemini analysis (runs in background thread)
    # ─────────────────────────────────────────────────────────────────────────
    def _perform_analysis(self, frame: np.ndarray) -> None:
        try:
            small = cv2.resize(frame, (512, 384))
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                return

            img_bytes = buf.tobytes()
            text_data = ""

            for _ in range(len(self.models_to_try)):
                model = self.models_to_try[self.current_model_idx]
                try:
                    resp = self.client.models.generate_content(
                        model=model,
                        contents=[
                            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                            HAZARD_PROMPT,
                        ],
                    )
                    text_data = resp.text.replace("```json", "").replace("```", "").strip()
                    logger.info("VISION [%s]: %s", model, text_data[:100])
                    break
                except Exception as exc:
                    msg = str(exc)
                    if "429" in msg or "quota" in msg.lower() or "exhausted" in msg.lower():
                        logger.warning("VISION: 429 on %s — rotating model, sleeping 3s.", model)
                        time.sleep(3)
                    else:
                        logger.warning("VISION: %s failed: %s — rotating.", model, exc)
                    self.current_model_idx = (self.current_model_idx + 1) % len(self.models_to_try)

            if not text_data:
                self.last_analysis_time = time.time() + 20.0  # 20s penalty backoff
                logger.error("VISION: All models failed. Backing off 20s.")
                return

            # Persist raw output for any other dashboards consuming status.json
            try:
                from utils.config import Config
                cfg = Config.get()
                export_dir = cfg["dashboard"].get("export_dir", "exports")
                with open(f"{export_dir}/status.json", "w") as f:
                    f.write(text_data)
                cv2.imwrite(f"{export_dir}/current_frame.jpg", small)
            except IOError:
                pass

            # ── Parse and update danger state ─────────────────────────────────
            try:
                chunk = text_data
                if "{" in chunk and "}" in chunk:
                    chunk = chunk[chunk.find("{"):chunk.rfind("}") + 1]
                data = json.loads(chunk)
            except json.JSONDecodeError:
                logger.error("VISION: JSON parse failed. Raw: %s", text_data)
                return

            status = data.get("status", "SAFE")
            issue  = data.get("issue", "").strip()

            if status == "DANGER" and issue:
                # ── Danger detected ───────────────────────────────────────────
                self._safe_count = 0          # reset safe counter
                prev_active = self._danger_active
                self._danger_active = True
                self._last_issue = issue

                if not prev_active:
                    # Brand-new alert — speak immediately
                    self._enqueue_speech(f"Danger detected! {issue}. Take immediate action!")
                    self._last_spoken_time = time.time()
                    logger.warning("VISION ALERT (new): %s", issue)
                else:
                    # Ongoing — repeat worker handles speaking; just update issue text
                    logger.warning("VISION ALERT (ongoing): %s", issue)

                self._log_incident(issue)

            else:
                # ── Safe reading ──────────────────────────────────────────────
                if self._danger_active:
                    self._safe_count += 1
                    logger.info("VISION: SAFE reading %d/%d before clearing alarm.",
                                self._safe_count, SAFE_THRESHOLD)
                    if self._safe_count >= SAFE_THRESHOLD:
                        logger.info("VISION: Alarm cleared — %d consecutive SAFE readings.", SAFE_THRESHOLD)
                        self._danger_active = False
                        self._last_issue    = ""
                        self._safe_count    = 0

        except Exception as exc:
            logger.error("VISION: Unexpected error: %s", exc)
        finally:
            with self._lock:
                self.is_analyzing = False

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _enqueue_speech(self, text: str) -> None:
        """Non-blocking put; drop if queue is full to avoid piling up stale alerts."""
        try:
            self.audio_queue.put_nowait(text)
        except queue.Full:
            pass  # audio worker is still busy — skip this repeat

    def _log_incident(self, issue_text: str) -> None:
        log_file = "incident_log.json"
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "issue": issue_text,
            "location": "Live Broadcast",
        }
        history = []
        if os.path.exists(log_file):
            try:
                with open(log_file) as f:
                    history = json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        history.append(entry)
        try:
            with open(log_file, "w") as f:
                json.dump(history, f, indent=4)
        except IOError:
            pass
