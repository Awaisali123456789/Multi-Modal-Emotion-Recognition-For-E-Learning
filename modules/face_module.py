"""
face_module.py — Webcam capture + DeepFace emotion detection.

Runs in a background thread. Captures frames from the webcam at a
configurable interval and analyses facial emotions using DeepFace.
Shares captured frames with eye_module via a thread-safe container.
Supports runtime camera switching via switch_camera().
"""

import time
import threading
import queue
import pathlib
import cv2
from deepface import DeepFace

from config import settings
from utils.emotion_mapper import map_deepface_emotion, map_deepface_scores
from utils.logger import get_logger

logger = get_logger("face_module")


class SharedFrame:
    """Thread-safe container so eye_module can read the latest webcam frame
    without opening its own VideoCapture."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._timestamp = 0.0

    def update(self, frame, timestamp: float):
        with self._lock:
            self._frame = frame.copy() if frame is not None else None
            self._timestamp = timestamp

    def get(self):
        with self._lock:
            if self._frame is not None:
                return self._frame.copy(), self._timestamp
            return None, 0.0


# Module-level shared frame — imported by eye_module
shared_frame = SharedFrame()

# ── Camera management ──────────────────────────────────────────────
_switch_request = None  # set to an int index to trigger a camera switch
_cached_cameras = None  # cached camera list to avoid re-probing


def _probe_cameras(max_check: int = 5) -> list:
    """Probe camera indices 0..max_check (called once, cached)."""
    available = []
    for idx in range(max_check):
        for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ret, _ = cap.read()
                cap.release()
                if ret:
                    available.append({"index": idx, "name": f"Camera {idx}"})
                    break
            else:
                cap.release()
    return available


def list_cameras(max_check: int = 5) -> list:
    """Return cached list of available cameras (probed once at first call)."""
    global _cached_cameras
    if _cached_cameras is None:
        _cached_cameras = _probe_cameras(max_check)
    return _cached_cameras


def switch_camera(index: int):
    """Request the face worker to switch to a different camera index."""
    global _switch_request
    _switch_request = index
    logger.info("Camera switch requested -> device %d", index)


def _open_camera(index: int):
    """Open a camera — try DirectShow first, then default OpenCV backend."""
    # Try DirectShow (best for Windows)
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        # Fallback to default backend
        cap = cv2.VideoCapture(index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # Warm-up: discard a few frames
        for _ in range(5):
            cap.read()
        logger.info("Camera device %d opened successfully.", index)
    return cap


def face_worker(result_queue: queue.Queue, stop_event: threading.Event):
    """
    Background worker that continuously captures webcam frames,
    runs DeepFace emotion analysis, and pushes results to the queue.
    Never exits — waits for camera switch requests if no camera is open.
    """
    global _switch_request

    interval = settings.get("frame_process_interval", 2)
    cam_index = settings.get("webcam_device_index", 0)

    # Check if DeepFace model weights exist
    model_path = pathlib.Path.home() / ".deepface" / "weights" / "facial_expression_model_weights.h5"
    if model_path.exists():
        logger.info("DeepFace model weights found at %s", model_path)
    else:
        logger.warning("DeepFace model weights not found -- will download on first analysis (~30s)")

    # ── Try to open the initial camera ──────────────────────────────
    logger.info("Opening webcam (device %d)...", cam_index)
    cap = None
    for attempt in range(3):
        cap = _open_camera(cam_index)
        if cap.isOpened():
            break
        logger.warning("Camera open attempt %d/3 failed, retrying in 2s...", attempt + 1)
        cap.release()
        time.sleep(2)

    camera_ok = cap is not None and cap.isOpened()
    if camera_ok:
        logger.info("Face module started (interval=%ds)", interval)
    else:
        logger.warning("No camera available on startup. Waiting for camera switch from dashboard...")
        if cap is not None:
            cap.release()
        cap = None

    # Thread to continuously capture frames at high FPS and update shared_frame
    def _capture_loop():
        nonlocal cap, camera_ok
        while not stop_event.is_set():
            if _switch_request is not None:
                # Let the main thread handle the switch
                time.sleep(0.1)
                continue
            
            if not camera_ok or cap is None:
                time.sleep(0.5)
                continue
                
            ret, frame = cap.read()
            if ret:
                shared_frame.update(frame, time.time())
            else:
                time.sleep(0.1)

    capture_thread = threading.Thread(target=_capture_loop, daemon=True)
    capture_thread.start()

    # ── Main loop — runs DeepFace at interval intervals ──
    try:
        while not stop_event.is_set():

            # Check for camera switch requests
            if _switch_request is not None:
                new_index = _switch_request
                _switch_request = None
                logger.info("Switching camera to device %d...", new_index)
                if cap is not None:
                    cap.release()
                cap = _open_camera(new_index)
                camera_ok = cap.isOpened()
                if camera_ok:
                    logger.info("Camera switched to device %d successfully.", new_index)
                else:
                    logger.warning("Failed to open camera %d.", new_index)
                    cap.release()
                    cap = None
                continue

            # If no camera is open, just wait
            if not camera_ok or cap is None:
                time.sleep(1)
                continue

            frame, timestamp = shared_frame.get()
            if frame is None:
                time.sleep(0.5)
                continue

            try:
                results = DeepFace.analyze(
                    frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True,
                )

                if isinstance(results, list):
                    result = results[0]
                else:
                    result = results

                dominant = result.get("dominant_emotion", "neutral")
                emotion_scores = result.get("emotion", {})

                elearning_emotion = map_deepface_emotion(dominant)
                elearning_scores = map_deepface_scores(emotion_scores)
                confidence = round(elearning_scores.get(elearning_emotion, 50.0) / 100.0, 2)

                payload = {
                    "emotion": elearning_emotion,
                    "confidence": confidence,
                    "raw_emotion": dominant,
                    "scores": elearning_scores,
                    "timestamp": timestamp,
                }

                if result_queue.full():
                    try:
                        result_queue.get_nowait()
                    except queue.Empty:
                        pass
                result_queue.put(payload)

                logger.debug("Face -> %s (%.0f%%)", elearning_emotion, confidence * 100)

            except Exception as e:
                logger.warning("DeepFace analysis failed: %s", e)

            # Wait for the next interval, but check stop_event frequently
            for _ in range(int(interval * 10)):
                if stop_event.is_set() or _switch_request is not None:
                    break
                time.sleep(0.1)

    finally:
        camera_ok = False
        if cap is not None:
            cap.release()
        logger.info("Face module stopped, webcam released.")
