"""
eye_module.py — MediaPipe gaze + eye state + blink tracking.

Runs in a background thread. Reads shared frames from face_module
(no second VideoCapture) and uses MediaPipe FaceLandmarker (Tasks API)
to track:
  - Gaze direction (left / right / up / down / center)
  - Eye openness (open / half-open / closed)
  - Blink rate (per minute)
  - Attention classification (attentive / distracted / thinking / reading / drowsy / sleepy / away)
"""

import os
import time
import threading
import queue
import collections
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import settings
from utils.logger import get_logger

logger = get_logger("eye_module")

# ── MediaPipe landmark indices (same as legacy 478 landmarks) ───────
# Right eye landmarks (6-point EAR)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
# Left eye landmarks (6-point EAR)
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# Iris landmarks (landmarks 468-477, available with FaceLandmarker)
RIGHT_IRIS = [468, 469, 470, 471, 472]
LEFT_IRIS = [473, 474, 475, 476, 477]

# Eye corner landmarks for gaze calculation
RIGHT_EYE_INNER = 133
RIGHT_EYE_OUTER = 33
LEFT_EYE_INNER = 362
LEFT_EYE_OUTER = 263


def _ear(landmarks, eye_indices, w, h):
    """Compute Eye Aspect Ratio for one eye."""
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    # Vertical distances
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    # Horizontal distance
    h1 = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    if h1 == 0:
        return 0.0
    return (v1 + v2) / (2.0 * h1)


def _iris_position(landmarks, iris_indices, inner_idx, outer_idx, w, h):
    """
    Compute iris center position relative to eye corners.
    Returns (horizontal_ratio, vertical_ratio) where:
      - horizontal: 0.0 = outer corner, 1.0 = inner corner, 0.5 = center
      - vertical: relative iris Y position vs eye center
    """
    # Check if iris landmarks exist
    if len(landmarks) <= max(iris_indices):
        return 0.5, 0.5

    iris_pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in iris_indices]
    iris_center = np.mean(iris_pts, axis=0)

    inner = np.array([landmarks[inner_idx].x * w, landmarks[inner_idx].y * h])
    outer = np.array([landmarks[outer_idx].x * w, landmarks[outer_idx].y * h])

    eye_width = np.linalg.norm(inner - outer)
    if eye_width == 0:
        return 0.5, 0.5

    # Horizontal ratio along the eye width
    h_ratio = np.dot(iris_center - outer, inner - outer) / (eye_width ** 2)

    # Vertical: compare iris Y to midpoint Y of eye corners
    mid_y = (inner[1] + outer[1]) / 2.0
    eye_height = eye_width * 0.4  # approximate
    v_ratio = 0.5 + (iris_center[1] - mid_y) / eye_height if eye_height > 0 else 0.5

    return float(h_ratio), float(v_ratio)


def eye_worker(result_queue: queue.Queue, stop_event: threading.Event):
    """Background worker — processes shared frames for eye tracking."""

    from modules.face_module import shared_frame  # import here to avoid circular

    # hardcode a fast interval to accurately catch human blinks (average blink ~0.1 - 0.4s)
    interval = 0.1
    ear_thresh = settings.get("ear_threshold", 0.25)
    gaze_sens = settings.get("gaze_sensitivity", 0.15)
    sleepy_secs = settings.get("sleepiness_threshold", 2)

    # ── Initialize FaceLandmarker (Tasks API) ────────────────────────
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "face_landmarker.task")

    if not os.path.exists(model_path):
        logger.error("FaceLandmarker model not found at %s — eye module exiting.", model_path)
        return

    logger.info("Initialising MediaPipe FaceLandmarker (Tasks API)...")

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    # Blink tracking — rolling 60-second window
    blink_times = collections.deque()
    was_blink = False                  # previous-frame blink state
    eyes_closed_since = None           # timestamp when eyes first closed

    logger.info("Eye module started (interval=%ds, EAR thresh=%.2f)", interval, ear_thresh)

    try:
        while not stop_event.is_set():
            frame, ts = shared_frame.get()

            if frame is None:
                time.sleep(0.2)
                continue

            h, w, _ = frame.shape
            rgb = frame[:, :, ::-1]  # BGR → RGB

            # Convert to mediapipe.Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.copy())

            # Detect face landmarks
            result = landmarker.detect(mp_image)

            now = time.time()

            if not result.face_landmarks or len(result.face_landmarks) == 0:
                # No face detected — student may be away
                payload = {
                    "gaze": "unknown",
                    "eye_state": "not_detected",
                    "blink_rate": 0,
                    "attention": "away",
                    "confidence": 0.3,
                    "timestamp": now,
                }
                if result_queue.full():
                    try: result_queue.get_nowait()
                    except queue.Empty: pass
                result_queue.put(payload)
                logger.debug("Eye -> away (no face detected)")
                time.sleep(interval)
                continue

            lm = result.face_landmarks[0]  # list of NormalizedLandmark

            # ── EAR ──────────────────────────────────────────────────
            left_ear = _ear(lm, LEFT_EYE, w, h)
            right_ear = _ear(lm, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0

            # Blink detection
            is_blink = avg_ear < ear_thresh
            if is_blink and not was_blink:
                blink_times.append(now)
            was_blink = is_blink

            # Purge blink timestamps older than 60 s
            while blink_times and blink_times[0] < now - 60:
                blink_times.popleft()
            blink_rate = len(blink_times)

            # Eye state classification
            if avg_ear < ear_thresh * 0.7:
                eye_state = "closed"
            elif avg_ear < ear_thresh:
                eye_state = "half_open"
            else:
                eye_state = "open"

            # Prolonged closure -> sleepy
            if eye_state in ("closed", "half_open"):
                if eyes_closed_since is None:
                    eyes_closed_since = now
            else:
                eyes_closed_since = None

            prolonged_closed = (
                eyes_closed_since is not None
                and (now - eyes_closed_since) >= sleepy_secs
            )

            # ── Gaze direction ───────────────────────────────────────
            has_iris = len(lm) > 477
            if has_iris:
                rh, rv = _iris_position(lm, RIGHT_IRIS, RIGHT_EYE_INNER, RIGHT_EYE_OUTER, w, h)
                lh, lv = _iris_position(lm, LEFT_IRIS, LEFT_EYE_INNER, LEFT_EYE_OUTER, w, h)
                h_ratio = (rh + lh) / 2.0
                v_ratio = (rv + lv) / 2.0
            else:
                # No iris landmarks — use basic heuristic from eye corners
                h_ratio = 0.5
                v_ratio = 0.5

            if h_ratio < 0.5 - gaze_sens:
                gaze = "right"      # mirrored in webcam
            elif h_ratio > 0.5 + gaze_sens:
                gaze = "left"
            elif v_ratio < 0.5 - gaze_sens:
                gaze = "up"
            elif v_ratio > 0.5 + gaze_sens:
                gaze = "down"
            else:
                gaze = "center"

            # ── Attention classification ─────────────────────────────
            if prolonged_closed:
                attention = "sleepy"
                confidence = 0.90
            elif eye_state == "half_open" or blink_rate > 25:
                attention = "drowsy"
                confidence = 0.70
            elif gaze == "center" and eye_state == "open":
                attention = "attentive"
                confidence = 0.85
            elif gaze in ("left", "right"):
                attention = "distracted"
                confidence = 0.65
            elif gaze == "up":
                attention = "thinking"
                confidence = 0.55
            elif gaze == "down":
                attention = "reading"
                confidence = 0.55
            else:
                attention = "attentive"
                confidence = 0.60

            payload = {
                "gaze": gaze,
                "eye_state": eye_state,
                "blink_rate": blink_rate,
                "attention": attention,
                "confidence": round(confidence, 2),
                "timestamp": now,
            }

            if result_queue.full():
                try: result_queue.get_nowait()
                except queue.Empty: pass
            result_queue.put(payload)

            logger.debug(
                "Eye -> %s | gaze=%s | state=%s | blinks=%d/min",
                attention, gaze, eye_state, blink_rate,
            )

            # Wait for next cycle
            for _ in range(int(interval * 10)):
                if stop_event.is_set():
                    break
                time.sleep(0.1)

    finally:
        landmarker.close()
        logger.info("Eye module stopped.")
