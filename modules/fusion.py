"""
fusion.py — Weighted fusion of all four modalities.

Runs in a background thread. Every N seconds it reads the latest values
from each modality queue, computes a weighted unified emotion, and
broadcasts the result via Flask-SocketIO.
"""

import time
import threading
import queue
import collections

from config import settings
from utils.logger import get_logger

logger = get_logger("fusion")


def _sanitize(obj):
    """Recursively convert numpy types to Python native for JSON serialization."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_sanitize(i) for i in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

# E-learning emotion labels
EMOTIONS = ["engaged", "confused", "bored", "frustrated", "neutral"]

# Special eye-tracking states that override the unified emotion
EYE_OVERRIDE_STATES = {"sleepy", "away"}


def _get_latest(q: queue.Queue):
    """Drain queue and return the most recent item, or None."""
    latest = None
    while True:
        try:
            latest = q.get_nowait()
        except queue.Empty:
            break
    return latest


def _weighted_fusion(modalities: dict, weights: dict) -> tuple:
    """
    Compute unified emotion from available modalities using weighted voting.

    Args:
        modalities: {"face": payload|None, "eye": payload|None, ...}
        weights:    {"face": 0.30, "eye": 0.25, "voice": 0.25, "text": 0.20}

    Returns:
        (unified_emotion, confidence)
    """
    # Determine which modalities are available
    available = {k: v for k, v in modalities.items() if v is not None}

    if not available:
        return "neutral", 0.0

    # Redistribute weights of unavailable modalities equally
    active_weights = {}
    missing_weight = sum(weights[k] for k in weights if k not in available)
    extra_per = missing_weight / len(available) if available else 0

    for k in available:
        active_weights[k] = weights.get(k, 0.25) + extra_per

    # Eye tracking override: if sleepy or away, heavily bias toward that
    eye_data = available.get("eye")
    if eye_data and eye_data.get("attention") in EYE_OVERRIDE_STATES:
        attention = eye_data["attention"]
        if attention == "sleepy":
            return "bored", 0.85
        elif attention == "away":
            return "neutral", 0.30

    # Weighted emotion scores
    emotion_scores = {e: 0.0 for e in EMOTIONS}

    for modality_key, payload in available.items():
        w = active_weights.get(modality_key, 0.25)

        if modality_key == "eye":
            # Map eye attention to emotion
            att = payload.get("attention", "attentive")
            att_map = {
                "attentive": "engaged",
                "distracted": "bored",
                "thinking": "confused",
                "reading": "neutral",
                "drowsy": "bored",
                "sleepy": "bored",
                "away": "neutral",
            }
            emo = att_map.get(att, "neutral")
        else:
            emo = payload.get("emotion", "neutral")

        conf = payload.get("confidence", 0.5)

        if emo in emotion_scores:
            emotion_scores[emo] += w * conf

    # Pick the emotion with the highest weighted score
    best_emotion = max(emotion_scores, key=emotion_scores.get)
    best_score = emotion_scores[best_emotion]

    # Normalise confidence to 0-1 range
    total = sum(emotion_scores.values())
    confidence = best_score / total if total > 0 else 0.5

    return best_emotion, round(confidence, 2)


def fusion_worker(
    face_queue: queue.Queue,
    eye_queue: queue.Queue,
    voice_queue: queue.Queue,
    text_queue: queue.Queue,
    stop_event: threading.Event,
    socketio=None,
    history: list = None,
):
    """
    Background worker — fuses modalities and broadcasts unified emotion.
    """
    interval = settings.get("fusion_interval", 5)
    weights = settings.get("fusion_weights", {
        "face": 0.30, "eye": 0.25, "voice": 0.25, "text": 0.20,
    })

    if history is None:
        history = []

    # Keep the last known values for each modality
    last_face = None
    last_eye = None
    last_voice = None
    last_text = None

    logger.info("Fusion engine started (interval=%ds, weights=%s)", interval, weights)

    try:
        while not stop_event.is_set():
            # Read latest from each queue
            face_val = _get_latest(face_queue)
            eye_val = _get_latest(eye_queue)
            voice_val = _get_latest(voice_queue)
            text_val = _get_latest(text_queue)

            # Update last-known values
            if face_val is not None:
                last_face = face_val
            if eye_val is not None:
                last_eye = eye_val
            if voice_val is not None:
                last_voice = voice_val
            if text_val is not None:
                last_text = text_val

            modalities = {
                "face": last_face,
                "eye": last_eye,
                "voice": last_voice,
                "text": last_text,
            }

            unified_emotion, confidence = _weighted_fusion(modalities, weights)

            now = time.time()

            payload = {
                "unified_emotion": unified_emotion,
                "confidence": round(confidence, 2),
                "face": last_face,
                "eye": last_eye,
                "voice": last_voice,
                "text": last_text,
                "timestamp": now,
            }

            # Sanitize numpy types for JSON serialization
            payload = _sanitize(payload)

            # Append to rolling history (max 720 = 1 hour at 5 s intervals)
            history.append(payload)
            if len(history) > 720:
                history.pop(0)

            # Broadcast to dashboard via SocketIO
            if socketio is not None:
                try:
                    socketio.emit("emotions", payload, namespace="/")
                except Exception as e:
                    logger.warning("SocketIO emit failed: %s", e)

            logger.debug(
                "Fusion → %s (%.0f%%) | face=%s eye=%s voice=%s text=%s",
                unified_emotion,
                confidence * 100,
                last_face.get("emotion") if last_face else "—",
                last_eye.get("attention") if last_eye else "—",
                last_voice.get("emotion") if last_voice else "—",
                last_text.get("emotion") if last_text else "—",
            )

            # Wait for next cycle
            for _ in range(int(interval * 10)):
                if stop_event.is_set():
                    break
                time.sleep(0.1)

    finally:
        logger.info("Fusion engine stopped.")
