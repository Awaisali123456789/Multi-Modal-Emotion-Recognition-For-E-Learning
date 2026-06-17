"""
voice_module.py — Mic capture + Librosa acoustic feature extraction.

Runs in a background thread. Continuously captures audio in short chunks,
performs VAD, and extracts acoustic features for voice-based emotion
heuristics (pitch, energy, speech rate).

Note: Speech transcription is handled by the Web Speech API in the browser
(dashboard). This module only does acoustic analysis.
"""

import time
import threading
import queue
import numpy as np
import sounddevice as sd
import librosa

from config import settings
from utils.vad import is_speech, get_rms_energy
from utils.logger import get_logger

logger = get_logger("voice_module")

# Sample rate for audio analysis
ANALYSIS_SR = 16000


def _extract_voice_features(audio: np.ndarray, sr: int = ANALYSIS_SR) -> dict:
    """
    Extract acoustic features from an audio chunk:
      - mean pitch (F0)
      - RMS energy
      - MFCCs (13 coefficients)
      - estimated speech rate (onset count / duration)
    """
    features = {}

    # RMS energy
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)
    features["energy"] = float(np.mean(rms))

    # Pitch (F0 estimation using pyin)
    try:
        f0, voiced_flag, _ = librosa.pyin(
            audio, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
            sr=sr,
        )
        f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        features["pitch_mean"] = float(np.mean(f0_valid)) if len(f0_valid) > 0 else 0.0
        features["pitch_std"] = float(np.std(f0_valid)) if len(f0_valid) > 0 else 0.0
    except Exception:
        features["pitch_mean"] = 0.0
        features["pitch_std"] = 0.0

    # MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    features["mfccs_mean"] = np.mean(mfccs, axis=1).tolist()

    # Speech rate estimate (onsets per second)
    duration = len(audio) / sr
    try:
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
        onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
        features["speech_rate"] = len(onsets) / duration if duration > 0 else 0.0
    except Exception:
        features["speech_rate"] = 0.0

    return features


def _classify_voice_emotion(features: dict) -> tuple:
    """
    Heuristic rule-based voice emotion classifier.

    Returns (emotion_label, confidence).
    """
    pitch = features.get("pitch_mean", 0)
    pitch_std = features.get("pitch_std", 0)
    energy = features.get("energy", 0)
    rate = features.get("speech_rate", 0)

    # High pitch + high energy → excited / frustrated
    if pitch > 250 and energy > 0.05:
        return "frustrated", 0.60

    # Low energy + slow rate → bored / disengaged
    if energy < 0.02 and rate < 2.0:
        return "bored", 0.55

    # Irregular pitch + mid energy → confused
    if pitch_std > 50 and 0.02 <= energy <= 0.06:
        return "confused", 0.50

    # Stable pitch + moderate energy → engaged / neutral
    if pitch_std < 30 and energy > 0.02:
        return "engaged", 0.55

    return "neutral", 0.45


def voice_worker(
    result_queue: queue.Queue,
    transcript_queue: queue.Queue,
    stop_event: threading.Event,
):
    """
    Background worker — captures mic audio, runs VAD, extracts acoustic
    features, and classifies voice emotion.

    Transcription is handled by the browser's Web Speech API.
    """
    chunk_dur = settings.get("audio_chunk_duration", 5)
    vad_thresh = settings.get("vad_energy_threshold", 0.01)

    # Check microphone
    try:
        test = sd.query_devices(kind="input")
        logger.info("Microphone detected: %s", test["name"])
    except Exception as e:
        logger.error("No microphone available: %s — voice module exiting.", e)
        return

    logger.info("Voice module started (chunk=%ds, VAD thresh=%.3f)", chunk_dur, vad_thresh)

    try:
        while not stop_event.is_set():
            try:
                # Record audio chunk
                audio = sd.rec(
                    int(chunk_dur * ANALYSIS_SR),
                    samplerate=ANALYSIS_SR,
                    channels=1,
                    dtype="float32",
                )
                sd.wait()
                audio = audio.flatten()

            except Exception as e:
                logger.warning("Mic recording failed: %s", e)
                time.sleep(1)
                continue

            if stop_event.is_set():
                break

            # VAD check
            if not is_speech(audio, sr=ANALYSIS_SR, threshold=vad_thresh):
                logger.debug("Voice → silence (skipped)")
                continue

            timestamp = time.time()

            # Extract acoustic features
            features = _extract_voice_features(audio, sr=ANALYSIS_SR)
            emotion, confidence = _classify_voice_emotion(features)

            voice_payload = {
                "emotion": emotion,
                "confidence": round(confidence, 2),
                "features": {
                    "pitch": round(features.get("pitch_mean", 0), 1),
                    "energy": round(features.get("energy", 0), 4),
                    "speech_rate": round(features.get("speech_rate", 0), 1),
                },
                "timestamp": timestamp,
            }

            if result_queue.full():
                try: result_queue.get_nowait()
                except queue.Empty: pass
            result_queue.put(voice_payload)

            logger.debug("Voice → %s (%.0f%%)", emotion, confidence * 100)

    finally:
        logger.info("Voice module stopped.")
