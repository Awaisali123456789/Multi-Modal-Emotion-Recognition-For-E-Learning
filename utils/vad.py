"""
vad.py — Voice Activity Detection + Audio Preprocessing helpers.

Provides:
  - Energy-threshold VAD to decide if audio contains speech
  - Noise gate to suppress background noise
  - Silence trimming to focus Whisper on actual speech
  - Audio normalization for consistent Whisper input levels
"""

import numpy as np
import librosa


def is_speech(audio_data: np.ndarray, sr: int = 16000, threshold: float = 0.01) -> bool:
    """
    Determine if an audio chunk contains speech by comparing its
    RMS energy against a threshold.

    Args:
        audio_data: 1-D numpy array of audio samples (float32, mono)
        sr:         sample rate (default 16 000 Hz — Whisper's native rate)
        threshold:  minimum RMS energy to consider the chunk as speech

    Returns:
        True if the chunk likely contains speech, False otherwise.
    """
    if audio_data is None or len(audio_data) == 0:
        return False

    # Compute RMS energy over the entire chunk
    rms = librosa.feature.rms(y=audio_data.astype(np.float32), frame_length=2048, hop_length=512)
    mean_rms = float(np.mean(rms))

    return mean_rms >= threshold


def get_rms_energy(audio_data: np.ndarray) -> float:
    """Return the mean RMS energy of the audio chunk."""
    if audio_data is None or len(audio_data) == 0:
        return 0.0
    rms = librosa.feature.rms(y=audio_data.astype(np.float32), frame_length=2048, hop_length=512)
    return float(np.mean(rms))


def apply_noise_gate(audio: np.ndarray, sr: int = 16000, threshold_db: float = -40.0) -> np.ndarray:
    """
    Apply a simple noise gate: samples below the threshold are attenuated.
    This helps reduce constant background noise (fan, AC, etc.) before
    sending audio to Whisper.

    Args:
        audio:        1-D float32 audio array
        sr:           sample rate
        threshold_db: gate threshold in dB (samples below this are suppressed)

    Returns:
        Noise-gated audio array
    """
    if audio is None or len(audio) == 0:
        return audio

    audio = audio.astype(np.float32)

    # Compute frame-level RMS energy
    frame_length = 2048
    hop_length = 512
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]

    # Convert threshold from dB to linear
    threshold_linear = librosa.db_to_amplitude(threshold_db)

    # Create a per-frame gate mask (1 = pass, 0 = suppress)
    gate_mask = (rms >= threshold_linear).astype(np.float32)

    # Smooth the mask to avoid harsh cuts (apply a small moving average)
    kernel_size = 5
    if len(gate_mask) > kernel_size:
        kernel = np.ones(kernel_size) / kernel_size
        gate_mask = np.convolve(gate_mask, kernel, mode='same')
        gate_mask = np.clip(gate_mask, 0.0, 1.0)

    # Expand mask from frame-level to sample-level
    sample_mask = np.repeat(gate_mask, hop_length)

    # Trim or pad to match audio length
    if len(sample_mask) < len(audio):
        sample_mask = np.pad(sample_mask, (0, len(audio) - len(sample_mask)), constant_values=1.0)
    else:
        sample_mask = sample_mask[:len(audio)]

    return audio * sample_mask


def trim_silence(audio: np.ndarray, sr: int = 16000, top_db: float = 25.0) -> np.ndarray:
    """
    Trim leading and trailing silence from an audio chunk.
    Uses librosa's trim function internally.

    Args:
        audio:   1-D float32 audio array
        sr:      sample rate
        top_db:  threshold in dB below peak to consider as silence

    Returns:
        Trimmed audio array (may be shorter than input)
    """
    if audio is None or len(audio) == 0:
        return audio

    trimmed, _ = librosa.effects.trim(audio.astype(np.float32), top_db=top_db)

    # Return original if trimming removed everything
    if len(trimmed) < sr * 0.3:  # less than 0.3 seconds
        return audio

    return trimmed


def normalize_audio(audio: np.ndarray, target_peak: float = 0.9) -> np.ndarray:
    """
    Normalize audio amplitude to a target peak level.
    This ensures consistent input levels for Whisper regardless
    of how far the speaker is from the microphone.

    Args:
        audio:       1-D float32 audio array
        target_peak: desired peak amplitude (0.0 to 1.0)

    Returns:
        Normalized audio array
    """
    if audio is None or len(audio) == 0:
        return audio

    audio = audio.astype(np.float32)
    peak = np.max(np.abs(audio))

    if peak < 1e-6:  # essentially silent
        return audio

    return audio * (target_peak / peak)


def apply_highpass_filter(audio: np.ndarray, sr: int = 16000, cutoff_hz: float = 80.0) -> np.ndarray:
    """
    Apply a highpass filter to remove low-frequency rumble/hum.
    Uses a simple first-order IIR filter.

    Args:
        audio:      1-D float32 audio array
        sr:         sample rate
        cutoff_hz:  cutoff frequency in Hz

    Returns:
        Filtered audio array
    """
    if audio is None or len(audio) == 0:
        return audio

    # Simple first-order highpass:  y[n] = alpha * (y[n-1] + x[n] - x[n-1])
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)

    filtered = np.zeros_like(audio, dtype=np.float32)
    filtered[0] = audio[0]
    for i in range(1, len(audio)):
        filtered[i] = alpha * (filtered[i - 1] + audio[i] - audio[i - 1])

    return filtered
