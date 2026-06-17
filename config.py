"""
config.py — Loads settings from config.yaml and .env
Provides a central `settings` dict used by all modules.
"""

import os
import yaml
from dotenv import load_dotenv

# Load .env file into environment variables
load_dotenv()

# ── Default configuration (fallback if config.yaml is missing) ───────────────
DEFAULTS = {
    "webcam_device_index": 0,
    "frame_process_interval": 2,
    "ear_threshold": 0.25,
    "gaze_sensitivity": 0.15,
    "sleepiness_threshold": 2,
    "audio_chunk_duration": 5,
    "vad_energy_threshold": 0.01,
    "whisper_model_size": "tiny",
    "use_faster_whisper": False,
    "text_batch_interval": 30,
    "keyword_triggers": [
        "I don't understand",
        "can you repeat",
        "I'm confused",
        "what does that mean",
        "I'm lost",
        "I don't get it",
        "this is hard",
        "too fast",
    ],
    "fusion_weights": {
        "face": 0.30,
        "eye": 0.25,
        "voice": 0.25,
        "text": 0.20,
    },
    "fusion_interval": 5,
    "dashboard_port": 8000,
    "session_log_directory": "logs",
}


def load_config() -> dict:
    """Load configuration from config.yaml, falling back to DEFAULTS."""
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")

    cfg = dict(DEFAULTS)  # start with defaults

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            file_cfg = yaml.safe_load(f) or {}
        cfg.update(file_cfg)

    # Inject secrets from environment
    cfg["pollinations_api_key"] = os.getenv("POLLINATIONS_API_KEY", "")

    # Validate fusion weights sum to 1.0
    weights = cfg.get("fusion_weights", DEFAULTS["fusion_weights"])
    total = sum(weights.values())
    if abs(total - 1.0) > 0.01:
        print(f"[WARNING] Fusion weights sum to {total}, normalising to 1.0")
        for k in weights:
            weights[k] /= total
        cfg["fusion_weights"] = weights

    return cfg


# Module-level settings dict — import this everywhere
settings = load_config()
