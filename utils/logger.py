"""
logger.py — Session logging to rotating file.

Logs only emotion labels and timestamps — never raw audio or video data.
"""

import os
import logging
from logging.handlers import RotatingFileHandler
from config import settings


def get_logger(name: str = "emotion_system") -> logging.Logger:
    """
    Create and return a configured logger with rotating file handler.
    
    Logs go to the session_log_directory defined in config.yaml.
    Each log file is capped at 5 MB with up to 3 backup rotations.
    """
    log_dir = settings.get("session_log_directory", "logs")
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, f"{name}.log")

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # Rotating file handler — 5 MB per file, keep 3 backups
    file_handler = RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)

    # Console handler — show INFO and above
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Formatter
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(fmt)
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
