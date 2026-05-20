# utils/config.py

"""
Centralized configuration for Emotion AI.
Values are loaded from environment variables with sensible defaults.
Supports .env files via python-dotenv.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

# Load .env if present (no-op if python-dotenv not installed)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass


def _env_int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


def _env_float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)


# ──────────────────────────────────────────────────────────
# Project Paths (auto-created)
# ──────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent  # emotion_ai/
_LOG_DIR = _PROJECT_ROOT / "logs"
_MODELS_DIR = _PROJECT_ROOT / "models"
_DATA_DIR = _PROJECT_ROOT / "data"

for _dir in [_LOG_DIR, _MODELS_DIR, _DATA_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────
# Configuration Dataclass
# ──────────────────────────────────────────────────────────

@dataclass
class Config:
    """Application-wide configuration. Override any value via env vars."""

    # ── Paths ────────────────────────────────────────────
    PROJECT_ROOT: Path = _PROJECT_ROOT
    LOG_DIR: Path = _LOG_DIR
    MODELS_DIR: Path = _MODELS_DIR
    DATA_DIR: Path = _DATA_DIR

    # ── Camera ───────────────────────────────────────────
    CAMERA_INDEX: int = _env_int("CAMERA_INDEX", 0)
    FRAME_WIDTH: int = _env_int("FRAME_WIDTH", 640)
    FRAME_HEIGHT: int = _env_int("FRAME_HEIGHT", 480)
    TARGET_FPS: int = _env_int("TARGET_FPS", 30)

    # ── Detection Thresholds ─────────────────────────────
    FACE_DETECTION_CONFIDENCE: float = _env_float("FACE_DETECTION_CONFIDENCE", 0.50)
    EMOTION_CONFIDENCE_THRESHOLD: float = _env_float("EMOTION_CONFIDENCE_THRESHOLD", 0.88)
    FALLBACK_THRESHOLD: float = _env_float("FALLBACK_THRESHOLD", 0.60)

    # ── Display ──────────────────────────────────────────
    BOX_COLOR: Tuple[int, int, int] = (0, 255, 0)
    TEXT_COLOR: Tuple[int, int, int] = (255, 255, 255)
    FONT_SCALE: float = 0.7
    THICKNESS: int = 2

    # ── API ──────────────────────────────────────────────
    API_HOST: str = _env_str("API_HOST", "0.0.0.0")
    API_PORT: int = _env_int("API_PORT", 8000)
    WEBSOCKET_HOST: str = _env_str("WEBSOCKET_HOST", "0.0.0.0")
    WEBSOCKET_PORT: int = _env_int("WEBSOCKET_PORT", 8001)

    # ── Inference Optimization ───────────────────────────
    INFERENCE_INTERVAL: int = _env_int("INFERENCE_INTERVAL", 5)
    BATCH_SIZE: int = _env_int("BATCH_SIZE", 4)
    MAX_WORKERS: int = _env_int("MAX_WORKERS", 4)

    # ── Memory (Vector DB) ───────────────────────────────
    MEMORY_INDEX_PATH: Path = _DATA_DIR / "memory"

    # ── Headless & Logging ───────────────────────────────
    HEADLESS: bool = False
    LOG_VERBOSE: bool = False

    # ── Emotions ─────────────────────────────────────────
    EMOTIONS: List[str] = field(default_factory=lambda: [
        "happy", "sad", "angry",
        "neutral", "fear", "surprise",
        "disgust", "confused",
    ])


config = Config()
# Ensure Memory path exists
config.MEMORY_INDEX_PATH.mkdir(parents=True, exist_ok=True)