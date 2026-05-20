# utils/logger.py

"""
Production-grade logging system for Emotion AI.
- Rotating file handler → logs/emotion_ai.log
- Colored console output for readability
- Configurable via LOG_LEVEL env var
"""

import os
import sys
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


# ──────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────

_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOG_FILE = _LOG_DIR / "emotion_ai.log"
_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
_MAX_BYTES = 5 * 1024 * 1024   # 5 MB per log file
_BACKUP_COUNT = 3               # Keep 3 rotated copies

# ANSI color codes for console output
_COLORS = {
    "DEBUG":    "\033[36m",   # Cyan
    "INFO":     "\033[32m",   # Green
    "WARNING":  "\033[33m",   # Yellow
    "ERROR":    "\033[31m",   # Red
    "CRITICAL": "\033[1;31m", # Bold Red
}
_RESET = "\033[0m"


# ──────────────────────────────────────────────────────────
# Custom Formatter
# ──────────────────────────────────────────────────────────

class _ColoredFormatter(logging.Formatter):
    """Adds ANSI colors to log level names in console output."""

    def __init__(self, fmt: str, datefmt: str = None, use_color: bool = True):
        super().__init__(fmt, datefmt)
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        if self.use_color:
            color = _COLORS.get(record.levelname, "")
            record.levelname = f"{color}{record.levelname:<8}{_RESET}"
        return super().format(record)


# ──────────────────────────────────────────────────────────
# Logger Factory
# ──────────────────────────────────────────────────────────

_initialized_loggers: dict = {}

def get_logger(name: str = "EmotionAI") -> logging.Logger:
    """
    Returns a configured logger instance.

    Args:
        name: Logger name (typically module or class name).

    Returns:
        logging.Logger with console + file handlers attached.

    Usage:
        from utils.logger import get_logger
        logger = get_logger("MyModule")
        logger.info("Hello world")
    """
    if name in _initialized_loggers:
        return _initialized_loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, _LOG_LEVEL, logging.INFO))
    logger.propagate = False

    # Avoid duplicate handlers on reimport
    if logger.handlers:
        _initialized_loggers[name] = logger
        return logger

    # ── Console Handler ──────────────────────────────────
    console_fmt = "%(asctime)s | %(levelname)s | %(name)-16s | %(message)s"
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(
        _ColoredFormatter(console_fmt, datefmt="%H:%M:%S")
    )
    logger.addHandler(console_handler)

    # ── File Handler (rotating) ──────────────────────────
    try:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            _LOG_FILE,
            maxBytes=_MAX_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_fmt = "%(asctime)s | %(levelname)-8s | %(name)-16s | %(message)s"
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(file_fmt, datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(file_handler)
    except OSError:
        logger.warning("Could not create log file — logging to console only.")

    _initialized_loggers[name] = logger
    return logger
