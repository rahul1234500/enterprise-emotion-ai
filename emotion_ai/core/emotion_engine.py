# core/emotion_engine.py

import time
import threading
import numpy as np
from deepface import DeepFace
from typing import Dict, Optional
from utils.logger import get_logger
from utils.config import config

logger = get_logger("EmotionEngine")

class EmotionEngine:
    """
    Wraps DeepFace for emotion classification.
    DeepFace uses a trained CNN (FER2013-based) internally.
    """

    EMOTION_EMOJI = {
        "happy": "😊",
        "sad": "😢",
        "angry": "😠",
        "neutral": "😐",
        "fear": "😨",
        "surprise": "😲",
        "disgust": "🤢",
        "confused": "😕"
    }

    def __init__(self):
        self._lock = threading.RLock()
        logger.info("Loading EmotionEngine (DeepFace CNN)...")
        # Warm-up call to load model weights into memory
        self._warmup()
        logger.info("EmotionEngine ready.")

    def _warmup(self):
        """Force-load model weights on startup."""
        try:
            dummy = np.zeros((48, 48, 3), dtype=np.uint8)
            with self._lock:
                DeepFace.analyze(
                    dummy,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True
                )
        except Exception:
            pass  # Expected on pure dummy image

    def predict(self, face_roi_bgr: np.ndarray) -> Optional[Dict]:
        """
        Returns:
            {
              "dominant_emotion": str,
              "confidence": float,
              "all_scores": dict,
              "emoji": str,
              "inference_ms": float
            }
        """
        with self._lock:
            try:
                t0 = time.time()

                result = DeepFace.analyze(
                    face_roi_bgr,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True
                )

                elapsed = time.time() - t0

                # DeepFace returns list
                if isinstance(result, list):
                    result = result[0]

                emotion_scores: dict = result["emotion"]   # {emotion: score}
                dominant = result["dominant_emotion"]
                confidence = emotion_scores[dominant] / 100.0  # normalize to 0-1

                if confidence < config.FALLBACK_THRESHOLD:
                    logger.warning(
                        f"Low confidence ({confidence:.2f}) → fallback to neutral"
                    )
                    dominant = "neutral"

                return {
                    "dominant_emotion": dominant,
                    "confidence": round(confidence, 3),
                    "all_scores": {
                        k: round(v / 100, 3)
                        for k, v in emotion_scores.items()
                    },
                    "emoji": self.EMOTION_EMOJI.get(dominant, "❓"),
                    "inference_ms": round(elapsed * 1000, 2)
                }

            except Exception as e:
                logger.error(f"Emotion prediction failed: {e}")
                return None