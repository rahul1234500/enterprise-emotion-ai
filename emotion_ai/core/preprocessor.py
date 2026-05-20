# core/preprocessor.py

import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger("Preprocessor")

class FramePreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Full frame preprocessing pipeline."""
        frame = self._resize(frame)
        frame = self._normalize_brightness(frame)
        return frame

    def preprocess_face(self, face_roi: np.ndarray) -> np.ndarray:
        """Preprocess a cropped face ROI for CNN input."""
        face = cv2.resize(face_roi, self.target_size)
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)  # grayscale for FER
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=-1)   # (224, 224, 1)
        face = np.expand_dims(face, axis=0)    # (1, 224, 224, 1)
        return face

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        return cv2.resize(frame, (640, 480))

    def _normalize_brightness(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge((l, a, b))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)