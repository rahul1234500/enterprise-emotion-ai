# core/detector.py

"""
Robust face detector with dual-engine support:
  1. Primary:  MediaPipe Tasks BlazeFace (GPU-friendly, accurate)
  2. Fallback: OpenCV Haar Cascade (always available, CPU-based)

Both run automatically — if MediaPipe finds nothing, Haar is tried as backup.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from utils.logger import get_logger
from utils.config import config

logger = get_logger("FaceDetector")

# Path to the downloaded BlazeFace TFLite model
_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "blaze_face_short_range.tflite"


class FaceDetector:
    """
    Dual-engine face detector:
      - MediaPipe BlazeFace (primary)
      - OpenCV Haar Cascade (fallback)

    Automatically falls back to Haar if MediaPipe returns no detections.
    """

    def __init__(self):
        self._init_mediapipe()
        self._init_haar_cascade()
        logger.info("FaceDetector initialized (MediaPipe + Haar fallback).")

    # ──────────────────────────────────────────────────────
    # Initialization
    # ──────────────────────────────────────────────────────

    def _init_mediapipe(self):
        """Initialize MediaPipe Tasks face detector."""
        if not _MODEL_PATH.exists():
            logger.warning(
                f"BlazeFace model not found at {_MODEL_PATH}. "
                "MediaPipe detection disabled — using Haar cascade only."
            )
            self._mp_detector = None
            return

        base_options = mp_python.BaseOptions(
            model_asset_path=str(_MODEL_PATH)
        )
        options = mp_vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=config.FACE_DETECTION_CONFIDENCE,
            running_mode=mp_vision.RunningMode.IMAGE,
        )
        self._mp_detector = mp_vision.FaceDetector.create_from_options(options)
        logger.info("MediaPipe BlazeFace loaded.")

    def _init_haar_cascade(self):
        """Initialize OpenCV Haar cascade as fallback detector."""
        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(haar_path)
        if self._haar.empty():
            logger.error("Haar cascade failed to load!")
            self._haar = None
        else:
            logger.info("Haar cascade fallback loaded.")

    # ──────────────────────────────────────────────────────
    # Detection
    # ──────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in a BGR frame.
        Tries MediaPipe first, falls back to Haar cascade if no faces found.

        Returns:
            List of bounding boxes: [(x, y, w, h), ...]
        """
        boxes = []

        # ── Primary: MediaPipe ────────────────────────────
        if self._mp_detector is not None:
            boxes = self._detect_mediapipe(frame)

        # ── Fallback: Haar cascade ────────────────────────
        if not boxes and self._haar is not None:
            boxes = self._detect_haar(frame)
            if boxes:
                logger.debug(f"Haar fallback found {len(boxes)} face(s).")

        return boxes

    def _detect_mediapipe(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Run MediaPipe BlazeFace detection."""
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._mp_detector.detect(mp_image)

            boxes = []
            for detection in result.detections:
                bbox = detection.bounding_box
                x = max(0, bbox.origin_x)
                y = max(0, bbox.origin_y)
                w = bbox.width
                h = bbox.height
                boxes.append((x, y, w, h))

            return boxes
        except Exception as e:
            logger.warning(f"MediaPipe detection error: {e}")
            return []

    def _detect_haar(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Run OpenCV Haar cascade detection."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            faces = self._haar.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )

            if len(faces) == 0:
                # Try with more lenient parameters
                faces = self._haar.detectMultiScale(
                    gray,
                    scaleFactor=1.05,
                    minNeighbors=3,
                    minSize=(20, 20),
                    flags=cv2.CASCADE_SCALE_IMAGE,
                )

            return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
        except Exception as e:
            logger.warning(f"Haar detection error: {e}")
            return []

    # ──────────────────────────────────────────────────────
    # ROI Extraction
    # ──────────────────────────────────────────────────────

    def extract_face_roi(
        self,
        frame: np.ndarray,
        box: Tuple[int, int, int, int],
        padding: int = 20,
    ) -> np.ndarray:
        """Extract a padded face region-of-interest from the frame."""
        x, y, w, h = box
        H, W = frame.shape[:2]
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(W, x + w + padding)
        y2 = min(H, y + h + padding)
        if x1 >= x2 or y1 >= y2:
            return np.empty((0, 0, 3), dtype=np.uint8)
        return frame[y1:y2, x1:x2]