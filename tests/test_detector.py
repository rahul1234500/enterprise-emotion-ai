# tests/test_detector.py

import pytest
import numpy as np
from core.detector import FaceDetector

def test_face_detector_initialization():
    detector = FaceDetector()
    assert detector is not None
    assert detector._mp_detector is not None

def test_face_detector_on_blank_image():
    detector = FaceDetector()
    # 480x640 black image
    blank_img = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = detector.detect(blank_img)
    assert isinstance(boxes, list)
    assert len(boxes) == 0

def test_extract_face_roi_invalid_box():
    detector = FaceDetector()
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Box completely outside bounds
    roi = detector.extract_face_roi(img, (-50, -50, 20, 20))
    assert roi.size == 0
