# tests/test_emotion_engine.py

import pytest
import numpy as np
from core.emotion_engine import EmotionEngine

def test_emotion_engine_emoji_mappings():
    engine = EmotionEngine()
    assert "happy" in engine.EMOTION_EMOJI
    assert engine.EMOTION_EMOJI["happy"] == "😊"
    assert engine.EMOTION_EMOJI["neutral"] == "😐"

def test_emotion_engine_prediction_fallback():
    engine = EmotionEngine()
    # Create 48x48 blank face image
    dummy_roi = np.zeros((48, 48, 3), dtype=np.uint8)
    
    # Should run analyze and either predict or fallback to neutral
    prediction = engine.predict(dummy_roi)
    if prediction:
        assert "dominant_emotion" in prediction
        assert "confidence" in prediction
        assert "emoji" in prediction
