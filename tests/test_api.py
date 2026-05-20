# tests/test_api.py

import pytest
import numpy as np
import cv2
from fastapi.testclient import TestClient
from api.routes import app

client = TestClient(app)

def test_api_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_api_config_endpoint():
    response = client.get("/config")
    assert response.status_code == 200
    data = response.json()
    assert "frame_width" in data
    assert "face_detection_confidence" in data

def test_api_analyze_endpoint_invalid_file():
    # Sending dummy text file instead of image should raise HTTP 400
    files = {"file": ("test.txt", b"not an image", "text/plain")}
    response = client.post("/analyze", files=files)
    assert response.status_code == 400

def test_api_memory_endpoints(tmp_path):
    # Test storing memory
    store_payload = {
        "text": "User was very happy when meeting friends.",
        "emotion_context": {
            "dominant_emotion": "happy",
            "confidence": 0.96
        }
    }
    response = client.post("/api/v1/memory/store", json=store_payload)
    assert response.status_code == 200
    assert response.json()["status"] == "success"
    
    # Test querying memory
    query_payload = {
        "query": "meeting and seeing friends",
        "top_k": 2
    }
    response = client.post("/api/v1/memory/query", json=query_payload)
    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert isinstance(response.json()["results"], list)
