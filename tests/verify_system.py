# tests/verify_system.py

import time
import requests
import asyncio
import websockets
import json
import numpy as np
import cv2

API_URL = "http://127.0.0.1:8000"
WS_URL = "ws://127.0.0.1:8000/api/v1/stream"

def test_rest_endpoints():
    print("=== Testing REST Endpoints ===")
    
    # 1. Health
    r = requests.get(f"{API_URL}/health")
    print(f"Health check status: {r.status_code}, body: {r.json()}")
    assert r.status_code == 200
    
    # 2. Config
    r = requests.get(f"{API_URL}/config")
    print(f"Config status: {r.status_code}, keys: {list(r.json().keys())}")
    assert r.status_code == 200

    # 3. Metrics
    r = requests.get(f"{API_URL}/metrics")
    print(f"Metrics endpoint status: {r.status_code}, lines count: {len(r.text.splitlines())}")
    assert r.status_code == 200

    # 4. Memory store
    store_data = {
        "text": "User presented a case study and felt confident.",
        "emotion_context": {"dominant_emotion": "happy", "confidence": 0.95}
    }
    r = requests.post(f"{API_URL}/api/v1/memory/store", json=store_data)
    print(f"Memory store status: {r.status_code}, body: {r.json()}")
    assert r.status_code == 200

    # 5. Memory query
    query_data = {
        "query": "case study confidence",
        "top_k": 1
    }
    r = requests.post(f"{API_URL}/api/v1/memory/query", json=query_data)
    print(f"Memory query status: {r.status_code}, top match: {r.json()['results'][0]['text']}")
    assert r.status_code == 200
    print("REST tests passed.\n")

async def test_websocket_stream():
    print("=== Testing WebSocket Streaming ===")
    # Generate dummy image
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw simple white rectangle (mocking face area)
    cv2.rectangle(img, (200, 150), (400, 350), (255, 255, 255), -1)
    _, buffer = cv2.imencode(".jpg", img)
    frame_bytes = buffer.tobytes()

    async with websockets.connect(WS_URL) as ws:
        # Send 5 frames
        for i in range(5):
            start = time.perf_counter()
            await ws.send(frame_bytes)
            response = await ws.recv()
            elapsed = (time.perf_counter() - start) * 1000
            data = json.loads(response)
            print(f"Frame {i+1} response time: {elapsed:.2f}ms")
            print(f"  Faces detected: {data.get('faces_detected')}")
            if data.get('faces_detected', 0) > 0:
                print(f"  First face prediction: {data.get('predictions')[0]}")
            await asyncio.sleep(0.1)
    print("WebSocket tests passed.\n")

if __name__ == "__main__":
    print("System verification started.")
    # Run REST tests
    try:
        test_rest_endpoints()
    except Exception as e:
        print(f"REST tests failed: {e}")
        
    # Run WS tests
    try:
        asyncio.run(test_websocket_stream())
    except Exception as e:
        print(f"WebSocket tests failed (make sure API server is running): {e}")
