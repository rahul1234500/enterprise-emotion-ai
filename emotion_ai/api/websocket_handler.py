# api/websocket_handler.py

import base64
import time
import asyncio
import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from utils.logger import get_logger
from utils.config import config
from core.inference_manager import ModelManager, InferenceWorkerPool
from core.tracker import SimpleFaceTracker

logger = get_logger("WebSocketHandler")

class WebSocketStreamManager:
    """
    Manages active WebSockets and orchestrates low-latency video streaming inference.
    """
    def __init__(self):
        self.model_manager = ModelManager()
        self.worker_pool = InferenceWorkerPool()
        self.tracker = SimpleFaceTracker()
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"WebSocket client connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(f"WebSocket client disconnected. Total: {len(self.active_connections)}")

    async def handle_stream(self, websocket: WebSocket):
        await self.connect(websocket)
        
        # Singleton models
        detector = self.model_manager.get_detector()
        
        # Cache for emotions
        emotion_cache = {}
        frame_count = 0
        loop = asyncio.get_running_loop()

        # Thread-safe prediction callback updates the emotion cache
        def make_callback(face_id):
            def callback(result):
                if result:
                    emotion_cache[face_id] = result
            return callback

        try:
            while True:
                # Expecting base64 image or raw bytes
                message = await websocket.receive()
                
                # Check for empty/disconnect message
                if "text" not in message and "bytes" not in message:
                    break

                t0 = time.time()
                frame_count += 1
                
                # ── Decode Frame ──────────────────────────────────
                frame = None
                if "text" in message:
                    # Expecting text base64 data
                    data = message["text"]
                    if data.startswith("data:image"):
                        data = data.split(",")[1]
                    try:
                        img_bytes = base64.b64decode(data)
                        nparr = np.frombuffer(img_bytes, np.uint8)
                        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    except Exception as e:
                        logger.error(f"Failed to decode base64 frame: {e}")
                elif "bytes" in message:
                    # Expecting binary JPEG data
                    try:
                        nparr = np.frombuffer(message["bytes"], np.uint8)
                        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    except Exception as e:
                        logger.error(f"Failed to decode binary frame: {e}")

                if frame is None:
                    await websocket.send_json({"error": "Invalid frame data"})
                    continue

                # ── Step 1: Detect Faces (Fast) ───────────────────
                boxes = detector.detect(frame)

                # ── Step 2: Track Faces ───────────────────────────
                tracked = self.tracker.update(boxes)

                # ── Step 3: Offload Emotion Classification (CNN) ──
                predictions = []
                for face_id, box in tracked.items():
                    # If interval reached, submit for background prediction
                    if frame_count % config.INFERENCE_INTERVAL == 0 or face_id not in emotion_cache:
                        roi = detector.extract_face_roi(frame, box)
                        if roi.size > 0:
                            self.worker_pool.submit(roi, make_callback(face_id))

                    # Retrieve latest prediction from cache
                    emotion_info = emotion_cache.get(face_id, {
                        "dominant_emotion": "neutral",
                        "confidence": 0.0,
                        "emoji": "😐",
                        "inference_ms": 0.0,
                        "all_scores": {}
                    })

                    predictions.append({
                        "face_id": face_id,
                        "bounding_box": {
                            "x": int(box[0]),
                            "y": int(box[1]),
                            "w": int(box[2]),
                            "h": int(box[3])
                        },
                        **emotion_info
                    })

                # ── Step 4: Stream Bounding Boxes & Emotions ──────
                latency_ms = (time.time() - t0) * 1000
                await websocket.send_json({
                    "frame_id": frame_count,
                    "latency_ms": round(latency_ms, 2),
                    "faces_detected": len(tracked),
                    "predictions": predictions
                })

        except WebSocketDisconnect:
            self.disconnect(websocket)
        except Exception as e:
            logger.error(f"WebSocket handler error: {e}")
            self.disconnect(websocket)

stream_manager = WebSocketStreamManager()
