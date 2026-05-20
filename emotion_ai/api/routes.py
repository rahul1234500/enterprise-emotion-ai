# api/routes.py

import sys
from pathlib import Path
# Ensure package root is on sys.path for uvicorn and any CWD
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import cv2

from core.inference_manager import ModelManager
from core.preprocessor import FramePreprocessor
from api.websocket_handler import stream_manager
from utils.metrics_collector import PerformanceMetricsCollector
from utils.logger import get_logger
from utils.config import config

logger = get_logger("API")

# ──────────────────────────────────────────────────────────
# FastAPI Application
# ──────────────────────────────────────────────────────────

app = FastAPI(
    title="Emotion AI API",
    description="Real-time facial emotion detection REST API powered by DeepFace CNN.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow all origins for development; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────────────────
# Lazy-loaded singletons / ModelManager integration
# ──────────────────────────────────────────────────────────

_preprocessor = None
_model_manager = ModelManager()

def _get_detector():
    return _model_manager.get_detector()


def _get_engine():
    return _model_manager.get_engine()


def _get_preprocessor():
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = FramePreprocessor()
    return _preprocessor


# ──────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────

@app.websocket("/api/v1/stream")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket route for real-time video frame emotion analysis."""
    await stream_manager.handle_stream(websocket)


@app.get("/health")
def health():
    """Service health check endpoint."""
    return {"status": "ok", "service": "EmotionAI v2.0"}


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Upload an image → get emotion predictions for all detected faces.

    Returns JSON with:
    - faces_detected: int
    - predictions: list of {face_id, bounding_box, dominant_emotion, confidence, emoji, ...}
    """
    try:
        t_start = time.time()
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image file.")

        detector = _get_detector()
        engine = _get_engine()
        preprocessor = _get_preprocessor()

        frame = preprocessor.preprocess_frame(frame)
        boxes = detector.detect(frame)

        results = []
        for i, box in enumerate(boxes):
            roi = detector.extract_face_roi(frame, box)
            prediction = engine.predict(roi)
            if prediction:
                results.append({
                    "face_id": i,
                    "bounding_box": {
                        "x": box[0], "y": box[1],
                        "w": box[2], "h": box[3],
                    },
                    **prediction,
                })

        duration = time.time() - t_start
        PerformanceMetricsCollector.record_inference(duration)

        return JSONResponse(content={
            "faces_detected": len(boxes),
            "predictions": results,
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"API error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


from pydantic import BaseModel
from core.memory import VectorMemory

_memory = None

def _get_memory():
    global _memory
    if _memory is None:
        _memory = VectorMemory()
    return _memory

class MemoryStoreRequest(BaseModel):
    text: str
    emotion_context: dict

class MemoryQueryRequest(BaseModel):
    query: str
    top_k: int = 5

@app.get("/config")
def get_config():
    """Return current runtime configuration (non-sensitive)."""
    return {
        "frame_width": config.FRAME_WIDTH,
        "frame_height": config.FRAME_HEIGHT,
        "face_detection_confidence": config.FACE_DETECTION_CONFIDENCE,
        "emotion_confidence_threshold": config.EMOTION_CONFIDENCE_THRESHOLD,
        "emotions_supported": config.EMOTIONS,
    }


@app.post("/api/v1/memory/store")
def store_memory(request: MemoryStoreRequest):
    """Store text and emotion context inside FAISS semantic memory."""
    try:
        memory = _get_memory()
        memory.add_memory(request.text, request.emotion_context)
        return {"status": "success", "message": "Memory stored successfully."}
    except Exception as e:
        logger.error(f"Failed to store memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/memory/query")
def query_memory(request: MemoryQueryRequest):
    """Search for relevant past emotion/context memory matches."""
    try:
        memory = _get_memory()
        results = memory.query_memory(request.query, request.top_k)
        return {"status": "success", "results": results}
    except Exception as e:
        logger.error(f"Failed to query memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
def metrics():
    """Prometheus telemetry scraper endpoint."""
    from core.inference_manager import InferenceWorkerPool
    pool = InferenceWorkerPool()
    
    # Safely obtain stats if worker pool is running
    active_workers = len(pool.workers)
    queue_size = pool.task_queue.qsize() if hasattr(pool, "task_queue") else 0

    PerformanceMetricsCollector.update_system_stats(
        active_workers_cnt=active_workers,
        queue_size=queue_size
    )

    data, content_type = PerformanceMetricsCollector.get_latest_metrics()
    return Response(content=data, media_type=content_type)