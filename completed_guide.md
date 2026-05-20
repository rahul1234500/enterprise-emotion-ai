# 🧠 Emotion AI — Complete Project Guide

> **Version:** 2.0.0 | **Stack:** Python · MediaPipe · DeepFace · FastAPI · Streamlit · OpenCV

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Project Structure](#3-project-structure)
4. [Prerequisites & Installation](#4-prerequisites--installation)
5. [Configuration](#5-configuration)
6. [Running the Application](#6-running-the-application)
7. [Module Reference](#7-module-reference)
8. [API Reference](#8-api-reference)
9. [Streamlit Dashboard](#9-streamlit-dashboard)
10. [Detection Pipeline Deep Dive](#10-detection-pipeline-deep-dive)
11. [Docker Deployment](#11-docker-deployment)
12. [Troubleshooting](#12-troubleshooting)
13. [Future Enhancements](#13-future-enhancements)

---

## 1. Project Overview

Emotion AI is a **real-time facial emotion detection system** that captures video from a webcam (or accepts uploaded images), detects faces using a dual-engine approach, and classifies emotions using a pre-trained CNN via DeepFace.

### Key Features

| Feature | Description |
|---|---|
| **Dual-Engine Face Detection** | MediaPipe BlazeFace (primary) + OpenCV Haar Cascade (fallback) |
| **CNN Emotion Classification** | DeepFace with FER2013-trained model — 7 emotion classes |
| **Real-Time OpenCV UI** | Live webcam feed with bounding boxes, emoji labels, and FPS overlay |
| **Streamlit Dashboard** | Web-based UI with image upload and webcam capture |
| **REST API** | FastAPI endpoint for programmatic image analysis |
| **Multi-Face Tracking** | Centroid-based tracker assigns persistent IDs across frames |
| **Production Logging** | Rotating file logs + colored console output |
| **Docker Ready** | Single-command containerized deployment |

### Supported Emotions

| Emotion | Emoji | Emotion | Emoji |
|---|---|---|---|
| Happy | 😊 | Fear | 😨 |
| Sad | 😢 | Surprise | 😲 |
| Angry | 😠 | Disgust | 🤢 |
| Neutral | 😐 | Confused | 😕 |

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT SOURCES                            │
│   Webcam (OpenCV)  │  Image Upload (Streamlit)  │  REST API     │
└────────┬───────────┴──────────────┬──────────────┴──────┬───────┘
         │                         │                     │
         ▼                         ▼                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                     DETECTION PIPELINE                          │
│                                                                 │
│  ┌──────────────┐    ┌──────────────────┐    ┌───────────────┐  │
│  │ Frame        │───▶│ Face Detector    │───▶│ Face Tracker  │  │
│  │ Preprocessor │    │ (MediaPipe+Haar) │    │ (Centroid ID) │  │
│  └──────────────┘    └──────────────────┘    └───────┬───────┘  │
│                                                      │          │
│                      ┌───────────────────┐           │          │
│                      │  Emotion Engine   │◀──────────┘          │
│                      │  (DeepFace CNN)   │                      │
│                      └────────┬──────────┘                      │
│                               │                                 │
│                               ▼                                 │
│                      ┌───────────────────┐                      │
│                      │  Output / Overlay │                      │
│                      └───────────────────┘                      │
└─────────────────────────────────────────────────────────────────┘
```

**Data flow:**
1. A raw BGR frame is captured from the input source
2. Face detection runs on the **raw frame** (preprocessing distorts features)
3. Detected faces are tracked across frames with persistent IDs
4. Face ROIs are extracted and sent to the DeepFace CNN for emotion classification
5. Results are rendered as overlays (bounding boxes + emoji labels)

---

## 3. Project Structure

```
emotion_ai/
├── .env.example              # Environment variable template
├── .gitignore
├── README.md
└── emotion_ai/               # Main Python package
    ├── __init__.py            # Package metadata (v2.0.0)
    ├── main.py                # OpenCV real-time webcam entry point
    ├── requirements.txt       # Python dependencies
    ├── Dockerfile             # Container deployment
    ├── core/                  # Core detection & ML modules
    │   ├── __init__.py        # Public exports
    │   ├── detector.py        # Dual-engine face detector
    │   ├── emotion_engine.py  # DeepFace emotion classifier
    │   ├── preprocessor.py    # Frame & face preprocessing
    │   └── tracker.py         # Centroid-based multi-face tracker
    ├── api/                   # REST API layer
    │   ├── __init__.py
    │   └── routes.py          # FastAPI endpoints
    ├── ui/                    # Web dashboard
    │   ├── __init__.py
    │   └── dashboard.py       # Streamlit app
    ├── utils/                 # Shared utilities
    │   ├── __init__.py
    │   ├── config.py          # Centralized configuration (env-driven)
    │   ├── logger.py          # Rotating file + colored console logger
    │   └── metrics.py         # FPS & inference time tracker
    ├── models/                # ML model files
    │   └── blaze_face_short_range.tflite  # MediaPipe BlazeFace model
    ├── data/                  # Data storage (auto-created)
    └── logs/                  # Log files (auto-created)
        └── emotion_ai.log
```

---

## 4. Prerequisites & Installation

### System Requirements

- **Python** 3.10 – 3.13
- **Webcam** (for real-time mode)
- **OS:** Windows, macOS, or Linux

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd emotion_ai

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r emotion_ai/requirements.txt

# 4. (Optional) Create .env from template
copy .env.example .env          # Windows
# cp .env.example .env          # macOS/Linux
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | ≥ 4.8.0 | Video capture, image processing, Haar cascades |
| `mediapipe` | ≥ 0.10.0 | BlazeFace face detection (primary engine) |
| `deepface` | ≥ 0.0.90 | CNN-based emotion classification (FER2013) |
| `tensorflow` | ≥ 2.13.0 | DeepFace backend / model inference |
| `tf-keras` | ≥ 2.16.0 | Keras compatibility layer for TF |
| `fastapi` | ≥ 0.104.0 | REST API framework |
| `uvicorn` | ≥ 0.24.0 | ASGI server for FastAPI |
| `numpy` | ≥ 1.24.0 | Array operations |
| `streamlit` | ≥ 1.28.0 | Web dashboard |
| `python-multipart` | ≥ 0.0.6 | File upload parsing (FastAPI) |
| `python-dotenv` | ≥ 1.0.0 | Environment variable loading |

---

## 5. Configuration

All settings are managed via **environment variables** with sensible defaults. Set them in a `.env` file or export directly.

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `CAMERA_INDEX` | `0` | Webcam device index |
| `FRAME_WIDTH` | `640` | Capture frame width (px) |
| `FRAME_HEIGHT` | `480` | Capture frame height (px) |
| `TARGET_FPS` | `30` | Target frames per second |
| `FACE_DETECTION_CONFIDENCE` | `0.50` | MediaPipe min detection confidence (0.0–1.0) |
| `EMOTION_CONFIDENCE_THRESHOLD` | `0.88` | Min confidence to accept an emotion prediction |
| `FALLBACK_THRESHOLD` | `0.60` | Below this, emotion falls back to "neutral" |
| `API_HOST` | `0.0.0.0` | FastAPI bind address |
| `API_PORT` | `8000` | FastAPI port |

### Display Settings (code-only)

| Setting | Value | Description |
|---|---|---|
| `BOX_COLOR` | `(0, 255, 0)` | Bounding box color (green BGR) |
| `TEXT_COLOR` | `(255, 255, 255)` | Label text color (white BGR) |
| `FONT_SCALE` | `0.7` | OpenCV font size |
| `THICKNESS` | `2` | Line/text thickness |

---

## 6. Running the Application

### Mode 1: Real-Time Webcam (OpenCV)

```bash
cd emotion_ai
python emotion_ai/main.py
```

- Opens a live webcam window titled **"Emotion AI - Real Time"**
- Displays bounding boxes, emotion labels with emojis, FPS, and inference time
- Emotion inference runs every **5 frames** for performance
- Press **Q** to quit

### Mode 2: Streamlit Dashboard

```bash
cd emotion_ai
streamlit run emotion_ai/ui/dashboard.py
```

Opens at `http://localhost:8501` with two modes:
- **📷 Upload Image** — Drag-and-drop any face image for analysis
- **🎥 Webcam Capture** — Take a photo via browser webcam

### Mode 3: REST API

```bash
cd emotion_ai
uvicorn emotion_ai.api.routes:app --host 0.0.0.0 --port 8000
```

API available at `http://localhost:8000` with interactive docs at `/docs`.

---

## 7. Module Reference

### 7.1 `core/detector.py` — FaceDetector

Dual-engine face detection with automatic fallback.

```python
from core.detector import FaceDetector

detector = FaceDetector()
boxes = detector.detect(frame_bgr)        # Returns: [(x, y, w, h), ...]
roi = detector.extract_face_roi(frame, box, padding=20)
```

| Method | Description |
|---|---|
| `detect(frame)` | Returns list of `(x, y, w, h)` bounding boxes. Tries MediaPipe first, falls back to Haar. |
| `extract_face_roi(frame, box, padding)` | Crops a padded face region from the frame. |

**Detection Strategy:**
1. **MediaPipe BlazeFace** — Uses `blaze_face_short_range.tflite` model, runs in IMAGE mode
2. **Haar Cascade Fallback** — If MediaPipe returns 0 detections, tries OpenCV's `haarcascade_frontalface_default.xml` with two sensitivity passes (strict → lenient)

---

### 7.2 `core/emotion_engine.py` — EmotionEngine

Wraps DeepFace for CNN-based emotion classification.

```python
from core.emotion_engine import EmotionEngine

engine = EmotionEngine()    # Warm-up on init
result = engine.predict(face_roi_bgr)
```

**Output format:**
```json
{
  "dominant_emotion": "happy",
  "confidence": 0.934,
  "all_scores": {"happy": 0.934, "sad": 0.012, "angry": 0.008, ...},
  "emoji": "😊",
  "inference_ms": 45.23
}
```

- Returns `None` on failure
- Falls back to `"neutral"` if confidence < `FALLBACK_THRESHOLD`
- Performs a warm-up call on initialization to pre-load model weights

---

### 7.3 `core/tracker.py` — SimpleFaceTracker

Lightweight centroid-based multi-face tracker for persistent ID assignment.

```python
from core.tracker import SimpleFaceTracker

tracker = SimpleFaceTracker(max_disappeared=20)
tracked = tracker.update(boxes)    # Returns: {face_id: (x, y, w, h)}
```

**Algorithm:**
1. Computes centroids for all detected bounding boxes
2. Matches new centroids to existing tracked objects via Euclidean distance
3. Uses a Hungarian-style greedy assignment (sorted by min distance)
4. Deregisters faces after `max_disappeared` consecutive missed frames

---

### 7.4 `core/preprocessor.py` — FramePreprocessor

Image preprocessing for display enhancement and CNN input preparation.

| Method | Purpose |
|---|---|
| `preprocess_frame(frame)` | Resize to 640×480 + CLAHE brightness normalization (for **display only**) |
| `preprocess_face(face_roi)` | Resize → grayscale → normalize → expand dims for CNN input |

> ⚠️ **Important:** Face detection runs on the **raw frame**, not the preprocessed one. Preprocessing distorts facial features and kills detection accuracy.

---

### 7.5 `utils/config.py` — Config

Centralized `@dataclass` configuration loaded from environment variables.

```python
from utils.config import config

config.CAMERA_INDEX              # 0
config.FACE_DETECTION_CONFIDENCE # 0.50
config.EMOTIONS                  # ["happy", "sad", "angry", ...]
```

---

### 7.6 `utils/logger.py` — Logger

Production-grade logging with colored console output and rotating file logs.

```python
from utils.logger import get_logger
logger = get_logger("MyModule")
logger.info("Hello world")
```

- **Console:** ANSI-colored, format: `HH:MM:SS | LEVEL | MODULE | message`
- **File:** `logs/emotion_ai.log`, 5 MB max, 3 rotated backups
- **Level:** Controlled via `LOG_LEVEL` env var

---

### 7.7 `utils/metrics.py` — PerformanceMetrics

Sliding-window FPS and inference time tracker.

```python
from utils.metrics import PerformanceMetrics

metrics = PerformanceMetrics(window_size=30)
metrics.tick()                          # Call each frame
metrics.log_inference(duration_seconds)  # Log CNN inference time
metrics.fps                             # Current FPS (float)
metrics.avg_inference_ms                # Avg inference in ms
metrics.summary()                       # {"fps": 28.5, "avg_inference_ms": 42.1}
```

---

## 8. API Reference

### `GET /health`

Health check endpoint.

```json
// Response
{"status": "ok", "service": "EmotionAI v2.0"}
```

### `POST /analyze`

Upload an image for emotion analysis.

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@photo.jpg"
```

```json
// Response
{
  "faces_detected": 2,
  "predictions": [
    {
      "face_id": 0,
      "bounding_box": {"x": 120, "y": 80, "w": 150, "h": 180},
      "dominant_emotion": "happy",
      "confidence": 0.934,
      "all_scores": {"happy": 0.934, "sad": 0.012, ...},
      "emoji": "😊",
      "inference_ms": 45.2
    }
  ]
}
```

### `GET /config`

Returns current runtime configuration.

```json
{
  "frame_width": 640,
  "frame_height": 480,
  "face_detection_confidence": 0.50,
  "emotion_confidence_threshold": 0.88,
  "emotions_supported": ["happy", "sad", "angry", "neutral", "fear", "surprise", "disgust", "confused"]
}
```

### Interactive Docs

- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

---

## 9. Streamlit Dashboard

The dashboard at `http://localhost:8501` provides:

### Sidebar Controls
- **Input Mode** toggle: Upload Image / Webcam Capture
- **Min Face Confidence** slider (0.1 – 1.0)
- **Show all emotion scores** checkbox (bar charts)
- **Session Stats:** total images analyzed, most frequent emotion
- **Clear History** button

### Upload Image Mode
- Supports: JPG, PNG, BMP, WebP
- Displays annotated image with bounding boxes
- Shows metric cards: Faces Found, Processing Time, Top Emotion
- Per-face result cards with colored emotion badges
- Optional bar chart of all emotion scores

### Webcam Capture Mode
- Browser-native camera capture
- One-click analysis with annotated result display

### Design
- Custom CSS with Inter font, gradient header, glassmorphism cards
- Dark-themed sidebar with gradient background
- Color-coded emotion badges per emotion type

---

## 10. Detection Pipeline Deep Dive

### Frame Processing Loop (`main.py`)

```
For each frame:
  1. Read raw BGR frame from webcam
  2. Detect faces on RAW frame (not preprocessed)
  3. Preprocess frame for DISPLAY only (CLAHE + resize)
  4. Update tracker with detected bounding boxes → get {face_id: box}
  5. Every 5th frame: extract ROI → run CNN → cache result per face_id
  6. Draw overlay (bounding box, emoji label, FPS) on display frame
  7. Show frame via cv2.imshow
  8. Break on 'Q' keypress
```

### Why detect on raw frames?

The preprocessor applies CLAHE (Contrast Limited Adaptive Histogram Equalization) and resizing, which enhances visual display but **distorts facial features**. Detection accuracy drops significantly on preprocessed frames. The pipeline deliberately separates detection (raw) from display (enhanced).

### Inference Interval

Emotion classification via DeepFace CNN is expensive (~40-80ms per face). Running it every frame would tank FPS. The system uses `INFERENCE_INTERVAL = 5` — the CNN runs every 5th frame, and cached results are displayed in between.

---

## 11. Docker Deployment

### Build & Run

```bash
cd emotion_ai/emotion_ai

# Build image
docker build -t emotion-ai .

# Run API server
docker run -p 8000:8000 emotion-ai
```

The Dockerfile:
- Uses `python:3.12-slim` base
- Installs OpenGL/GLib system dependencies for OpenCV
- Exposes port 8000
- Runs the FastAPI server via uvicorn

> **Note:** The Docker image runs the **API server only**. Webcam and Streamlit modes require a local environment with display/camera access.

---

## 12. Troubleshooting

| Issue | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | `pip install opencv-python` |
| `ModuleNotFoundError: No module named 'mediapipe'` | `pip install -r emotion_ai/requirements.txt` |
| `No faces detected` | Ensure good lighting, face the camera directly, lower `FACE_DETECTION_CONFIDENCE` |
| `BlazeFace model not found` | Verify `models/blaze_face_short_range.tflite` exists |
| Camera not opening | Check `CAMERA_INDEX` (try 0, 1, or 2) |
| Slow FPS | Reduce `FRAME_WIDTH`/`FRAME_HEIGHT`, increase `INFERENCE_INTERVAL` |
| Haar cascade fails to load | Reinstall opencv-python: `pip install --force-reinstall opencv-python` |
| `Low confidence → fallback to neutral` | Normal for unclear faces; adjust `FALLBACK_THRESHOLD` |

---

## 13. Future Enhancements

- [ ] **GPU Acceleration** — CUDA-enabled TensorFlow for faster CNN inference
- [ ] **WebSocket Streaming** — Real-time emotion feed via FastAPI WebSockets
- [ ] **Emotion History Charts** — Time-series visualization in the dashboard
- [ ] **Multi-Model Support** — Swap between FER, AffectNet, or custom models
- [ ] **Audio Sentiment** — Combine facial + voice emotion for multimodal analysis
- [ ] **Edge Deployment** — TFLite/ONNX optimized models for Raspberry Pi / Jetson

---

<p align="center">
  <strong>Emotion AI v2.0</strong> — MediaPipe + DeepFace CNN<br>
  Built with ❤️ using Python, OpenCV, FastAPI & Streamlit
</p>
