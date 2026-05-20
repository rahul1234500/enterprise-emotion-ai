# 🧠 Emotion AI

> Real-time facial emotion detection system powered by **MediaPipe**, **DeepFace CNN**, **FastAPI**, and **Streamlit**.

---

## 🏗️ Architecture

```
emotion_ai/
├── main.py                 # Real-time webcam emotion detection
├── Dockerfile              # Container deployment
├── requirements.txt        # Python dependencies
│
├── core/                   # Detection & ML pipeline
│   ├── detector.py         # MediaPipe face detection
│   ├── emotion_engine.py   # DeepFace CNN emotion classifier
│   ├── preprocessor.py     # Frame preprocessing (CLAHE, resize)
│   └── tracker.py          # Centroid-based multi-face tracker
│
├── api/                    # REST API
│   └── routes.py           # FastAPI endpoints (/health, /analyze)
│
├── ui/                     # Frontend
│   └── dashboard.py        # Streamlit dashboard (upload + webcam)
│
├── utils/                  # Shared utilities
│   ├── config.py           # Centralized env-var configuration
│   ├── logger.py           # Rotating file + colored console logger
│   └── metrics.py          # FPS & inference time tracker
│
├── models/                 # Auto-downloaded model weights
├── logs/                   # Rotating log files
└── data/                   # Datasets (auto-created)
```

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone <repo-url>
cd emotion_ai
```

### 2. Create Virtual Environment

```bash
py -3.12 -m venv .venv312
.venv312\Scripts\Activate.ps1    # Windows PowerShell
```

### 3. Install Dependencies

```bash
pip install -r emotion_ai/requirements.txt
```

### 4. Configure (Optional)

```bash
copy .env.example .env
# Edit .env to customize camera index, thresholds, etc.
```

### 5. Run

#### 🎥 Real-time Webcam Detection
```bash
python emotion_ai/main.py
```

#### 🌐 REST API Server
```bash
uvicorn emotion_ai.api.routes:app --reload --host 127.0.0.1 --port 8000
```
Open docs at: http://127.0.0.1:8000/docs

#### 📊 Streamlit Dashboard
```bash
streamlit run emotion_ai/ui/dashboard.py
```

---

## 🔌 API Endpoints

| Method | Endpoint   | Description                        |
|--------|------------|------------------------------------|
| GET    | `/health`  | Service health check               |
| POST   | `/analyze` | Upload image → emotion predictions |
| GET    | `/config`  | Current runtime configuration      |

### Example: Analyze an Image

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -F "file=@face.jpg"
```

Response:
```json
{
  "faces_detected": 1,
  "predictions": [
    {
      "face_id": 0,
      "dominant_emotion": "happy",
      "confidence": 0.94,
      "emoji": "😊",
      "inference_ms": 45.2,
      "all_scores": { "happy": 0.94, "neutral": 0.03, ... }
    }
  ]
}
```

---

## 🐳 Docker

```bash
cd emotion_ai
docker build -t emotion-ai .
docker run -p 8000:8000 emotion-ai
```

---

## 🛠️ Configuration

All settings can be overridden via environment variables or a `.env` file:

| Variable                       | Default | Description                    |
|--------------------------------|---------|--------------------------------|
| `LOG_LEVEL`                    | INFO    | Logging verbosity              |
| `CAMERA_INDEX`                 | 0       | Webcam device index            |
| `FRAME_WIDTH`                  | 640     | Capture frame width            |
| `FRAME_HEIGHT`                 | 480     | Capture frame height           |
| `FACE_DETECTION_CONFIDENCE`    | 0.90    | Min face detection confidence  |
| `EMOTION_CONFIDENCE_THRESHOLD` | 0.88    | Min emotion confidence         |
| `FALLBACK_THRESHOLD`           | 0.60    | Below this → fallback neutral  |
| `API_HOST`                     | 0.0.0.0 | API bind address               |
| `API_PORT`                     | 8000    | API port                       |

---

## 📦 Tech Stack

| Component        | Technology           |
|------------------|----------------------|
| Face Detection   | MediaPipe            |
| Emotion Analysis | DeepFace (FER2013)   |
| Preprocessing    | OpenCV (CLAHE)       |
| REST API         | FastAPI + Uvicorn    |
| Dashboard        | Streamlit            |
| Logging          | Python `logging`     |
| Containerization | Docker               |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
