# Enterprise Emotion AI v4.0 — Usage Guide

This guide explains how to configure, run, and test the modernized Enterprise Emotion AI application.

---

## Important: Directory Context

Depending on which directory your terminal is currently in, select the appropriate commands below:

### Directory Context A: If inside the `emotion_ai` sub-folder (Current Workspace Folder)
If your terminal path ends with `.../emotion_ai/emotion_ai`:

1. **Activate Virtual Environment**:
   ```powershell
   ..\.venv312\Scripts\Activate.ps1
   ```
2. **Start the Streamlit UI Dashboard**:
   ```bash
   streamlit run ui/dashboard.py
   ```
3. **Start the FastAPI Server**:
   ```bash
   python -m uvicorn api.routes:app --host 127.0.0.1 --port 8000 --reload
   ```
4. **Run the CLI**:
   ```bash
   python main.py --camera 0
   ```

---

### Directory Context B: If inside the Project Root folder
If your terminal path ends with `.../emotion_ai`:

1. **Activate Virtual Environment**:
   ```powershell
   .venv312\Scripts\Activate.ps1
   ```
2. **Start the Streamlit UI Dashboard**:
   ```bash
   streamlit run emotion_ai/ui/dashboard.py
   ```
3. **Start the FastAPI Server**:
   ```bash
   python -m uvicorn api.routes:app --app-dir emotion_ai --host 127.0.0.1 --port 8000 --reload
   ```
4. **Run the CLI**:
   ```bash
   python emotion_ai/main.py --camera 0
   ```

---

## 2. Working with Semantic Vector Memory

The server stores emotional context and transcripts in local FAISS vector indices for semantic search retrieval.

### Store session context
Send a `POST` request to `/api/v1/memory/store`:
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/memory/store" \
     -H "Content-Type: application/json" \
     -d '{"text": "Client was excited during the product demo.", "emotion_context": {"dominant_emotion": "happy", "confidence": 0.94}}'
```

### Query session history semantically
Send a `POST` request to `/api/v1/memory/query`:
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/memory/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "client product demo feedback", "top_k": 1}'
```

---

## 3. Observability & Prometheus

The server exposes real-time telemetry at `/metrics`. 

To launch the local scraping setup with Prometheus:
1. Ensure [docker-compose.yml](file:///d:/C%20folder%20to%20D/CODING%20TASKS/ML%20projects/emotion_ai/docker-compose.yml) and [prometheus.yml](file:///d:/C%20folder%20to%20D/CODING%20TASKS/ML%20projects/emotion_ai/prometheus.yml) are present in your root directory.
2. Spin up the containers (run from the **project root** directory):
   ```bash
   docker compose up --build
   ```
3. Open [http://localhost:9090](http://localhost:9090) to query metrics like CPU load, queue size, and inference latencies.

---

## 4. Running Tests and System Verification

Run these from the **project root** directory:

### Run unit tests
```bash
.venv312\Scripts\pytest tests/
```

### Run system verification script
1. Make sure your FastAPI server is running on port 8000.
2. Execute the verification script:
   ```bash
   .venv312\Scripts\python.exe tests/verify_system.py
   ```
