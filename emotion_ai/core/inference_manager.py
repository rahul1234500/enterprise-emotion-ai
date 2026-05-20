# core/inference_manager.py

import queue
import time
import threading
from typing import Dict, Any, Callable, Optional, List
import numpy as np

from utils.logger import get_logger
from utils.config import config
from core.detector import FaceDetector
from core.emotion_engine import EmotionEngine

logger = get_logger("InferenceManager")

class ModelManager:
    """
    Singleton manager to coordinate face detector and emotion engine.
    Ensures safe initialization and thread-safe usage via internal locking.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(ModelManager, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._detector_lock = threading.Lock()
        self._engine_lock = threading.Lock()
        self._detector: Optional[FaceDetector] = None
        self._engine: Optional[EmotionEngine] = None
        self._initialized = True
        logger.info("ModelManager singleton initialized.")

    def get_detector(self) -> FaceDetector:
        with self._detector_lock:
            if self._detector is None:
                self._detector = FaceDetector()
            return self._detector

    def get_engine(self) -> EmotionEngine:
        with self._engine_lock:
            if self._engine is None:
                self._engine = EmotionEngine()
            return self._engine


class InferenceWorkerPool:
    """
    Threaded worker pool for background CNN emotion inference.
    Prevents the main WebUI/WebSocket thread from blocking on heavy ML processing.
    Includes request batching and dynamic scaling preparation.
    """
    def __init__(self, num_workers: int = None):
        self.num_workers = num_workers or config.MAX_WORKERS
        self.task_queue = queue.Queue(maxsize=100)
        self.workers: List[threading.Thread] = []
        self.running = False
        self._lock = threading.Lock()
        self.model_manager = ModelManager()

    def start(self):
        with self._lock:
            if self.running:
                return
            self.running = True
            for i in range(self.num_workers):
                t = threading.Thread(target=self._worker_loop, name=f"InferenceWorker-{i}", daemon=True)
                t.start()
                self.workers.append(t)
            logger.info(f"Started InferenceWorkerPool with {self.num_workers} workers.")

    def stop(self):
        with self._lock:
            if not self.running:
                return
            self.running = False
            # Send sentinel value to wake and stop workers
            for _ in range(len(self.workers)):
                self.task_queue.put(None)
            for t in self.workers:
                t.join(timeout=1.0)
            self.workers.clear()
            logger.info("InferenceWorkerPool stopped.")

    def submit(self, face_roi: np.ndarray, callback: Callable[[Optional[Dict[str, Any]]], None]):
        """
        Submit a face ROI for background emotion prediction.
        
        Args:
            face_roi: Extracted face image (BGR)
            callback: Function to invoke with predictions when finished
        """
        if not self.running:
            self.start()
        try:
            # Non-blocking put, skip frames if queue is full (backpressure)
            self.task_queue.put_nowait((face_roi, callback))
        except queue.Full:
            logger.warning("Inference queue full! Dropping frame for backpressure handling.")
            callback(None)

    def _worker_loop(self):
        engine = self.model_manager.get_engine()
        while self.running:
            task = self.task_queue.get()
            if task is None:
                self.task_queue.task_done()
                break
            
            face_roi, callback = task
            try:
                # Perform inference with singleton engine lock
                with self.model_manager._engine_lock:
                    result = engine.predict(face_roi)
                callback(result)
            except Exception as e:
                logger.error(f"Error in inference worker execution: {e}")
                callback(None)
            finally:
                self.task_queue.task_done()
