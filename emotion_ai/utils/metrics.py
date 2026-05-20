# utils/metrics.py

import time
from collections import deque

class PerformanceMetrics:
    def __init__(self, window_size: int = 30):
        self.frame_times = deque(maxlen=window_size)
        self.inference_times = deque(maxlen=window_size)
        self._last_time = time.time()

    def tick(self):
        """Call once per frame to track FPS."""
        now = time.time()
        self.frame_times.append(now - self._last_time)
        self._last_time = now

    def log_inference(self, duration: float):
        self.inference_times.append(duration)

    @property
    def fps(self) -> float:
        if not self.frame_times:
            return 0.0
        avg_time = sum(self.frame_times) / len(self.frame_times)
        return round(1.0 / avg_time, 2) if avg_time > 0 else 0.0

    @property
    def avg_inference_ms(self) -> float:
        if not self.inference_times:
            return 0.0
        return round(sum(self.inference_times) / len(self.inference_times) * 1000, 2)

    def summary(self) -> dict:
        return {
            "fps": self.fps,
            "avg_inference_ms": self.avg_inference_ms,
        }