# utils/metrics_collector.py

import psutil
import threading
from typing import Tuple
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

from utils.logger import get_logger

logger = get_logger("MetricsCollector")

# ──────────────────────────────────────────────────────────
# Prometheus Metrics Definitions
# ──────────────────────────────────────────────────────────

INF_REQUESTS = Counter(
    "emotion_ai_inference_requests_total",
    "Total number of inference requests processed"
)

INF_LATENCY = Histogram(
    "emotion_ai_inference_latency_seconds",
    "Histogram of inference latency in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5]
)

SYSTEM_CPU_USAGE = Gauge(
    "emotion_ai_system_cpu_usage_ratio",
    "System CPU usage percentage ratio"
)

SYSTEM_RAM_USAGE = Gauge(
    "emotion_ai_system_ram_usage_ratio",
    "System RAM usage percentage ratio"
)

ACTIVE_WORKERS = Gauge(
    "emotion_ai_active_workers_count",
    "Number of active inference workers"
)

QUEUE_BACKLOG = Gauge(
    "emotion_ai_queue_backlog_count",
    "Number of tasks backlogged in worker queue"
)


class PerformanceMetricsCollector:
    """
    Utility class to record application/server metrics and system stats.
    Exposes metrics format compatible with Prometheus scraper.
    """
    _lock = threading.Lock()

    @classmethod
    def record_inference(cls, duration_seconds: float):
        """Record inference execution counts and durations."""
        INF_REQUESTS.inc()
        INF_LATENCY.observe(duration_seconds)

    @classmethod
    def update_system_stats(cls, active_workers_cnt: int = 0, queue_size: int = 0):
        """Update CPU, RAM, and internal queue health telemetry."""
        with cls._lock:
            try:
                SYSTEM_CPU_USAGE.set(psutil.cpu_percent() / 100.0)
                SYSTEM_RAM_USAGE.set(psutil.virtual_memory().percent / 100.0)
                ACTIVE_WORKERS.set(active_workers_cnt)
                QUEUE_BACKLOG.set(queue_size)
            except Exception as e:
                logger.error(f"Error collecting system metrics: {e}")

    @classmethod
    def get_latest_metrics(cls) -> Tuple[bytes, str]:
        """Generate formatted Prometheus metrics output."""
        return generate_latest(), CONTENT_TYPE_LATEST
