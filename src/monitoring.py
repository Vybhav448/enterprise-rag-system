"""
monitoring.py – Production-grade RAG observability utilities

Features:
- Structured JSON logging (console and file)
- Metrics collection (latency, accuracy, error, cache stats)
- Error tracking with context/request ID propagation
- Latency and performance profiling decorators
- Alert threshold support

Example:
    from monitoring import logger, metrics, PerformanceMonitor

    @PerformanceMonitor.track_timing("db_call")
    def foo(...): ...

    logger.info("Query started", context={"request_id": "..."})
    metrics.track_metric("query_latency", 328)
    metrics.record_query("...", results, 0.8)
    metrics.record_error("TimeoutError", context={"component": "LLM"})
"""

import sys
import uuid
import time
import logging
import json
from typing import Any, Dict, Optional, List, Callable, Tuple, Type
from statistics import median, quantiles
from functools import wraps
from threading import Lock

### ==== StructuredLogger ==== ###
class StructuredLogger:
    """
    Structured JSON logger with contextual info and dual handlers.
    """

    def __init__(self, name: str, log_file: str = "rag.log"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        self.set_handlers(log_file)
        self._lock = Lock()

    def set_handlers(self, log_file: str):
        if not self.logger.hasHandlers():
            # Console
            ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(logging.INFO)
            ch.setFormatter(self.JsonFormatter())
            # File
            fh = logging.FileHandler(log_file, mode='a')
            fh.setLevel(logging.INFO)
            fh.setFormatter(self.JsonFormatter())
            self.logger.addHandler(ch)
            self.logger.addHandler(fh)

    class JsonFormatter(logging.Formatter):
        def format(self, record):
            log_record = {
                "timestamp": int(record.created * 1000),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
                "context": getattr(record, "context", None),
                "request_id": getattr(record, "request_id", None)
            }
            if hasattr(record, "extra"):
                log_record.update(record.extra)
            return json.dumps(log_record)

    def log(self, level: str, message: str, context: Optional[Dict[str, Any]] = None, request_id: Optional[str] = None, extra: Optional[Dict[str, Any]] = None):
        if not hasattr(self.logger, level.lower()):
            level = "info"
        log_fn = getattr(self.logger, level.lower())
        log_fn(message, extra={"context": context, "request_id": request_id, "extra": extra or {}})

    def debug(self, message: str, context=None, request_id=None, extra=None):
        self.log("debug", message, context, request_id, extra)

    def info(self, message: str, context=None, request_id=None, extra=None):
        self.log("info", message, context, request_id, extra)

    def warning(self, message: str, context=None, request_id=None, extra=None):
        self.log("warning", message, context, request_id, extra)

    def error(self, message: str, context=None, request_id=None, extra=None):
        self.log("error", message, context, request_id, extra)

logger = StructuredLogger("rag_monitor")

### ==== MetricsCollector ==== ###
class MetricsCollector:
    """
    Collects/exports RAG system metrics (latency, accuracy, errors, cache).
    """

    def __init__(self):
        self._metrics = {}
        self._lock = Lock()
        self._latencies = []
        self._errors = {}
        self._cache_stats = {"hits": 0, "misses": 0}
        self._usage_counters = {
            "queries": 0,
            "documents_ingested": 0,
        }

    def track_metric(self, name: str, value: float):
        with self._lock:
            if name not in self._metrics:
                self._metrics[name] = []
            self._metrics[name].append(value)

    def record_query(self, query: str, results: Any, latency: float):
        self._usage_counters["queries"] += 1
        self._latencies.append(latency)
        self.track_metric("query_latency", latency)
        if "sources" in results and results["sources"]:
            self.track_metric("retrieval_accuracy", 1.0)
        else:
            self.track_metric("retrieval_accuracy", 0.0)
        return

    def record_error(self, error_type: str, context: Optional[Dict[str, Any]] = None):
        with self._lock:
            self._errors.setdefault(error_type, 0)
            self._errors[error_type] += 1
            if self._errors[error_type] > 5:  # Example alert threshold
                logger.error(f"High error count: {error_type}", context=context)

    def track_cache(self, hit: bool):
        if hit:
            self._cache_stats["hits"] += 1
        else:
            self._cache_stats["misses"] += 1

    def get_query_latency(self) -> Dict[str, float]:
        if not self._latencies:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        q = quantiles(self._latencies, n=100)
        return {
            "p50": median(self._latencies),
            "p95": q[94] if len(q) >= 95 else max(self._latencies),
            "p99": q[98] if len(q) >= 99 else max(self._latencies),
        }

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "usage": dict(self._usage_counters),
                "latency": self.get_query_latency(),
                "accuracy": {
                    "retrieval_acc": sum(self._metrics.get("retrieval_accuracy", [])) / max(1, len(self._metrics.get("retrieval_accuracy", [])))
                } if "retrieval_accuracy" in self._metrics else {},
                "errors": dict(self._errors),
                "cache_stats": dict(self._cache_stats),
                "custom_metrics": {k: v[-10:] for k, v in self._metrics.items()}
            }

    def export_metrics(self, to_file: Optional[str] = None):
        output = self.get_metrics()
        if to_file:
            with open(to_file, "w") as fp:
                json.dump(output, fp, indent=2)
        else:
            print(json.dumps(output, indent=2))

metrics = MetricsCollector()

### ==== PerformanceMonitor ==== ###
class PerformanceMonitor:
    """
    Decorator for timing/query profiling, automatic metrics logging.
    """
    @staticmethod
    def track_timing(metric_name: str):
        def decorator(fn: Callable):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                start = time.time()
                try:
                    return fn(*args, **kwargs)
                finally:
                    elapsed = time.time() - start
                    metrics.track_metric(metric_name, elapsed)
            return wrapper
        return decorator

### ==== ErrorTracker ==== ###
class ErrorTracker:
    """
    Central error tracking registry.
    """
    def __init__(self):
        self._lock = Lock()
        self.errors: Dict[str, int] = {}

    def record(self, error_type: str, context: Optional[Dict[str, Any]]=None):
        with self._lock:
            self.errors.setdefault(error_type, 0)
            self.errors[error_type] += 1
            logger.error(f"Error tracked: {error_type}", context=context, extra={"count": self.errors[error_type]})
            if self.errors[error_type] > 10:
                logger.warning(f"ALERT: Error {error_type} count exceeded threshold ({self.errors[error_type]})", context=context)

    def get_stats(self) -> Dict[str, int]:
        with self._lock:
            return dict(self.errors)

error_tracker = ErrorTracker()

### ==== Request ID utils ==== ###
def generate_request_id() -> str:
    return str(uuid.uuid4())

# ### ==== Example Usage ==== ###
# if __name__ == "__main__":
#     req_id = generate_request_id()
#     logger.info("RAG system startup", context={"component": "monitor"}, request_id=req_id)
#     metrics.track_metric("startup_time", 2.3)
#     metrics.record_query("example query", {"sources":[1]}, 0.14)
#     error_tracker.record("FileNotFound", context={"path": "badfile.txt", "req": req_id})
#
#     @PerformanceMonitor.track_timing("random_sleep")
#     def zzz():
#         time.sleep(0.1)
#     zzz()
#     metrics.export_metrics()
