"""Structured prediction logging and in-process metrics: a counter, a gauge and a latency distribution."""
import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")


class Monitor:
    def __init__(self, window=100):
        self.lock = threading.Lock()
        self.total_predictions = 0          # counter
        self.total_errors = 0               # counter
        self.recent_flags = deque(maxlen=window)  # feeds the gauge
        self.latencies_ms = []              # distribution

    def record(self, endpoint, model_version, prediction, confidence, latency_ms, flag=None):
        """Write ONE JSON line. Only derived outputs are logged: never the request body, personal data or keys."""
        line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "endpoint": endpoint, "model_version": model_version, "prediction": prediction,
                "confidence": confidence, "latency_ms": round(latency_ms, 3)}
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if flag is not None:
                self.recent_flags.append(int(flag))
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            with open(LOG_PATH, "a") as f:
                f.write(json.dumps(line) + "\n")

    def error(self):
        with self.lock:
            self.total_errors += 1

    def flagged_share_last_100(self):       # gauge
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {"p50": None, "p95": None, "p99": None}
        a = np.array(self.latencies_ms)
        return {f"p{q}": float(np.percentile(a, q)) for q in (50, 95, 99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "cancel_flagged_share_last_100": self.flagged_share_last_100(),
                "latency_ms": self.latency_percentiles()}


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000
