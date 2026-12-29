"""Structured JSON logging and in-process request metrics."""

import json
import logging
import statistics
from collections import deque
from datetime import UTC, datetime
from typing import Any


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
        }
        entry.update(getattr(record, "extra_data", {}))
        return json.dumps(entry, default=str)


def get_logger(name: str = "endtoendrag") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


class MetricsCollector:
    """Process-local counters. Latency percentiles cover the last 1,000 served answers."""

    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.blocked = 0
        self.refusals = 0
        self.cache_hits = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._latencies: deque[float] = deque(maxlen=1000)

    def record_answer(
        self,
        latency_ms: float,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached: bool = False,
        refused: bool = False,
    ) -> None:
        self.requests += 1
        self.cache_hits += cached
        self.refusals += refused
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self._latencies.append(latency_ms)

    def record_error(self) -> None:
        self.requests += 1
        self.errors += 1

    def record_blocked(self) -> None:
        self.requests += 1
        self.blocked += 1

    @property
    def summary(self) -> dict[str, Any]:
        def rate(n: int) -> float:
            return round(n / self.requests, 4) if self.requests else 0.0

        latencies = list(self._latencies)
        p95 = (
            statistics.quantiles(latencies, n=20, method="inclusive")[-1]
            if len(latencies) > 1
            else sum(latencies)
        )
        return {
            "total_requests": self.requests,
            "total_errors": self.errors,
            "total_blocked": self.blocked,
            "total_refusals": self.refusals,
            "error_rate": rate(self.errors),
            "cache_hit_rate": rate(self.cache_hits),
            "p50_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
            "p95_latency_ms": round(p95, 2),
            "total_input_tokens": self.input_tokens,
            "total_output_tokens": self.output_tokens,
        }
