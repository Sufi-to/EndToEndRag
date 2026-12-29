import json
import logging

from app.monitoring import JSONFormatter, MetricsCollector


def test_log_lines_are_json_with_extra_fields():
    record = logging.LogRecord("n", logging.INFO, "f.py", 1, "hello %s", ("you",), None)
    record.extra_data = {"thread_id": "t1", "odd": object}
    entry = json.loads(JSONFormatter().format(record))
    assert entry["message"] == "hello you"
    assert entry["level"] == "INFO"
    assert entry["thread_id"] == "t1"


def test_summary_without_requests():
    summary = MetricsCollector().summary
    assert summary["error_rate"] == 0.0
    assert summary["p95_latency_ms"] == 0


def test_summary_counts_and_percentiles():
    metrics = MetricsCollector()
    for latency in range(1, 101):
        metrics.record_answer(latency, input_tokens=2, output_tokens=1, cached=latency <= 50)
    metrics.record_error()
    metrics.record_blocked()
    summary = metrics.summary
    assert summary["total_requests"] == 102
    assert summary["total_errors"] == summary["total_blocked"] == 1
    assert summary["total_input_tokens"] == 200
    assert summary["cache_hit_rate"] == round(50 / 102, 4)
    # Errors must not drag latency down.
    assert summary["p50_latency_ms"] == 50.5
    assert 95 <= summary["p95_latency_ms"] <= 96
