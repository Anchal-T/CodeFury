"""Opt-in telemetry must stay out of the execution authority and payloads."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import httpx
import pytest

from orchestrator import telemetry
from orchestrator.logging_setup import RunLogger


@pytest.fixture
def active(monkeypatch):
    pytest.importorskip("prometheus_client")
    pytest.importorskip("opentelemetry.sdk.trace")
    monkeypatch.setenv("CODEFURY_TELEMETRY", "1")
    monkeypatch.setenv("CODEFURY_METRICS_PORT", "0")
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "parentbased_always_on")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    telemetry.start("worker")
    try:
        yield telemetry._active
    finally:
        telemetry.stop()


def _metrics(active):
    return httpx.get(f"http://127.0.0.1:{active.server.server_port}/metrics").text


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("CODEFURY_TELEMETRY", raising=False)
    telemetry.start("coordinator")
    assert telemetry._active is None
    with telemetry.span("dispatch"):
        assert telemetry.trace_headers() == {}
    assert telemetry.log_record("critic", {"warnings": []}) == {
        "event": "critic",
        "warnings": [],
    }


def test_failed_start_keeps_redaction(monkeypatch, capsys):
    monkeypatch.setenv("CODEFURY_TELEMETRY", "1")
    monkeypatch.setenv("CODEFURY_METRICS_PORT", "private-marker")
    telemetry.start("worker")
    assert telemetry._active is None
    assert "private-marker" not in capsys.readouterr().err
    assert telemetry.log_record("private-marker", {"warnings": ["private-marker"]}) == {
        "event": "other"
    }


def test_redacted_logs_trace_and_exception(active, tmp_path, capsys):
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    active.provider.add_span_processor(SimpleSpanProcessor(exporter))
    marker = "private-marker"
    target = tmp_path / "events.jsonl"
    with (
        RunLogger(target) as logger,
        pytest.raises(ValueError, match=marker),
        telemetry.span("dispatch", task_id=marker, attempt=2),
    ):
        assert set(telemetry.trace_headers()) == {"traceparent"}
        logger.event("critic", task_id=marker, warnings=[marker], attempt=2, prompt=marker)
        raise ValueError(marker)
    (span,) = exporter.get_finished_spans()
    event = json.loads(target.read_text())
    assert event["trace_id"] == f"{span.context.trace_id:032x}"
    assert event["task_id"] == span.attributes["task"]
    assert not span.events and not span.status.is_ok
    assert marker not in span.to_json() + str(event) + capsys.readouterr().err + _metrics(
        active
    )


def test_pool_queue_cancellation_rejection_and_cardinality(active):
    entered = Event()
    release = Event()
    record = SimpleNamespace(
        request=SimpleNamespace(task_id="private-marker", attempt=1),
        handle=SimpleNamespace(execution_id="private-marker"),
    )

    def run(_):
        entered.set()
        assert release.wait(timeout=10)
        return SimpleNamespace(state="succeeded")

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = telemetry.submit(pool, run, record)
        try:
            assert entered.wait(timeout=3)
            queued = telemetry.submit(pool, run, record)
            metrics = _metrics(active)
            assert "codefury_queue_depth 1.0" in metrics
            assert "codefury_active_workers 1.0" in metrics
            assert queued.cancel()
        finally:
            release.set()
        first.result()
    with pytest.raises(RuntimeError):
        telemetry.submit(pool, run, record)
    telemetry.unknown()
    telemetry.merged("private-marker")
    telemetry.merged("conflict")
    telemetry.tokens(42)
    metrics = _metrics(active)
    assert "codefury_queue_depth 0.0" in metrics
    assert "codefury_active_workers 0.0" in metrics
    assert "codefury_execution_seconds_count 1.0" in metrics
    assert "codefury_unknown_total 1.0" in metrics
    assert "codefury_tokens_total 42.0" in metrics
    assert 'codefury_merges_total{outcome="conflict"} 1.0' in metrics
    assert "private-marker" not in metrics
