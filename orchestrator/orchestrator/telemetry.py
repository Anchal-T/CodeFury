"""Opt-in process telemetry. No SDK imports, threads or servers by default."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import contextmanager, suppress
from time import monotonic, time_ns

_active = None


def fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:24]


class _Telemetry:
    def __init__(self, role: str):
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.trace.propagation.tracecontext import (
            TraceContextTextMapPropagator,
        )
        from prometheus_client import (
            CollectorRegistry,
            Counter,
            Gauge,
            Histogram,
            start_http_server,
        )

        self.role = role
        self.provider = TracerProvider(resource=Resource({"service.name": f"codefury-{role}"}))
        if os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            self.provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        self.tracer = self.provider.get_tracer("codefury")
        self.propagator = TraceContextTextMapPropagator()
        registry = CollectorRegistry()
        self.queued = Gauge(
            "codefury_queue_depth", "Waiting in the execution pool", registry=registry
        )
        self.active = Gauge("codefury_active_workers", "Running executions", registry=registry)
        self.capacity = Gauge(
            "codefury_worker_slots", "Configured execution pool slots", registry=registry
        )
        buckets = (0.01, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600)
        self.wait = Histogram(
            "codefury_queue_wait_seconds",
            "Worker pool wait",
            buckets=buckets,
            registry=registry,
        )
        self.duration = Histogram(
            "codefury_execution_seconds",
            "Execution including finalization",
            buckets=buckets,
            registry=registry,
        )
        self.results = Counter(
            "codefury_executions", "Execution outcomes", ["outcome"], registry=registry
        )
        self.merges = Counter(
            "codefury_merges", "Manager merge attempts", ["outcome"], registry=registry
        )
        self.unknown = Counter(
            "codefury_unknown", "Unknown outcomes accepted by the scheduler", registry=registry
        )
        self.tokens = Counter(
            "codefury_tokens", "Worker-reported tokens, not estimated spend", registry=registry
        )
        port = int(
            os.getenv("CODEFURY_METRICS_PORT", "9464" if role == "coordinator" else "9465")
        )
        self.server, self.thread = start_http_server(port, addr="127.0.0.1", registry=registry)


def start(role: str) -> None:
    """Call once at process startup; a configuration error must not block work."""
    global _active
    if _active is None and os.getenv("CODEFURY_TELEMETRY") == "1":
        try:
            _active = _Telemetry(role)
        except (ImportError, OSError, ValueError, OverflowError):
            print(
                "CodeFury telemetry disabled: check optional dependencies and metrics port",
                file=sys.stderr,
            )


def stop() -> None:
    global _active
    state, _active = _active, None
    if state is not None:
        state.server.shutdown()
        state.server.server_close()
        state.thread.join(timeout=2)
        state.provider.shutdown()


def trace_headers() -> dict[str, str]:
    """Only W3C traceparent crosses the wire. No baggage or exporter metadata."""
    carrier = {}
    if _active is not None:
        _active.propagator.inject(carrier)
    return {"traceparent": carrier["traceparent"]} if "traceparent" in carrier else {}


@contextmanager
def span(name: str, *, task_id=None, attempt=None, execution_id=None, traceparent=None):
    """Correlate opaque identities; never record request bodies or exception text."""
    state = _active
    if state is None:
        yield
        return

    from opentelemetry.trace import StatusCode

    fields = {}
    if task_id:
        fields["task"] = fingerprint(task_id)
    if execution_id:
        fields["execution"] = fingerprint(execution_id)
    if attempt is not None:
        fields["attempt"] = attempt
    parent = None
    if traceparent:
        parent = state.propagator.extract({"traceparent": traceparent})
    with state.tracer.start_as_current_span(
        name,
        context=parent,
        attributes=fields,
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        failed = False
        try:
            yield current
        except BaseException:
            failed = True
            current.set_status(StatusCode.ERROR)
            raise
        finally:
            context = current.get_span_context()
            failed = (
                failed
                or current.is_recording()
                and current.status.status_code == StatusCode.ERROR
            )
            with suppress(OSError, ValueError):
                print(
                    json.dumps(
                        {
                            "event": name,
                            "service": state.role,
                            "trace_id": f"{context.trace_id:032x}",
                            "span_id": f"{context.span_id:016x}",
                            "error": failed,
                            "timestamp_ns": time_ns(),
                            **fields,
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )


def submit(pool, run, record):
    """Propagate only the trace to pool threads. Balance gauges on every exit."""
    state = _active
    if state is None:
        return pool.submit(run, record)

    headers = trace_headers()
    queued_at = monotonic()
    state.queued.inc()

    def execute():
        state.queued.dec()
        state.wait.observe(monotonic() - queued_at)
        request = record.request
        outcome = "error"
        with state.active.track_inprogress(), state.duration.time():
            try:
                with span(
                    "worker.execute",
                    task_id=request.task_id,
                    attempt=request.attempt,
                    execution_id=record.handle.execution_id,
                    **headers,
                ) as current:
                    result = run(record)
                    if result.state in ("succeeded", "failed", "timed_out", "cancelled"):
                        outcome = result.state
                    if current is not None:
                        from opentelemetry.trace import StatusCode

                        current.set_attribute("outcome", outcome)
                        if outcome not in ("succeeded", "cancelled"):
                            current.set_status(StatusCode.ERROR)
                    return result
            finally:
                state.results.labels(outcome).inc()

    try:
        future = pool.submit(execute)
    except BaseException:
        state.queued.dec()
        raise
    future.add_done_callback(lambda done: state.queued.dec() if done.cancelled() else None)
    return future


def capacity(slots: int) -> None:
    if _active:
        _active.capacity.set(slots)


def log_record(kind: str, fields: dict) -> dict:
    """Limit opt-in JSONL to identifiers and typed facts, never free-form text."""
    if _active is None and os.getenv("CODEFURY_TELEMETRY") != "1":
        return {"event": kind, **fields}
    safe = {
        key: fields[key]
        for key in ("attempt", "tokens_used", "level", "with_feedback")
        if type(fields.get(key)) in (int, bool)
    }
    known = ("report", "critic", "task_start", "task_end", "merge", "retry")
    safe["event"] = kind if kind in known else "other"
    if isinstance(fields.get("task_id"), str):
        safe["task_id"] = fingerprint(fields["task_id"])
    if fields.get("status") in ("done", "failed", "review", "pending", "in_progress"):
        safe["status"] = fields["status"]
    parent = trace_headers().get("traceparent")
    if parent:
        safe["trace_id"] = parent.split("-")[1]
    return safe


def merged(outcome: str) -> None:
    if _active and outcome in ("merged", "conflict", "error"):
        _active.merges.labels(outcome).inc()


def unknown() -> None:
    if _active:
        _active.unknown.inc()


def tokens(count: int) -> None:
    if _active and count > 0:
        _active.tokens.inc(count)
