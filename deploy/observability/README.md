# CodeFury execution observability

This is an opt-in local setup. Nothing installs, opens a port or exports a
trace by default. No Grafana, Prometheus or OpenTelemetry dependency is needed
in an execution container.

## Enable a run

From `orchestrator/`, install the additional dependencies in both the
coordinator and Worker Service environments. In each shell:

```sh
python -m pip install -r requirements-observability.txt
export CODEFURY_TELEMETRY=1
# Optional: only set this if you have a trusted OTLP/HTTP traces receiver.
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:4318/v1/traces
# For a deterministic local demo:
export OTEL_TRACES_SAMPLER=parentbased_always_on
```

Run a [Worker Service and coordinator](../../orchestrator/WORKER_SERVICE.md)
as usual. Without the OTLP endpoint the opt-in metrics and local JSON span
logs still work, but spans are not exported. A single W3C `traceparent`
travels with the submission, **not** in the durable request body or its hash.
The worker thread continues that trace; no baggage or prompt crosses in
telemetry headers. If you embed the library rather than using the CLI, call
`orchestrator.telemetry.start("coordinator")` once and `stop()` on shutdown.

Scrape `http://127.0.0.1:9464/metrics` for the coordinator and port `9465`
for the Worker Service. Change `CODEFURY_METRICS_PORT` per process if needed
and adjust the scrape targets. Do not expose these development HTTP endpoints
publicly. A missing dependency or busy port produces a local warning.

## Provision the dashboard

Use dedicated local instances of Prometheus and Grafana on the same host.
The following commands assume their unpacked distributions, not containers.
In the first shell, from this directory:

```sh
promtool check config prometheus.yml
prometheus --config.file="$PWD/prometheus.yml" --web.listen-address=127.0.0.1:9090
```

In the second, from this directory, set `GRAFANA_HOME` to the local Grafana
distribution. Use a fresh writable data directory for this demo:

```sh
export CODEFURY_DASHBOARD_DIR="$PWD/dashboards"
export GF_PATHS_PROVISIONING="$PWD/provisioning"
export GF_PATHS_DATA="$(mktemp -d)"
export GF_SERVER_HTTP_ADDR=127.0.0.1
"$GRAFANA_HOME/bin/grafana" server --homepath "$GRAFANA_HOME"
```

Open [CodeFury / Execution health](http://127.0.0.1:3000/d/codefury-executions).
The file provider and datasource UID are already wired. One unavailable
target is expected when using only the local executor or when the coordinator
has exited. Counters are per process, **not** a durable accounting ledger.
A short-lived command may finish between scrapes; use its trace and JSONL.

## Read the signals

* A manager run groups claim, dispatch, worker acceptance, preparation,
  execution, artifact publication, wait, review, retry and manager merge.
  The trace ID is the run correlation key; epic resumes add an outer epic
  span. Attempts carry their attempt number. On process restart there is a
  new trace; opaque task fingerprints remain comparable. No cross-restart
  parent reconstruction or per-heartbeat events.
* The queue and capacity panels measure the **local execution pool**, not
  PostgreSQL dispatch backlog, unscheduled DAG nodes or Kubernetes pending
  Pods. Execution duration includes finalization. Percentiles are histogram
  estimates over two minutes; they need observations and at least two scrapes.
  The unknown counter is updated when the scheduler accepts an unknown
  outcome. Merge counters cover manager merge attempts, not every Git command.
* The tokens panel sums usage reported by workers; missing reports add
  nothing. The runtime has no verified price per model, so no USD estimate
  is fabricated.
* Prometheus labels are fixed outcomes and standard histogram buckets; no
  task, user, path or execution IDs. Trace/log identifiers are truncated
  SHA-256 fingerprints, not an authorization mechanism. Opt-in structured
  fields omit prompts, warnings, code, exception messages and responses.
  This is **not** a scrubber for third-party logs, existing artifacts or
  terminal output. Keep exporter configuration and destinations trusted.

## Verify locally

```sh
cd ../../orchestrator
pytest -q tests/test_telemetry.py tests/execution/test_remote_executor_e2e.py
```

The trace test uses a temporary OTLP/HTTP receiver and a separate Worker
Service process. A fake worker fails once, receives feedback, succeeds on
retry and merges in a disposable repository. Both attempts must share one
trace, with the correct HTTP and thread parentage. Other checks cover
redaction, rejected submissions, queued cancellation and bounded labels.
The provisioning files were checked with Prometheus 3.2.1 and Grafana
11.6.1 against local test events; all nine panel queries returned data.
