# Durable local Worker Service

The Worker Service runs as one local process on loopback. The orchestrator uses
`RemoteExecutor` to submit an immutable request, poll its execution handle, and
retrieve the reviewed result. The service owns its SQLite execution database,
workspaces, runtime, artifacts, and repository clone; the Manager imports and
reviews the returned Git bundle through the existing merge path.

This is a single-service design, not distributed scheduling. The Worker Service
keeps its execution journal in SQLite and does not require PostgreSQL, Kubernetes,
or a separate queue. A coordinator may separately use PostgreSQL for shared
orchestrator state and LangGraph checkpoints.

## Shared orchestrator state

The coordinator defaults to SQLite for local runs. To share task, report,
assignment, and LangGraph checkpoint state across coordinator processes, set
`storage.backend: postgres` in its config and provide a PostgreSQL connection URL
through `CODEFURY_DATABASE_URL` (or `storage.postgres_dsn`). PostgreSQL schemas
are created and migrated on startup. The Worker Service's `paths.execution_db`
remains a node-local SQLite journal and is not moved to the coordinator database.

## Prepare the worker repository

The Worker Service needs an independent clone of the trusted integration
repository. `RemoteExecutor` checks whether each requested base commit exists on
the service and sends a self-contained Git bundle when it does not. The service
pins imported bases under `refs/orchestrator/bases/` without changing its
checked-out branch. Seed the clone before starting work when convenient:

```bash
git clone --no-hardlinks /path/to/integration-repo /path/to/worker-repo
```

The service does not read or write the orchestrator's worktree directory. Base
bundles travel to the service before submission; reviewed result bundles travel
back to the orchestrator. The service verifies the requested SHA and required
Git objects before accepting an execution.

## Durable lifecycle

The Worker Service uses `paths.execution_db` (default
`./data/worker-executions.db`, relative to the service config directory) as its
SQLite source of truth. SQLite WAL mode and full synchronous commits are
configured. A sibling `worker-executions.artifacts/` directory stores each
execution's result JSON, stdout/stderr/test logs, manifest, and optional reviewed
Git bundle. Artifacts are written to a staging directory, fsynced, and atomically
published before the terminal state is committed in SQLite.

The database persists canonical request JSON and its hash, the stable execution
ID, lifecycle state, workspace reservation, review decision, result and artifact
path, and Docker container identity. Re-submitting the same `(repo_id, task_id,
attempt)` with the same request returns the original execution ID; changed input
for that key conflicts. A review decision is immutable and must explicitly
authorize a retry. A file lock prevents a second Worker Service process from
owning the same database.

The database is bound to the configured repository ID and the canonical path
of the Worker Service clone. Startup rejects a mismatch before recovery. A
nonempty database created before repository binding has no verified clone path
and is also rejected. Keep that database and its artifacts for reference and
configure a new database path for new work.

On startup, recovery completes before the service can report healthy:

- A `queued` execution resumes with the same execution ID because no runtime
  side effect has begun.
- A `running` execution is never rerun. It becomes an infrastructure-interrupted
  failure after owned runtime cleanup is attempted.
- A `finalizing` execution is promoted only if its complete artifact manifest,
  result, logs, and optional Git bundle validate. Invalid/incomplete artifacts
  produce a safe failed result.
- If runtime cleanup cannot be confirmed, the workspace reservation stays
  locked and review and retry requests are rejected. Docker can verify cleanup
  during a later recovery. An interrupted host-process attempt stays locked
  across restarts because the service cannot verify that its worker and all
  descendants have stopped.
- Completed results and bundles remain available from the result and bundle
  endpoints after restart.

For Docker runtime, container names are deterministic from the service and
execution IDs. Containers carry managed, service, execution, task, and attempt
labels. Recovery only stops/removes containers whose labels exactly match this
service and execution; unrelated containers are left untouched. Orphaned
containers carrying this service's labels are removed during reconciliation.

Keep the execution database, its artifact directory, and service workspaces on
persistent local storage. Stop the service before copying these files for a
backup so the SQLite WAL and artifacts are captured consistently.

## Build and configure the Docker worker image

The default runtime remains `process`. To run Worker Service attempts in Docker,
build the image from the repository root:

```bash
docker build --file docker/worker.Dockerfile --tag codefury-worker:dev .
```

For a Worker Service-owned config, set:

```yaml
execution:
    runtime: docker
    worker_command: [python, /opt/codefury/fake_worker.py]
    docker:
        image: codefury-worker:dev
        cpu_limit: 2
        memory_limit_mb: 1024
        network: none
paths:
    workspaces: ./worker-workspaces
    execution_db: ./data/worker-executions.db
```

Each attempt runs the `ExecutionRequest` test command in the container. A
host-specific Python executable path is mapped to the image's `python`, while
the remaining arguments are preserved; other test executables must be installed
in the worker image. Each attempt gets a non-root container with a private
writable checkout, a read-only mount of the service Git object store, no Docker
socket, no inherited service environment, and the configured CPU/memory/network
limits. The service imports and verifies the container's transfer bundle, creates
the reviewed commit itself, then publishes the durable execution result. Created
containers are stopped and removed after result collection.

The default `network: none` is intended for fake-worker testing. Real agent CLIs
need an explicit, controlled model-provider network and credential policy; this
image/runtime does not forward host credentials. The post-merge integration gate
remains an orchestrator-side test, as defined by the executor boundary ADR.

## Start the Worker Service

From the `orchestrator/` project directory, start a service with a config file
owned by the worker process. Keep its `paths.workspaces` and `paths.execution_db`
separate from the orchestrator's state/workspaces and use a trusted disposable
repository:

```bash
python -m orchestrator.execution.worker_service \
  --repo-root /path/to/worker-repo \
  --repo-id /absolute/path/to/integration-repo \
  --config /path/to/worker-config.yaml \
  --port 8765
```

`--repo-id` must match the ID used by the orchestrator (currently its resolved
integration repository path). The API binds to `127.0.0.1` only and has no
production authentication; do not expose it publicly or use it with an
untrusted repository. `execution.worker_timeout_s` must match the orchestrator
config. For a no-LLM smoke run, point `worker_command` at
`orchestrator/scripts/fake_worker.py` relative to the worker repository root.

## Select RemoteExecutor

In the orchestrator's `config.yaml`, set:

```yaml
execution:
    executor: remote
    remote_url: http://127.0.0.1:8765
    remote_request_timeout_s: 10
    remote_poll_interval_s: 0.25
    remote_recovery_deadline_s: 60
    remote_max_backoff_s: 5
```

`remote_recovery_deadline_s` bounds how long a `wait(handle)` call reconnects
after transport failures; `remote_max_backoff_s` caps exponential reconnect
delays. If the deadline expires, `ExecutionOutcomeUnknownError` carries the same
handle. The caller can invoke `wait(handle)` again on that same `RemoteExecutor`
when connectivity returns. If all POST retries lose their response, the same
exception carries the immutable request but no handle yet; after reconnecting,
the caller may submit that exact request again so the service's idempotency key
returns the original handle. Do not advance the attempt or alter the request
until the outcome is resolved. The client never resubmits while waiting, and the
graph worker propagates unknown outcomes instead of manufacturing an ordinary
failed report that Manager could automatically retry.

Run the existing Manager workflow as usual, for example:

```bash
python -m orchestrator manage \
  --goal "add a generated module" \
  --sub-goal "create one module" \
  --config config.yaml
```

A successful test result and matching imported commit SHA are both required
before the unchanged Manager can merge. Failed tests can still report a commit
for review, but that report cannot pass the merge gate. Direct in-process
`LocalExecutor` instances without an `ExecutionStore` retain their existing
volatile behavior; the Worker Service entrypoint always supplies the durable
store.
