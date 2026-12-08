# Local Worker Service prototype

This prototype runs the Worker Service as a separate process on loopback. The
orchestrator keeps its SQLite state and uses `RemoteExecutor` to submit, poll,
and retrieve tasks. The service owns a separate `LocalExecutor`, registry,
repository clone, and worktree directory. The Manager imports a Git bundle,
checks the returned commit SHA, and then uses its existing review/merge path.

## Prepare the worker repository

The Worker Service needs an independent clone of the trusted integration
repository. `RemoteExecutor` checks whether each requested base commit exists on
the service and sends a self-contained Git bundle when it does not. The service
pins imported bases under `refs/orchestrator/bases/` without changing its
checked-out branch. Seed the clone before starting work when convenient:

```bash
git clone --no-hardlinks /path/to/integration-repo /path/to/worker-repo
```

The worker service does not read or write the orchestrator's worktree directory.
Base bundles travel from the orchestrator to the service before submission;
reviewed result bundles continue to travel back to the orchestrator. The service
verifies the requested SHA and required Git objects before accepting an execution.

## Build and configure the Docker worker image

The default runtime remains `process`. To run Worker Service attempts in Docker,
build the image from the repository root:

```bash
docker build --file docker/worker.Dockerfile --tag codefury-worker:dev .
```

The initial image contains Git, pytest, and the fake worker only. For a Worker
Service-owned config, set:

```yaml
execution:
    runtime: docker
    worker_command: [python, /opt/codefury/fake_worker.py]
    docker:
        image: codefury-worker:dev
        cpu_limit: 2
        memory_limit_mb: 1024
        network: none
```

Each attempt runs the `ExecutionRequest` test command in the container. A
host-specific Python executable path is mapped to the image's `python`, while
the remaining arguments are preserved; other test executables must be installed
in the worker image. Each attempt gets a non-root container with a private writable checkout, a read-only
mount of the service Git object store, no Docker socket, no inherited service
environment, and the configured CPU/memory/network limits. The service imports
and verifies the container's transfer bundle, creates the reviewed commit itself,
and then uses the existing result-bundle and Manager flow. Containers are
stopped and removed after result collection.

The default `network: none` is intended for fake-worker testing. Real agent CLIs
will need an explicit, controlled model-provider network and credential policy;
this image/runtime does not forward host credentials. The post-merge integration
gate remains an orchestrator-side test, as defined by the executor boundary ADR;
worker execution and its per-attempt tests run inside the selected runtime.

## Start the Worker Service

From the `orchestrator/` project directory, start a service with a config file
owned by the worker process. Keep its `paths.workspaces` separate from the
orchestrator's workspaces and use a trusted disposable repository:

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
untrusted repository.

The worker config supplies the usual `execution.worker_command`, worker timeout,
concurrency, and a service-owned `paths.workspaces` directory. Its
`execution.worker_timeout_s` must match the orchestrator config so the existing
Executor contract remains consistent. For a no-LLM smoke run, point
`worker_command` at `orchestrator/scripts/fake_worker.py` (relative to the repo
root).

## Select RemoteExecutor

In the orchestrator's `config.yaml`, set:

```yaml
execution:
    executor: remote
    remote_url: http://127.0.0.1:8765
    remote_request_timeout_s: 10
    remote_poll_interval_s: 0.25
```

Run the existing Manager workflow as usual, for example:

```bash
python -m orchestrator manage \
  --goal "add a generated module" \
  --sub-goal "create one module" \
  --config config.yaml
```

The result endpoint is idempotent. The Worker Service also de-duplicates a
repeated submission by repository/task/attempt, so a lost HTTP response can be
retried without starting the same attempt twice. The execution registry is
in-memory: service restart recovery is intentionally not supported.

A successful test result and matching imported commit SHA are both required
before the unchanged Manager can merge. Failed tests still report a commit for
review, but that report cannot pass the merge gate.
