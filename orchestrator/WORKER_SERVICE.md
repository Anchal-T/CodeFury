# Local Worker Service prototype

This prototype runs the Worker Service as a separate process on loopback. The
orchestrator keeps its SQLite state and uses `RemoteExecutor` to submit, poll,
and retrieve tasks. The service owns a separate `LocalExecutor`, registry,
repository clone, and worktree directory. The Manager imports a Git bundle,
checks the returned commit SHA, and then uses its existing review/merge path.

## Prepare the worker repository

The Worker Service needs an independent clone containing the exact base commit
that the orchestrator will send in each `ExecutionRequest`. For this prototype,
seed that clone from the trusted integration repository before starting work:

```bash
git clone --no-hardlinks /path/to/integration-repo /path/to/worker-repo
```

The worker service does not read or write the orchestrator's worktree directory.
Only the returned bundle crosses back to the orchestrator. Importing new base
commits into the worker clone is not part of this prototype; if a requested base
SHA is missing there, the execution fails and cannot be merged.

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
