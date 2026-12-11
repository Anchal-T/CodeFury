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

## Shared Kubernetes artifacts (ANC-13)

Opt-in only. The default remains local storage. For a **fresh** Worker Service
execution DB with `execution.runtime: kubernetes`, rebuild the worker image from
this revision (the supervisor now performs a single upload). On the trusted
Worker Service host, install the optional SDK alongside the usual requirements:

```bash
python -m pip install 'botocore>=1.36,<2'
export CODEFURY_S3_BUCKET=codefury-private
export CODEFURY_S3_ENDPOINT=https://objects.example.org
export AWS_DEFAULT_REGION=us-east-1
# Start the Worker Service as below with your configured SDK credential chain.
```

Use a private bucket supporting SigV4, strong read-after-write, and conditional
`PutObject` with `If-None-Match: *`. Enforce conditional writes, no deletes and
no public access in bucket policy. Scope controller access to Get/Put for
`codefury/v1/<service_id>/*` and the ability to distinguish missing objects
(404) from denied reads (403). Use credentials valid through each run. Pin
the endpoint and bucket: restarting with a different store fails closed.
Keep SQLite and the controller clone persistent. This is not failover for
a lost controller disk.

- Allow the Pod to reach **only** the configured S3 host on TCP 443 in
  addition to normal worker policy. Trust the endpoint CA in both images.
  HTTP is accepted only for loopback tests. No SDK, bucket credentials or
  service account token are passed to the Pod.
- A unique execution ID is reserved once per repository/task/attempt. A
  short-lived URL permits one conditional PUT to its `staged` key only.
  Treat the URL as a secret; do not log request bodies or URL queries.
  The supervisor uploads one SHA-256-framed report and optional Git bundle
  (64 MiB total limit) before returning. Lost, **unuploaded** work is not
  recoverable. A missing upload is a failed attempt, never implicit success.
- Staging is untrusted. The controller checks the request hash, schema,
  checksum, test consistency and Git transfer parent, then publishes the
  service-generated result, logs and reviewed bundle under their digests.
  A conditional `manifest.json` PUT commits the set. Only after read-back
  validation does SQLite conditionally commit its pointer and terminal state.
  Identical writes are safe to repeat; conflicting manifests are rejected.
- On an ambiguous storage error, restore access and restart the Worker
  Service. It recovers running uploads and finishes pending publications
  without rerunning commands. Failed Job cleanup keeps the workspace fenced
  until a subsequent startup confirms cleanup. Resolve any corrupt immutable
  publication manually; it is never silently replaced.
- The Manager still reviews over the existing HTTP API and imports into its
  own clone. For separate hosts, use an authenticated SSH loopback tunnel
  (`ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 worker-host`) and point the
  Manager at `http://127.0.0.1:8765`. Never expose the service publicly.
  Verify the Manager can inspect the report and commit after the Pod is gone.

Local proof, from `orchestrator/`:

```bash
python -m pip install 'moto[server]>=5.1,<6' 'botocore>=1.36,<2'
python -m pytest -q tests/execution/test_s3_artifacts.py
```

This runs real Git clones, the worker supervisor subprocess, loopback
Worker Service HTTP and Moto S3. The Kubernetes API and Pod loss are
simulated. It does not prove cloud IAM, CNI enforcement, a physical
two-host deployment or a particular S3 vendor's conditional semantics.

## Shared orchestrator state

The coordinator defaults to SQLite for local runs. To share task, report,
assignment, and LangGraph checkpoint state across coordinator processes, set
`storage.backend: postgres` in its config and provide a PostgreSQL connection URL
through `CODEFURY_DATABASE_URL` (or `storage.postgres_dsn`). PostgreSQL schemas
are created and migrated on startup. The Worker Service's `paths.execution_db`
remains a node-local SQLite journal and is not moved to the coordinator database.

## Repository authority (PostgreSQL control plane)

Give the coordinator a dedicated integration checkout on a named branch
(outside `orchestrator/` and `codefury/`) with Git 2.38+ and a commit identity.
All coordinators for that project must see **the same Git refs**. A second
independent clone is not shared authority. Only the control plane may write
this checkout; do not mount it in workers or forward Git write credentials.
Use separate OS/storage permissions and the isolated Docker/Kubernetes
runtime for untrusted jobs. Local process execution is not a sandbox.

The Worker Service returns a bundle, never a publication command. Import
accepts only the expected worker scratch branch. The Manager and Domain
Lead call the same in-process Repository Service for passing reviews:

1. Lock the task against claims. Require the newest fence, attempt number
   and exact stored completed report. Insert one durable `merge_queue` ticket
   per fence (state schema v4), then commit before waiting. Pre-fence
   reports remain readable but cannot authorize new distributed publication.
2. A reviewer drains older committed tickets on the same target through
   its own. A PostgreSQL transaction advisory lock serializes the target
   (canonical checkout path + branch); a separate connection keeps worker
   heartbeats free. Use the **same absolute path, database/schema and test
   configuration** on each coordinator. Set database idle-transaction and
   lock timeouts high enough for a full gate. No separate daemon or broker.
3. Recheck the fence, pin the immutable reviewed commit at
   `refs/codefury/attempts/<sha256(task-id)>/<attempt>-<fence>`, then build
   a candidate on the current tip. Conflicts follow the existing Domain
   Lead reconciliation path. A newer fence invalidates an old ticket.
4. Run the configured test command in a fresh shallow, detached Git checkout
   of the exact candidate. It has no remote, linked worktree or inherited
   coordinator credentials. Only exit **0** advances a queued merge, even
   when the worker accepted pytest's no-tests exit 5. A timeout or failing
   combination leaves the target unchanged. The existing final aggregate
   tests are separate. This is host execution for **trusted code**, not a
   security sandbox: the command can still access the host filesystem.
5. One Git ref transaction verifies scratch and attempt tips and conditionally
   updates the current branch, `refs/heads/codefury/project` and ancestor
   `refs/heads/codefury/{manager,domain,epic}/<sha256(id)>` snapshots.
   A changed tip rejects the transaction. A create-only receipt under
   `refs/codefury/published/<sha256(task-id)>/<attempt>-<fence>` records the
   winning candidate in the same transaction.

Resume the interrupted run or submit another review on the same target to
drain queued work. Restore the original command and timeout if the gate
fingerprint changed. A crash before publication can repeat tests, so use
side-effect-free commands. After Git commits, a replay verifies the receipt
instead of republishing, even if the worker branch is gone. An interrupted
checkout can be completed from its exact parent index; conflicting local
edits require operator inspection. Do not edit the checkout during a run.
Task status and queue outcome commit together, but PostgreSQL, Git refs and
working files are **not** a single atomic transaction. A hard kill inside a
test can leave an unregistered temporary directory for OS cleanup.

Publication is local, not a network push. SQLite retains single-coordinator
behavior. With `TEST_POSTGRES_DSN` set to a disposable test database, run:

```bash
python -m pytest -q tests/execution/test_repository_service.py \
  tests/execution/test_integration_gate.py tests/memory/test_postgres_merge_queue.py \
  tests/graph/test_merge_queue_graph.py tests/graph/test_dag_driver_outbox.py
```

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
before the Manager can merge. Failed tests can still report a commit
for review, but that report cannot pass the merge gate. Direct in-process
`LocalExecutor` instances without an `ExecutionStore` retain their existing
volatile behavior; the Worker Service entrypoint always supplies the durable
store.
