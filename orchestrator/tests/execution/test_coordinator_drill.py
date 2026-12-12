"""PostgreSQL recovery hints and a 50-task coordinator hard-kill drill.

With TEST_POSTGRES_DSN pointing at a disposable PostgreSQL database, run
pytest -q -s -m slow tests/execution/test_coordinator_drill.py
from orchestrator/. Only the model workload is a stand-in: each real worker
process writes its own file. Leases elapse on the database clock, not via SQL edits.
"""

from __future__ import annotations

import os
import signal
import sqlite3
import subprocess
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import httpx
import pytest
import yaml
from coordinator_drill import CAP, COUNT, WIDTH
from dispatch_dispatcher_support import (
    DSN,
    _request,
    _schema_dsn,
    harness,  # noqa: F401
    pg_scope,  # noqa: F401
)
from test_dispatch_restart_e2e import _service, _wait_until
from test_distributed_executor_e2e import _free_port, _git

from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.memory.postgres_store import PostgresStateStore

ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).with_name("coordinator_drill.py").resolve()
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")


def test_resume_hints_are_read_only_and_attempt_scoped(harness):  # noqa: F811
    h = harness
    h.save_task("busy")
    h.save_task("waiting")
    lease = h.state.claim_attempt("busy", 1, "owner", lease_seconds=30)
    assert lease
    with h.executor() as executor:
        executor.submit(_request("busy"))
        assert executor.recovery_hints({"busy": 1}) == (set(), 0.0)
        h.assignments.enable_admission(1, 1)
        bound, delay = executor.recovery_hints({"busy": 1, "waiting": 1})
        assert bound == {"busy"} and 0 < delay <= 30
        assert executor.recovery_hints({"busy": 2}) == (set(), 0.0)
        assert not h.state.claim_attempt("busy", 1, "other")
        assert h.state.heartbeat_attempt(lease)


def test_resume_waits_for_outbox_claim_even_before_binding(harness):  # noqa: F811
    h = harness
    h.assignments.enable_admission(1, 1)
    h.save_task("waiting")
    event = h.outbox.prepare_intent(_request("waiting"))
    claim = h.outbox.claim_specific(event.event_id, "owner", lease_s=20)
    assert claim
    bound, delay = h.outbox.recovery_hints(event.repo_id, {"waiting": 1})
    assert not bound and 0 < delay <= 20
    assert h.outbox.recovery_hints("unrelated", {"waiting": 1}) == (set(), 0.0)
    assert h.outbox.renew_claim(claim, 5)


def _prepare_worker(root: Path, git_init, python: str) -> Path:
    repo, clone = root / "repo", root / "worker"
    git_init(repo)
    _git(["commit", "--allow-empty", "-m", "base"], repo)
    _git(["clone", "--no-hardlinks", str(repo), str(clone)], root)
    _git(["config", "user.name", "Worker"], clone)
    _git(["config", "user.email", "worker@example.test"], clone)
    config = root / "worker.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "execution": {
                    "runtime": "process",
                    "worker_timeout_s": 120,
                    "worker_command": [python, str(DRIVER), "worker", str(root)],
                },
                "concurrency": {"max_workers": WIDTH},
                "paths": {"workspaces": "service-workspaces"},
            }
        ),
        encoding="utf-8",
    )
    return config


def _kill_when_saturated(cmd, env, pg, trace, logfile: Path) -> None:
    with (
        logfile.open("w", encoding="utf-8") as output,
        subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT
        ) as proc,
    ):

        def ready() -> bool:
            if proc.poll() is not None:
                pytest.fail(logfile.read_text(encoding="utf-8"))
            if trace.execute("SELECT count(*) FROM trace").fetchone()[0] < CAP:
                return False
            row = pg.execute(
                """SELECT
                    (SELECT count(*) FROM task_schedule_events WHERE event_type='dispatch') AS n,
                    count(*) FILTER (WHERE state='ACKNOWLEDGED') AS accepted,
                    count(*) FILTER (WHERE state='RETRY_WAIT') AS queued FROM dispatch_outbox"""
            ).fetchone()
            return row == {"n": COUNT, "accepted": CAP, "queued": WIDTH - CAP}

        try:
            _wait_until(ready, "Workers did not saturate admission", timeout_s=30)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
        if os.name == "posix":
            assert proc.returncode == -signal.SIGKILL
        assert trace.execute("SELECT sum(delta) FROM trace").fetchone()[0] == CAP
        leases = pg.execute(
            "SELECT state, count(*) AS n FROM dispatch_outbox GROUP BY state"
        ).fetchall()
        print(
            f"Coordinator exited {proc.returncode}: {COUNT} dispatched, {CAP} workers active"
        )
        print("Outbox at crash:", {row["state"]: row["n"] for row in leases})


def _check_results(pg, trace, expected, repo: Path) -> None:
    def tasks(sql):
        return Counter(row["task_id"] for row in pg.execute(sql))

    assert tasks("SELECT task_id FROM reports WHERE task_id != 'batch'") == expected
    assert (
        tasks("SELECT task_id FROM task_attempts WHERE state='completed' AND attempt=1")
        == expected
    )
    assert (
        tasks("SELECT task_id FROM distributed_assignments WHERE state='succeeded'")
        == expected
    )
    assert (
        tasks("SELECT task_id FROM dispatch_outbox WHERE state='ACKNOWLEDGED'")
        == expected
    )
    assert (
        tasks("SELECT task_id FROM task_schedule_events WHERE event_type='completion'")
        == expected
    )
    assert (
        tasks("SELECT task_id FROM task_schedule_events WHERE outcome='merged'")
        == expected
    )
    assert not pg.execute(
        "SELECT 1 FROM distributed_assignments WHERE state!='succeeded'"
    ).fetchone()
    ids = pg.execute(
        "SELECT DISTINCT remote_execution_id FROM distributed_assignments"
    ).fetchall()
    assert len(ids) == COUNT and all(row["remote_execution_id"] for row in ids)
    assert Counter(p.stem for p in repo.glob("batch-*.txt")) == expected
    assert int(_git(["rev-list", "--count", "--merges", "HEAD"], repo)) == COUNT

    events = trace.execute("SELECT task, delta FROM trace ORDER BY rowid").fetchall()
    assert Counter(task for task, delta in events if delta == 1) == expected
    assert Counter(task for task, delta in events if delta == -1) == expected
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    assert active == 0 and peak == CAP
    print(
        f"After replay: {COUNT} starts, {COUNT} worker reports, {COUNT} merges, peak {peak}/{CAP}"
    )


@pytest.mark.slow
def test_killed_coordinator_recovers_full_queue(
    tmp_path,
    git_init,
    python_bin,
    pg_scope,  # noqa: F811
    monkeypatch,
):
    for key in ("CODEFURY_S3_BUCKET", "CODEFURY_S3_ENDPOINT", "WORKER_CMD"):
        monkeypatch.delenv(key, raising=False)
    config = _prepare_worker(tmp_path, git_init, python_bin)
    repo = tmp_path / "repo"
    url = f"http://127.0.0.1:{_free_port()}"
    cmd = [python_bin, str(DRIVER), "coordinate", str(tmp_path), pg_scope, url]
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    with (
        PostgresStateStore(_schema_dsn(pg_scope)) as state,
        PostgresAssignmentStore(DSN, schema=pg_scope),
        closing(sqlite3.connect(tmp_path / "starts.db", isolation_level=None)) as trace,
        httpx.Client(base_url=url, timeout=5, trust_env=False) as client,
        _service(
            client, python_bin, tmp_path / "worker", config, repo_id=str(repo.resolve())
        ),
    ):
        trace.execute("CREATE TABLE trace (task TEXT, delta INTEGER)")
        state.init_schema()
        pg = state.connection()
        try:
            _kill_when_saturated(cmd, env, pg, trace, tmp_path / "coordinator.log")
            expected = Counter(t.id for t in state.tasks_by_parent("batch"))
            assert len(expected) == COUNT
            for phase in ("restart", "replay"):
                start = time.monotonic()
                result = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                print(f"{phase}: {time.monotonic() - start:.2f}s")
                assert result.returncode == 0, result.stderr
            _check_results(pg, trace, expected, repo)
        finally:
            (tmp_path / "release").touch()
