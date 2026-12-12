"""Bind report provenance and frozen worker evidence to trusted coordinator scope."""

from __future__ import annotations

from collections.abc import Callable

from orchestrator.contracts import Report, Task
from orchestrator.memory.postgres_store import PostgresStateStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS repo_context_v1_reports (
    fence BIGINT PRIMARY KEY REFERENCES task_attempts(fencing_token) ON DELETE CASCADE,
    tenant TEXT NOT NULL, repo TEXT NOT NULL, revision TEXT NOT NULL,
    domain TEXT, goal TEXT NOT NULL, accepted_at_sha TEXT
);
CREATE INDEX IF NOT EXISTS repo_context_v1_by_revision
    ON repo_context_v1_reports(tenant, repo, accepted_at_sha);
CREATE TABLE IF NOT EXISTS repo_context_v1_attempts (
    digest TEXT PRIMARY KEY, evidence TEXT NOT NULL
);
"""


class ContextLedger:
    def __init__(self, dsn: str, tenant: str, repo: str) -> None:
        self._dsn = dsn
        self._scope = (tenant, repo)

    @staticmethod
    def _init(db) -> None:
        with db.transaction():
            db.execute("SELECT pg_advisory_xact_lock(hashtext('codefury.context.v1'))")
            db.execute(_SCHEMA)

    def pin(self, digest: str, build: Callable[[], str]) -> str:
        """A replay must not change a dispatch payload if an index arrives late."""
        with PostgresStateStore(self._dsn) as store:
            db = store.connection()
            self._init(db)
            select = "SELECT evidence FROM repo_context_v1_attempts WHERE digest=%s"
            existing = db.execute(select, (digest,)).fetchone()
            if existing is not None:
                return existing["evidence"]
            db.execute(
                "INSERT INTO repo_context_v1_attempts(digest,evidence) VALUES (%s,%s) "
                "ON CONFLICT DO NOTHING",
                (digest, build()),
            )
            return db.execute(select, (digest,)).fetchone()["evidence"]

    def bind(self, task: Task, report: Report, revision: str) -> None:
        """Only a matching authoritative attempt can acquire a scope, once."""
        with PostgresStateStore(self._dsn) as store:
            db = store.connection()
            self._init(db)
            db.execute(
                """INSERT INTO repo_context_v1_reports
                    (tenant,repo,revision,domain,goal,fence)
                    SELECT %s,%s,%s,%s,%s,a.fencing_token
                    FROM task_attempts a JOIN reports r ON r.id=a.report_id
                    WHERE a.fencing_token=%s AND a.task_id=%s AND a.state='completed'
                      AND r.tests_passed AND r.payload::jsonb = %s::jsonb
                    ON CONFLICT DO NOTHING""",
                (
                    *self._scope,
                    revision,
                    task.domain,
                    task.goal[:360],
                    report.fencing_token,
                    task.id,
                    report.model_dump_json(),
                ),
            )

    def accept(self, report: Report, candidate: str) -> None:
        """Record the integration commit once, never every descendant of it."""
        with PostgresStateStore(self._dsn) as store:
            db = store.connection()
            self._init(db)
            db.execute(
                """UPDATE repo_context_v1_reports SET accepted_at_sha=%s
                    WHERE tenant=%s AND repo=%s AND fence=%s AND revision=%s
                    AND accepted_at_sha IS NULL""",
                (candidate, *self._scope, report.fencing_token, report.commit_sha),
            )

    def reports(self, task: Task, revision: str) -> list[dict]:
        """Never share raw stdout. Restrict reports to accepted, current fences."""
        if not task.dependencies and task.level == 0:
            return []
        with PostgresStateStore(self._dsn) as store:
            db = store.connection()
            self._init(db)
            return db.execute(
                """SELECT r.task_id, c.goal, c.fence, c.revision, r.tokens_used
                    FROM repo_context_v1_reports c
                    JOIN task_attempts a ON a.fencing_token=c.fence
                    JOIN reports r ON r.id=a.report_id AND r.task_id=a.task_id
                    JOIN tasks t ON t.id=a.task_id
                    WHERE c.tenant=%s AND c.repo=%s AND c.accepted_at_sha=%s
                      AND t.status='done' AND a.state='completed' AND r.tests_passed
                      AND (%s OR c.domain IS NOT DISTINCT FROM %s)
                      AND (%s OR r.task_id=ANY(%s)) AND r.task_id<>%s
                      AND NOT EXISTS (SELECT 1 FROM task_attempts newer
                        WHERE newer.task_id=a.task_id AND newer.fencing_token>c.fence)
                    ORDER BY c.fence DESC LIMIT 20""",
                (
                    *self._scope,
                    revision,
                    task.level == 3,
                    task.domain,
                    task.level != 0,
                    task.dependencies,
                    task.id,
                ),
            ).fetchall()
