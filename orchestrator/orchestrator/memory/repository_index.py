"""Content-addressed, immutable repository snapshots in shared PostgreSQL."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from orchestrator.config_models import DEFAULT_FORBIDDEN_GLOBS
from orchestrator.execution.git_bundle_utils import _validate_sha
from orchestrator.memory.index_search import Embedder, embed_documents, rank
from orchestrator.memory.index_source import manifest, read_changed
from orchestrator.memory.postgres_store import PostgresStateStore

# This is a rebuildable cache, not a migration on the task/lease store. Change
# the table version for layout changes, the profile version for parser changes.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS repo_index_v1_files (
    tenant TEXT NOT NULL, repo TEXT NOT NULL, profile TEXT NOT NULL,
    blob_key TEXT NOT NULL, documents JSONB NOT NULL, embeddings BYTEA,
    PRIMARY KEY (tenant, repo, profile, blob_key)
);
CREATE TABLE IF NOT EXISTS repo_index_v1_snapshots (
    tenant TEXT NOT NULL, repo TEXT NOT NULL, profile TEXT NOT NULL,
    revision TEXT NOT NULL, files JSONB NOT NULL,
    PRIMARY KEY (tenant, repo, profile, revision)
);
"""
_GET_SNAPSHOT = """
SELECT files FROM repo_index_v1_snapshots
WHERE tenant=%s AND repo=%s AND profile=%s AND revision=%s
"""
_CANDIDATES = """
SELECT path.key AS path, b.blob_key, b.documents, b.embeddings
FROM repo_index_v1_snapshots AS s
CROSS JOIN LATERAL jsonb_each_text(s.files) AS path
JOIN repo_index_v1_files AS b ON (b.tenant, b.repo, b.profile, b.blob_key)
    = (s.tenant, s.repo, s.profile, path.value)
WHERE s.tenant=%s AND s.repo=%s AND s.profile=%s AND s.revision=%s
"""


def _init(connection) -> None:
    with connection.transaction():
        connection.execute(
            "SELECT pg_advisory_xact_lock(hashtext('codefury.repo_index.v1'))"
        )
        connection.execute(_SCHEMA)


class RepositoryIndex:
    """Trusted coordinator API: bind scope once; never default to a latest commit."""

    def __init__(
        self,
        dsn: str,
        *,
        tenant: str,
        repo: Path,
        forbidden: tuple[str, ...] = (),
        model: Embedder | None = None,
        model_id: str | None = None,
    ) -> None:
        if not tenant.strip() or tenant != tenant.strip():
            raise ValueError(
                "a nonblank tenant without surrounding whitespace is required"
            )
        if (model is None) != (model_id is None) or (
            model_id is not None and not model_id.strip()
        ):
            raise ValueError("supply both a model and its stable model_id, or neither")
        self._dsn = dsn
        self._repo = repo.resolve()
        self._model = model
        self._forbidden = tuple(sorted(set(DEFAULT_FORBIDDEN_GLOBS).union(forbidden)))
        profile = json.dumps(["ast-md-1", model_id, self._forbidden])
        # Match the executor's coordinator-side repo_id, not worker input.
        self._scope = (
            tenant,
            str(self._repo),
            hashlib.sha256(profile.encode()).hexdigest(),
        )

    def build(self, revision: str) -> dict:
        """Scan tree metadata; fetch/parse/embed only unseen language + blob IDs."""
        revision = _validate_sha(revision, "index revision")
        files = manifest(self._repo, revision, self._forbidden)
        keys = set(files.values())
        with PostgresStateStore(self._dsn) as store:
            db = store.connection()
            _init(db)
            cached = db.execute(
                "SELECT blob_key FROM repo_index_v1_files "
                "WHERE tenant=%s AND repo=%s AND profile=%s AND blob_key=ANY(%s)",
                (*self._scope, sorted(keys)),
            )
            missing = sorted(keys.difference(row["blob_key"] for row in cached))
            # Immutable inserts are safe to race; write in common key order and
            # publish the manifest only if every parser and embedding succeeded.
            with db.transaction():
                for key, docs in read_changed(self._repo, missing):
                    db.execute(
                        "INSERT INTO repo_index_v1_files "
                        "(tenant,repo,profile,blob_key,documents,embeddings) "
                        "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                        (
                            *self._scope,
                            key,
                            json.dumps(docs),
                            embed_documents(self._model, docs),
                        ),
                    )
                db.execute(
                    "INSERT INTO repo_index_v1_snapshots (tenant,repo,profile,revision,files) "
                    "VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                    (*self._scope, revision, json.dumps(files)),
                )
                snapshot = db.execute(
                    _GET_SNAPSHOT, (*self._scope, revision)
                ).fetchone()
                if snapshot["files"] != files:
                    raise RuntimeError("immutable index manifest mismatch")
        return {
            "revision": revision,
            "paths": len(files),
            "processed_blobs": len(missing),
            "reused_blobs": len(keys) - len(missing),
        }

    def search(
        self,
        revision: str,
        query: str,
        *,
        references: bool = False,
        limit: int = 5,
        allow_path: Callable[[str], bool] | None = None,
    ) -> list[dict]:
        revision = _validate_sha(revision, "search revision")
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        scope = (*self._scope, revision)
        with PostgresStateStore(self._dsn) as store:
            db = store.connection()
            with db.transaction():
                exists = db.execute(
                    "SELECT to_regclass('repo_index_v1_snapshots') AS t"
                ).fetchone()
                if not exists["t"] or not db.execute(_GET_SNAPSHOT, scope).fetchone():
                    raise LookupError(
                        "revision not indexed for this tenant, repository and profile"
                    )
                with db.cursor(name="repo_search") as rows:
                    rows.itersize = 16
                    rows.execute(_CANDIDATES, scope)
                    return rank(
                        (
                            row
                            for row in rows
                            if allow_path is None or allow_path(row["path"])
                        ),
                        revision,
                        query.strip(),
                        model=self._model,
                        references=references,
                        limit=limit,
                    )
