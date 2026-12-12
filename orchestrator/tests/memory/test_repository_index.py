"""PostgreSQL restart, revision scope, concurrency and rollback checks."""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np
import pytest

from orchestrator.execution.git_bundle_utils import GitBundleError
from orchestrator.memory.repository_index import RepositoryIndex

DSN = os.environ.get("TEST_POSTGRES_DSN")
postgres = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")


def commit(repo):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("add", "-A")
    git("commit", "-m", "test")
    return git("rev-parse", "HEAD")


def test_requires_full_revision_tenant_and_model_identity(tmp_path):
    with pytest.raises(ValueError, match="tenant"):
        RepositoryIndex("", tenant=" ", repo=tmp_path)
    with pytest.raises(ValueError, match="model_id"):
        RepositoryIndex("", tenant="A", repo=tmp_path, model=object())
    index = RepositoryIndex("", tenant="A", repo=tmp_path)
    for bad in ("HEAD", "a" * 8, "a" * 40 + "^"):
        with pytest.raises(GitBundleError):
            index.build(bad)
        with pytest.raises(GitBundleError):
            index.search(bad, "find")


@postgres
def test_reuse_rename_deletion_and_stale_rejection(tmp_path, git_init):
    git_init(tmp_path)
    tenant = uuid4().hex
    index = RepositoryIndex(DSN, tenant=tenant, repo=tmp_path)
    (tmp_path / "client.py").write_text("from legacy import obsolete\nobsolete()")
    (tmp_path / "remove.py").write_text("def discarded(): pass")
    (tmp_path / "keep.py").write_text("def persistent(): pass")
    (tmp_path / "secrets.py").write_text("def withheld(): pass")
    first = commit(tmp_path)
    assert index.build(first)["processed_blobs"] == 3
    (tmp_path / "client.py").write_text("from modern import replacement\nreplacement()")
    (tmp_path / "remove.py").unlink()
    (tmp_path / "keep.py").rename(tmp_path / "renamed.py")
    second = commit(tmp_path)
    with pytest.raises(LookupError):
        index.search(second, "obsolete")
    stats = index.build(second)
    assert (stats["paths"], stats["processed_blobs"], stats["reused_blobs"]) == (
        2,
        1,
        1,
    )
    reopened = RepositoryIndex(DSN, tenant=tenant, repo=tmp_path)
    assert reopened.build(second)["processed_blobs"] == 0
    assert reopened.search(second, "withheld") == []
    assert reopened.search(second, "persistent")[0]["path"] == "renamed.py"
    assert reopened.search(first, "persistent")[0]["path"] == "keep.py"
    assert reopened.search(second, "discarded") == []
    assert reopened.search(second, "obsolete") == []
    assert reopened.search(second, "legacy", references=True) == []
    assert reopened.search(second, "replacement", references=True)[0][
        "dependencies"
    ] == ["modern"]
    old = reopened.search(first, "obsolete", references=True)[0]
    assert (old["revision"], old["path"]) == (first, "client.py")
    assert reopened.search(first, "discarded")[0]["symbol"] == "discarded"


@postgres
def test_concurrent_builds_never_cross_scope(tmp_path, git_init):
    a, b = tmp_path / "one", tmp_path / "two"
    git_init(a)
    (a / "one.py").write_text("def unique(): pass")
    rev = commit(a)
    subprocess.run(["git", "clone", "--quiet", str(a), str(b)], check=True)
    tenant = uuid4().hex
    original = RepositoryIndex(DSN, tenant=tenant, repo=a)
    with ThreadPoolExecutor(2) as workers:
        assert all(r["paths"] == 1 for r in workers.map(original.build, [rev, rev]))
    assert len(original.search(rev, "unique")) == 1
    for other in (
        RepositoryIndex(DSN, tenant=tenant + "x", repo=a),
        RepositoryIndex(DSN, tenant=tenant, repo=b),
        RepositoryIndex(DSN, tenant=tenant, repo=a, forbidden=("one.py",)),
    ):
        with pytest.raises(LookupError):
            other.search(rev, "unique")
        assert other.build(rev)["reused_blobs"] == 0
    assert other.search(rev, "unique") == []


@postgres
def test_failed_embeddings_do_not_publish_or_partially_cache(tmp_path, git_init):
    git_init(tmp_path)
    for name in ("pay", "mail"):
        (tmp_path / f"{name}.py").write_text(f"def {name}(): pass")
    first = commit(tmp_path)
    tenant = uuid4().hex

    class Encoder:
        calls = 0

        def embed(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("encoder unavailable")
            return [
                np.array([1, 0]) if "mail" in t or "letter" in t else np.array([0, 1])
                for t in texts
            ]

    model = Encoder()
    index = RepositoryIndex(
        DSN, tenant=tenant, repo=tmp_path, model=model, model_id="fake-v1"
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        index.build(first)
    with pytest.raises(LookupError):
        index.search(first, "mail")
    assert index.build(first)["processed_blobs"] == 2
    assert index.search(first, "letter")[0]["symbol"] == "mail"
    old = model.calls
    (tmp_path / "mail.py").write_text("def archive(): pass")
    second = commit(tmp_path)
    assert index.build(second)["processed_blobs"] == 1
    assert model.calls == old + 1
    assert index.search(second, "letter") == []
    wrong_model = RepositoryIndex(
        DSN, tenant=tenant, repo=tmp_path, model=model, model_id="fake-v2"
    )
    with pytest.raises(LookupError):
        wrong_model.search(second, "letter")
