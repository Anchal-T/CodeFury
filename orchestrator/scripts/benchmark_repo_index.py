"""Reproducible retrieval/refresh probe. Only use with a disposable TEST_POSTGRES_DSN."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orchestrator.memory.repository_index import RepositoryIndex
from orchestrator.memory.vector import FastEmbedder

# A small labeled slice of the actual codebase, not a model-quality dataset.
FILES = (
    "execution/repository_service.py",
    "execution/worktree_manager.py",
    "execution/postgres_assignment_store.py",
    "execution/git_bundle.py",
    "execution/git_bundle_utils.py",
    "execution/postgres_dispatch_outbox.py",
    "execution/kubernetes_runtime.py",
    "memory/postgres_attempts.py",
    "memory/knowledge_docs.py",
    "memory/postgres_checkpointer.py",
    "memory/vector.py",
    "governance/budget.py",
    "governance/retry_policy.py",
)
QUESTIONS = {
    "RepositoryService.publish": "RepositoryService.publish",
    "create_git_bundle": "create_git_bundle",
    "cosine_top_k": "cosine_top_k",
    "prepare_intent": "PostgresDispatchOutbox.prepare_intent",
    "which files did a worker edit": "WorktreeManager.changed_files",
    "how many tokens are left": "BudgetTracker.remaining",
    "renew lease on a running task": "PostgresAttemptStore.heartbeat_attempt",
    "save a new markdown section": "KnowledgeDocs.append_section",
    "may a failed task run again": "RetryPolicy.can_retry",
    "walk up to the enclosing git repository": "find_repo_root",
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _commit(repo: Path, name: str) -> str:
    _git(repo, "add", "-A")
    _git(
        repo,
        "-c",
        "user.name=Benchmark",
        "-c",
        "user.email=bench@example.com",
        "commit",
        "-m",
        name,
    )
    return _git(repo, "rev-parse", "HEAD")


def benchmark(repo: Path, dsn: str, semantic: bool) -> dict:
    _git(repo, "init", "-q")
    for path in FILES:
        target = repo / path
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((ROOT / "orchestrator" / path).read_bytes())
    probe = repo / "probe.py"
    probe.write_text("def obsolete_marker(): return legacy_call()\n")
    old = _commit(repo, "baseline")
    probe.write_text("def current_marker(): return new_call()\n")
    new = _commit(repo, "one change")
    index = RepositoryIndex(
        dsn,
        tenant="index-benchmark",
        repo=repo,
        model=FastEmbedder() if semantic else None,
        model_id=FastEmbedder.DEFAULT_MODEL_NAME if semantic else None,
    )
    result = {"semantic": semantic}
    for name, rev in (("cold", old), ("incremental", new), ("repeated", new)):
        start = perf_counter()
        stats = index.build(rev)
        result[name] = {**stats, "ms": round((perf_counter() - start) * 1000, 1)}
    if (
        result["incremental"]["processed_blobs"] != 1
        or result["repeated"]["processed_blobs"]
    ):
        raise RuntimeError("unexpected work on incremental or repeated build")
    if not index.search(old, "legacy_call", references=True) or not index.search(
        new, "new_call", references=True
    ):
        raise RuntimeError("missing expected references")
    obsolete = index.search(new, "legacy_call", references=True)
    hits = index.search(new, "obsolete_marker", limit=100)
    result["stale_hits"] = len(obsolete) + sum(
        h["revision"] != new or h["symbol"] == "obsolete_marker" for h in hits
    )
    if result["stale_hits"]:
        raise RuntimeError(f"stale context: {result['stale_hits']} hits")
    ranks = {}
    for question, expected in QUESTIONS.items():
        found = index.search(new, question, limit=3)
        ranks[question] = next(
            (i for i, h in enumerate(found, start=1) if h["symbol"] == expected), None
        )
    result["rank_at_3"] = ranks
    result["top_1"] = sum(r == 1 for r in ranks.values())
    result["top_3"] = sum(r is not None for r in ranks.values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic", action="store_true", help="Also use local MiniLM")
    args = parser.parse_args()
    if not os.getenv("TEST_POSTGRES_DSN"):
        parser.error("set TEST_POSTGRES_DSN to a disposable database")
    if args.semantic and os.environ.get("ORCHESTRATOR_SEMANTIC") == "0":
        parser.error("ORCHESTRATOR_SEMANTIC=0 disables the model")
    with TemporaryDirectory() as directory:
        print(
            json.dumps(
                benchmark(
                    Path(directory), os.environ["TEST_POSTGRES_DSN"], args.semantic
                ),
                indent=2,
            )
        )
