"""Tests for merge error types and parsing of git conflict output."""

from orchestrator.execution.merge_errors import MergeConflictError, parse_conflicted_files


def test_parse_conflicted_files_returns_sorted_unique_paths() -> None:
    stderr = (
        "Auto-merging b.py\n"
        "CONFLICT (content): Merge conflict in b.py\n"
        "CONFLICT (add/add): Merge conflict in a.py\n"
        "CONFLICT (content): Merge conflict in b.py\n"
    )
    assert parse_conflicted_files(stderr) == ["a.py", "b.py"]


def test_parse_conflicted_files_ignores_non_conflict_output() -> None:
    assert parse_conflicted_files("fatal: refusing to merge unrelated histories") == []


def test_merge_conflict_error_carries_files_and_is_runtime_error() -> None:
    error = MergeConflictError("merge failed", ["x.py"])
    assert str(error) == "merge failed"
    assert error.conflicted_files == ["x.py"]
    assert isinstance(error, RuntimeError)
