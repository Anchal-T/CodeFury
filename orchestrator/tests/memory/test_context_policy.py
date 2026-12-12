"""Trusted paths and whole-record prompt limits."""

import json

import pytest
from pydantic import ValidationError

from orchestrator.memory.context_policy import Grant, Policy, evidence
from orchestrator.memory.role_context import load_context


def test_paths_match_only_authorized_components():
    grant = Grant(paths=("app", "docs/map.md"))
    assert grant.allows("app/x.py") and grant.allows("docs/map.md")
    assert not grant.allows("application/x.py")
    assert not grant.allows("app/../private/credentials.py")
    assert not Grant().allows("x.py")


@pytest.mark.parametrize("raw", ["", ".", "..", "*", "/etc", "a//b", "a/../b", "a\\b"])
def test_ambiguous_grants_rejected(raw):
    with pytest.raises(ValidationError):
        Grant(paths=(raw,))


def test_budget_counts_metadata_and_escaped_utf8_without_cutting_json():
    records = [{"kind": "code", "path": "src/api.py", "text": '🤖"\n' * 500}] * 10
    for budget in (0, 100, 180, 400, 800, 8192):
        result = evidence("worker", "a" * 40, records, budget)
        assert len(result.encode()) <= budget
        if budget <= 100:
            assert result == ""
        else:
            assert result.endswith("\n\n")
            for row in result.strip().splitlines()[1:]:
                item = json.loads(row)
                assert item["path"] == "src/api.py"
                assert records[0]["text"].startswith(item["text"])
                assert len(item["text"]) <= 360


def test_policy_outside_checkout_and_strict_fields(tmp_path, monkeypatch):
    policy = tmp_path / "grants.json"
    policy.write_text(
        Policy(tenant="a", repo=str(tmp_path), roles={}).model_dump_json()
    )
    monkeypatch.setenv("CODEFURY_CONTEXT_POLICY", str(policy))
    with pytest.raises(ValueError, match="outside"):
        load_context("", ())
    with pytest.raises(ValidationError):
        Grant(reports="true")
    with pytest.raises(ValidationError):
        Grant(max_tokens=100000)
