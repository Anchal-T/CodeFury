"""Secret redaction patterns (ANC-24): error/log text must not leak secrets."""

from __future__ import annotations

import pytest
from orchestrator.execution.redaction import redact_secrets


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Authorization: Bearer abc123def", "abc123def"),
        ("token=hunter2", "hunter2"),
        ("password: hunter2", "hunter2"),
        ("api_key=AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
        ("CODEFURY_WORKER_TOKEN=supersecretvalue", "supersecretvalue"),
        ("connect postgres://user:p4ss@db.internal/x", "p4ss"),
        ("-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----", "abc"),
    ],
)
def test_redact_secrets_masks_secret_shapes(text: str, secret: str) -> None:
    redacted = redact_secrets(text)
    assert secret not in redacted
    assert "***" in redacted


def test_redact_secrets_leaves_ordinary_text_alone() -> None:
    text = "execution failed after 3 attempts for task worker-1"
    assert redact_secrets(text) == text
