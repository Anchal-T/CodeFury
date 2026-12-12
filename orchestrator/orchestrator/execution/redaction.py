"""Secret redaction for error details and log-facing strings (ANC-24).

Applied to Worker Service HTTP error details and to remote-client error
messages so bearer tokens, passwords, keys, and credentialed URLs never
propagate into coordinator logs or telemetry-adjacent surfaces. Prompts and
execution payloads themselves are deliberately not rewritten here; this is
for diagnostics text only.
"""

from __future__ import annotations

import re

_REDACTED = "***"

_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+\S+")
_KEY_VALUE_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|"
    r"authorization)\b(\s*[:=]\s*)[^\s,;]+"
)
_ENV_ASSIGNMENT_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_]*(?:token|secret|password|api[_-]?key)[A-Za-z0-9_]*)"
    r"(\s*=\s*)[^\s,;]+"
)
_URL_CREDENTIAL_RE = re.compile(r"://[^/@\s]+@")
_AWS_ACCESS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_PEM_RE = re.compile(
    r"-----BEGIN [^-]+-----.*?-----END [^-]+-----", re.DOTALL
)


def redact_secrets(text: str) -> str:
    """Mask secret-shaped substrings in ``text``; other text passes through."""
    redacted = _PEM_RE.sub(_REDACTED, text)
    redacted = _BEARER_RE.sub(rf"\1 {_REDACTED}", redacted)
    redacted = _KEY_VALUE_RE.sub(rf"\1\2{_REDACTED}", redacted)
    redacted = _ENV_ASSIGNMENT_RE.sub(rf"\1\2{_REDACTED}", redacted)
    redacted = _URL_CREDENTIAL_RE.sub(f"://{_REDACTED}@", redacted)
    redacted = _AWS_ACCESS_KEY_RE.sub(_REDACTED, redacted)
    return redacted
