"""Check an immutable integration candidate in a disposable, independent repo."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from orchestrator.execution.git_bundle_utils import _require_git, _validate_sha
from orchestrator.execution.git_object_store import git_object_format
from orchestrator.execution.tests_runner import TEST_TIMEOUT_S, run_tests


@dataclass
class IntegrationGate:
    """The coordinator supplies the command, never a worker or queue record."""

    repo_root: Path
    test_command: list[str]
    timeout: float = TEST_TIMEOUT_S

    def fingerprint(self) -> str:
        # A different coordinator must not drain a review under a weaker gate.
        config = json.dumps([self.test_command, float(self.timeout)])
        return hashlib.sha256(config.encode()).hexdigest()

    def check_candidate(self, sha: str) -> None:
        """Run the tests with an isolated Git checkout as the working directory."""
        sha = _validate_sha(sha, "integration candidate")
        if not self.test_command or self.timeout <= 0:
            raise RuntimeError("invalid integration test configuration")
        try:
            with TemporaryDirectory(prefix="codefury-integration-") as tmp:
                root = Path(tmp)
                repo = root / "candidate"
                # No linked worktree, shared index, alternates or origin URL.
                # Fetch just the unreferenced candidate rather than exposing
                # the control plane's writable refs or copying all history.
                fmt = git_object_format(self.repo_root)
                _require_git(
                    ["init", "-q", f"--object-format={fmt}", str(repo)],
                    cwd=root,
                    action="init integration checkout",
                )
                _require_git(
                    [
                        "fetch",
                        "--depth=1",
                        "--no-tags",
                        "--no-write-fetch-head",
                        str(self.repo_root.resolve()),
                        sha,
                    ],
                    cwd=repo,
                    action="fetch integration candidate",
                )
                _require_git(
                    ["checkout", "--detach", sha], cwd=repo, action="checkout candidate"
                )
                # This is trusted host execution, not an OS sandbox. Do not
                # forward the coordinator's database or model credentials.
                env = {
                    key: os.environ[key]
                    for key in (
                        "PATH",
                        "SystemRoot",
                        "WINDIR",
                        "PATHEXT",
                        "LANG",
                        "LC_ALL",
                    )
                    if key in os.environ
                }
                env.update(
                    dict.fromkeys(("HOME", "USERPROFILE", "TMPDIR", "TEMP", "TMP"), tmp)
                )
                result = run_tests(
                    self.test_command, cwd=repo, timeout=self.timeout, env=env
                )
                if not result.passed or result.returncode != 0:
                    reason = (
                        "timeout" if result.timed_out else f"exit {result.returncode}"
                    )
                    raise RuntimeError(
                        f"integration tests failed before publication ({reason})"
                    )
        except (OSError, ValueError) as exc:
            raise RuntimeError("cannot run isolated integration tests") from exc
