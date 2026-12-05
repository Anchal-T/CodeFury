"""Isolated Git/runtime fixture used by the CodeFury CLI verifier."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CommandCapture:
    purpose: str
    argv: tuple[str, ...]
    cwd: str
    returncode: int
    stdout: str
    stderr: str


class VerificationFixture:
    def __init__(self, project_root: Path, scenario: str) -> None:
        self.project_root = project_root
        self.scenario = scenario
        self.commands: list[CommandCapture] = []
        self.root: Path | None = None
        self.repo: Path | None = None
        self.instance: Path | None = None
        self.config: Path | None = None
        self.env: dict[str, str] = {}
        self._temporary: tempfile.TemporaryDirectory[str] | None = None

    def open(self) -> None:
        scratch = Path(tempfile.gettempdir()) / "codefury-verification" / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix=f"{self.scenario}-", dir=str(scratch)
        )
        self.root = Path(self._temporary.name)
        self.repo = self.root / "repo"
        self.instance = self.root / "instance"
        self.repo.mkdir()
        self.instance.mkdir()

        self.env = os.environ.copy()
        self.env.pop("WORKER_CMD", None)
        self.env.pop("ZCODE_CMD", None)
        self.env["ORCHESTRATOR_SEMANTIC"] = "0"
        self.env["FAKE_WORKER_TARGET"] = "verification-proof.txt"
        self.env["FAKE_WORKER_CONTENT"] = "verification proof"
        self.env["FAKE_WORKER_TOKENS"] = "137"
        package_root = str(self.project_root / "orchestrator")
        existing_pythonpath = self.env.get("PYTHONPATH")
        self.env["PYTHONPATH"] = os.pathsep.join(
            value for value in (package_root, existing_pythonpath) if value
        )

        self.git("init", check=True)
        self.git("config", "user.name", "CodeFury Verification", check=True)
        self.git(
            "config", "user.email", "codefury-verification@example.invalid", check=True
        )
        (self.repo / "README.md").write_text(
            "Disposable CodeFury verification repository.\n", encoding="utf-8"
        )
        self.git("add", "README.md", check=True)
        self.git("commit", "-m", "verification fixture", check=True)

        test_code = (
            "from pathlib import Path; "
            "p = Path('verification-proof.txt'); "
            "text = p.read_text(encoding='utf-8'); "
            "assert 'verification proof' in text.lower(); "
            "assert 'written by: fake worker' in text.lower()"
        )
        fake_worker = self.project_root / "orchestrator" / "scripts" / "fake_worker.py"
        self.config = self.instance / "config.yaml"
        config = {
            "execution": {
                "harness": "cli",
                "worker_command": [sys.executable, str(fake_worker)],
                "test_command": [sys.executable, "-c", test_code],
                "worker_timeout_s": 30,
            },
            "budgets": {"worker_tokens": 5000},
            "paths": {
                "workspaces": "./workspaces",
                "domains": "./domains",
                "db": "./data/orchestrator.db",
                "logs": "./logs",
            },
        }
        self.config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    def close(self) -> bool:
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
        return self.root is not None and not self.root.exists()

    def git(self, *args: str, check: bool = False) -> CommandCapture:
        assert self.repo is not None
        capture = self._capture(
            "fixture git " + " ".join(args), ["git", *args], self.repo
        )
        if check:
            require_success(capture)
        return capture

    def cli(self, *args: str) -> CommandCapture:
        assert self.repo is not None and self.config is not None
        argv = [
            sys.executable,
            "-m",
            "orchestrator",
            *args,
            "--config",
            str(self.config),
        ]
        return self._capture("CodeFury CLI " + " ".join(args), argv, self.repo)

    def _capture(self, purpose: str, argv: list[str], cwd: Path) -> CommandCapture:
        try:
            process = subprocess.run(
                argv,
                cwd=str(cwd),
                env=self.env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                timeout=120,
            )
            capture = CommandCapture(
                purpose,
                tuple(argv),
                str(cwd),
                process.returncode,
                process.stdout or "",
                process.stderr or "",
            )
        except subprocess.TimeoutExpired as exc:
            capture = CommandCapture(
                purpose,
                tuple(argv),
                str(cwd),
                -1,
                _text(exc.stdout),
                _text(exc.stderr) or "command timed out after 120 seconds",
            )
        self.commands.append(capture)
        return capture


def _text(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def require_success(capture: CommandCapture) -> None:
    if capture.returncode != 0:
        raise RuntimeError(
            f"{capture.purpose} exited {capture.returncode}: "
            f"{capture.stderr or capture.stdout}"
        )
