"""Run one worker and its tests in a private Docker checkout."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

WORKSPACE = Path("/workspace")
RESULT_PATH = Path("/tmp/codefury-result.json")
BUNDLE_PATH = Path("/tmp/codefury-result.bundle")
TRANSFER_REF = "refs/codefury/transfer"
PYTEST_NO_TESTS_EXIT_CODE = 5


def _run_command(args: list[str], timeout: float) -> dict[str, Any]:
    started = time.monotonic()
    proc = subprocess.Popen(
        args,
        cwd=WORKSPACE,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=(os.name == "posix"),
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _stop_process_group(proc)
        stdout, stderr = proc.communicate()
    return {
        "returncode": proc.returncode,
        "stdout": stdout or "",
        "stderr": stderr or "",
        "timed_out": timed_out,
        "duration_s": time.monotonic() - started,
    }


def _stop_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        return
    try:
        proc.communicate(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass


def _git(args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(WORKSPACE), *args],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _create_result_bundle(base_sha: str) -> str | None:
    _git(["add", "-A"])
    tree_sha = _git(["write-tree"])
    base_tree = _git(["rev-parse", f"{base_sha}^{{tree}}"])
    if tree_sha == base_tree:
        return None

    transfer_sha = _git(
        [
            "-c",
            "user.name=CodeFury Worker",
            "-c",
            "user.email=worker@codefury.invalid",
            "commit-tree",
            tree_sha,
            "-p",
            base_sha,
            "-m",
            "CodeFury container transfer",
        ]
    )
    _git(["update-ref", TRANSFER_REF, transfer_sha])
    _git(
        [
            "bundle",
            "create",
            str(BUNDLE_PATH),
            TRANSFER_REF,
            f"^{base_sha}",
        ]
    )
    return transfer_sha


def run(config_path: Path) -> int:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    upload = config.pop("upload", None)
    if upload is not None:
        # Do not leave a bearer URL in the worker's request file.
        config_path.unlink()
    worker = _run_command(config["worker_args"], float(config["worker_timeout_s"]))
    tests = _run_command(config["test_command"], float(config["test_timeout_s"]))
    test_output = tests["stdout"] + tests["stderr"]
    tests["output"] = test_output.strip()
    tests["passed"] = not tests["timed_out"] and tests["returncode"] in (
        0,
        PYTEST_NO_TESTS_EXIT_CODE,
    )
    blocked_marker = (WORKSPACE / "BLOCKED.md").is_file()
    transfer_sha = _create_result_bundle(config["base_sha"])
    result = {
        "worker": worker,
        "tests": tests,
        "transfer_sha": transfer_sha,
        "blocked_marker": blocked_marker,
    }
    if upload is not None:
        result.update(execution_id=upload["execution_id"], request_hash=upload["request_hash"])
        data = json.dumps(result).encode() + b"\n"
        if transfer_sha:
            data += BUNDLE_PATH.read_bytes()
        if len(data) + 32 > 64 * 1024 * 1024:
            raise RuntimeError("staged output exceeds 64 MiB")
        request = Request(
            upload["url"], data=hashlib.sha256(data).digest() + data,
            headers={"If-None-Match": "*", "Content-Type": "application/octet-stream"}, method="PUT",
        )
        try:
            with urlopen(request, timeout=90) as response:
                if not 200 <= response.status < 300:
                    raise RuntimeError("unexpected S3 status")
        except Exception:
            raise RuntimeError("worker staging failed") from None
        return 0
    RESULT_PATH.write_text(json.dumps(result), encoding="utf-8")
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: worker_runtime.py CONFIG.json", file=sys.stderr)
        return 2
    try:
        return run(Path(sys.argv[1]))
    except Exception as exc:
        print(f"container runtime failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
