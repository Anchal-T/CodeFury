"""Docker CLI execution and artifact transfer helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path


class DockerRuntimeError(RuntimeError):
    """Raised when Docker cannot prepare or collect an execution container."""


def run_docker(
    docker_binary: str,
    args: list[str],
    *,
    timeout: float = 60.0,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            [docker_binary, *args],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            input=input_text,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise DockerRuntimeError(f"Docker CLI not found: {docker_binary!r}") from exc
    except subprocess.TimeoutExpired:
        raise
    except OSError as exc:
        raise DockerRuntimeError(f"could not run Docker CLI: {exc}") from exc
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise DockerRuntimeError(
            f"docker {' '.join(args[:3])} failed ({result.returncode}): {detail}"
        )
    return result


def collect_container_artifact(
    docker_binary: str, container_id: str, source_path: str, destination: Path
) -> None:
    try:
        with destination.open("wb") as output:
            result = subprocess.run(
                [docker_binary, "exec", container_id, "cat", source_path],
                stdout=output,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=300.0,
            )
    except FileNotFoundError as exc:
        raise DockerRuntimeError(f"Docker CLI not found: {docker_binary!r}") from exc
    except subprocess.TimeoutExpired as exc:
        destination.unlink(missing_ok=True)
        raise DockerRuntimeError(
            f"timed out collecting {source_path} from container {container_id}"
        ) from exc
    except OSError as exc:
        destination.unlink(missing_ok=True)
        raise DockerRuntimeError(
            f"could not collect container artifact: {exc}"
        ) from exc
    if result.returncode != 0:
        destination.unlink(missing_ok=True)
        detail = result.stderr.strip()
        raise DockerRuntimeError(
            f"could not collect {source_path} from container {container_id}: {detail}"
        )
