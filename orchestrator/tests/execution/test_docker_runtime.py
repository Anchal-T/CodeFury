"""Docker runtime lifecycle and in-container worker supervisor tests."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from local_executor_support import _git, make_request
from orchestrator.config_models import DockerNetwork, DockerRuntimeConfig
from orchestrator.execution import docker_container
from orchestrator.execution import docker_runtime as docker_runtime_module
from orchestrator.execution.docker_runtime import (
    DockerRuntime,
    DockerRuntimeError,
    _DockerSession,
)
from orchestrator.execution.executor import ResourceRequest
from orchestrator.execution.git_object_store import (
    git_object_format,
    git_object_store_paths,
)
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.worktree_manager import WorktreeManager

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_SCRIPT = PROJECT_ROOT / "docker" / "worker_runtime.py"


def _load_runtime_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "codefury_worker_runtime", RUNTIME_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _repo(tmp_path: Path, git_init) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    return repo


def _runtime(
    *,
    image: str = "codefury-worker:test",
    cpu_limit: float = 2.0,
    memory_limit_mb: int = 1024,
    network: DockerNetwork = "none",
) -> DockerRuntime:
    return DockerRuntime(
        docker_config=DockerRuntimeConfig(
            image=image,
            cpu_limit=cpu_limit,
            memory_limit_mb=memory_limit_mb,
            network=network,
        )
    )


def test_docker_runtime_rejects_nonisolated_network() -> None:
    config = DockerRuntimeConfig(network=cast(DockerNetwork, "host"))
    with pytest.raises(ValueError, match="network='none'"):
        DockerRuntime(docker_config=config)


def test_docker_container_is_limited_and_removed(
    tmp_path: Path, git_init, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    runtime = _runtime()
    request = make_request(worktrees, test_command=("python", "-m", "pytest"))
    calls: list[list[str]] = []

    def fake_docker(
        args: list[str],
        *,
        timeout: float = 60.0,
        check: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del timeout, check, input_text
        calls.append(args)
        stdout = "container-id\n" if args[0] == "create" else "true\n"
        return subprocess.CompletedProcess(["docker", *args], 0, stdout, "")

    monkeypatch.setattr(
        docker_container,
        "run_docker",
        lambda _binary, args, **kwargs: fake_docker(args, **kwargs),
    )
    session = runtime.prepare(request, repo_root=repo, worktree=tmp_path / "unused")
    assert isinstance(session, _DockerSession)
    runtime.terminate(session)
    runtime.cleanup(session)

    create = calls[0]
    assert create[0] == "create"
    assert create[create.index("--network") + 1] == "none"
    assert create[create.index("--cpus") + 1] == "2"
    assert create[create.index("--memory") + 1] == "1073741824b"
    assert create[create.index("--memory-swap") + 1] == "1073741824b"
    tmpfs_mounts = [
        create[index + 1] for index, arg in enumerate(create[:-1]) if arg == "--tmpfs"
    ]
    assert any(
        mount.startswith("/tmp:") and mount.endswith("size=1073741824")
        for mount in tmpfs_mounts
    )
    assert "--read-only" in create
    worker_uid, worker_gid = runtime._containers._worker_identity(
        git_object_store_paths(repo)
    )
    assert worker_uid != 0
    assert create[create.index("--user") + 1] == f"{worker_uid}:{worker_gid}"
    assert "--cap-drop" in create and "ALL" in create
    mounts = [arg for arg in create if arg.startswith("type=bind,")]
    assert len(mounts) == 1
    assert mounts[0].endswith(",readonly")
    init = next(
        args for args in calls if args[:4] == ["exec", "container-id", "git", "init"]
    )
    assert "--object-format=sha1" in init
    assert any(args[:2] == ["rm", "--force"] for args in calls)
    assert not session.artifact_dir.exists()


def test_docker_checkout_uses_sha256_object_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "sha256-repo"
    repo.mkdir()
    init = subprocess.run(
        ["git", "init", "--object-format=sha256"],
        cwd=repo,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert init.returncode == 0, init.stderr
    _git(["symbolic-ref", "HEAD", "refs/heads/main"], cwd=repo)
    _git(["config", "user.email", "test@example.com"], cwd=repo)
    _git(["config", "user.name", "Test"], cwd=repo)
    (repo / "README.md").write_text("sha256 base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    assert len(_git(["rev-parse", "HEAD"], cwd=repo)) == 64

    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    runtime = _runtime()
    calls: list[list[str]] = []

    def fake_docker(
        args: list[str],
        *,
        timeout: float = 60.0,
        check: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del timeout, check, input_text
        calls.append(args)
        stdout = "container-id\n" if args[0] == "create" else "true\n"
        return subprocess.CompletedProcess(["docker", *args], 0, stdout, "")

    monkeypatch.setattr(
        docker_container,
        "run_docker",
        lambda _binary, args, **kwargs: fake_docker(args, **kwargs),
    )
    session = runtime.prepare(
        make_request(worktrees), repo_root=repo, worktree=tmp_path / "unused"
    )
    runtime.cleanup(session)

    init_command = next(
        args for args in calls if args[:4] == ["exec", "container-id", "git", "init"]
    )
    assert "--object-format=sha256" in init_command


def test_git_object_format_ignores_conflicting_global_setting(
    tmp_path: Path, git_init, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, git_init)
    global_config = tmp_path / "global-gitconfig"
    global_config.write_text(
        "[extensions]\n\tobjectformat = sha256\n", encoding="utf-8"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    assert (
        _git(["config", "--global", "--get", "extensions.objectformat"], cwd=repo)
        == "sha256"
    )
    assert git_object_format(repo) == "sha1"


def test_create_timeout_removes_container_by_name(
    tmp_path: Path, git_init, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    runtime = _runtime()
    calls: list[list[str]] = []

    def fake_docker(
        args: list[str],
        *,
        timeout: float = 60.0,
        check: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del timeout, check, input_text
        calls.append(args)
        if args[0] == "create":
            raise subprocess.TimeoutExpired(["docker", *args], timeout=60.0)
        return subprocess.CompletedProcess(
            ["docker", *args], 1, "", "no such container"
        )

    monkeypatch.setattr(
        docker_container,
        "run_docker",
        lambda _binary, args, **kwargs: fake_docker(args, **kwargs),
    )
    with pytest.raises(subprocess.TimeoutExpired):
        runtime.prepare(make_request(worktrees), repo_root=repo, worktree=repo)

    container_name = calls[0][calls[0].index("--name") + 1]
    assert calls[-1] == ["rm", "--force", container_name]


def test_docker_runtime_preserves_requested_test_command(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    runtime = _runtime()
    request = make_request(
        worktrees,
        test_command=(python_bin, "-m", "pytest", "-q", "tests/custom.py"),
    )

    assert runtime._container_test_command(request.test_command) == [
        "python",
        "-m",
        "pytest",
        "-q",
        "tests/custom.py",
    ]
    assert runtime._container_test_command(("pytest", "-q", "tests/custom.py")) == [
        "pytest",
        "-q",
        "tests/custom.py",
    ]


def test_docker_runtime_clamps_requested_resources(tmp_path: Path, git_init) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    runtime = _runtime()
    request = replace(
        make_request(worktrees),
        resources=ResourceRequest(cpu_millicores=500, memory_bytes=128 * 1024 * 1024),
    )
    assert runtime._containers._cpu_limit_for(request) == 0.5
    assert runtime._containers._memory_limit_bytes(request) == 128 * 1024 * 1024


def test_docker_runtime_propagates_blocked_marker_from_result(
    tmp_path: Path,
    git_init,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees)
    runtime = _runtime()
    temp_dir = tempfile.TemporaryDirectory(prefix="docker-result-")
    session = _DockerSession("container-id", Path(temp_dir.name), temp_dir)
    payload = {
        "worker": {
            "returncode": 0,
            "stdout": "worker ok",
            "stderr": "",
            "timed_out": False,
            "duration_s": 0.1,
        },
        "tests": {
            "passed": True,
            "output": "",
            "timed_out": False,
            "returncode": 0,
        },
        "transfer_sha": None,
        "blocked_marker": True,
    }

    class CommandRunner:
        def build_args(self, prompt: str) -> list[str]:
            return ["fake-worker", prompt]

        def run(self, prompt: str, cwd: Path) -> RunnerResult:
            del prompt, cwd
            raise NotImplementedError

    def fake_run_docker(
        _binary: str,
        args: list[str],
        *,
        timeout: float = 60.0,
        check: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        del timeout, check, input_text
        return subprocess.CompletedProcess(args, 0, "", "")

    def fake_collect(
        _binary: str, _container_id: str, _source: str, destination: Path
    ) -> None:
        destination.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(docker_runtime_module, "run_docker", fake_run_docker)
    monkeypatch.setattr(
        docker_runtime_module, "collect_container_artifact", fake_collect
    )
    try:
        result = runtime.run(session, request, runner=CommandRunner())
    finally:
        temp_dir.cleanup()

    assert result.blocked_marker is True


@pytest.mark.parametrize("cpu_limit", [float("nan"), float("inf")])
def test_docker_cpu_limit_must_be_finite(
    tmp_path: Path, git_init, cpu_limit: float
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    runtime = _runtime(cpu_limit=cpu_limit)

    with pytest.raises(DockerRuntimeError, match="finite"):
        runtime._containers._cpu_limit_for(make_request(worktrees))


def test_worker_supervisor_runs_tests_after_worker_timeout_and_bundles_changes(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    workspace = _repo(tmp_path, git_init)
    base_sha = _git(["rev-parse", "HEAD"], cwd=workspace)
    module = _load_runtime_script()
    module.WORKSPACE = workspace
    module.RESULT_PATH = tmp_path / "result.json"
    module.BUNDLE_PATH = tmp_path / "result.bundle"
    config_path = tmp_path / "request.json"
    config_path.write_text(
        json.dumps(
            {
                "base_sha": base_sha,
                "worker_args": [python_bin, "-c", "import time; time.sleep(5)"],
                "test_command": [
                    python_bin,
                    "-c",
                    "from pathlib import Path; Path('test-ran.txt').write_text('yes')",
                ],
                "worker_timeout_s": 0.05,
                "test_timeout_s": 5.0,
            }
        ),
        encoding="utf-8",
    )

    assert module.run(config_path) == 0
    result = json.loads(module.RESULT_PATH.read_text(encoding="utf-8"))
    assert result["worker"]["timed_out"] is True
    assert result["tests"]["passed"] is True
    assert result["blocked_marker"] is False
    assert result["transfer_sha"]
    assert module.BUNDLE_PATH.is_file()


def test_worker_supervisor_reports_ignored_blocked_marker(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    workspace = _repo(tmp_path, git_init)
    (workspace / ".gitignore").write_text("*.md\n", encoding="utf-8")
    _git(["add", ".gitignore"], cwd=workspace)
    _git(["commit", "-m", "ignore markdown files"], cwd=workspace)
    base_sha = _git(["rev-parse", "HEAD"], cwd=workspace)
    module = _load_runtime_script()
    module.WORKSPACE = workspace
    module.RESULT_PATH = tmp_path / "result.json"
    module.BUNDLE_PATH = tmp_path / "result.bundle"
    config_path = tmp_path / "request.json"
    config_path.write_text(
        json.dumps(
            {
                "base_sha": base_sha,
                "worker_args": [
                    python_bin,
                    "-c",
                    "from pathlib import Path; Path('BLOCKED.md').write_text('needs help')",
                ],
                "test_command": [python_bin, "-c", "pass"],
                "worker_timeout_s": 5.0,
                "test_timeout_s": 5.0,
            }
        ),
        encoding="utf-8",
    )

    assert module.run(config_path) == 0
    result = json.loads(module.RESULT_PATH.read_text(encoding="utf-8"))

    assert result["blocked_marker"] is True
    assert result["transfer_sha"] is None
    assert not module.BUNDLE_PATH.exists()
    assert _git(["check-ignore", "BLOCKED.md"], cwd=workspace) == "BLOCKED.md"


def test_worker_supervisor_keeps_test_failure_and_changed_files(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    workspace = _repo(tmp_path, git_init)
    base_sha = _git(["rev-parse", "HEAD"], cwd=workspace)
    module = _load_runtime_script()
    module.WORKSPACE = workspace
    module.RESULT_PATH = tmp_path / "result.json"
    module.BUNDLE_PATH = tmp_path / "result.bundle"
    config_path = tmp_path / "request.json"
    config_path.write_text(
        json.dumps(
            {
                "base_sha": base_sha,
                "worker_args": [
                    python_bin,
                    "-c",
                    "from pathlib import Path; Path('partial.txt').write_text('kept')",
                ],
                "test_command": [python_bin, "-c", "raise SystemExit(1)"],
                "worker_timeout_s": 5.0,
                "test_timeout_s": 5.0,
            }
        ),
        encoding="utf-8",
    )

    assert module.run(config_path) == 0
    result = json.loads(module.RESULT_PATH.read_text(encoding="utf-8"))
    assert result["worker"]["returncode"] == 0
    assert result["tests"]["passed"] is False
    assert result["tests"]["returncode"] == 1
    assert result["transfer_sha"]
    assert module.BUNDLE_PATH.is_file()
