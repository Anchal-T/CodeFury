"""The proposed SHA is tested outside the authoritative checkout and Git refs."""

import subprocess
from pathlib import Path

import pytest

from orchestrator.execution.integration_gate import IntegrationGate


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, text=True, capture_output=True, check=True
    ).stdout.strip()


@pytest.fixture
def candidate(tmp_path, git_init):
    repo = tmp_path / "coordinator"
    git_init(repo)
    git(repo, "commit", "--allow-empty", "-m", "base")
    (repo / "source").write_text("proposed")
    git(repo, "add", "source")
    tree = git(repo, "write-tree")
    sha = git(repo, "commit-tree", tree, "-p", "HEAD", "-m", "candidate")
    git(repo, "restore", "--staged", "source")
    (repo / "source").write_text("coordinator")
    return repo, sha


@pytest.mark.parametrize("exit_code", [0, 1, 5])
def test_private_checkout_and_cleanup_on_pass_failure_or_no_tests(
    candidate, tmp_path, python_bin, monkeypatch, exit_code
):
    repo, sha = candidate
    old = git(repo, "rev-parse", "HEAD")
    where = tmp_path / "where"
    monkeypatch.setenv("CODEFURY_DATABASE_URL", "do-not-inherit")
    command = [
        python_bin,
        "-c",
        """from pathlib import Path
import os, subprocess, sys
def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()
Path(sys.argv[1]).write_text(str(Path.cwd()), encoding='utf-8')
assert 'CODEFURY_DATABASE_URL' not in os.environ
assert Path('source').read_text() == 'proposed'
assert not Path('.git/objects/info/alternates').exists()
assert not git('remote')
assert git('rev-parse', 'HEAD') == sys.argv[2]
git('update-ref', 'refs/heads/main', 'HEAD')
Path('source').write_text('private mutation')
raise SystemExit(int(sys.argv[3]))
""",
        str(where),
        sha,
        str(exit_code),
    ]
    gate = IntegrationGate(repo, command)
    if exit_code:
        with pytest.raises(RuntimeError, match=f"exit {exit_code}"):
            gate.check_candidate(sha)
    else:
        gate.check_candidate(sha)
    assert not Path(where.read_text(encoding="utf-8")).exists()
    assert git(repo, "rev-parse", "HEAD") == old
    assert (repo / "source").read_text() == "coordinator"
    assert not git(repo, "diff", "--cached", "--name-only")


def test_timeout_missing_command_and_missing_executable_fail_closed(
    candidate, python_bin
):
    repo, sha = candidate
    with pytest.raises(RuntimeError, match="timeout"):
        IntegrationGate(
            repo, [python_bin, "-c", "import time; time.sleep(60)"], 0.2
        ).check_candidate(sha)
    with pytest.raises(RuntimeError, match="invalid integration"):
        IntegrationGate(repo, []).check_candidate(sha)
    with pytest.raises(RuntimeError, match="cannot run isolated"):
        IntegrationGate(
            repo, ["nonexistent-codefury-program-for-test"]
        ).check_candidate(sha)
