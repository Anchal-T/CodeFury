"""Run the public index command against a separate checkout and database."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from orchestrator.main import cli


@pytest.mark.parametrize(
    "extra, message",
    [
        ([], "storage.backend: postgres"),
        (["--semantic"], "disabled"),
        (["--query", "f", "--references-to", "f"], "choose either"),
    ],
)
def test_repo_index_guardrails(tmp_path, monkeypatch, extra, message):
    monkeypatch.chdir(tmp_path)
    args = ["repo-index", "--tenant", "local", "--revision", "a" * 40, *extra]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    assert message in result.output


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_DSN"), reason="needs TEST_POSTGRES_DSN"
)
def test_repo_index_cli(tmp_path, git_init, python_bin):
    git_init(tmp_path)
    (tmp_path / "app.py").write_text("def submit(): return approved()\n")
    (tmp_path / "omit.py").write_text("def submit(): pass")
    (tmp_path / "config.yaml").write_text(
        "storage:\n  backend: postgres\ncritic:\n  forbidden_globs: [omit.py]\n"
    )
    subprocess.run(["git", "add", "."], check=True, cwd=tmp_path)
    subprocess.run(["git", "commit", "-m", "fixture"], cwd=tmp_path, check=True)
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()
    (tmp_path / "app.py").write_text("def dirty(): pass\n")
    env = dict(
        os.environ,
        CODEFURY_DATABASE_URL=os.environ["TEST_POSTGRES_DSN"],
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
    )

    def invoke(*extra):
        result = subprocess.run(
            [
                python_bin,
                "-m",
                "orchestrator",
                "repo-index",
                "--revision",
                sha,
                "--tenant",
                "fixture",
                *extra,
            ],
            cwd=tmp_path,
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    assert invoke()["paths"] == 1
    (hit,) = invoke("--query", "submit")
    assert (hit["path"], hit["revision"]) == ("app.py", sha)
    assert invoke("--references-to", "approved") == [dict(hit, score=1.0)]
