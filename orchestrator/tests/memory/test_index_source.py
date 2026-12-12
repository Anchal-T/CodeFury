"""Index the immutable Git object, not whatever files a worker left on disk."""

import subprocess

import pytest

from orchestrator.execution.git_bundle_utils import GitBundleError
from orchestrator.memory.index_source import extract, manifest, read_changed


def _git(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, text=True).strip()


def test_reads_only_committed_bounded_sources(tmp_path, git_init):
    git_init(tmp_path)
    (tmp_path / "two words.py").write_text("def source(): pass")
    (tmp_path / "settings.py").write_text("def excluded(): pass")
    (tmp_path / "binary.py").write_bytes(b"a\0b")
    (tmp_path / "legacy.md").write_bytes(b"\xff")
    (tmp_path / "big.py").write_text("x" * (256 * 1024 + 1))
    (tmp_path / "vendor.txt").write_text("excluded")
    try:
        (tmp_path / "link.py").symlink_to("two words.py")
    except OSError:
        pass  # Windows without permission to create symlinks.
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "initial")
    revision = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "two words.py").write_text("def dirty(): pass")
    (tmp_path / "untracked.py").write_text("def not_tracked(): pass")
    files = manifest(tmp_path, revision, ("settings.py",))
    assert sorted(files) == ["binary.py", "legacy.md", "two words.py"]
    docs = dict(read_changed(tmp_path, list(files.values())))
    assert docs[files["binary.py"]] == docs[files["legacy.md"]] == []
    assert docs[files["two words.py"]][0]["symbol"] == "source"
    with pytest.raises(GitBundleError):
        manifest(tmp_path, _git(tmp_path, "rev-parse", "HEAD^{tree}"), ())


def test_symbol_references_and_dependencies_are_local_to_each_declaration():
    docs = extract(
        "py",
        """from .billing import charge as pay
class Basket(Base):
    async def place(self):
        return pay(self.total)
def status():
    import api
    return api.read()
""",
    )
    by_name = {doc["symbol"]: doc for doc in docs}
    assert by_name[""]["dependencies"] == [".billing"]
    assert by_name[""]["references"] == ["charge"]
    assert by_name["Basket"]["references"] == ["Base"]
    assert by_name["Basket.place"]["line"] == 3
    assert by_name["Basket.place"]["references"] == ["pay", "self", "total"]
    assert by_name["status"]["dependencies"] == ["api"]
    assert by_name["status"]["references"] == ["api", "read"]


def test_broken_python_keeps_text_but_never_invents_a_symbol():
    docs = extract("py", "def halfway(")
    assert [(d["symbol"], d["text"]) for d in docs] == [("", "def halfway(")]


def test_markdown_maps_keep_preamble_sections_and_long_bodies():
    docs = extract("md", "prologue\n## Topic\n" + "a" * 1510 + "\n## Next\nok")
    assert [d["symbol"] for d in docs] == ["", "Topic", "Topic", "Next"]
    assert docs[0]["text"] == "prologue"
    assert docs[-1]["line"] == 4
    assert docs[1]["text"] + docs[2]["text"] == "a" * 1510


def test_replacement_ref_cannot_substitute_another_commit(tmp_path, git_init):
    git_init(tmp_path)
    (tmp_path / "pinned.py").write_text("def pinned(): pass")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "pinned")
    expected = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "pinned.py").write_text("def replacement(): pass")
    _git(tmp_path, "commit", "-am", "replacement")
    _git(tmp_path, "replace", expected, "HEAD")
    paths = manifest(tmp_path, expected, ())
    docs = dict(read_changed(tmp_path, list(paths.values())))
    assert docs[paths["pinned.py"]][0]["symbol"] == "pinned"
