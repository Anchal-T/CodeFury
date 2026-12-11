"""Read a pinned Git tree and extract path-independent Python and Markdown facts."""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Iterator
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from orchestrator.execution.git_bundle_utils import GitBundleError
from orchestrator.execution.worktree_manager import GIT_TIMEOUT_S
from orchestrator.memory.knowledge_docs import parse_sections

_MAX_BYTES = 256 * 1024
_SNIPPET = 1400
_SYMBOLS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _git(repo: Path, *args: str, stdin: bytes = b"") -> bytes:
    """Git's NUL-delimited pathnames and size-framed objects are binary."""
    try:
        return subprocess.run(
            ["git", "--no-replace-objects", *args],
            cwd=repo,
            capture_output=True,
            input=stdin,
            check=True,
            timeout=GIT_TIMEOUT_S,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise GitBundleError(f"index cannot read Git objects ({args[0]})") from exc


def manifest(repo: Path, revision: str, forbidden: tuple[str, ...]) -> dict[str, str]:
    """Map eligible tracked paths to kind + object ID. No worktree reads."""
    metadata = _git(repo, "cat-file", "--batch-check", stdin=f"{revision}\n".encode())
    if metadata.split()[:2] != [revision.encode(), b"commit"]:
        raise GitBundleError("repository index requires an existing full commit ID")
    tree = _git(repo, "ls-tree", "-rlz", "--full-tree", revision)
    paths = {}
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        header, raw = entry.split(b"\t", 1)
        mode, kind, oid, size = header.split()
        if (
            mode not in (b"100644", b"100755")
            or kind != b"blob"
            or int(size) > _MAX_BYTES
        ):
            continue
        try:
            path = raw.decode()
        except UnicodeDecodeError:
            continue
        file = PurePosixPath(path)
        if file.suffix not in (".py", ".pyi", ".md"):
            continue
        if any(fnmatchcase(path, g) or fnmatchcase(file.name, g) for g in forbidden):
            continue
        language = "md" if file.suffix == ".md" else "py"
        paths[path] = f"{language}:{oid.decode()}"
    return paths


def read_changed(repo: Path, keys: list[str]) -> Iterator[tuple[str, list[dict]]]:
    """Read just the missing Git blobs, bounded to 16 × 256 KiB per batch."""
    for start in range(0, len(keys), 16):
        batch = keys[start : start + 16]
        request = "".join(key.split(":")[1] + "\n" for key in batch)
        result = _git(repo, "cat-file", "--batch", stdin=request.encode())
        offset = 0
        for key in batch:
            kind, oid = key.split(":")
            end = result.index(b"\n", offset)
            header = result[offset:end].split()
            if header[:2] != [oid.encode(), b"blob"]:
                raise GitBundleError("unexpected repository index blob")
            offset = end + 1 + int(header[2])
            raw = result[end + 1 : offset]
            offset += 1
            try:
                source = raw.decode() if b"\0" not in raw else ""
            except UnicodeDecodeError:
                source = ""
            yield key, extract(kind, source)


def _document(name: str, line: int, text: str, nodes=()) -> dict:
    references, dependencies = set(), set()
    for node in nodes:
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                references.add(child.id)
            elif isinstance(child, ast.Attribute) and isinstance(child.ctx, ast.Load):
                references.add(child.attr)
            elif isinstance(child, ast.Import):
                dependencies.update(alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                dependencies.add("." * child.level + (child.module or ""))
                references.update(alias.name for alias in child.names)
    return {
        "symbol": name,
        "line": line,
        "text": text[:_SNIPPET],
        "references": sorted(references),
        "dependencies": sorted(dependencies),
    }


def _python(source: str) -> Iterator[dict]:
    lines = source.split("\n")
    tree = ast.parse(source)
    module = []
    for item in tree.body:
        if not isinstance(item, _SYMBOLS):
            module.append(item)
            continue
        if isinstance(item, ast.ClassDef):
            # Don't duplicate a method's references on its enclosing class.
            body = [n for n in item.body if not isinstance(n, _SYMBOLS)]
            nodes = [*item.bases, *item.keywords, *item.decorator_list, *body]
            first = next((n.lineno for n in item.body if isinstance(n, _SYMBOLS)), None)
            text = "\n".join(
                lines[item.lineno - 1 : first - 1 if first else item.end_lineno]
            )
            yield _document(item.name, item.lineno, text, nodes)
            for method in item.body:
                if isinstance(method, _SYMBOLS):
                    text = "\n".join(lines[method.lineno - 1 : method.end_lineno])
                    yield _document(
                        f"{item.name}.{method.name}", method.lineno, text, [method]
                    )
        else:
            text = "\n".join(lines[item.lineno - 1 : item.end_lineno])
            yield _document(item.name, item.lineno, text, [item])
    if module:
        text = "\n".join("\n".join(lines[n.lineno - 1 : n.end_lineno]) for n in module)
        yield _document("", module[0].lineno, text, module)


def extract(kind: str, source: str) -> list[dict]:
    """Use cheap syntax facts, falling back to text for incomplete Python."""
    if kind == "py":
        try:
            return list(_python(source))
        except (SyntaxError, RecursionError, ValueError):
            pass
    sections = parse_sections(source) if kind == "md" else []
    if sections:
        headings = [
            i for i, line in enumerate(source.splitlines(), 1) if line.startswith("## ")
        ]
        parts = [(1, "", "\n".join(source.splitlines()[: headings[0] - 1]))]
        parts.extend(
            (line, title, body)
            for line, (title, body) in zip(headings, sections, strict=True)
        )
    else:
        parts = [(1, "", source)]
    docs = []
    for line, title, text in parts:
        if not text and title:
            docs.append(_document(title, line, ""))
        for offset in range(0, len(text), _SNIPPET):
            docs.append(_document(title, line, text[offset : offset + _SNIPPET]))
            line += text.count("\n", offset, offset + _SNIPPET)
    return docs
