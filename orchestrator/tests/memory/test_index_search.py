"""No network or model downloads: deterministic tests for ranking mechanics."""

import numpy as np
import pytest

from orchestrator.memory.index_search import embed_documents, rank
from orchestrator.memory.index_source import extract


class ByTopic:
    def embed(self, texts):
        return [
            np.array([1, 0]) if "pay" in t or "checkout" in t else np.array([0, 1])
            for t in texts
        ]


def _file(path, text, model=None):
    docs = extract("py", text)
    return {
        "path": path,
        "blob_key": "py:abc",
        "documents": docs,
        "embeddings": embed_documents(model, docs),
    }


def _search(files, query, *, model=None, references=False):
    return rank(files, "rev", query, model=model, references=references, limit=3)


def test_exact_names_outrank_mentions_and_ties_sort_by_path():
    files = [
        _file("use.py", "callMe()"),
        _file("b.py", "def callMe(): pass"),
        _file("a.py", "def callMe(): pass"),
    ]
    assert [h["path"] for h in _search(files, "callMe")] == ["a.py", "b.py", "use.py"]
    assert [h["path"] for h in _search(files, "callMe", references=True)] == ["use.py"]
    assert _search(files, "unrelated") == []
    with pytest.raises(ValueError, match="query"):
        _search(files, "   ")


def test_vector_only_hit_and_reference_filter():
    model = ByTopic()
    files = [_file("sales.py", "def pay(): pass\ndef ship(): pass", model)]
    assert _search(files, "checkout") == []
    assert _search(files, "checkout", model=model)[0]["symbol"] == "pay"
    assert _search(files, "checkout", model=model, references=True) == []


@pytest.mark.parametrize("output", [[], [[np.nan]], [[]], [1.0], [[1], [2]]])
def test_rejects_bad_vectors(output):
    class BadModel:
        def embed(self, texts):
            return output

    with pytest.raises(ValueError, match="embeddings"):
        _file("bad.py", "def f(): pass", BadModel())
