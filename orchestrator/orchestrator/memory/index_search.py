"""Exact, deterministic hybrid ranking over one revision's candidate files."""

from __future__ import annotations

import heapq
import re
from collections.abc import Iterable
from typing import Protocol

import numpy as np

from orchestrator.memory.vector import _from_blob, _to_blob, cosine_top_k


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[np.ndarray]: ...


def _vectors(model: Embedder, texts: list[str]) -> np.ndarray:
    matrix = np.asarray(model.embed(texts), dtype=np.float32)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != len(texts)
        or not matrix.shape[1]
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("invalid repository index embeddings")
    return matrix


def embed_documents(model: Embedder | None, docs: list[dict]) -> bytes | None:
    if model is None or not docs:
        return None
    texts = [f"{doc['symbol']}\n{doc['text']}" for doc in docs]
    return _to_blob(_vectors(model, texts))


def _words(text: str) -> set[str]:
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return set(re.findall(r"[^\W_]+", text.casefold()))


def _lexical(query: str, terms: set[str], doc: dict, path: set[str]) -> float:
    name = doc["symbol"]
    if query.casefold() in (name.casefold(), name.split(".")[-1].casefold()):
        return 3.0
    symbol = _words(name)
    body = _words(doc["text"])
    return (
        len(terms & symbol) + 0.5 * len(terms & body) + 0.25 * len(terms & path)
    ) / len(terms)


def rank(
    files: Iterable[dict],
    revision: str,
    query: str,
    *,
    model: Embedder | None,
    references: bool,
    limit: int,
) -> list[dict]:
    """Keep only the best hits; don't load every file's vectors at once."""
    terms = _words(query)
    if not terms:
        raise ValueError("query must include a word")
    vector = (
        _vectors(model, [query])[0] if model is not None and not references else None
    )

    def candidates():
        for file in files:
            docs = file["documents"]
            semantic = {}
            if vector is not None and docs:
                matrix = _from_blob(file["embeddings"]).reshape(len(docs), -1)
                scores, ids = cosine_top_k(vector, matrix, top_k=len(docs))
                semantic = dict(zip(ids.tolist(), scores.tolist(), strict=True))
            path = _words(file["path"])
            for i, doc in enumerate(docs):
                if references:
                    if (
                        query not in doc["references"]
                        and query not in doc["dependencies"]
                    ):
                        continue
                    score = 1.0
                else:
                    score = _lexical(query, terms, doc, path) + max(
                        0.0, semantic.get(i, 0.0)
                    )
                    if not score:
                        continue
                yield {
                    **doc,
                    "path": file["path"],
                    "blob": file["blob_key"].split(":")[1],
                    "revision": revision,
                    "score": score,
                }

    return heapq.nsmallest(
        limit,
        candidates(),
        key=lambda hit: (-hit["score"], hit["path"], hit["line"], hit["symbol"]),
    )
