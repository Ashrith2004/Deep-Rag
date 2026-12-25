"""Search the indexes built by index.py.

search(query_text, representation, mode, exclude_id) -> [(id, score), ...] best first.
  bm25          BM25 top-k
  dense         FAISS (bge-small, cosine) top-k
  hybrid        BM25 top-20 + dense top-20 fused with Reciprocal Rank Fusion (k=60), top-k
  hybrid+rerank the fused top-20 rescored by a cross-encoder, top-k
Scores are not comparable across modes (BM25 score, cosine, RRF score, cross-encoder logit).
"""

import json
import pickle
from functools import cache

import faiss
import numpy as np

import config
from index import embed, tokenize

MODES = ["bm25", "dense", "hybrid", "hybrid+rerank"]


@cache
def _docs() -> dict:
    with open(config.INDEX_DIR / "docs.json") as f:
        return json.load(f)


@cache
def _bm25(rep: str):
    with open(config.INDEX_DIR / f"{rep}_bm25.pkl", "rb") as f:
        return pickle.load(f)


@cache
def _faiss(rep: str):
    return faiss.read_index(str(config.INDEX_DIR / f"{rep}.faiss"))


@cache
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


@cache
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL)


def _drop(ranked: list[tuple[str, float]], exclude_id, n: int) -> list[tuple[str, float]]:
    return [(i, s) for i, s in ranked if i != exclude_id][:n]


def bm25_search(query: str, rep: str, n: int, exclude_id=None) -> list[tuple[str, float]]:
    scores = _bm25(rep).get_scores(tokenize(query))
    top = np.argsort(-scores)[: n + 1]
    ids = _docs()["ids"]
    return _drop([(ids[i], float(scores[i])) for i in top], exclude_id, n)


def dense_search(query: str, rep: str, n: int, exclude_id=None) -> list[tuple[str, float]]:
    scores, idx = _faiss(rep).search(embed([query], _embedder()), n + 1)
    ids = _docs()["ids"]
    return _drop([(ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0], exclude_id, n)


def rrf(rankings: list[list[tuple[str, float]]], k: int = config.RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank), rank from 1."""
    fused = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


def rerank(query: str, rep: str, candidates: list[tuple[str, float]]) -> list[tuple[str, float]]:
    docs = _docs()
    text = dict(zip(docs["ids"], docs[rep]))
    scores = _reranker().predict([(query, text[i]) for i, _ in candidates], show_progress_bar=False)
    return sorted(((i, float(s)) for (i, _), s in zip(candidates, scores)), key=lambda x: -x[1])


def search(query_text: str, representation: str = "signature", mode: str = config.DEFAULT_MODE,
           k: int = config.TOP_K, exclude_id: str | None = None) -> list[tuple[str, float]]:
    if representation not in config.REPRESENTATIONS:
        raise ValueError(f"representation must be one of {config.REPRESENTATIONS}")
    if mode == "bm25":
        return bm25_search(query_text, representation, k, exclude_id)
    if mode == "dense":
        return dense_search(query_text, representation, k, exclude_id)
    if mode not in ("hybrid", "hybrid+rerank"):
        raise ValueError(f"mode must be one of {MODES}")

    n = config.CANDIDATES
    fused = rrf([bm25_search(query_text, representation, n, exclude_id),
                 dense_search(query_text, representation, n, exclude_id)])[:n]
    if mode == "hybrid":
        return fused[:k]
    return rerank(query_text, representation, fused)[:k]
