"""Build BM25 + FAISS indexes over two representations of every library problem.

  raw:       the problem statement
  signature: patterns + data structures + core idea + complexity (no reasoning: it can contain story)

Writes to data/index/: docs.json (ids and texts), {rep}_bm25.pkl, {rep}.faiss
(IndexFlatIP over L2-normalized bge-small embeddings, i.e. cosine similarity).

Usage: python index.py
"""

import json
import pickle
import re

import faiss
from rank_bm25 import BM25Okapi

import config


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def signature_text(sig: dict) -> str:
    """The text indexed (and queried) for a signature."""
    return (f"Patterns: {', '.join(sig['patterns'])}. "
            f"Data structures: {', '.join(sig['data_structures']) or 'none'}. "
            f"Core idea: {sig['core_idea']} "
            f"Time complexity: {sig['time_complexity']}.")


def load_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def embed(texts: list[str], model=None):
    """L2-normalized float32 embeddings (cosine similarity = inner product)."""
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.EMBED_MODEL)
    return model.encode(texts, batch_size=32, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=len(texts) > 1).astype("float32")


def main():
    from sentence_transformers import SentenceTransformer

    problems = load_jsonl(config.PROBLEMS_PATH)
    sigs = {s["id"]: s for s in load_jsonl(config.SIGNATURES_PATH)}
    problems = [p for p in problems if p["id"] in sigs]   # index only problems that have a signature
    docs = {
        "ids": [p["id"] for p in problems],
        "raw": [p["statement"] for p in problems],
        "signature": [signature_text(sigs[p["id"]]) for p in problems],
    }

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.INDEX_DIR / "docs.json", "w") as f:
        json.dump(docs, f)

    model = SentenceTransformer(config.EMBED_MODEL)
    for rep in config.REPRESENTATIONS:
        with open(config.INDEX_DIR / f"{rep}_bm25.pkl", "wb") as f:
            pickle.dump(BM25Okapi([tokenize(t) for t in docs[rep]]), f)

        vectors = embed(docs[rep], model)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(config.INDEX_DIR / f"{rep}.faiss"))
        print(f"{rep}: {index.ntotal} docs, dim {vectors.shape[1]}")

    print(f"Saved indexes to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
