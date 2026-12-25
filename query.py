"""Find library problems that share a pasted question's solution pattern.

The question gets a signature with the same prompt and schema as signatures.py (no reference
solution, so the model works out the approach itself), then the signature index is searched.
Query signatures are cached in data/query_signatures.jsonl, keyed by question hash and model.
"""

import hashlib
import json

import config
from index import load_jsonl, signature_text
from retrieve import search
from signatures import Signature, append_jsonl, make_signature


def query_signature(question: str) -> dict:
    key = hashlib.sha256(f"{config.QUALITY_MODEL}\n{question.strip()}".encode()).hexdigest()
    if config.QUERY_CACHE_PATH.exists():
        for record in load_jsonl(config.QUERY_CACHE_PATH):
            if record["key"] == key:
                return Signature.model_validate(record["signature"]).model_dump()
    sig = make_signature({"statement": question, "solution": ""}).model_dump()
    append_jsonl(config.QUERY_CACHE_PATH, {"key": key, "model": config.QUALITY_MODEL, "signature": sig})
    return sig


def similar(question: str, representation: str = "signature", mode: str = config.DEFAULT_MODE,
            k: int = config.TOP_K, exclude_id: str | None = None) -> tuple[dict | None, list[dict]]:
    """Return (query signature or None for raw search, top-k results with their problem + signature)."""
    sig = None
    if representation == "signature":
        sig = query_signature(question)
        query_text = signature_text(sig)
    else:
        query_text = question
    problems = {p["id"]: p for p in load_jsonl(config.PROBLEMS_PATH)}
    sigs = {s["id"]: s for s in load_jsonl(config.SIGNATURES_PATH)}
    results = [{"id": i, "score": score, **problems[i], "signature": sigs[i]}
               for i, score in search(query_text, representation, mode, k, exclude_id)]
    return sig, results


def print_results(sig: dict | None, results: list[dict]):
    if sig:
        print("QUERY SIGNATURE")
        print(f"  patterns:        {', '.join(sig['patterns'])}")
        print(f"  data structures: {', '.join(sig['data_structures']) or '-'}")
        print(f"  core idea:       {sig['core_idea']}")
        print(f"  complexity:      {sig['time_complexity']}")
        print()
    print(f"TOP {len(results)}")
    for rank, r in enumerate(results, start=1):
        s = r["signature"]
        print(f"{rank}. {r['name']}  [{r['difficulty']}]  score {r['score']:.3f}  ({r['id']})")
        print(f"   {r['url']}")
        print(f"   patterns:  {', '.join(s['patterns'])}")
        print(f"   core idea: {s['core_idea']}")
