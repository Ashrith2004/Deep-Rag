"""Retrieval evaluation: {raw, signature} x {bm25, dense, hybrid, hybrid+rerank} on eval/queries.jsonl.

raw queries use the problem statement against the raw index; signature queries use the stored
signature (signature_text) against the signature index. The query problem itself is excluded.
No LLM calls.

Metrics per configuration, averaged over queries:
  Recall@k     |relevant in top k| / |relevant|   (relevant sets are large, so this is small by construction)
  Precision@k  |relevant in top k| / k            (reported too: easier to read here)
  MRR          1 / rank of the first relevant result in the top max(EVAL_KS), 0 if none
  latency      mean seconds per search call (models loaded and warmed up first)
A random-ranking baseline (expected values) is reported for reference.

Writes eval/results.json. Usage: python eval/run_eval.py
"""

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from index import load_jsonl, signature_text  # noqa: E402
from retrieve import MODES, search  # noqa: E402

KS = config.EVAL_KS
DEPTH = max(KS)


def metrics(ranked: list[str], relevant: set[str]) -> dict:
    hits = [i in relevant for i in ranked[:DEPTH]]
    m = {}
    for k in KS:
        m[f"R@{k}"] = sum(hits[:k]) / len(relevant)
        m[f"P@{k}"] = sum(hits[:k]) / k
    m["MRR"] = next((1 / r for r, h in enumerate(hits, start=1) if h), 0.0)
    return m


def random_baseline(queries: list[dict], n_docs: int) -> dict:
    """Expected metrics of a uniformly random ranking of the n_docs - 1 candidates."""
    n = n_docs - 1
    out = {}
    for k in KS:
        out[f"R@{k}"] = k / n
        out[f"P@{k}"] = sum(len(q["relevant"]) / n for q in queries) / len(queries)
    mrr = 0.0
    for q in queries:
        r = len(q["relevant"])
        p_none_before = 1.0
        for rank in range(1, DEPTH + 1):   # P(first relevant at this rank), sampling without replacement
            p_here = r / (n - rank + 1)
            mrr += p_none_before * p_here / rank
            p_none_before *= 1 - p_here
    out["MRR"] = mrr / len(queries)
    return {k: v for k, v in out.items()}


# (a, b): the difference a - b is bootstrapped per metric.
COMPARISONS = [(f"signature / {m}", f"raw / {m}") for m in MODES] + [
    (f"{rep} / hybrid+rerank", f"{rep} / hybrid") for rep in config.REPRESENTATIONS] + [
    (f"{rep} / hybrid", f"{rep} / {m}") for rep in config.REPRESENTATIONS for m in ("bm25", "dense")]


def paired_bootstrap(a: dict, b: dict, metric: str, n: int = 10000) -> tuple[float, float, float]:
    """Mean difference a - b over queries and its 95% paired-bootstrap interval."""
    diffs = [a[q][metric] - b[q][metric] for q in a]
    rng = random.Random(config.EVAL_SEED)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    return sum(diffs) / len(diffs), means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    queries = load_jsonl(config.EVAL_QUERIES_PATH)
    problems = {p["id"]: p for p in load_jsonl(config.PROBLEMS_PATH)}
    sigs = {s["id"]: s for s in load_jsonl(config.SIGNATURES_PATH)}
    query_text = {
        "raw": lambda i: problems[i]["statement"],
        "signature": lambda i: signature_text(sigs[i]),
    }

    # Load every model and index once so the first query's latency is not inflated.
    for rep in config.REPRESENTATIONS:
        search(query_text[rep](queries[0]["id"]), rep, "hybrid+rerank", DEPTH)

    results = {}
    for rep in config.REPRESENTATIONS:
        for mode in MODES:
            name = f"{rep} / {mode}"
            totals, seconds, per_query = {}, 0.0, {}
            for q in queries:
                start = time.perf_counter()
                ranked = [i for i, _ in search(query_text[rep](q["id"]), rep, mode, DEPTH, q["id"])]
                seconds += time.perf_counter() - start
                m = metrics(ranked, set(q["relevant"]))
                per_query[q["id"]] = m
                for key, value in m.items():
                    totals[key] = totals.get(key, 0.0) + value
            row = {key: value / len(queries) for key, value in totals.items()}
            row["latency_ms"] = 1000 * seconds / len(queries)
            results[name] = {"mean": row, "per_query": per_query}
            print(f"{name:28s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "latency_ms")
                  + f"  {row['latency_ms']:.1f} ms")

    n_docs = len(json.load(open(config.INDEX_DIR / "docs.json"))["ids"])
    baseline = random_baseline(queries, n_docs)
    print(f"{'random (expected)':28s} " + "  ".join(f"{k} {v:.3f}" for k, v in baseline.items()))

    print("\npaired differences, mean [95% bootstrap CI]:")
    comparisons = {}
    for a, b in COMPARISONS:
        cmp = {m: paired_bootstrap(results[a]["per_query"], results[b]["per_query"], m)
               for m in ("P@10", "MRR")}
        comparisons[f"{a} - {b}"] = cmp
        print(f"  {a + ' - ' + b:52s} " + "  ".join(
            f"{m} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, (d, lo, hi) in cmp.items()))

    with open(config.EVAL_RESULTS_PATH, "w") as f:
        json.dump({"n_queries": len(queries), "ks": KS, "random": baseline,
                   "comparisons": comparisons, "configs": results}, f, indent=1)
    print(f"Saved {config.EVAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
