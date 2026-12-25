"""Fair end-to-end test: eval queries get signatures made from the statement only.

run_eval.py's signature queries reuse the library signatures, which the model wrote while seeing a
reference solution. A pasted question has none, so here each of the 184 eval queries gets a new
signature exactly as query.py makes one (make_signature with an empty solution: the model works out
the approach itself). These are cached in data/signatures_statement_only.jsonl (resumable; failures
logged to data/signatures_statement_only_failures.jsonl; a daily-quota 429 stops cleanly).

Then signature/hybrid is evaluated with these query signatures against the existing library index
and compared, per query, with raw/hybrid and the optimistic signature/hybrid from eval/results.json
(run eval/run_eval.py first). Writes eval/results_statement_only.json.

Usage: python eval/statement_only.py
"""

import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from index import load_jsonl, signature_text  # noqa: E402
from llm import DailyQuotaExceeded  # noqa: E402
from retrieve import search  # noqa: E402
from run_eval import DEPTH, metrics, paired_bootstrap  # noqa: E402
from signatures import append_jsonl, make_signature  # noqa: E402

MODE = "hybrid"
METRICS = ["P@5", "P@10", "MRR"]


def generate_signatures(queries: list[dict], problems: dict) -> dict:
    path = config.STATEMENT_ONLY_SIGNATURES_PATH
    done = {r["id"]: r for r in load_jsonl(path)} if path.exists() else {}
    todo = [q for q in queries if q["id"] not in done]
    print(f"{len(queries)} queries, {len(done)} statement-only signatures cached, {len(todo)} to go")
    for q in tqdm(todo):
        start = time.perf_counter()
        try:
            sig = make_signature({"statement": problems[q["id"]]["statement"], "solution": ""})
        except DailyQuotaExceeded:
            print("\nDaily quota reached; re-run tomorrow (resets at midnight Pacific time).")
            break
        except Exception as e:   # log and move on; retried on the next run
            append_jsonl(config.STATEMENT_ONLY_FAILURES_PATH,
                         {"id": q["id"], "error": f"{type(e).__name__}: {e}"[:1000]})
            continue
        record = {"id": q["id"], **sig.model_dump(), "model": config.QUALITY_MODEL,
                  "seconds": round(time.perf_counter() - start, 2)}
        append_jsonl(path, record)
        done[q["id"]] = record
    return done


def main():
    queries = load_jsonl(config.EVAL_QUERIES_PATH)
    problems = {p["id"]: p for p in load_jsonl(config.PROBLEMS_PATH)}
    sigs = generate_signatures(queries, problems)
    queries = [q for q in queries if q["id"] in sigs]
    if not queries:
        return
    print(f"evaluating {len(queries)} queries with statement-only signatures")

    per_query = {}
    for q in queries:
        ranked = [i for i, _ in search(signature_text(sigs[q["id"]]), "signature", MODE, DEPTH, q["id"])]
        per_query[q["id"]] = metrics(ranked, set(q["relevant"]))

    earlier = json.load(open(config.EVAL_RESULTS_PATH))["configs"]
    ids = [q["id"] for q in queries]   # compare on the same queries
    configs = {
        "raw / hybrid": {i: earlier["raw / hybrid"]["per_query"][i] for i in ids},
        "signature / hybrid (library signature, optimistic)":
            {i: earlier["signature / hybrid"]["per_query"][i] for i in ids},
        "signature / hybrid (statement-only signature)": per_query,
    }
    means = {name: {m: sum(pq[i][m] for i in ids) / len(ids) for m in METRICS}
             for name, pq in configs.items()}
    for name, row in means.items():
        print(f"{name:52s} " + "  ".join(f"{m} {v:.3f}" for m, v in row.items()))

    raw = configs["raw / hybrid"]
    comparisons = {}
    print("\npaired differences, mean [95% bootstrap CI]:")
    for name in list(configs)[1:]:
        cmp = {m: paired_bootstrap(configs[name], raw, m) for m in METRICS}
        comparisons[f"{name} - raw / hybrid"] = cmp
        print(f"  {name + ' - raw':60s} " + "  ".join(
            f"{m} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, (d, lo, hi) in cmp.items()))
    opt = configs["signature / hybrid (library signature, optimistic)"]
    cmp = {m: paired_bootstrap(per_query, opt, m) for m in METRICS}
    comparisons["statement-only - optimistic"] = cmp
    print(f"  {'statement-only - optimistic':60s} " + "  ".join(
        f"{m} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, (d, lo, hi) in cmp.items()))

    # How often the statement-only signature keeps a pattern of the library signature.
    lib = {s["id"]: s for s in load_jsonl(config.SIGNATURES_PATH)}
    overlap = sum(bool(set(sigs[i]["patterns"]) & set(lib[i]["patterns"])) for i in ids)
    print(f"\nstatement-only signature shares >=1 pattern with the library signature: {overlap}/{len(ids)}")

    with open(config.STATEMENT_ONLY_RESULTS_PATH, "w") as f:
        json.dump({"n_queries": len(ids), "mode": MODE, "means": means, "comparisons": comparisons,
                   "pattern_overlap_with_library": overlap,
                   "per_query": per_query}, f, indent=1)
    print(f"Saved {config.STATEMENT_ONLY_RESULTS_PATH}")


if __name__ == "__main__":
    main()
