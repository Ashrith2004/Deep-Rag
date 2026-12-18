"""Pattern agreement between signatures and TACO's tags (our evaluation ground truth).

A problem agrees if any predicted pattern maps to any of its TACO tags (TAG_TO_PATTERNS).
  lenient: all tags count; catch-all tags match "simulation/implementation".
  strict:  catch-all tags (CATCH_ALL_TAGS) are ignored, so "simulation/implementation" never scores.
           Problems with only catch-all or unmapped tags have no strict ground truth and are left out.

Usage: python eval/agreement.py [signatures.jsonl ...] [--verbose]
       (default: data/signatures.jsonl; several files are scored on the problems they share)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

DP = {"1D DP", "2D/grid DP", "knapsack DP", "interval DP", "bitmask DP"}
GRAPH = {"BFS", "DFS", "union-find", "shortest path", "topological sort", "minimum spanning tree"}
IMPL = {"simulation/implementation"}

# TACO tags that say "no particular algorithm"; they only match the catch-all pattern.
CATCH_ALL_TAGS = {"Implementation", "Fundamentals", "Ad-hoc", "Constructive algorithms"}

TAG_TO_PATTERNS = {
    "Sorting": {"sorting"},
    "Greedy algorithms": {"greedy"},
    "Dynamic programming": DP,
    "Mathematics": {"number theory/math"},
    "Combinatorics": {"number theory/math"},
    "Number theory": {"number theory/math"},
    "Geometry": {"number theory/math"},
    "Game theory": {"number theory/math"},
    "Probability": {"number theory/math"},
    "Graph algorithms": GRAPH,
    "Graph traversal": {"BFS", "DFS"},
    "Shortest paths": {"shortest path", "BFS"},
    "Trees": GRAPH,
    "Bit manipulation": {"bit manipulation", "bitmask DP"},
    "Data structures": {"stack", "monotonic stack", "heap", "hashing", "trie",
                        "segment tree/Fenwick", "union-find"},
    "String algorithms": {"string matching", "trie", "hashing"},
    "Hashing": {"hashing"},
    "Complete search": {"backtracking"} | IMPL,
    "Divide and conquer": {"binary search", "segment tree/Fenwick"},
    "Amortized analysis": {"two pointers", "sliding window", "monotonic stack", "stack"},
    "Matrices": {"2D/grid DP", "number theory/math"},
    "Range queries": {"prefix sum", "segment tree/Fenwick"},
    "Sliding window": {"sliding window"},
    "Two pointers": {"two pointers"},
    "Binary search": {"binary search"},
    **{tag: IMPL for tag in CATCH_ALL_TAGS},
}


def load_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def allowed_patterns(tags: list[str], strict: bool) -> set[str]:
    allowed = set()
    for tag in tags:
        if strict and tag in CATCH_ALL_TAGS:
            continue
        allowed |= TAG_TO_PATTERNS.get(tag, set())
    if strict:
        allowed -= IMPL
    return allowed


def score(signatures: list[dict], problems: dict[str, dict]) -> dict:
    """Lenient/strict hit counts, evaluable counts, and per-problem results."""
    result = {"lenient": 0, "lenient_n": 0, "strict": 0, "strict_n": 0, "impl_uses": 0, "rows": []}
    for sig in signatures:
        tags = problems[sig["id"]]["tags"]
        predicted = set(sig["patterns"])
        result["impl_uses"] += "simulation/implementation" in predicted
        row = {"id": sig["id"], "tags": tags, "patterns": sig["patterns"]}
        for mode in ("lenient", "strict"):
            allowed = allowed_patterns(tags, strict=mode == "strict")
            if not allowed:          # nothing to check against in this mode
                row[mode] = None
                continue
            hit = bool(allowed & predicted)
            result[mode] += hit
            result[f"{mode}_n"] += 1
            row[mode] = hit
        result["rows"].append(row)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", default=[str(config.SIGNATURES_PATH)])
    parser.add_argument("--verbose", action="store_true", help="per-problem results")
    args = parser.parse_args()

    problems = {p["id"]: p for p in load_jsonl(config.PROBLEMS_PATH)}
    runs = {f: {s["id"]: s for s in load_jsonl(f)} for f in args.files}
    shared = set.intersection(*(set(r) for r in runs.values()))

    unmapped = {t for i in shared for t in problems[i]["tags"] if t not in TAG_TO_PATTERNS}
    print(f"{len(shared)} problems scored" + (f"; unmapped tags: {sorted(unmapped)}" if unmapped else ""))
    for name, run in runs.items():
        r = score([run[i] for i in sorted(shared)], problems)
        print(f"{Path(name).name:32s} lenient {r['lenient']}/{r['lenient_n']}  "
              f"strict {r['strict']}/{r['strict_n']}  simulation/implementation used {r['impl_uses']}x")
        if args.verbose:
            mark = {True: "Y", False: ".", None: "-"}
            for row in r["rows"]:
                print(f"  {row['id']} L{mark[row['lenient']]} S{mark[row['strict']]}  "
                      f"{row['patterns']}  tags={row['tags']}")


if __name__ == "__main__":
    main()
