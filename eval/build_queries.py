"""Build the retrieval evaluation set: queries sampled from the library, with tag-based relevance.

Sample EVAL_SAMPLE_PER_DIFFICULTY problems per difficulty (fixed seed). A library problem is
relevant to a query if they share at least one SPECIFIC TACO tag: a tag in agreement.py's strict
mapping (TAG_TO_PATTERNS), minus catch-all tags (CATCH_ALL_TAGS) and very broad ones (BROAD_TAGS).
Queries with no specific tag, or with no other relevant problem in the library, are skipped.

Writes eval/queries.jsonl: id, difficulty, specific_tags, relevant (ids, the query itself excluded).
Only ids and tags are stored, no problem text.

Usage: python eval/build_queries.py
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from agreement import CATCH_ALL_TAGS, TAG_TO_PATTERNS, load_jsonl  # noqa: E402

BROAD_TAGS = {"Data structures", "Mathematics"}
SPECIFIC_TAGS = set(TAG_TO_PATTERNS) - CATCH_ALL_TAGS - BROAD_TAGS


def specific_tags(problem: dict) -> set[str]:
    return set(problem["tags"]) & SPECIFIC_TAGS


def main():
    problems = load_jsonl(config.PROBLEMS_PATH)
    indexed = set(json.load(open(config.INDEX_DIR / "docs.json"))["ids"])
    problems = [p for p in problems if p["id"] in indexed]
    tags = {p["id"]: specific_tags(p) for p in problems}

    rng = random.Random(config.EVAL_SEED)
    by_difficulty = {}
    for p in problems:
        by_difficulty.setdefault(p["difficulty"], []).append(p)
    sample = []
    for difficulty in sorted(by_difficulty):
        sample += rng.sample(by_difficulty[difficulty], config.EVAL_SAMPLE_PER_DIFFICULTY)

    queries, skipped = [], Counter()
    for q in sample:
        if not tags[q["id"]]:
            skipped["no specific tag"] += 1
            continue
        relevant = sorted(i for i, t in tags.items() if i != q["id"] and t & tags[q["id"]])
        if not relevant:
            skipped["no relevant problem"] += 1
            continue
        queries.append({"id": q["id"], "difficulty": q["difficulty"],
                        "specific_tags": sorted(tags[q["id"]]), "relevant": relevant})

    with open(config.EVAL_QUERIES_PATH, "w") as f:
        for q in queries:
            f.write(json.dumps(q) + "\n")

    n_rel = sorted(len(q["relevant"]) for q in queries)
    print(f"sampled {len(sample)}; kept {len(queries)}; skipped {dict(skipped)}")
    print("kept per difficulty:", dict(Counter(q["difficulty"] for q in queries)))
    print(f"relevant per query: min {n_rel[0]}, median {n_rel[len(n_rel) // 2]}, max {n_rel[-1]}, "
          f"mean {sum(n_rel) / len(n_rel):.0f} of {len(problems) - 1}")
    print("tag frequency among kept queries:",
          Counter(t for q in queries for t in q["specific_tags"]).most_common())
    print(f"Saved {config.EVAL_QUERIES_PATH}")


if __name__ == "__main__":
    main()
