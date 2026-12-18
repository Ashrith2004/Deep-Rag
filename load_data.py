"""Download the BAAI/TACO test split (1,000 problems) and save a clean data/problems.jsonl."""

import ast
import json

from datasets import load_dataset

import config

# Load the test parquet directly; the repo's TACO.py loader script is not supported by `datasets`,
# and pointing at the parquet file avoids downloading the 2.4 GB train split.
TEST_PARQUET = f"hf://datasets/{config.HF_DATASET}/{config.HF_TEST_FILES}"


def parse_list(value) -> list:
    """TACO stores lists as strings: tags as Python literals, solutions as JSON."""
    if not value:
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def pick_solution(solutions: list[str]) -> str:
    """Shortest solution longer than MIN_SOLUTION_CHARS (the very shortest are often cryptic
    one-liners); the longest one if none is that long."""
    long_enough = [s for s in solutions if len(s) > config.MIN_SOLUTION_CHARS]
    if long_enough:
        return min(long_enough, key=len)
    return max(solutions, key=len) if solutions else ""


def to_problem(idx: int, row: dict) -> dict:
    solutions = [s for s in parse_list(row["solutions"]) if s and s.strip()]
    url = row["url"] or ""
    return {
        "id": f"taco-test-{idx:04d}",
        # Many rows have no name; fall back to the url tail, e.g. "codeforces 630/H".
        "name": row["name"] or f"{row['source']} {'/'.join(url.rstrip('/').split('/')[-2:])}",
        "statement": row["question"],
        "solution": pick_solution(solutions),
        "tags": parse_list(row["tags"]),
        "skill_types": parse_list(row["skill_types"]),
        "difficulty": row["difficulty"],
        "source": row["source"],
        "url": url,
    }


def main():
    ds = load_dataset("parquet", data_files={"test": TEST_PARQUET}, split="test",
                      cache_dir=str(config.RAW_DIR))
    print(ds)

    print("\n--- Raw example (row 0) ---")
    for key, value in ds[0].items():
        print(f"{key!r}: {str(value)[:200]!r}")

    problems = [to_problem(i, row) for i, row in enumerate(ds)]

    config.DATA_DIR.mkdir(exist_ok=True)
    with open(config.PROBLEMS_PATH, "w") as f:
        for p in problems:
            f.write(json.dumps(p) + "\n")

    print("\n--- Cleaned example ---")
    print(json.dumps({k: (v[:300] if isinstance(v, str) else v) for k, v in problems[0].items()}, indent=2))
    print(f"\nSaved {len(problems)} problems to {config.PROBLEMS_PATH}")
    print(f"Without a reference solution: {sum(not p['solution'] for p in problems)}")


if __name__ == "__main__":
    main()
