"""Generate an LLM "solution signature" for each problem, cached to data/signatures.jsonl (resumable).

Usage: python signatures.py [--limit N]
"""

import argparse
import json
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError
from tqdm import tqdm

import config
import llm
from llm import DailyQuotaExceeded

Pattern = Literal[tuple(config.PATTERNS)]


class Signature(BaseModel):
    # reasoning comes first so the model analyses the solution before it commits to patterns.
    reasoning: str
    patterns: list[Pattern] = Field(min_length=1, max_length=3)
    data_structures: list[str]
    core_idea: str
    time_complexity: str
    # No self-reported confidence: llama3's averaged 0.98 even on wrong answers (uncalibrated).


SYSTEM = (
    "You are an expert competitive programmer. You classify problems by the algorithmic "
    "technique that solves them, ignoring the story they are wrapped in. Answer with JSON only."
)

PROMPT = """Analyze this programming problem and its reference solution, then give its solution signature.

Fields, in this order:
- reasoning: 2-4 sentences on what the reference solution actually does step by step (loops, data
  structures, what is precomputed or memoised). Write this BEFORE choosing patterns.
- patterns: 1 to 3 patterns that the reasoning supports, most important first, chosen ONLY from this list:
  {patterns}
  Use "simulation/implementation" ONLY when no specific algorithmic pattern from the list applies.
  If the solution uses DP, a graph algorithm, a data structure (stack, heap, hash map, ...), sorting,
  math, etc., name that pattern instead.
- data_structures: the key data structures used (e.g. "array", "hash map", "priority queue", "adjacency list"). Empty list if none beyond plain variables.
- core_idea: ONE sentence describing the algorithmic idea in generic terms, so that it would also
  describe a differently-worded problem solved the same way. No story details, character names,
  objects from the statement, or specific numbers.
- time_complexity: target time complexity in big-O, e.g. "O(n log n)".

EXAMPLE 1 (problem: Alice picks apples from a row of trees and may carry at most K kg; find the longest
run of consecutive trees she can pick from)
{{"reasoning": "The solution moves a right pointer over the array adding weights, and while the sum exceeds K it advances a left pointer and subtracts. The answer is the largest right-left+1 seen.",
 "patterns": ["sliding window", "two pointers"],
 "data_structures": ["array"],
 "core_idea": "Maintain a window over the array and shrink it from the left whenever the constraint breaks, tracking the best window length.",
 "time_complexity": "O(n)"}}
NOT: "core_idea": "Find the longest stretch of trees whose apples Alice can carry."

EXAMPLE 2 (problem: a knight in a castle grid must reach the princess, avoiding walls; print the fewest moves)
{{"reasoning": "The solution pushes the start cell into a queue and expands neighbours level by level, storing the distance to each visited cell, and stops at the target.",
 "patterns": ["BFS"],
 "data_structures": ["queue", "2D array"],
 "core_idea": "Run breadth-first search from the source over an unweighted grid graph; the first time the target is dequeued its level is the shortest distance.",
 "time_complexity": "O(R*C)"}}
NOT: "core_idea": "Help the knight reach the princess in the fewest moves."

PROBLEM STATEMENT:
{statement}

REFERENCE SOLUTION:
{solution}
"""


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


# Used for pasted questions (query.py), which come without a solution.
NO_SOLUTION = ("(none provided: first work out the intended efficient solution yourself, then "
               "describe that solution in the fields above)")


def build_prompt(problem: dict) -> str:
    solution = problem.get("solution") or ""
    return PROMPT.format(
        patterns=", ".join(config.PATTERNS),
        statement=truncate(problem["statement"], config.MAX_STATEMENT_CHARS),
        solution=truncate(solution, config.MAX_SOLUTION_CHARS) if solution.strip() else NO_SOLUTION,
    )


def make_signature(problem: dict, retries: int = 2) -> Signature:
    """Ask the LLM for a signature; retry on invalid output, raise the last error if all fail."""
    error = None
    for _ in range(retries + 1):
        raw = llm.generate(build_prompt(problem), system=SYSTEM,
                       json_schema=Signature.model_json_schema())
        try:
            return Signature.model_validate_json(raw)
        except ValidationError as e:
            error = e
    raise error


def load_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, record: dict):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N problems")
    args = parser.parse_args()

    problems = load_jsonl(config.PROBLEMS_PATH)[: args.limit]
    done = {r["id"] for r in load_jsonl(config.SIGNATURES_PATH)}
    todo = [p for p in problems if p["id"] not in done]
    print(f"{len(problems)} problems, {len(problems) - len(todo)} already done, {len(todo)} to go")

    times, failures = [], 0
    wall_start = time.perf_counter()
    for p in tqdm(todo):
        start = time.perf_counter()
        try:
            sig = make_signature(p)
        except DailyQuotaExceeded:
            n_done = len(problems) - len(todo) + len(times)
            print(f"\nDaily quota reached — {n_done} done, {len(problems) - n_done} remaining, "
                  f"re-run tomorrow (quota resets at midnight Pacific time).")
            break
        except Exception as e:  # log and move on; failed ids are retried on the next run
            failures += 1
            append_jsonl(config.SIGNATURE_FAILURES_PATH,
                         {"id": p["id"], "error": f"{type(e).__name__}: {e}"[:1000]})
            continue
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        append_jsonl(config.SIGNATURES_PATH,
                     {"id": p["id"], **sig.model_dump(), "model": config.QUALITY_MODEL,
                      "seconds": round(elapsed, 2)})

    if times:
        avg = sum(times) / len(times)
        wall = (time.perf_counter() - wall_start) / (len(times) + failures)
        print(f"\nOK: {len(times)}, failed: {failures}, avg {avg:.1f}s/problem incl. pacing "
              f"({wall:.1f}s wall), ~{wall * 1000 / 3600:.1f} h of requests for all 1,000")
    elif failures:
        print(f"\nAll {failures} attempts failed; see {config.SIGNATURE_FAILURES_PATH}")


if __name__ == "__main__":
    main()
