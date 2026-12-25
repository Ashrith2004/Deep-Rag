"""LLM-only baseline: ask the model to recommend similar practice problems from memory.

For LLM_BASELINE_QUERIES eval queries (a seeded sample of eval/queries.jsonl), the model sees the
problem statement and names 5 practice problems that share its solution technique. Each suggestion
is matched to the library by source-specific key (Codeforces contest/index, CodeChef code,
HackerRank/HackerEarth slug, Codewars kata id), read from its URL or id, with a fuzzy slug match
(difflib ratio >= SLUG_MATCH) for the slug-based sources. Reported:
  - share of suggestions found in the library (the query itself counted separately)
  - of those found, share that share a specific TACO tag with the query (same relevance as run_eval)
One LLM call per query, cached in data/llm_baseline.jsonl (resumable).

Usage: python eval/llm_baseline.py
"""

import difflib
import json
import random
import re
import sys
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from index import load_jsonl  # noqa: E402
from llm import DailyQuotaExceeded, generate  # noqa: E402
from signatures import append_jsonl, truncate  # noqa: E402

SLUG_MATCH = 0.9
SOURCES = ["codeforces", "codechef", "hackerrank", "hackerearth", "codewars"]


class Suggestion(BaseModel):
    name: str
    source: str
    problem_id: str
    url: str


class Suggestions(BaseModel):
    problems: list[Suggestion] = Field(min_length=1, max_length=5)


SYSTEM = "You are an expert competitive programming coach. Answer with JSON only."

PROMPT = """A student is practising for coding interviews and online assessments. Recommend 5 existing
practice problems that are solved with the same algorithmic technique as the problem below (the same
solution pattern, not the same story). Recommend real problems you know, from these sites only:
Codeforces, CodeChef, HackerRank, HackerEarth, Codewars. Do not recommend the problem itself.

For each give: name (the problem title), source (one of: {sources}), problem_id (Codeforces: contest
number and index such as "1352C"; CodeChef: the problem code; HackerRank / HackerEarth: the URL slug;
Codewars: the kata id), and url.

PROBLEM:
{statement}
"""


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def library_key(problem: dict) -> tuple[str, str]:
    """(source, key) for a library problem."""
    src, url, name = problem["source"], problem["url"], problem["name"]
    if src == "codeforces":
        contest, index = re.search(r"problem/(\d+)/(\w+)", url).groups()
        return src, f"{contest}{index.upper()}"
    if src == "codechef":
        return src, url.rstrip("/").split("/")[-1].upper()
    if src == "hackerrank":
        return src, re.search(r"challenges/([^/]+)", url).group(1)
    if src == "codewars":
        return src, url.rstrip("/").split("/")[-1].lower()
    return src, slug(name)   # hackerearth: no url, the name is the slug


def suggestion_keys(s: dict) -> tuple[str, set[str]]:
    """(source, candidate keys) for a suggestion, read from its url, id and name."""
    text = f"{s['url']} {s['problem_id']}"
    src = next((x for x in SOURCES if x in f"{s['source']} {s['url']}".lower()), s["source"].lower())
    keys = set()
    if src == "codeforces":
        for contest, index in re.findall(
                r"(?:problemset/problem/|contest/|gym/)?(\d{1,4})\s*[/ -]?\s*(?:problem/)?([A-Za-z]\d?)\b", text):
            keys.add(f"{contest}{index.upper()}")
    elif src == "codechef":
        keys |= {m.upper() for m in re.findall(r"problems/([A-Za-z0-9_]+)", s["url"])}
        keys.add(s["problem_id"].strip().upper())
    elif src == "hackerrank":
        keys |= set(re.findall(r"challenges/([^/?#\s]+)", s["url"]))
        keys |= {slug(s["problem_id"]), slug(s["name"])}
    elif src == "codewars":
        keys |= {m.lower() for m in re.findall(r"[0-9a-f]{24}", text, flags=re.I)}
    elif src == "hackerearth":
        keys |= set(re.findall(r"algorithm/([a-z0-9-]+)", s["url"]))
        keys |= {slug(s["problem_id"]), slug(s["name"])}
    return src, {k for k in keys if k}


def match(s: dict, index: dict[tuple[str, str], str]) -> str | None:
    """Library id of a suggestion, or None."""
    src, keys = suggestion_keys(s)
    for k in keys:
        if (src, k) in index:
            return index[(src, k)]
    if src in ("hackerrank", "hackerearth"):   # fuzzy slug match
        lib = [k for (ls, k) in index if ls == src]
        for k in keys:
            close = difflib.get_close_matches(k, lib, n=1, cutoff=SLUG_MATCH)
            if close:
                return index[(src, close[0])]
    return None


def main():
    queries = load_jsonl(config.EVAL_QUERIES_PATH)
    queries = random.Random(config.EVAL_SEED).sample(queries, config.LLM_BASELINE_QUERIES)
    problems = {p["id"]: p for p in load_jsonl(config.PROBLEMS_PATH)}
    from build_queries import specific_tags
    index = {library_key(p): p["id"] for p in problems.values()}

    done = {r["id"]: r for r in load_jsonl(config.LLM_BASELINE_PATH)} \
        if config.LLM_BASELINE_PATH.exists() else {}
    for q in queries:
        if q["id"] in done:
            continue
        prompt = PROMPT.format(sources=", ".join(SOURCES),
                               statement=truncate(problems[q["id"]]["statement"], config.MAX_STATEMENT_CHARS))
        try:
            text = generate(prompt, system=SYSTEM, json_schema=Suggestions.model_json_schema())
            suggestions = Suggestions.model_validate_json(text).model_dump()["problems"]
        except DailyQuotaExceeded:
            print("Daily quota used up; re-run tomorrow to finish.")
            break
        except Exception as e:   # bad JSON etc.: record and move on
            print(f"{q['id']}: failed ({e})")
            continue
        record = {"id": q["id"], "model": config.QUALITY_MODEL, "suggestions": suggestions}
        append_jsonl(config.LLM_BASELINE_PATH, record)
        done[q["id"]] = record
        print(f"{q['id']}: {[s['source'] + ' ' + s['problem_id'] for s in suggestions]}")

    total = found = itself = relevant = 0
    by_source = {}
    for q in queries:
        if q["id"] not in done:
            continue
        qtags = set(q["specific_tags"])
        for s in done[q["id"]]["suggestions"]:
            total += 1
            lib_id = match(s, index)
            src = suggestion_keys(s)[0]
            by_source.setdefault(src, [0, 0])[0] += 1
            if lib_id == q["id"]:
                itself += 1
            elif lib_id:
                found += 1
                by_source[src][1] += 1
                relevant += bool(specific_tags(problems[lib_id]) & qtags)
                print(f"  {q['id']} -> {lib_id}  {s['source']} {s['problem_id']} ({s['name']})")

    n = sum(q["id"] in done for q in queries)
    print(f"\n{n} queries, {total} suggestions")
    print(f"found in library: {found}/{total} ({found / max(total, 1):.1%}); the query itself: {itself}")
    print(f"of those found, share a specific tag with the query: {relevant}/{found}"
          + (f" ({relevant / found:.1%})" if found else ""))
    print("suggestions by source [suggested, found]:", by_source)


if __name__ == "__main__":
    main()
