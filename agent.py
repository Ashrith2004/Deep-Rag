"""LangGraph agent: pasted question -> signature -> retrieve -> grade -> (rewrite -> retrieve -> grade) -> finish.

  analyse   query_signature(question) (cached, as for `deeprag similar`)
  retrieve  signature/hybrid search, top AGENT_CANDIDATES (exclude_id honoured)
  grade     ONE LLM call grading every candidate not graded before: per id a one-sentence reason,
            then same_technique. The grader sees the question and the candidates' signatures, but NOT
            the query signature, so it can catch a wrong query signature. No TACO tags/skill_types.
  rewrite   ONE LLM call: a new Signature from the question, the old signature and the rejected
            candidates with reasons (reconsider the technique, not just reword)
  finish    accepted candidates in retrieval order (round 1 first), at most TOP_K;
            status "no close match" if none
After grade: finish if >= AGENT_MIN_MATCHES accepted or AGENT_MAX_REWRITES rewrites used, else rewrite.

Grade and rewrite outputs are cached in data/agent_cache.jsonl keyed by hash(model + system + prompt),
so re-runs are free and resumable. llm.DailyQuotaExceeded propagates (the CLI stops cleanly).
The state carries a trace: per round the signature, ranked candidate ids and grades; plus LLM calls.
"""

import hashlib
import json
from functools import cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

import config
import llm
from index import load_jsonl
from query import query_signature
from retrieve import search
from signatures import Signature, append_jsonl, truncate


class State(TypedDict, total=False):
    question: str
    exclude_id: str | None
    signature: dict          # current query signature
    candidates: list[str]    # current round's ranked ids
    grades: dict             # id -> {"reason", "same_technique", "round"} over all rounds
    accepted: list[str]      # accepted ids in retrieval order, across rounds
    rewrites: int
    rounds: list[dict]       # trace: {"signature", "candidates", "grades"} per round
    path: list[str]          # nodes visited
    llm_calls: int           # LLM requests actually sent (cache hits not counted)
    matches: list[dict]      # final result
    status: str              # "ok" | "no close match"


# --- LLM output schemas ---

class Grade(BaseModel):
    id: str
    reason: str              # first, so the verdict follows the reasoning
    same_technique: bool


class Grades(BaseModel):
    grades: list[Grade]


GRADE_SYSTEM = (
    "You are an expert competitive programmer judging whether practice problems are solved with the "
    "same algorithmic technique as a given question. Ignore the story; compare solution methods. "
    "Answer with JSON only."
)

GRADE_PROMPT = """A student pasted the QUESTION below and wants practice problems solved with the same technique.
First work out for yourself how the QUESTION is solved efficiently. Then, for EACH candidate below,
give a one-sentence reason comparing its technique with that solution, then same_technique: true only
if practising the candidate would directly help with the QUESTION (same core algorithm or key idea;
sharing only a generic label such as "greedy" or "implementation" is not enough). If the QUESTION is
not an algorithmic problem at all, every candidate is false.

Return exactly one grade per candidate id, using the ids exactly as given: {ids}

QUESTION:
{question}

CANDIDATES:
{candidates}
"""

REWRITE_SYSTEM = (
    "You are an expert competitive programmer. You classify problems by the algorithmic technique "
    "that solves them, ignoring the story they are wrapped in. Answer with JSON only."
)

REWRITE_PROMPT = """A solution signature was written for the QUESTION below and used to search a problem library,
but a reviewer rejected the retrieved problems as not sharing the question's technique. The signature
itself may be wrong. Reconsider from scratch how the QUESTION is actually solved: if the technique was
misidentified, choose the right one; do not just reword the old signature.

Fields, in this order:
- reasoning: 2-4 sentences on how the question is solved efficiently, and what (if anything) the old
  signature got wrong, using the reviewer's reasons.
- patterns: 1 to 3 patterns, most important first, ONLY from this list:
  {patterns}
  Use "simulation/implementation" only when no specific pattern applies.
- data_structures: key data structures used (empty list if none).
- core_idea: ONE story-free sentence describing the algorithmic idea, so it would also describe a
  differently-worded problem solved the same way.
- time_complexity: target big-O.

QUESTION:
{question}

OLD SIGNATURE:
{old}

REJECTED CANDIDATES (their signatures, and why the reviewer rejected them):
{rejected}
"""


# --- helpers ---

@cache
def _library() -> dict:
    return {s["id"]: s for s in load_jsonl(config.SIGNATURES_PATH)}


def describe(sig: dict) -> str:
    """Signature fields shown to the grader/rewriter (no reasoning, no TACO tags)."""
    return (f"patterns: {', '.join(sig['patterns'])}; "
            f"data structures: {', '.join(sig['data_structures']) or 'none'}; "
            f"core idea: {sig['core_idea']}; complexity: {sig['time_complexity']}")


def _cached_json(prompt: str, system: str, schema: type[BaseModel], check=None) -> dict:
    """Validated LLM JSON for (model, system, prompt), from the cache or a new call (retried if invalid).

    check(parsed) may raise ValueError for semantically invalid output (e.g. wrong ids).
    """
    key = hashlib.sha256(f"{config.QUALITY_MODEL}\n{system}\n{prompt}".encode()).hexdigest()
    if config.AGENT_CACHE_PATH.exists():
        for record in load_jsonl(config.AGENT_CACHE_PATH):
            if record["key"] == key:
                return record["output"]
    error = None
    for _ in range(config.AGENT_LLM_RETRIES + 1):
        text = llm.generate(prompt, system=system, json_schema=schema.model_json_schema())
        try:
            parsed = schema.model_validate_json(text)
            if check:
                check(parsed)
        except (ValidationError, ValueError) as e:
            error = e
            continue
        output = parsed.model_dump()
        append_jsonl(config.AGENT_CACHE_PATH, {"key": key, "model": config.QUALITY_MODEL, "output": output})
        return output
    raise ValueError(f"invalid LLM output after {config.AGENT_LLM_RETRIES + 1} attempts: {error}")


def _check_ids(expected: list[str]):
    def check(parsed: Grades):
        got = [g.id for g in parsed.grades]
        dupes = {i for i in got if got.count(i) > 1}
        unknown = set(got) - set(expected)
        missing = set(expected) - set(got)
        if dupes or unknown or missing:
            raise ValueError(f"ids: duplicate {sorted(dupes)}, unknown {sorted(unknown)}, "
                             f"missing {sorted(missing)}")
    return check


# --- nodes (each returns the state keys it changes) ---

def analyse(state: State) -> State:
    before = llm.calls
    sig = query_signature(state["question"])
    return {"signature": sig, "grades": {}, "accepted": [], "rewrites": 0, "rounds": [],
            "path": ["analyse"], "llm_calls": llm.calls - before}


def retrieve(state: State) -> State:
    from index import signature_text
    ranked = [i for i, _ in search(signature_text(state["signature"]), "signature", "hybrid",
                                   config.AGENT_CANDIDATES, state.get("exclude_id"))]
    rounds = state["rounds"] + [{"signature": state["signature"], "candidates": ranked, "grades": {}}]
    return {"candidates": ranked, "rounds": rounds, "path": state["path"] + ["retrieve"]}


def grade(state: State) -> State:
    new = [i for i in state["candidates"] if i not in state["grades"]]
    before = llm.calls
    graded = {}
    if new:
        lib = _library()
        prompt = GRADE_PROMPT.format(
            ids=", ".join(new),
            question=truncate(state["question"], config.MAX_STATEMENT_CHARS),
            candidates="\n".join(f"- {i}: {describe(lib[i])}" for i in new))
        out = _cached_json(prompt, GRADE_SYSTEM, Grades, _check_ids(new))
        graded = {g["id"]: {"reason": g["reason"], "same_technique": g["same_technique"],
                            "round": len(state["rounds"])} for g in out["grades"]}
    grades = {**state["grades"], **graded}
    accepted = state["accepted"] + [i for i in new if graded[i]["same_technique"]]
    rounds = [*state["rounds"][:-1], {**state["rounds"][-1], "grades": graded}]
    return {"grades": grades, "accepted": accepted, "rounds": rounds,
            "path": state["path"] + ["grade"], "llm_calls": state["llm_calls"] + llm.calls - before}


def rewrite(state: State) -> State:
    lib = _library()
    rejected = [i for i in state["candidates"] if not state["grades"][i]["same_technique"]]
    prompt = REWRITE_PROMPT.format(
        patterns=", ".join(config.PATTERNS),
        question=truncate(state["question"], config.MAX_STATEMENT_CHARS),
        old=json.dumps({k: state["signature"][k] for k in Signature.model_fields}, indent=1),
        rejected="\n".join(f"- {i}: {describe(lib[i])}\n  rejected because: {state['grades'][i]['reason']}"
                           for i in rejected) or "(none)")
    before = llm.calls
    sig = _cached_json(prompt, REWRITE_SYSTEM, Signature)
    return {"signature": sig, "rewrites": state["rewrites"] + 1, "path": state["path"] + ["rewrite"],
            "llm_calls": state["llm_calls"] + llm.calls - before}


def finish(state: State) -> State:
    lib = _library()
    matches = [{"id": i, "reason": state["grades"][i]["reason"], "signature": lib[i]}
               for i in state["accepted"][: config.TOP_K]]
    return {"matches": matches, "status": "ok" if matches else "no close match",
            "path": state["path"] + ["finish"]}


def route_after_grade(state: State) -> str:
    if len(state["accepted"]) >= config.AGENT_MIN_MATCHES or state["rewrites"] >= config.AGENT_MAX_REWRITES:
        return "finish"
    return "rewrite"


def build_graph():
    g = StateGraph(State)
    for name, fn in [("analyse", analyse), ("retrieve", retrieve), ("grade", grade),
                     ("rewrite", rewrite), ("finish", finish)]:
        g.add_node(name, fn)
    g.add_edge(START, "analyse")
    g.add_edge("analyse", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade, {"finish": "finish", "rewrite": "rewrite"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("finish", END)
    return g.compile()


def run(question: str, exclude_id: str | None = None) -> State:
    return build_graph().invoke({"question": question, "exclude_id": exclude_id})


def print_trace(state: State):
    problems = {p["id"]: p for p in load_jsonl(config.PROBLEMS_PATH)}
    print("PATH: " + " -> ".join(state["path"]))
    for n, r in enumerate(state["rounds"], start=1):
        s = r["signature"]
        print(f"\nROUND {n}")
        print(f"  signature: {', '.join(s['patterns'])} | {', '.join(s['data_structures']) or '-'} | "
              f"{s['time_complexity']}")
        print(f"  core idea: {s['core_idea']}")
        for i in r["candidates"]:
            g = r["grades"].get(i)
            mark = "already graded" if g is None else ("ACCEPT" if g["same_technique"] else "reject")
            print(f"  {i} [{mark}] {problems[i]['name']}: {g['reason'] if g else ''}")
    print(f"\nSTATUS: {state['status']}")
    for rank, m in enumerate(state["matches"], start=1):
        p = problems[m["id"]]
        print(f"{rank}. {p['name']}  [{p['difficulty']}]  ({m['id']})  {p['url']}")
        print(f"   patterns: {', '.join(m['signature']['patterns'])}")
        print(f"   why: {m['reason']}")
    print(f"\nLLM calls: {state['llm_calls']}")
