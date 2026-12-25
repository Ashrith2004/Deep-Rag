"""Routing tests for agent.py with a fake LLM, fake search and fake library (no API calls, no models).

Run: python tests/test_agent.py   (or pytest tests/)
"""

import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import agent  # noqa: E402
import config  # noqa: E402
import llm  # noqa: E402


def sig(pattern: str) -> dict:
    return {"reasoning": "r", "patterns": [pattern], "data_structures": [], "core_idea": f"use {pattern}",
            "time_complexity": "O(n)"}


class Fake:
    """Scripted LLM: grades by an accept set, rewrites to a fixed signature, records grade prompts."""

    def __init__(self, accept: set[str], rewritten: dict | None = None, bad_first_grade: bool = False):
        self.accept, self.rewritten, self.bad_first_grade = accept, rewritten, bad_first_grade
        self.grade_prompts = []

    def generate(self, prompt, model=None, system=None, json_schema=None, json_mode=False, temperature=None):
        llm.calls += 1
        if system == agent.GRADE_SYSTEM:
            ids = re.search(r"ids exactly as given: (.*)", prompt).group(1).split(", ")
            self.grade_prompts.append(ids)
            if self.bad_first_grade:            # duplicate + missing ids: must be rejected and retried
                self.bad_first_grade = False
                ids = [ids[0], ids[0]]
            return json.dumps({"grades": [{"id": i, "reason": f"reason {i}",
                                           "same_technique": i in self.accept} for i in ids]})
        if system == agent.REWRITE_SYSTEM:
            assert "rejected because" in prompt
            return json.dumps(self.rewritten)
        raise AssertionError("unexpected LLM call")


# Library: "a*" problems are what the first signature retrieves, "b*" what the rewritten one retrieves.
LIBRARY = {f"{p}{n}": sig("BFS" if p == "a" else "shortest path") for p in "ab" for n in range(10)}


def fake_search(query_text, representation, mode, k, exclude_id=None):
    ids = [f"a{n}" for n in range(10)] if "BFS" in query_text else \
        [f"b{n}" for n in range(6)] + ["a0", "a1", "a2", "a3"]       # overlaps round 1
    return [(i, 1.0) for i in ids if i != exclude_id][:k]


def fake_query_signature(question):
    llm.calls += 1
    return sig("BFS")


def setup(fake: Fake):
    agent.llm.generate = fake.generate
    agent.search = fake_search
    agent.query_signature = fake_query_signature
    agent._library = lambda: LIBRARY
    config.AGENT_CACHE_PATH = Path(tempfile.mkdtemp()) / "agent_cache.jsonl"


def test_enough_matches_first_round():
    fake = Fake(accept={"a0", "a2", "a4"})
    setup(fake)
    s = agent.run("q1")
    assert s["path"] == ["analyse", "retrieve", "grade", "finish"]
    assert [m["id"] for m in s["matches"]] == ["a0", "a2", "a4"]
    assert s["status"] == "ok" and s["rewrites"] == 0 and s["llm_calls"] == 2
    assert len(s["rounds"]) == 1 and len(s["rounds"][0]["grades"]) == 10


def test_rewrite_helps():
    fake = Fake(accept={"a1", "b1", "b3"}, rewritten=sig("shortest path"))
    setup(fake)
    s = agent.run("q2")
    assert s["path"] == ["analyse", "retrieve", "grade", "rewrite", "retrieve", "grade", "finish"]
    assert fake.grade_prompts[1] == [f"b{n}" for n in range(6)]          # only ungraded candidates
    assert [m["id"] for m in s["matches"]] == ["a1", "b1", "b3"]         # both rounds, retrieval order
    assert s["rounds"][1]["signature"]["patterns"] == ["shortest path"]
    assert s["status"] == "ok" and s["llm_calls"] == 4


def test_no_match():
    fake = Fake(accept=set(), rewritten=sig("shortest path"))
    setup(fake)
    s = agent.run("q3")
    assert s["path"] == ["analyse", "retrieve", "grade", "rewrite", "retrieve", "grade", "finish"]
    assert s["matches"] == [] and s["status"] == "no close match"
    assert s["rewrites"] == config.AGENT_MAX_REWRITES


def test_invalid_grade_retried_and_cache_reused():
    fake = Fake(accept={"a0", "a1", "a2"}, bad_first_grade=True)
    setup(fake)
    s = agent.run("q4")
    assert s["llm_calls"] == 3                     # signature + bad grade + valid grade
    assert [m["id"] for m in s["matches"]] == ["a0", "a1", "a2"]
    s = agent.run("q4")                            # same prompt -> grade comes from the cache
    assert s["llm_calls"] == 1                     # only the (fake, uncached) signature call


def test_exclude_id():
    setup(Fake(accept={"a0", "a1", "a2"}, rewritten=sig("shortest path")))
    s = agent.run("q5", exclude_id="a0")
    assert all("a0" not in r["candidates"] for r in s["rounds"])    # both rounds
    assert [m["id"] for m in s["matches"]] == ["a1", "a2"]          # 2 < 3 accepted -> one rewrite
    assert "rewrite" in s["path"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
