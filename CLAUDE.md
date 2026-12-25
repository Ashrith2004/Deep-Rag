# DeepRAG

A user pastes a coding / online-assessment question and gets practice problems that share the
same **solution pattern**, retrieved from an open problem library.

Core idea: similar problems share solution methods, not wording. Each library problem is indexed
by an LLM-generated **solution signature** (patterns, data structures, core idea, complexity), and
retrieval over signatures is compared against plain raw-text retrieval.

## Stack
- Python 3.14, virtualenv at `.venv` (`.venv/bin/python ...`). Dependencies in `requirements.txt`.
- LLM provider is set by `PROVIDER` in `config.py`: `"gemini"` (default; Gemini API, model
  `gemini-3.5-flash-lite`, key read from the `GEMINI_API_KEY` env var, never written to a file) or
  `"ollama"` (local `llama3` for quality steps, `llama3.2` for fast steps). Every model call goes
  through `llm.generate()`.
- Gemini free tier: 500 requests/day; requests are paced to `GEMINI_RPM`. A per-minute 429 backs off
  and retries; a daily-quota 429 raises `llm.DailyQuotaExceeded` and the script stops cleanly (re-run
  the next day; the quota resets at midnight Pacific time).
- Data: test split of `BAAI/TACO` (Apache-2.0, 1,000 problems, 200 per difficulty), loaded from
  `hf://datasets/BAAI/TACO/ALL/test-00000-of-00001.parquet`. The repo's `TACO.py` loader script is not
  supported by current `datasets`, so load the parquet file directly. Never download the train split.

## Phases
1. **Data + signatures** (done): `load_data.py` -> `data/problems.jsonl`; `signatures.py` -> `data/signatures.jsonl`
   (all 1,000, gemini-3.5-flash-lite). Pattern agreement with TACO tags: lenient 894/990, strict 746/956;
   "simulation/implementation" chosen for 419 problems.
2. **Retrieval** (done): `index.py` builds BM25 + FAISS indexes over two representations; `retrieve.py`
   searches them (bm25 / dense / hybrid via RRF / hybrid+rerank); `query.py` + `deeprag.py` CLI.
3. **Evaluation / ablation** (done): `eval/build_queries.py`, `eval/run_eval.py`, `eval/llm_baseline.py`;
   write-up in `eval/results.md`. 184 queries. Signature beats raw in every mode (P@10 ~0.55 vs ~0.41,
   significant). The reranker does not help (slightly hurts on raw). Best config: signature + hybrid.
   Fair test with statement-only query signatures (`eval/statement_only.py`): P@10 0.553 vs raw 0.429
   (+0.124, CI [+0.080, +0.167]), barely below the optimistic 0.564.
   LLM-only recommendations: 7/150 found in the library.
4. **Agent** (step 1 done: graph + CLI + routing tests; not evaluated yet): `agent.py`, a LangGraph
   StateGraph analyse -> retrieve -> grade -> [rewrite -> retrieve -> grade] -> finish. First real
   runs (5 non-eval library problems + "Design a URL shortener"): every run used the one rewrite. The
   grader is strict (0-2 accepts out of 10). Rewrites often keep the same patterns. The non-algorithmic
   question still got 2 "hashing" matches. Do not tune agent prompts on the 184 eval queries.

## Files
- `config.py` - model names, paths, truncation limits, and the `PATTERNS` taxonomy (the only labels a signature may use).
- `llm.py` - `generate(prompt, model, system, json_schema, json_mode, temperature)`.
- `load_data.py` - downloads TACO test, prints the fields and one example, writes `data/problems.jsonl`
  with `id, name, statement, solution, tags, skill_types, difficulty, source, url`.
  The `solution` is the shortest reference solution longer than `MIN_SOLUTION_CHARS` (300); the very
  shortest are often cryptic one-liners.
- `signatures.py [--limit N]` - one LLM call per problem, schema-constrained JSON validated with
  pydantic (`Signature`: reasoning, patterns, data_structures, core_idea, time_complexity). Appends to
  `data/signatures.jsonl`, skips ids already done (resumable), logs failures to
  `data/signature_failures.jsonl` instead of crashing.
  - `reasoning` comes before `patterns` so the model analyses the solution before choosing labels.
  - The prompt has two worked examples of a story-free `core_idea`.
  - There is no self-reported confidence field: llama3's averaged 0.98 even on wrong answers, so it
    was dropped as uncalibrated.
  - TACO's `tags`/`skill_types` are evaluation ground truth: never put them in a prompt.
  - `data/signatures_llama3.jsonl` keeps the first llama3 run (first 20 problems) for comparison.
  - A problem with no solution (a pasted question) gets the same prompt with a note telling the
    model to work out the intended solution itself.
- `eval/agreement.py [files...] [--verbose]` - pattern agreement of signature files against TACO tags.
  Lenient counts every tag (catch-all tags like Implementation/Ad-hoc match "simulation/implementation");
  strict ignores catch-all tags. Some rarer TACO tags (e.g. Spanning trees, Tree algorithms) are not
  mapped yet.
- `index.py` - builds `data/index/`: `docs.json` (ids + texts), `{rep}_bm25.pkl`, `{rep}.faiss`
  (IndexFlatIP over normalized `BAAI/bge-small-en-v1.5` embeddings, i.e. cosine) for two representations:
  `raw` = the statement, `signature` = `signature_text()`: patterns + data structures + core idea +
  complexity. The `reasoning` field is left out because it can contain story details. Re-run after
  signatures change.
- `retrieve.py` - `search(query_text, representation, mode, k, exclude_id)` -> `[(id, score)]`. Modes:
  `bm25`, `dense`, `hybrid` (BM25 top-20 + dense top-20 fused with RRF, k=60), `hybrid+rerank`
  (`cross-encoder/ms-marco-MiniLM-L-6-v2` over the fused top-20, top 5). `exclude_id` drops a library
  problem used as its own query. Models and indexes load lazily, once. The default mode
  (`config.DEFAULT_MODE`, used by `search`, `query.similar` and the CLI) is `hybrid`, not
  `hybrid+rerank`. In the Phase 3 eval the reranker added about 5x latency (80 vs 16 ms on signatures,
  328 vs 64 ms on raw) for no gain, and was slightly worse on raw text. ms-marco rewards topical/story
  overlap, not shared technique. `hybrid+rerank` is still available via `--mode`.
- `query.py` - `similar(question, representation, mode, k, exclude_id)`: makes the question's signature
  (cached in `data/query_signatures.jsonl` by question hash + model), searches, prints the results.
- `eval/build_queries.py` - 40 problems per difficulty (seed `EVAL_SEED`) -> `eval/queries.jsonl`
  (ids + tags only). Relevant = shares a *specific* tag: in `agreement.TAG_TO_PATTERNS`, minus
  `CATCH_ALL_TAGS` and `BROAD_TAGS` (Data structures, Mathematics). Queries with no specific tag are dropped.
- `eval/run_eval.py` - 8 configs ({raw, signature} x 4 modes), query excluded from its own results,
  stored signatures as signature queries (no LLM calls). Recall@5/10, P@5/10, MRR@10, latency, a random
  baseline, and paired-bootstrap CIs -> `eval/results.json`. Relevant sets are large (median 197), so
  Recall@k is tiny by construction: read P@k.
- `eval/llm_baseline.py` - 30 queries, Gemini recommends 5 problems from memory (cached in
  `data/llm_baseline.jsonl`). Suggestions are matched to the library by source-specific key
  (CF contest+index, CodeChef code, HR/HE slug with a fuzzy match, Codewars id). TACO's Codeforces/CodeChef
  `name` is an id (`codeforces 630/H`), not a title.
- `eval/statement_only.py` - fair end-to-end test: new signatures for the eval queries from the statement
  only (`make_signature` with an empty solution, as `query.py` does), cached in
  `data/signatures_statement_only.jsonl` (resumable; failures logged in
  `data/signatures_statement_only_failures.jsonl`). Scores signature/hybrid against the existing
  library index, next to raw/hybrid and the optimistic run -> `eval/results_statement_only.json`.
  Needs `eval/results.json` from `run_eval.py`.
- `agent.py` - `run(question, exclude_id)` -> final state; `print_trace(state)`. Nodes are plain functions:
  - `analyse` = `query_signature` (cached).
  - `retrieve` = signature/hybrid, top `AGENT_CANDIDATES`.
  - `grade` = ONE `llm.generate` call for all not-yet-graded candidates (`Grades` schema: per id a
    reason first, then `same_technique`). Unknown, missing or duplicate ids are rejected and retried
    (`AGENT_LLM_RETRIES`).
  - `rewrite` = ONE call returning a new `Signature` from the question, the old signature and the
    rejected candidates with reasons.
  - `finish` = accepted ids in retrieval order (round 1 first), at most `TOP_K`, else status
    "no close match".
  - Route after grade: finish if >= `AGENT_MIN_MATCHES` accepted or `AGENT_MAX_REWRITES` used, else rewrite.
  - The grader sees the question + candidates' patterns/DS/core idea/complexity, NOT the query signature
    (so it can catch a wrong one), and never TACO tags/skill_types.
  - Grade/rewrite outputs are cached in `data/agent_cache.jsonl` by sha256(model + system + prompt).
  - Trace in state: `rounds` (signature, ranked ids, grades), `path`, `llm_calls` (requests actually
    sent; `llm.calls` is a process-wide counter, diffed per node). No checkpointer.
- `tests/test_agent.py` - routing tests with a fake LLM/search/library, offline
  (`python tests/test_agent.py` or pytest): enough matches first round, a rewrite that helps, no match,
  invalid grade retried + cache reuse, exclude_id. `signatures.py` calls `llm.generate` via the module
  so it can be faked.
- `deeprag.py` - CLI: `python -m deeprag similar "question"` or `--file q.txt`
  (`--representation raw|signature`, `--mode`, `-k`); `python -m deeprag agent "question"` or `--file`
  (`--exclude-id`): prints the path, per-round grades, matches with reasons, and the LLM call count.
  A `DailyQuotaExceeded` exits cleanly; cached steps are kept.

## Conventions
- Keep code simple and modular: plain functions and scripts, no unnecessary abstractions.
- Settings live in `config.py`; no hard-coded model names or paths elsewhere.
- Intermediate data is JSONL under `data/`, keyed by `id` (`taco-test-0000` ...). `data/` is gitignored:
  never commit dataset files. `.env` is gitignored too.
- Pipeline steps that call the LLM must be cached and resumable.
- Add new dependencies to `requirements.txt` when a phase needs them.
