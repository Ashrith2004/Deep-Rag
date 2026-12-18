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
1. **Data + signatures** (done): `load_data.py` -> `data/problems.jsonl`; `signatures.py` -> `data/signatures.jsonl`.
2. **Retrieval**: hybrid BM25 + FAISS dense retrieval fused with Reciprocal Rank Fusion, then a
   cross-encoder reranker. Index both raw text and signatures.
3. **Evaluation / ablation**: signature vs raw-text retrieval, effect of hybrid/RRF/reranker.
4. **Agent**: LangGraph agent wrapping the pipeline (analyse the pasted question -> signature -> retrieve -> explain).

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

## Conventions
- Keep code simple and modular: plain functions and scripts, no unnecessary abstractions.
- Settings live in `config.py`; no hard-coded model names or paths elsewhere.
- Intermediate data is JSONL under `data/`, keyed by `id` (`taco-test-0000` ...). `data/` is gitignored:
  never commit dataset files. `.env` is gitignored too.
- Pipeline steps that call the LLM must be cached and resumable.
- Add new dependencies to `requirements.txt` when a phase needs them (retrieval libs arrive in Phase 2).
