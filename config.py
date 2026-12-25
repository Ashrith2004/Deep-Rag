"""Central configuration: model names, paths, and the solution-pattern taxonomy."""

from pathlib import Path

# --- LLM provider: "gemini" (Google Gemini API, key in the GEMINI_API_KEY env var) or "ollama" (local) ---
PROVIDER = "gemini"

# Ollama (local)
OLLAMA_QUALITY_MODEL = "llama3"     # signatures and other quality-sensitive steps
OLLAMA_FAST_MODEL = "llama3.2"      # cheap/fast steps
OLLAMA_TEMPERATURE = 0.0
# 8192 spills ~18% of llama3 onto the CPU on an 8 GB M1 (~120 s/problem); 4096 stays on the GPU.
LLM_NUM_CTX = 4096

# Gemini (exact ID from client.models.list())
GEMINI_QUALITY_MODEL = "gemini-3.5-flash-lite"
GEMINI_FAST_MODEL = "gemini-3.5-flash-lite"
GEMINI_TEMPERATURE = None   # None = model default (Google advises against lowering it for Gemini 3.x)
# Free-tier limits for this model. Requests are paced to stay under GEMINI_RPM.
GEMINI_RPM = 15
GEMINI_RPD = 500
GEMINI_MAX_RETRIES = 5      # retries on a per-minute 429 / transient server error

QUALITY_MODEL = GEMINI_QUALITY_MODEL if PROVIDER == "gemini" else OLLAMA_QUALITY_MODEL
FAST_MODEL = GEMINI_FAST_MODEL if PROVIDER == "gemini" else OLLAMA_FAST_MODEL

# --- Paths ---
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROBLEMS_PATH = DATA_DIR / "problems.jsonl"
SIGNATURES_PATH = DATA_DIR / "signatures.jsonl"
SIGNATURES_LLAMA3_PATH = DATA_DIR / "signatures_llama3.jsonl"   # first llama3 run, kept for comparison
SIGNATURE_FAILURES_PATH = DATA_DIR / "signature_failures.jsonl"
INDEX_DIR = DATA_DIR / "index"                     # BM25 + FAISS indexes built by index.py
QUERY_CACHE_PATH = DATA_DIR / "query_signatures.jsonl"   # cached signatures of pasted questions
EVAL_DIR = ROOT / "eval"
EVAL_QUERIES_PATH = EVAL_DIR / "queries.jsonl"           # eval queries + relevance (build_queries.py)
EVAL_RESULTS_PATH = EVAL_DIR / "results.json"            # retrieval metrics (run_eval.py)
LLM_BASELINE_PATH = DATA_DIR / "llm_baseline.jsonl"      # cached LLM-only suggestions (llm_baseline.py)
# Eval-query signatures made from the statement only, as for a pasted question (statement_only.py)
STATEMENT_ONLY_SIGNATURES_PATH = DATA_DIR / "signatures_statement_only.jsonl"
STATEMENT_ONLY_FAILURES_PATH = DATA_DIR / "signatures_statement_only_failures.jsonl"
STATEMENT_ONLY_RESULTS_PATH = EVAL_DIR / "results_statement_only.json"

# --- Retrieval ---
REPRESENTATIONS = ["raw", "signature"]   # raw = statement; signature = patterns/DS/core idea/complexity
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20    # BM25 top-N and dense top-N fed into fusion; fused top-N fed to the reranker
RRF_K = 60         # Reciprocal Rank Fusion constant
TOP_K = 5          # results returned
# Default search mode. Not hybrid+rerank: in eval/results.md the cross-encoder added ~5x latency for no
# gain (slightly worse on raw text), since ms-marco rewards topical/story overlap, not shared technique.
DEFAULT_MODE = "hybrid"

# --- Evaluation ---
EVAL_SEED = 13
EVAL_SAMPLE_PER_DIFFICULTY = 40    # 5 difficulties -> 200 sampled queries
EVAL_KS = [5, 10]                  # Recall@k; MRR is computed over the top max(EVAL_KS)
LLM_BASELINE_QUERIES = 30

# --- Agent (agent.py) ---
AGENT_CANDIDATES = 10      # signature/hybrid results graded per round
AGENT_MIN_MATCHES = 3      # finish once this many candidates are accepted...
AGENT_MAX_REWRITES = 1     # ...or once this many signature rewrites have been used
AGENT_LLM_RETRIES = 2      # extra attempts when a grade/rewrite answer is invalid
AGENT_CACHE_PATH = DATA_DIR / "agent_cache.jsonl"   # grade/rewrite outputs, keyed by hash(model + prompt)

# --- Dataset ---
HF_DATASET = "BAAI/TACO"
HF_TEST_FILES = "ALL/test-*.parquet"   # test split only (~250 MB, 1,000 problems)

# --- Prompt truncation (characters; ~4 chars/token -> ~2.4k tokens, leaving room in LLM_NUM_CTX
# for the instructions and the JSON answer) ---
MAX_STATEMENT_CHARS = 5000
MAX_SOLUTION_CHARS = 2500
# The reference solution shown is the shortest one longer than this (the very shortest are often
# cryptic one-liners); if none is that long, the longest one.
MIN_SOLUTION_CHARS = 300

# --- Pattern taxonomy: signatures may only use these labels ---
PATTERNS = [
    "two pointers",
    "sliding window",
    "prefix sum",
    "binary search",
    "hashing",
    "sorting",
    "greedy",
    "stack",
    "monotonic stack",
    "heap",
    "BFS",
    "DFS",
    "union-find",
    "shortest path",
    "topological sort",
    "minimum spanning tree",
    "1D DP",
    "2D/grid DP",
    "knapsack DP",
    "interval DP",
    "bitmask DP",
    "backtracking",
    "trie",
    "segment tree/Fenwick",
    "number theory/math",
    "bit manipulation",
    "string matching",
    "simulation/implementation",
]
