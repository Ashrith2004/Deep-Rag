# Phase 3 results: signature vs raw-text retrieval

## Setup

- **Queries** (`eval/build_queries.py`): 200 library problems sampled at 40 per difficulty (seed 13).
  A library problem is **relevant** to a query if they share at least one *specific* TACO tag. Specific
  tags are the tags in the strict mapping of `eval/agreement.py`, minus the catch-all tags
  (Implementation, Fundamentals, Ad-hoc, Constructive algorithms) and the broad ones (Data structures,
  Mathematics). 16 queries had no specific tag, so **184 queries remain** (EASY 38, MEDIUM 35,
  MEDIUM_HARD 33, HARD 39, VERY_HARD 39). Relevant sets are large: median 197 and mean 212 of the
  999 other problems (min 45, max 579).
- **Retrieval** (`eval/run_eval.py`): the query problem is excluded from its own results. Raw queries
  search the raw index with the problem statement. Signature queries search the signature index with
  the problem's stored signature. No LLM calls are made.
- **Metrics**: Recall@k = relevant in top k / all relevant. Because relevant sets are so large,
  Recall@5 can be at most about 0.03 here, so **Precision@k** (relevant in top k / k) is also reported
  and is easier to read. MRR uses the first relevant result in the top 10. Latency is the mean time
  per search call on the development laptop (M1, 8 GB), with models already loaded.

## Results (184 queries)

| Representation | Mode | Recall@5 | Recall@10 | P@5 | P@10 | MRR | Latency |
|---|---|---|---|---|---|---|---|
| raw | bm25 | 0.014 | 0.025 | 0.434 | 0.414 | 0.580 | 31 ms |
| raw | dense | 0.013 | 0.025 | 0.410 | 0.402 | 0.609 | 28 ms |
| raw | hybrid | 0.014 | 0.027 | 0.440 | 0.429 | 0.642 | 64 ms |
| raw | hybrid+rerank | 0.013 | 0.025 | 0.421 | 0.410 | 0.595 | 328 ms |
| signature | bm25 | 0.018 | 0.034 | 0.575 | 0.552 | 0.703 | 3 ms |
| signature | dense | 0.018 | 0.035 | 0.571 | 0.551 | **0.734** | 10 ms |
| signature | hybrid | **0.019** | 0.035 | **0.600** | **0.564** | 0.713 | 16 ms |
| signature | hybrid+rerank | 0.018 | 0.035 | 0.575 | 0.560 | 0.714 | 80 ms |
| random ranking (expected) | | 0.005 | 0.010 | 0.212 | 0.212 | 0.383 | |

Paired differences, mean with 95% paired-bootstrap interval (10,000 resamples):

| Comparison | P@10 | MRR |
|---|---|---|
| signature − raw, bm25 | +0.139 [+0.093, +0.183] | +0.124 [+0.056, +0.190] |
| signature − raw, dense | +0.148 [+0.104, +0.191] | +0.125 [+0.059, +0.188] |
| signature − raw, hybrid | +0.135 [+0.090, +0.177] | +0.071 [+0.004, +0.136] |
| signature − raw, hybrid+rerank | +0.150 [+0.104, +0.195] | +0.118 [+0.049, +0.186] |
| rerank − hybrid, raw | −0.018 [−0.036, −0.001] | −0.047 [−0.100, +0.008] |
| rerank − hybrid, signature | −0.003 [−0.021, +0.015] | +0.001 [−0.040, +0.040] |
| hybrid − bm25, raw | +0.015 [−0.004, +0.035] | +0.063 [+0.014, +0.111] |
| hybrid − dense, raw | +0.027 [+0.007, +0.047] | +0.033 [−0.013, +0.079] |
| hybrid − bm25, signature | +0.011 [−0.005, +0.028] | +0.010 [−0.023, +0.044] |
| hybrid − dense, signature | +0.013 [−0.007, +0.033] | −0.021 [−0.060, +0.018] |

Full per-query numbers are in `eval/results.json`.

## Interpretation

- **The signature representation beats raw text in every mode.** Precision@10 rises from about 0.41 to
  0.55 (+0.14 to +0.15) and MRR rises by 0.07 to 0.13. Every interval excludes zero. With signatures,
  about 57% of the top 5 share a specific algorithmic tag with the query, against 43% for raw text
  and 21% for a random ranking. Raw statements mostly match on story and wording. Signatures match on
  technique.
- **The reranker does not help, and on raw text it slightly hurts.** On raw text, hybrid+rerank loses
  0.018 P@10 (the interval only just excludes zero) and 0.047 MRR (not significant). It also costs
  about 5× the latency of hybrid. On signatures it makes no difference. This is expected:
  `ms-marco-MiniLM` is trained to score passage relevance for web search questions. It rewards topical
  overlap, which on raw statements means the story, not the solution pattern.
- **Hybrid (RRF) gives small, mostly non-significant gains.** On raw text it beats dense on P@10 and
  BM25 on MRR. On signatures it is level with either retriever alone. Signature texts are short and
  use a closed vocabulary of pattern labels, so BM25 and dense already agree. Signature BM25 is also
  the fastest configuration (3 ms).
- **Recommended default:** signature + hybrid (best P@5/P@10, 16 ms). Signature + dense is a close
  second, with the best MRR. The default mode (`config.DEFAULT_MODE`, used by the CLI) is now
  `hybrid`, not `hybrid+rerank`.

## Fair end-to-end test: statement-only query signatures (`eval/statement_only.py`)

The signature queries above reuse the library's stored signatures, which the model wrote while
seeing a reference solution. A pasted question has no solution. So each of the 184 eval queries got
a new signature from its statement only, made the same way as `query.py` makes one for a pasted
question (184 Gemini requests, 0 failures). It was then searched against the unchanged library
signature index. Same 184 queries, hybrid mode:

| Query representation | P@5 | P@10 | MRR |
|---|---|---|---|
| raw statement | 0.440 | 0.429 | 0.642 |
| library signature (optimistic, saw the solution) | 0.600 | 0.564 | 0.713 |
| **statement-only signature (fair)** | **0.573** | **0.553** | **0.727** |

Paired differences, mean with 95% paired-bootstrap interval:

| Comparison | P@5 | P@10 | MRR |
|---|---|---|---|
| optimistic signature − raw | +0.160 [+0.107, +0.212] | +0.135 [+0.090, +0.177] | +0.071 [+0.004, +0.136] |
| **statement-only signature − raw** | **+0.133 [+0.079, +0.186]** | **+0.124 [+0.080, +0.167]** | **+0.085 [+0.017, +0.151]** |
| statement-only − optimistic | −0.027 [−0.068, +0.013] | −0.011 [−0.046, +0.023] | +0.014 [−0.036, +0.065] |

- **The signature advantage survives without the reference solution.** Statement-only signatures
  still beat raw text by +0.12 P@10 and +0.09 MRR, and both intervals exclude zero.
- Losing the solution costs little: −0.027 P@5 and −0.011 P@10, neither significant, and MRR is
  level. For 166 of the 184 queries, the statement-only signature shares at least one pattern with
  the library signature.
- This is the number to quote for real use: about 55% of the top 10 share a specific technique tag
  with the pasted question, against 43% for raw-text search and 21% for random.

Per-query numbers: `eval/results_statement_only.json`.

## LLM-only baseline (`eval/llm_baseline.py`)

For 30 of the queries (a seeded sample), Gemini (`gemini-3.5-flash-lite`) was given the statement
and asked to recommend 5 real practice problems with the same technique, from memory. It returned a
name, source, problem id and URL for each. Each suggestion was matched to the library by a
source-specific key (Codeforces contest+index, CodeChef code, HackerRank/HackerEarth slug, Codewars
kata id), with a fuzzy slug match for HackerRank and HackerEarth. This took 30 requests.

**"Not in library" means not in our 1,000-problem subset** (the TACO test split). It does **not**
mean the problem was invented. Codeforces alone has about 10,000 problems, so most real problems the
model names will not be here. The suggestions outside the subset were not checked against the web,
so this baseline cannot say how many of them exist.

- **150 suggestions, 7 (4.7%) in our subset.** One more was the query problem itself and is not
  counted. By source: Codeforces 5/89, CodeChef 1/30, HackerEarth 1/16, HackerRank 0/15.
- **Of the 7 in the subset, 3 share a specific tag with the query.** With only 7 matches this
  says little. For comparison, signature + hybrid retrieval on the same 30 queries has P@5 0.63
  (raw + hybrid 0.35, random 0.21).
- **An ID match does not mean the model got the problem right.** Two of the 7 are confirmed
  ID/title mismatches. The model's title and the problem at that ID disagree, as checked against the
  library statement:
  - "Codeforces 432A (Maximum Subarray Sum)": 432A is *Choosing Teams*, a sorting/greedy problem.
  - "Codeforces 1370C (Grid-00100)": 1370C is *Number Game*. *Grid-00100* is another Codeforces
    problem, 1371D.

  Either the ID or the title is wrong in each case, so a link built from the model's output can send
  the user to a different problem. Of the other five, 839C, 242C and 1469B have titles that fit the
  library statement, CHEFDICE is plausible, and the HackerEarth match is only a fuzzy slug match
  (`counting-triangles-11` to `counting-triangles`).
- **Takeaway:** an LLM alone cannot recommend problems from *our* library, and its IDs and titles
  need checking before they can be linked. Retrieval only returns problems that are in the library,
  each with a known solution.

## Limitations

- **TACO tags are noisy and coarse.** "Graph algorithms", "Greedy algorithms" and "Sorting" each cover
  very different techniques. Sharing one of them is weak evidence of the same solution pattern, and
  two problems with the same specific trick can get no tag in common. Relevant sets are huge (about
  21% of the library on average), so Recall@k is tiny by construction and P@k is fairly forgiving.
  The absolute numbers matter less than the comparison between configurations.
- **The ground truth is close to the signature's vocabulary.** Signature patterns were chosen from a
  taxonomy that roughly mirrors TACO's tags (strict agreement 746/956 in Phase 1). Some of the
  signature's advantage comes from that alignment, not from understanding the problem. The tags were
  never shown to the model, so this is not leakage, but it does favour the signature representation.
- **The main table's signature queries are optimistic**, because they reuse signatures the model
  wrote while seeing the solution. The statement-only test above removes this, and the gain over raw
  stays significant. The library side still uses solution-informed signatures, which is how the
  system really works: library problems have solutions.
- Queries are library problems, so they are well-formed competitive-programming statements, and
  Gemini may have seen some of them in training. Real pasted OA questions may be messier.
- Tags with no strict mapping (Tree algorithms, Spanning trees, Segment trees revisited, Flows and
  cuts, ...) are ignored for relevance, which loses some real matches.
- Single library (1,000 problems), single embedding model, single reranker. Latency was measured on
  one laptop CPU.
- The LLM baseline uses 30 queries and one model, and only 7 suggestions could be matched, so its
  tag-share figure is very uncertain.
