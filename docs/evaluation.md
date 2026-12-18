# Evaluation

Full results: [evals/results.md](../evals/results.md). How the golden set is built and checked:
[evals/README.md](../evals/README.md).

**Method.**
- **Golden set.** 39 hand-labeled questions over the FY2026 10-Ks of Apple, Microsoft and Nike:
  31 answerable (factual, numeric, risk and cross-company) and 8 "not found" traps.
- **Labels are tied to the filings.** Each label is anchored to verbatim quotes from the PDFs. A
  chunk counts as relevant if it contains one of them, and the build fails if any quote can't be
  found. A trap must have no match anywhere in its filing.
- **Labels were checked.** A separate reviewer re-checked every label against the PDF text. A
  wording-leak check rewrote questions that copied their source's wording, so keyword search gets
  no unfair help.
- **Retrieval metrics** (Recall@8, MRR, nDCG@8) cover all four modes and need no LLM calls.
- **Answers** are generated in the default mode (`dense`) for all 39 questions. The long-context
  baseline's answers on a 10-question subset are reused from the previous run.
- **Scoring.** Rules: an answer is correct only if it states every expected fact (each number,
  after unit scaling, or most words of a non-numeric fact), and a trap only if the answer is
  "not found". The rules can miss a paraphrase, so risk and cross-company answers are also graded
  by an LLM judge with a short rubric (`prompts/judge_v1.md`), shown next to the rule score.
- **Filters as in production.** Ticker and year filters and per-company search are inferred
  from each question by the app's rules.

**Retrieval** (31 answerable questions, top 8 chunks):

| Mode | Recall@8 | MRR@8 | nDCG@8 | p50 latency |
|---|---|---|---|---|
| dense (default) | **0.736** | 0.554 | 0.545 | 243 ms |
| hybrid (dense + BM25, RRF) | 0.734 | 0.515 | 0.518 | 236 ms |
| hybrid + cross-encoder rerank | 0.648 | 0.411 | 0.415 | 3,793 ms |
| hybrid + windowed rerank (since removed) | 0.603 | 0.400 | 0.396 | 7,297 ms |

**Answers** (v2 labels):

| System | Accuracy | Traps rejected | False "not found" | Citations verified | Cost/query | p50 latency |
|---|---|---|---|---|---|---|
| dense, all 39 questions | 31/39 (79%) | 8/8 | 2/31 | 57/61 | $0.0008 | 2.1 s |
| dense, 10-question subset | 6/10 | 2/2 | 1/8 | 17/18 | $0.0008 | 2.3 s |
| long-context baseline, same 10 | 8/10 | 2/2 | 0/8 | 16/20 | $0.0084 | 1.4 s |

Costs are upper bounds: `CACHED_INPUT_COST_PER_MTOK` is not set, so cached input tokens are
priced at the full input price. This overstates the long-context baseline most, since its
filing is mostly read from the cache.

On the 12 risk and cross-company questions, the rules and the judge each mark 7/12 correct, but
they disagree on 4 questions (rules too strict on AAPL-08 and MSFT-08; judge stricter on X-02 and
X-03, where the answer wrongly said Apple's data was missing).

**Findings.**
- **Dense and hybrid tie; reranking hurts.** Dense leads hybrid by 0.002 Recall@8 (under one
  question). The cross-encoder lowers recall and adds about 3.6 s per query on CPU.
- **Truncation was not the reranker's main problem.** Scoring each chunk by its best 512-token
  window, instead of its first 512 tokens, lowered recall further (0.648 to 0.603) at twice the
  latency ([ADR 0005](adr/0005-cross-encoder-reranking.md)). It was then removed (YAGNI);
  the result is kept in the ADR and `evals/history/`.
- **Per-company search fixes missing companies.** With one global search, a comparison could get
  8 chunks from one company (X-01 and X-04 got no Apple chunk under hybrid + rerank). Searching
  each company separately raised companies covered (at least one relevant chunk) from 7/12 to
  9/12 with dense and from 6/12 to 9/12 with rerank; plain hybrid lost one (8/12 to 7/12).
- **A rerank-score threshold can't replace the model's "not found" decision.** Traps score as
  high as answerable questions. The model's own decision rejected all 8 traps.
- **Long context is competitive but costly.** On the subset it answered 8/10 against 6/10 for
  RAG, at about 10× the cost per query (an upper bound, see above), and with more citations that fail verification. Its
  prompt now caches the filing between questions (a second question on Apple's filing read
  60,817 of 60,842 input tokens from the cache; before, 0).
- **The numbers are noisy.** These are single runs on 31 answerable questions: one question is
  about 3 points.

Reproduce (needs Qdrant, the indexed corpus and `OPENAI_API_KEY`; about $0.12 with the
long-context subset, about $0.03 without, at the prices in `.env`):
```bash
python evals/build_golden.py      # labels -> golden JSONL, checked against the PDFs
python evals/leak_check.py        # questions that copy their gold quote's wording
python evals/run_ablation.py      # retrieval for all modes, answers, judge, long-context subset
python evals/run_ablation.py --skip-answers   # retrieval metrics only, no LLM calls
```
