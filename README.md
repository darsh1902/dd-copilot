# AI Due Diligence Co-Pilot

An AI co-pilot that answers due-diligence questions over a corpus of SEC filings (several years of
10-Ks for a few companies). It produces a company snapshot, categorized risk flags, cited Q&A, and
a one-page diligence memo. Every quote the model returns is checked against the cited chunk
before it is shown.

> Status: Phase 4 done: a hand-labeled golden set and an ablation study (see
> [Evaluation](#evaluation)). Phase 5 (API, UI, Docker, CI) is next.

## Design decisions
- **RAG is the main path.** Filings are split into section-aware chunks (by 10-K Item) and
  retrieved by dense search (the default, chosen by the ablation), or by dense + BM25 search fused
  by Reciprocal Rank Fusion and optionally reranked by a cross-encoder. The model answers only
  from the retrieved chunks and cites them by `chunk_id`.
- **Long context is the baseline.** Sending a whole filing to the model, with no retrieval, is
  kept as an evaluation baseline for the ablation study, not as the main path. Each page becomes
  one context entry, so it uses the same prompt and citation verifier as RAG
  (`core/pipelines/long_context_pipeline.py`). `MAX_DOC_TOKENS` caps its size.
- **Section-aware chunking.** Each filing is split on its 10-K Item headings (1, 1A, 7, 7A, 8,
  ...), skipping the table of contents and running page headers. Each Item is then cut into
  ~800-token windows (tiktoken) with ~15% overlap that never cross an Item boundary. Chunk text
  is the extracted page text, unchanged, so quotes can be verified against it. Every chunk
  carries `ticker, company, form, fiscal_year, item, page_start, page_end`. See
  [ADR 0002](docs/adr/0002-section-aware-chunking.md).
- **Two indexes, same chunk IDs.** Embeddings (`text-embedding-3-small`, 100 texts per request)
  go to Qdrant with payload indexes for metadata filters
  ([ADR 0003](docs/adr/0003-vector-database.md)). A BM25 keyword index over the same chunks is
  persisted to `data/index/bm25.json`.
- **Hybrid retrieval.** Each question runs dense search (Qdrant, top 50) and BM25 (top 50)
  with the same metadata filters. Reciprocal Rank Fusion (k=60) merges the two by rank, since
  their scores are on unrelated scales ([ADR 0004](docs/adr/0004-rrf-fusion.md)). The fused
  top 50 are then rescored by a local cross-encoder (`BAAI/bge-reranker-base`, CPU), and the
  top 8 go to the model ([ADR 0005](docs/adr/0005-cross-encoder-reranking.md)).
  `RETRIEVAL_MODE` selects `dense` (default), `hybrid` or `hybrid_rerank`. `dense` is the
  default because it had the highest Recall@8 in the ablation, tied with `hybrid` within noise;
  `hybrid` and `hybrid_rerank` remain for evaluation (see the ADR 0005 update). The reranker is
  an optional extra (`.[rerank]`).
- **Filters from the question.** Rules recognise a ticker ("AAPL"), a company name ("Apple",
  "Nike's") or a fiscal year ("2026", "FY26") that matches an indexed filing, and apply it as a
  metadata filter. Explicit `--ticker`/`--year` flags override the rules.
- **Per-company retrieval for comparisons.** A question that names two or more companies, or
  asks about several without naming them ("compare", "all three", "which company"), is searched
  once per company and the results are merged by rank (each company's best chunk first). Each
  company gets an equal share of the 8 chunks and of the rerank candidates. With one global
  search, the company whose filing matched the wording best could take all 8 slots.
- **Answering.** The model answers only from the retrieved chunks, as structured output with a
  `chunk_id`, page and exact quote per citation. Each citation is then verified, and the
  answer gets a status: `verified` (every citation matches), `partially_verified`,
  `unverified` (shown with a warning, never as fact), or `not_found`. "Not found" always reads
  "Not found in the filings." with no citations. If retrieval returns nothing, the model is
  not called.
- **Agents with targeted retrieval.** The snapshot agent reads the cover page and Items 1, 1A
  and 7. The risk agent runs one sub-query per risk category over Items 1A, 3 and 7A. Both
  verify their citations, and a risk flag is `verified` only if all its quotes are. The memo
  agent writes from the verified findings only and lists unverified risks as open questions.
  Prompts are versioned files in `prompts/` (`answer_v1.md`, `snapshot_v1.md`, `risks_v1.md`,
  `memo_v1.md`).
- **Prompt-injection defense.** Filing text is untrusted. It reaches the model only inside
  `<context>`, one `<chunk>` element per excerpt, and every prompt says to treat that block as
  data, not instructions. Text in a chunk that would open or close a `<context>` or `<chunk>`
  tag is escaped, so an excerpt cannot break out of the block. Nothing else is changed, so
  quotes still verify.
- **Tracing.** Every request opens a trace. Each stage (filters, embed_query, dense_search,
  keyword_search, fuse, rerank, merge, generate, verify) logs one `trace` event with its latency,
  counts, and the tokens and cost spent in it. The OpenAI adapters add their usage to the
  current trace through a context variable, so the ports keep their vendor-neutral signatures.
  Langfuse export is not wired in yet.
- **Idempotent ingestion.** `chunk_id = sha256(ticker|year|item|text)`. Re-ingesting embeds only
  chunks the vector store does not already hold, so an unchanged filing costs nothing and an
  interrupted run resumes. Chunks the chunker no longer produces are deleted from both indexes.
- **Ports and adapters.** Business logic depends on interfaces in `core/ports.py` (`LLMClient`,
  `Embedder`, `VectorStore`, `KeywordIndex`, `Reranker`). Vendor code lives in `adapters/`, and
  only `core/container.py` builds vendor clients. Errors are typed (`core/errors.py`) so callers
  never handle OpenAI or PyMuPDF exceptions directly.
- **Verified citations.** `core/verify.py` checks each quote against the chunk it cites: the
  chunk must exist, the cited page must be inside the chunk, and the quote must match the chunk
  text exactly or, after normalizing whitespace and case, with a `difflib` similarity of at least
  0.90 against the best-aligned passage. Quotes under 6 words are rejected as `too_short`,
  because short fragments match too many chunks to count as evidence. A risk flag is marked
  verified only if all of its citations pass.
- **Fakes over mocks.** `tests/fakes.py` has an in-memory fake for every port, so unit tests never
  touch the network.
- **Prompt caching.** Each agent's system prompt goes in `instructions` and is identical on
  every call. Retrieved context and the question follow in the user message. The long-context
  baseline sends the filing as its own content block ending in an explicit
  `prompt_cache_breakpoint`. Without that mark, a second question about the same filing got no
  cache hits; with it, the filing (about 61k tokens) is read from the cache.
- **Token counting.** tiktoken counts tokens for chunk sizes, embedding cost and the
  long-context budget. It maps embedding models exactly. `gpt-6-luna` is not in tiktoken's
  table, so its counts use `o200k_base` and are close estimates. Exact counts come from the API
  usage and are logged per call.
- **Retries.** `tenacity` retries only rate limits (429), server errors (5xx), and timeouts, with
  exponential backoff and jitter. The SDK's own retries are turned off so they don't stack.
- **Cost logging.** Prices are not hardcoded. Set `INPUT_COST_PER_MTOK`, `OUTPUT_COST_PER_MTOK`
  (and optionally `CACHED_INPUT_COST_PER_MTOK`) for LLM calls and `EMBEDDING_COST_PER_MTOK` for
  embeddings to get cost estimates. Otherwise cost is logged as null. Without
  `CACHED_INPUT_COST_PER_MTOK`, cached input tokens are priced at the full input price, so cost
  figures are upper bounds.

## Architecture decision records
- [0001: Ports and adapters](docs/adr/0001-ports-and-adapters.md)
- [0002: Section-aware chunking](docs/adr/0002-section-aware-chunking.md)
- [0003: Qdrant as the vector database](docs/adr/0003-vector-database.md)
- [0004: Reciprocal Rank Fusion for hybrid retrieval](docs/adr/0004-rrf-fusion.md)
- [0005: Local cross-encoder reranking](docs/adr/0005-cross-encoder-reranking.md)

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then set OPENAI_API_KEY
```
The default (`dense`) and `hybrid` modes need nothing more. The cross-encoder (`hybrid_rerank`,
and the ablation, which compares all modes) needs the optional `rerank` extra, which installs
`sentence-transformers` and PyTorch: `pip install -e ".[dev,rerank]"`. Without it, asking for
`hybrid_rerank` fails with an error naming that command. On macOS the default torch wheel is
CPU/MPS only. On Linux, install the CPU-only wheel first to avoid several GB of CUDA libraries:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Put filings in `data/corpus/` (gitignored), named `TICKER_YEAR_FORM.pdf`, e.g. `AAPL_2026_10K.pdf`.
Ticker, fiscal year and form come from the filename; the company name comes from the cover page.

## Ingestion
```bash
docker compose up -d qdrant                 # vector DB on :6333, data kept in a Docker volume
python scripts/ingest_corpus.py --dry-run   # parse and chunk only: chunk counts per Item, no API calls
python scripts/ingest_corpus.py             # embed and index everything in data/corpus/
python scripts/ingest_corpus.py data/corpus/AAPL_2026_10K.pdf   # or specific files
```
Re-running is safe: unchanged chunks are not re-embedded. Inspect the vectors at
http://localhost:6333/dashboard.

## Asking questions
Needs Qdrant running, the corpus ingested, and `OPENAI_API_KEY` in `.env`. For cost estimates
set `INPUT_COST_PER_MTOK` and `OUTPUT_COST_PER_MTOK` (and optionally
`CACHED_INPUT_COST_PER_MTOK`) from OpenAI's pricing page. Otherwise tokens are shown and cost
is reported as unknown.

```bash
python scripts/ask.py "What does Apple say about its dependence on outsourcing partners?"
python scripts/ask.py "What were total net sales?" --ticker NKE --year 2026
python scripts/ask.py "..." --ticker MSFT --item 1A     # restrict to an Item (repeatable)
python scripts/ask.py "..." --mode hybrid      # dense | hybrid | hybrid_rerank (needs .[rerank])
python scripts/ask.py "..." --show-chunks -v            # chunk text, plus trace events on stderr
python scripts/ask.py "..." --json                      # the full result as JSON

python scripts/analyze.py AAPL 2026                     # snapshot, risk flags and memo
python scripts/analyze.py NKE 2026 --only risks
python scripts/analyze.py MSFT 2026 --memo-out memo.md
```
`ask.py` prints the answer with its verification status, each citation with ✓/✗ and the
verifier's outcome, the chunks the model saw (with their rank before reranking), stage
latencies, tokens and estimated cost. The first rerank in a process downloads the reranker
model (about 1.1 GB, once) and loads it (about 1 s).

## Evaluation
Full results: [evals/results.md](evals/results.md). How the golden set is built and checked:
[evals/README.md](evals/README.md).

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
  latency ([ADR 0005](docs/adr/0005-cross-encoder-reranking.md)). It was then removed (YAGNI);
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

## Development
```bash
pytest -q
ruff check . && mypy core adapters evals tests scripts
```
