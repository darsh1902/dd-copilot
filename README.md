# AI Due Diligence Co-Pilot

An AI co-pilot that answers due-diligence questions over SEC 10-K filings. It produces a company
snapshot, categorized risk flags, cited Q&A, and a one-page diligence memo. Every quote the
model returns is checked against the filing text it cites before it is shown; claims whose
quotes don't check out are flagged, never presented as fact. Any company's 10-K works: find it
on SEC EDGAR, save it as a PDF and upload it.

> Status: all five phases done: retrieval and verified answering, a hand-labeled evaluation
> (see [Evaluation](#evaluation)), and an API, UI, Docker setup and CI.

> **Hosted demo:** the app runs on Render's free tier, which sleeps after 15 minutes without
> visitors. **The first load may take about a minute** while it wakes up and indexes the sample
> filings; after that it responds normally.

> **Demo GIF: placeholder.** Record `docs/demo.gif` (upload a 10-K, Analyze, open a ✓
> citation, ask a question), then replace this note with `![Demo](docs/demo.gif)`.

## Quickstart

**Docker** (API, UI and Qdrant). Open Docker Desktop, then:
```bash
make start     # build, start, wait until healthy, open http://localhost:8501
make stop      # stop; filings and the index are kept
```
The first `make start` creates `.env` from `.env.example` and asks you to put your OpenAI key in
it. `make` lists the other commands: `restart`, `status`, `logs`, and `ingest` (index the PDFs in
`corpus/`; uploads in the app don't need it). Without make, the same steps are:
```bash
cp .env.example .env    # set OPENAI_API_KEY
docker compose up --build                                       # UI on http://localhost:8501
docker compose run --rm api python scripts/ingest_corpus.py     # optional: index corpus/*.pdf
```
The API waits for Qdrant to be healthy, and the UI for the API. Secrets are read from `.env` at
runtime and never copied into the image; the UI container gets none. Qdrant's data lives in the
`qdrant_data` volume, and `./data` (corpus, BM25 index, caches) is mounted into the API. If ports
8501 or 8000 are taken: `UI_PORT=8502 API_PORT=8001 docker compose up --build`.

**Local** (Python 3.11+):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                 # set OPENAI_API_KEY
docker compose up -d qdrant          # vector DB on :6333
uvicorn api.main:app --reload        # API on http://localhost:8000, docs at /docs
streamlit run ui/app.py              # UI on http://localhost:8501 (another terminal)
```

**Free hosting** (Render, Docker): `render.yaml` describes one free web service. Render builds
it from the root `Dockerfile` and redeploys it on every push to `main`. The image's default
command (`scripts/start_app.sh`) runs the API and the UI in one container, with Streamlit on
Render's `$PORT`. Qdrant runs embedded in the API process (`QDRANT_PATH`, qdrant-client's local
mode), so no database service is needed. On startup the API indexes the sample filings in
`corpus/` when the index is empty (`AUTO_INGEST`); meanwhile the app says it is indexing. The
only secret is `OPENAI_API_KEY`, set in Render's dashboard. The free plan has 512 MB of RAM; the
container used about 170–290 MB idle in local tests. It sleeps after 15 minutes without visitors,
and its disk is wiped on every restart and wake, so each start embeds the samples again: 399
chunks, about 271k embedding tokens. Setting `QDRANT_URL` (and `QDRANT_API_KEY`) to a Qdrant
server keeps the vectors across restarts instead.

## Try any company
1. In the sidebar, **Find a 10-K** opens SEC EDGAR's full-text search
   (https://www.sec.gov/search-filings) in a new tab. Find the company's latest 10-K and save
   it as a PDF (the browser's Print > Save as PDF works on the HTML filing).
2. Under **Upload your own PDF**, upload it as it is: the ticker, fiscal year and form are read
   from the filing's cover page. PDF only, up to 30 MB and 500 pages; Streamlit's upload limit
   matches the API's (`.streamlit/config.toml`).
3. The filing is parsed, chunked, embedded and indexed, then selected. Click **Analyze**, or ask
   questions in the Ask tab.

## Architecture
```mermaid
flowchart LR
    user([Analyst]) --> ui["Streamlit UI<br/>ui/app.py"]
    ui -- "HTTP + X-Session-ID" --> api["FastAPI<br/>validation, rate limits,<br/>token budget"]
    api --> ingest["Ingest pipeline<br/>parse, chunk, embed, upsert"]
    api --> answer["Answer pipeline<br/>filters, retrieve,<br/>generate, verify"]
    api --> agents["Agents<br/>snapshot, risk flags, memo"]
    answer --> retriever["Retriever<br/>dense, BM25, RRF, rerank"]
    agents --> retriever
    answer --> verify["Citation verifier"]
    agents --> verify
    subgraph ports["Ports in core/ports.py, adapters in adapters/"]
        llm["LLMClient: OpenAI Responses API"]
        emb["Embedder: OpenAI embeddings"]
        vs["VectorStore: Qdrant"]
        kw["KeywordIndex: BM25 file"]
        rr["Reranker: cross-encoder (optional)"]
        cache["ResultCache: SQLite"]
    end
    ingest --> emb
    ingest --> vs
    ingest --> kw
    retriever --> emb
    retriever --> vs
    retriever --> kw
    retriever --> rr
    answer --> llm
    agents --> llm
    answer --> cache
    agents --> cache
```
`core/` holds the business logic and depends only on the ports; `core/container.py` (the
composition root) is the only place that builds vendor clients. The API and UI hold no business
logic: the UI calls only the API.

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
  Prompts are versioned files in `prompts/` (`answer_v1.md`, `snapshot_v2.md`, `risks_v1.md`,
  `memo_v1.md`). `PROMPT_VERSION` sets the default and `PROMPT_VERSIONS` pins single prompts;
  `snapshot_v2` returns "Not named in the filing" when a filing names no specific customers or
  competitors, instead of a generic description.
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
  `Embedder`, `VectorStore`, `KeywordIndex`, `Reranker`, `ResultCache`). Vendor code lives in `adapters/`, and
  only `core/container.py` builds vendor clients. Errors are typed (`core/errors.py`) so callers
  never handle OpenAI or PyMuPDF exceptions directly.
- **Verified citations.** `core/verify.py` checks each quote against the chunk it cites: the
  chunk must exist, the cited page must be inside the chunk, and the quote must match the chunk
  text exactly or, after normalizing whitespace and case, with a `difflib` similarity of at least
  0.90 against the best-aligned passage. Numbers must be exact: a fuzzy match whose quote has
  a number the chunk lacks fails as `number_mismatch`. For table rows, which PDF extraction
  scatters one cell per line, a quote with numbers also passes as `numeric` when all its numbers
  appear in the chunk in the same order and close together (ignoring `$`, `%`, thousands
  separators and line breaks), and at least 80% of its words appear in the chunk. Quotes under
  6 words are rejected as `too_short`, because short fragments match too many chunks to count
  as evidence, unless they pass the `numeric` match (a labeled figure such as
  "Total net sales 478,834"). A risk flag is marked verified only if all of its citations pass.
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

## Setup details
The default (`dense`) and `hybrid` modes need only `pip install -e ".[dev]"`. The cross-encoder (`hybrid_rerank`,
and the ablation, which compares all modes) needs the optional `rerank` extra, which installs
`sentence-transformers` and PyTorch: `pip install -e ".[dev,rerank]"`. Without it, asking for
`hybrid_rerank` fails with an error naming that command. On macOS the default torch wheel is
CPU/MPS only. On Linux, install the CPU-only wheel first to avoid several GB of CUDA libraries:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. The Docker image has no
`rerank` extra.

`corpus/` holds three sample filings (public SEC 10-Ks: Apple, Microsoft, Nike), committed so
the hosted app can index them on startup. Add your own PDFs there, under any name. The ticker, fiscal year, form
and company name are read from the cover page (the fiscal year is the year the fiscal year ends
in). If the cover page does not state one of them, a `TICKER_YEAR_FORM.pdf` name such as
`AAPL_2026_10K.pdf` supplies it.

## Ingestion
```bash
docker compose up -d qdrant                 # vector DB on :6333, data kept in a Docker volume
python scripts/ingest_corpus.py --dry-run   # parse and chunk only: chunk counts per Item, no API calls
python scripts/ingest_corpus.py             # embed and index everything in corpus/
python scripts/ingest_corpus.py corpus/AAPL_2026_10K.pdf        # or specific files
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

## API and UI
Start them as in the [Quickstart](#quickstart). OpenAPI docs: http://localhost:8000/docs.

| Endpoint | What it does |
|---|---|
| `GET /health` | Status, model, retrieval mode, prompt versions, number of indexed filings |
| `GET /filings` | The indexed filings (ticker, company, form, fiscal year) |
| `POST /ask` | `{"question": ..., "ticker"?, "fiscal_year"?, "items"?}`: answer, citations with verification results, retrieved chunks, retrieval debug rows, usage |
| `POST /analyze/{ticker}/{year}` | Company snapshot, risk flags (high severity first) and memo, with verified citations |
| `GET /memo/{ticker}/{year}` | The memo only; served from the result cache after `/analyze` |
| `POST /ingest` | JSON `{"files"?: ["AAPL_2026_10K.pdf"]}`: ingest from `CORPUS_DIR` (all PDFs if omitted). Or multipart upload: `file`, with ticker, fiscal year and form read from its cover page (optional `ticker`, `fiscal_year`, `form` fields override them) |

- **Validation**: request bodies reject unknown fields; tickers, years, Items and file names are
  checked; questions are 3 to 1,000 characters. Unknown filings return 404.
- **Token budget**: each request may spend at most `REQUEST_TOKEN_BUDGET` LLM tokens (default
  60,000; a measured full analysis used about 31k). The check runs before each model call (estimated input plus what the request has
  already spent), so an over-budget call is never made; the response is 422 `budget_exceeded`.
- **Uploads**: PDF only (checked by content, not by the client's content type), at most
  `MAX_UPLOAD_MB` (30) and `MAX_UPLOAD_PAGES` (500): over the size limit is 413, not a PDF is
  415, too many pages is 422. An upload is indexed (not saved to the corpus folder) and
  replaces any indexed filing with the same ticker, year and form.
  `curl -F file=@AAPL_2026_10K.pdf http://localhost:8000/ingest`
- **Rate limits** (slowapi, in memory): per UI session, from the `X-Session-ID` header the UI
  sends (per client IP without one). Behind Docker every UI request comes from the UI
  container's IP, so the IP alone would make all visitors share one limit. `/ask` 30/min,
  `/analyze` and `/memo` 6/min combined, `/ingest` 2/min, plus a per-IP cap of 120/min on
  each, so a client cannot dodge the
  limits by sending a new session ID each time. Over a limit: 429 `rate_limited`.
- **Result cache**: model outputs are cached in SQLite (`data/cache/results.sqlite`), keyed by
  question (or agent task), filters, retrieved chunk IDs, prompt version and text hash,
  reasoning effort and model. Re-ingesting changed text or editing a prompt changes the key, so
  nothing stale is served. Citations are re-verified on every hit. Responses carry `cached`.
- **Errors** come back as `{"error": code, "detail": message}`: 404 for an unknown filing or
  ticker, 502 when the model call fails, 503 when OpenAI is not configured or Qdrant cannot be
  reached.

The UI calls only the API (`DD_API_URL`, default `http://localhost:8000`). Upload a filing or
pick an indexed one in the sidebar and click **Analyze** to fill the Snapshot, Risk Flags and Memo tabs. Ask questions
in the Ask tab, either about the selected filing or letting the app infer company and year.
Each citation shows ✓ or ✗ and expands to its source chunk. **Retrieval debug** shows each
chunk's rank and score at every stage (dense, BM25, RRF, and before and after rerank in
`hybrid_rerank` mode), stage latencies and the trace ID. The sidebar keeps a running cost for
the session.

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

## Limitations and future work
- **Uploads are shared.** Everything indexed is visible to every visitor,
  and an upload replaces an indexed filing with the same ticker, year and form. Uploads are not
  saved to `corpus/`, so `ingest_corpus.py` and the long-context baseline don't see them.
  On Render's free tier, whose disk is wiped on restart, uploads are gone after a restart or
  wake from sleep. Per-user workspaces and persistent storage would fix this.
- **The hosted app re-embeds the sample filings on every start** (about 271k embedding tokens),
  and the first visit after it sleeps takes about a minute. Embedded Qdrant keeps its data on
  the free tier's temporary disk. A Qdrant server (`QDRANT_URL`), or a paid Render plan with a
  persistent disk holding `QDRANT_PATH`, avoids the re-embedding.
- **Some table citations still fail verification.** Numeric matching accepts a table row whose
  numbers appear in order near each other, but a quote that mixes cells from different rows or
  reorders columns still fails (it is shown as unverified, never as fact).
- **Cross-company answers sometimes miss a company.** Per-company search covers 9 of 12
  company-question pairs in the evaluation; the rest lack a relevant chunk for one company.
- **The judge uses the same model** as the answers, so it may favor that model's phrasing. A
  different judge model, or human grading of a sample, would check it.
- **Guard rails, not measurements:** the upload limits (30 MB, 500 pages), the rate limits and
  the 6-per-minute analysis limit are reasonable defaults, not tuned on traffic. Only the token
  budget (60k) rests on a measurement (a full analysis used about 31k).
- **Cover-page metadata is read with simple rules**, tested on Apple, Microsoft and Nike
  layouts. A company with no listed stock has no ticker on its cover page; such an upload is
  rejected with a message asking to rename the file like `AAPL_2026_10K.pdf`.
- **Getting a filing takes a manual step**: find it on EDGAR and save it as a PDF. Ingesting
  EDGAR's HTML directly would remove the print-to-PDF step. The HTML text extractor and
  page-less citations (cited by Item) are already in `core/html_text.py` and tested, but no
  endpoint uses them now.
- **Rate limits live in process memory** and reset on restart. Several API replicas would need
  a shared store (slowapi supports Redis). There is no authentication: don't expose the API
  publicly as it is.
- **Dependencies are not locked.** The Docker image installed PyMuPDF 2.3 where the local venv
  had 2.2, and one MSFT chunk's text came out differently. A lock file (pip-tools or uv) would
  make ingestion reproducible.
- Not done yet: Langfuse tracing export, an LLM fallback for filter extraction, the demo GIF.

## Development
CI (`.github/workflows/ci.yml`) runs ruff, mypy and pytest on Python 3.11 and 3.12 on every push
and pull request. No API key is needed: the tests use fakes for OpenAI and Qdrant.
```bash
pytest -q
ruff check . && ruff format --check .
mypy core adapters api ui evals tests scripts
```
