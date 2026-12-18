# Architecture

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
  [ADR 0002](adr/0002-section-aware-chunking.md).
- **Two indexes, same chunk IDs.** Embeddings (`text-embedding-3-small`, 100 texts per request)
  go to Qdrant with payload indexes for metadata filters
  ([ADR 0003](adr/0003-vector-database.md)). A BM25 keyword index over the same chunks is
  persisted to `data/index/bm25.json`.
- **Hybrid retrieval.** Each question runs dense search (Qdrant, top 50) and BM25 (top 50)
  with the same metadata filters. Reciprocal Rank Fusion (k=60) merges the two by rank, since
  their scores are on unrelated scales ([ADR 0004](adr/0004-rrf-fusion.md)). The fused
  top 50 are then rescored by a local cross-encoder (`BAAI/bge-reranker-base`, CPU), and the
  top 8 go to the model ([ADR 0005](adr/0005-cross-encoder-reranking.md)).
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

## API and UI
Start them as in [setup.md](setup.md). OpenAPI docs: http://localhost:8000/docs.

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

## Architecture decision records
- [0001: Ports and adapters](adr/0001-ports-and-adapters.md)
- [0002: Section-aware chunking](adr/0002-section-aware-chunking.md)
- [0003: Qdrant as the vector database](adr/0003-vector-database.md)
- [0004: Reciprocal Rank Fusion for hybrid retrieval](adr/0004-rrf-fusion.md)
- [0005: Local cross-encoder reranking](adr/0005-cross-encoder-reranking.md)
