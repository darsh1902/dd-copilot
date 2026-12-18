# AI Due Diligence Co-Pilot

An AI co-pilot that answers due-diligence questions over a corpus of SEC filings (several years of
10-Ks for a few companies). It produces a company snapshot, categorized risk flags, cited Q&A, and
a one-page diligence memo. Every quote the model returns is checked against the cited chunk
before it is shown.

> Status: Phase 2 done (section-aware chunking, Qdrant and BM25 indexes, idempotent ingestion
> pipeline). Phase 3 (hybrid retrieval, reranking and answering) is next.

## Design decisions
- **RAG is the main path.** Filings are split into section-aware chunks (by 10-K Item), retrieved
  with dense + BM25 search fused by Reciprocal Rank Fusion, then reranked by a cross-encoder.
  The model answers only from the reranked chunks and cites them by `chunk_id`.
- **Long context is the baseline.** Sending a whole page-tagged filing to the model, with no
  retrieval, is kept as an evaluation baseline for the ablation study, not as the main path.
  `MAX_DOC_TOKENS` caps its size.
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
- **Prompt caching.** The system prompt goes first and stays identical across calls; retrieved
  context follows in `<context>` tags.
- **Token counting.** tiktoken counts tokens for chunk sizes, embedding cost and the
  long-context budget. It maps embedding models exactly. `gpt-6-luna` is not in tiktoken's
  table, so its counts use `o200k_base` and are close estimates. Exact counts come from the API
  usage and are logged per call.
- **Retries.** `tenacity` retries only rate limits (429), server errors (5xx), and timeouts, with
  exponential backoff and jitter. The SDK's own retries are turned off so they don't stack.
- **Cost logging.** Prices are not hardcoded. Set `INPUT_COST_PER_MTOK`, `OUTPUT_COST_PER_MTOK`
  (and optionally `CACHED_INPUT_COST_PER_MTOK`) for LLM calls and `EMBEDDING_COST_PER_MTOK` for
  embeddings to get cost estimates. Otherwise cost is logged as null.

## Architecture decision records
- [0001: Ports and adapters](docs/adr/0001-ports-and-adapters.md)
- [0002: Section-aware chunking](docs/adr/0002-section-aware-chunking.md)
- [0003: Qdrant as the vector database](docs/adr/0003-vector-database.md)

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then set OPENAI_API_KEY
```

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

## Development
```bash
pytest -q
ruff check . && mypy core adapters tests scripts
```
