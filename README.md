# AI Due Diligence Co-Pilot

An AI co-pilot that answers due-diligence questions over a corpus of SEC filings (several years of
10-Ks for a few companies). It produces a company snapshot, categorized risk flags, cited Q&A, and
a one-page diligence memo. Every quote the model returns is checked against the cited chunk
before it is shown.

> Status: Phase 1 done (scaffold, ingestion, LLM adapter, ports and composition root, test fakes,
> citation verifier). Phase 2 (ingestion pipeline) is next.

## Design decisions
- **RAG is the main path.** Filings are split into section-aware chunks (by 10-K Item), retrieved
  with dense + BM25 search fused by Reciprocal Rank Fusion, then reranked by a cross-encoder.
  The model answers only from the reranked chunks and cites them by `chunk_id`.
- **Long context is the baseline.** Sending a whole page-tagged filing to the model, with no
  retrieval, is kept as an evaluation baseline for the ablation study, not as the main path.
  `MAX_DOC_TOKENS` caps its size.
- **Ports and adapters.** Business logic depends on interfaces in `core/ports.py` (`LLMClient`,
  `Embedder`, `VectorStore`, `KeywordIndex`, `Reranker`). Vendor code lives in `adapters/`, and
  only `core/container.py` builds vendor clients. Errors are typed (`core/errors.py`) so callers
  never handle OpenAI or PyMuPDF exceptions directly.
- **Verified citations.** `core/verify.py` checks each quote against the chunk it cites: the
  chunk must exist, the cited page must be inside the chunk, and the quote must match the chunk
  text exactly or, after normalizing whitespace and case, with a `difflib` similarity of at least
  0.90 against the best-aligned passage. A risk flag is marked verified only if all of its
  citations pass.
- **Fakes over mocks.** `tests/fakes.py` has an in-memory fake for every port, so unit tests never
  touch the network.
- **Prompt caching.** The system prompt goes first and stays identical across calls; retrieved
  context follows in `<context>` tags.
- **Token estimate.** Ingestion estimates tokens at ~4 characters per token to reject oversized
  documents early. Exact counts come from the API usage and are logged per call.
- **Retries.** `tenacity` retries only rate limits (429), server errors (5xx), and timeouts, with
  exponential backoff and jitter. The SDK's own retries are turned off so they don't stack.
- **Cost logging.** Prices are not hardcoded. Set `INPUT_COST_PER_MTOK`, `OUTPUT_COST_PER_MTOK`
  (and optionally `CACHED_INPUT_COST_PER_MTOK`) to get a cost estimate; otherwise cost is logged
  as null.

## Architecture decision records
- [0001: Ports and adapters](docs/adr/0001-ports-and-adapters.md)

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then set OPENAI_API_KEY
```

Put filings in `data/corpus/` (gitignored), named `TICKER_YEAR_FORM.pdf`, e.g. `AAPL_2026_10K.pdf`.

## Development
```bash
pytest -q
ruff check . && mypy core adapters tests
```
