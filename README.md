# AI Due Diligence Co-Pilot

Answers due-diligence questions about any SEC 10-K filing, with every quote checked against the
filing before it is shown.

**Live demo: <https://dd-copilot-a312.onrender.com/>**. The first load can take about a minute:
the free host wakes up and indexes the sample filings (Apple, Microsoft, Nike). No filing at hand?
Click **Try this file: Apple 10-K**, then **Analyze**.

> **Demo GIF: placeholder.** Record `docs/demo.gif` (upload a 10-K, Analyze, open a ✓
> citation, ask a question), then replace this note with `![Demo](docs/demo.gif)`.

## What it does
Works on any 10-K you upload: company, year and form are read from its cover page.
- **Company snapshot**: name, sector, revenue, key customers and competitors.
- **Risk flags**: grouped by category and rated by severity, each backed by exact quotes.
- **Cited Q&A**: answers with citations, or "Not found in the filings" instead of a guess.
- **Diligence memo**: a one-page summary with key risks, open questions and a recommendation.

## How it works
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

1. **Ingest and chunk**: read the PDF page by page, split it at its 10-K Item headings, then
   into ~800-token pieces that never cross an Item.
2. **Embed and index**: store each chunk's embedding in Qdrant and its words in a BM25 index.
3. **Retrieve**: find the 8 chunks most relevant to the question, filtered by company and year.
4. **Generate**: the model answers only from those chunks and cites each one it uses.
5. **Verify citations**: every quote is checked against the chunk it cites; failures are
   flagged, never shown as fact.

Details: [docs/architecture.md](docs/architecture.md).

## Tech stack
| Technology | Used for |
|---|---|
| GPT-6 Luna (OpenAI Responses API) | Answers, snapshot, risk flags, memo; structured outputs |
| text-embedding-3-small | Chunk and question embeddings |
| Qdrant | Vector search with metadata filters (server locally, embedded when hosted) |
| BM25 (`rank-bm25`) | Keyword search for hybrid retrieval |
| BAAI/bge-reranker-base | Optional cross-encoder reranking, compared in the evaluation |
| PyMuPDF, tiktoken, SQLite | PDF text extraction; token counting; cache of model results |
| FastAPI, slowapi | Backend API; rate limiting |
| Streamlit | Web UI |
| pydantic, structlog, tenacity | Schemas and settings; structured logs; retries |
| Docker, docker-compose | Local stack (API, UI, Qdrant) and the hosted image |
| GitHub Actions, pytest, ruff, mypy | CI on every push: tests, linting, type checks |
| Render | Free hosting, redeployed on every push to `main` |

## Engineering highlights
- **Ports and adapters**: business logic depends on small interfaces, not on vendor SDKs, so
  OpenAI or Qdrant can be swapped, and tests replace them with fakes.
- **Section-aware chunking**: chunks follow the 10-K's own Items (Business, Risk Factors, ...),
  so a retrieved passage keeps its context and its metadata says where it came from.
- **Hybrid retrieval with RRF**: Reciprocal Rank Fusion merges dense (meaning) and BM25 (exact
  words) results by rank, since their scores aren't comparable.
- **Reranker ablation**: a cross-encoder reranker lowered Recall@8 and added ~3.6 s per query,
  and dense tied hybrid, so plain dense search became the default.
- **Citation verification**: each quote must match its chunk exactly, or fuzzily (≥ 0.90
  similarity, numbers exact), or, for table rows, by the same numbers in order.
- **Idempotent ingestion**: chunk IDs are content hashes, so re-ingesting a filing creates no
  duplicates and only embeds what changed.
- **Rate limiting**: per-session and per-IP limits on the expensive endpoints keep one visitor
  from using up the API budget.
- **Per-request token budgets**: each request has a token cap, checked before every model call,
  so a runaway request is refused instead of billed.
- **Result caching**: answers are cached by question, filters, retrieved chunks and prompt
  version, so repeats are free and never stale.
- **Prompt-injection defense**: filing text goes inside `<context>` tags, escaped, and the
  model is told to treat it as data, not instructions.
- **Typed errors**: callers handle a few clear error types, each mapped to an HTTP status,
  instead of vendor exceptions.
- **Tests with fakes, plus CI**: in-memory fakes for every external service keep tests fast and
  offline; GitHub Actions runs ruff, mypy and pytest on every push.

## Evaluation
39 hand-labeled questions over the FY2026 10-Ks of Apple, Microsoft and Nike: 31 answerable,
plus 8 traps whose answer is not in the filings. Default mode (dense retrieval), single run:

| Accuracy | Traps rejected | Citations verified | p50 / p95 latency | Cost per query |
|---|---|---|---|---|
| 31/39 (79%) | 8/8 | 57/61 (93%) | 2.1 s / 3.4 s | $0.0008 (upper bound) |

- **Dense and hybrid tie; reranking hurts**: Recall@8 0.736 (dense), 0.734 (hybrid), 0.648
  (hybrid + rerank).
- **Long context is competitive but costly**: sending the whole filing scored 8/10 against 6/10
  for retrieval on a 10-question subset, at about 10× the cost per query.
- **"Not found" must stay the model's call**: traps get rerank scores as high as answerable
  questions, so no score cutoff can reject them; the model rejected all 8.

Method, full tables and findings: [docs/evaluation.md](docs/evaluation.md).

## Run locally
Needs Docker Desktop. The only setting you need is your OpenAI key, as one line in `.env`:
`OPENAI_API_KEY=sk-...`. Then, on macOS or Linux:
```bash
make start     # build and start; opens http://localhost:8501 (creates .env on first run)
make ingest    # optional: index the sample filings in corpus/
make stop      # stop; the index is kept
```
On Windows, or without make: copy `.env.example` to `.env`, then run `docker compose up --build`.
More options: [docs/setup.md](docs/setup.md).

## Limitations
- Uploads are shared by all visitors, and the free host forgets them on restart.
- The hosted app re-embeds the sample filings each time it wakes up (about 271k tokens).
- Some table citations still fail verification; they are flagged, never shown as fact.
- The LLM judge in the evaluation is the same model that writes the answers.
- No authentication: the API isn't meant to be exposed publicly as it is.

Full list: [docs/limitations.md](docs/limitations.md).

## Further reading
- [Architecture and design decisions](docs/architecture.md)
- [Evaluation method and results](docs/evaluation.md), [full ablation report](evals/results.md),
  [how the golden set is built](evals/README.md)
- [Setup, CLI and hosting](docs/setup.md)
- [Limitations and future work](docs/limitations.md)
- Architecture decision records: [0001 Ports and adapters](docs/adr/0001-ports-and-adapters.md),
  [0002 Section-aware chunking](docs/adr/0002-section-aware-chunking.md),
  [0003 Qdrant](docs/adr/0003-vector-database.md),
  [0004 RRF fusion](docs/adr/0004-rrf-fusion.md),
  [0005 Cross-encoder reranking](docs/adr/0005-cross-encoder-reranking.md)
