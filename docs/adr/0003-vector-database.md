# ADR 0003: Qdrant as the vector database

- Status: Accepted
- Date: 2026-12-17

## Context

Dense retrieval needs a store for about 400 chunk embeddings per filing year across a few
companies (1,536 dimensions for `text-embedding-3-small`). It must:

- filter by metadata at query time (`ticker`, `fiscal_year`, `form`, `item`), because questions
  are usually about one company and year, and agents target specific Items;
- upsert by a stable ID, so re-ingestion is idempotent;
- list and delete a filing's chunks, so the ingest pipeline can skip chunks it has already
  embedded and remove stale ones;
- persist across restarts and run locally with `docker compose`;
- be testable without a server, under the "fakes over mocks" rule.

## Decision

Use **Qdrant**, run as the `qdrant` service in `docker-compose.yml` (image pinned to `v1.20.4`,
matching `qdrant-client` 1.20.x), with a named volume for storage. Access goes only through
`adapters/qdrant_store.py`, which implements the `VectorStore` port.

- **Point IDs**: Qdrant accepts only UUIDs or unsigned integers, so the point ID is a UUID made
  from the first 128 bits of the sha256 `chunk_id`. The full chunk, including `chunk_id`, is the
  payload, so search results rebuild `Chunk` objects without a second lookup.
- **Collection**: created on first upsert, sized from the first vector, with cosine distance and
  payload indexes on `ticker`, `form`, `item` (keyword) and `fiscal_year` (integer). If the stored
  dimension differs from new vectors (for example, after `EMBEDDING_MODEL` changes), upsert fails
  with an error that says so.
- **Port additions**: `VectorStore` gained `ids(filters)` and `delete(chunk_ids)`. The ingest
  pipeline uses them to embed only chunks the store does not already hold and to delete chunks
  the chunker no longer produces. The in-memory fake implements both.
- **Errors**: Qdrant's `ApiException` (HTTP errors and connection failures) is wrapped in
  `IngestionError` on writes and `RetrievalError` on reads.
- **Tests**: adapter tests use `QdrantClient(":memory:")`, the client's in-process local mode. It
  runs the adapter's real calls with no server and no network. Pipeline tests use
  `InMemoryVectorStore`.

## Alternatives considered

- **pgvector (Postgres).** A strong choice when the app already has Postgres: one database, SQL
  filters, transactions with the rest of the data. This project has no relational data, so it
  would add a database to run and a schema to migrate just for vectors, and it has no in-process
  mode for tests. It stays the documented alternative. Moving to it would mean a
  `PgVectorStore` adapter and a container change.
- **FAISS or numpy in-process.** Fast at this size, but persistence, metadata filtering and
  upsert or delete by ID would all be custom code.
- **Chroma.** Easy to embed, but its metadata filtering and operational story are weaker, and
  Qdrant's local mode already gives a server-free option for tests.
- **Managed services (Pinecone and others).** Add an account, network dependency and cost for a
  portfolio-scale corpus. The port keeps this open if needed.

## Consequences

- Running the app needs `docker compose up -d qdrant`. Data persists in the `qdrant_data`
  volume until `docker compose down -v`.
- The web dashboard at `http://localhost:6333/dashboard` helps debug ingestion.
- Qdrant's local mode ignores payload indexes (it logs a warning). Index behaviour is only
  exercised against the real server.
- Upgrading Qdrant means bumping the image tag and the `qdrant-client` pin together.
- The BM25 keyword index (`adapters/bm25_index.py`) is kept separately, on disk. The ingest
  pipeline keeps both indexes holding the same chunk IDs. That is not an ADR-level decision under
  the project plan.
