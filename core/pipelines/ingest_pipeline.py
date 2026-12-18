"""Ingest pipeline: parse -> chunk -> embed -> upsert into the vector store and keyword index.

Depends only on the `Embedder`, `VectorStore` and `KeywordIndex` ports.

Idempotent: chunk IDs are content hashes, and only chunks the vector store does not already hold
are embedded. Re-ingesting an unchanged filing embeds nothing; an interrupted run resumes where it
stopped, because each batch is upserted as soon as it is embedded. Chunks of the filing that the
current chunker no longer produces (e.g. after a chunking change) are deleted from both indexes.
"""

import time
from dataclasses import dataclass

import structlog

from core.chunking import chunk_filing
from core.domain import Chunk, Filing, Filters
from core.ports import Embedder, KeywordIndex, VectorStore
from core.tokens import count_tokens

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class IngestResult:
    ticker: str
    fiscal_year: int
    form: str
    chunks: int
    embedded: int  # new chunks embedded and upserted this run
    unchanged: int  # already in the vector store, skipped
    removed: int  # stale chunks deleted from the vector store
    embedding_tokens: int
    est_cost_usd: float | None  # None when EMBEDDING_COST_PER_MTOK is not set
    seconds: float


class IngestPipeline:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_index: KeywordIndex,
        embedding_model: str,
        chunk_tokens: int,
        overlap_tokens: int,
        batch_size: int,
        embedding_cost_per_mtok: float | None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_index = keyword_index
        self.embedding_model = embedding_model
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.batch_size = batch_size
        self.embedding_cost_per_mtok = embedding_cost_per_mtok

    def chunk(self, filing: Filing) -> list[Chunk]:
        return chunk_filing(
            filing,
            max_tokens=self.chunk_tokens,
            overlap_tokens=self.overlap_tokens,
            tokenizer_model=self.embedding_model,
        )

    def run(self, filing: Filing) -> IngestResult:
        start = time.perf_counter()
        bound = log.bind(ticker=filing.ticker, fiscal_year=filing.fiscal_year, form=filing.form)
        chunks = self.chunk(filing)
        scope = Filters.for_filing(filing.ticker, filing.fiscal_year, filing.form)
        current = {c.chunk_id for c in chunks}

        stored = self.vector_store.ids(scope)
        to_embed = [c for c in chunks if c.chunk_id not in stored]
        bound.info(
            "ingest_start",
            pages=len(filing.pages),
            chunks=len(chunks),
            to_embed=len(to_embed),
            unchanged=len(chunks) - len(to_embed),
        )

        tokens = self._embed_and_upsert(to_embed, bound)

        stale = stored - current
        self.vector_store.delete(stale)

        # The keyword index is synced separately: it may be missing chunks the vector store has
        # (e.g. its file was deleted, or a previous run stopped between the two).
        keyword_stored = self.keyword_index.ids(scope)
        self.keyword_index.upsert([c for c in chunks if c.chunk_id not in keyword_stored])
        self.keyword_index.delete(keyword_stored - current)

        result = IngestResult(
            ticker=filing.ticker,
            fiscal_year=filing.fiscal_year,
            form=filing.form,
            chunks=len(chunks),
            embedded=len(to_embed),
            unchanged=len(chunks) - len(to_embed),
            removed=len(stale),
            embedding_tokens=tokens,
            est_cost_usd=self._cost(tokens),
            seconds=round(time.perf_counter() - start, 2),
        )
        bound.info(
            "ingest_done",
            chunks=result.chunks,
            embedded=result.embedded,
            unchanged=result.unchanged,
            removed=result.removed,
            embedding_tokens=result.embedding_tokens,
            est_cost_usd=result.est_cost_usd,
            seconds=result.seconds,
        )
        return result

    def _embed_and_upsert(
        self, chunks: list[Chunk], bound: structlog.typing.FilteringBoundLogger
    ) -> int:
        tokens = 0
        batches = (len(chunks) + self.batch_size - 1) // self.batch_size
        for n, i in enumerate(range(0, len(chunks), self.batch_size), start=1):
            batch = chunks[i : i + self.batch_size]
            texts = [c.text for c in batch]
            self.vector_store.upsert(batch, self.embedder.embed(texts))
            tokens += sum(count_tokens(t, self.embedding_model) for t in texts)
            bound.info("embed_progress", batch=n, batches=batches, chunks_done=i + len(batch))
        return tokens

    def _cost(self, tokens: int) -> float | None:
        if self.embedding_cost_per_mtok is None:
            return None
        return tokens * self.embedding_cost_per_mtok / 1_000_000
