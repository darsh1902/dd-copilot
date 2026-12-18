"""Ports: the interfaces business logic depends on. Implementations live in `adapters/`."""

from typing import Protocol, TypeVar

from pydantic import BaseModel

from core.domain import Chunk, FilingRef, Filters, ReasoningEffort, ScoredChunk

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    def parse(self, *, system: str, user: str, schema: type[T], effort: ReasoningEffort) -> T: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    """Chunks and their embeddings, keyed by chunk_id: upserting an existing ID replaces it."""

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def search(self, vector: list[float], k: int, filters: Filters | None) -> list[ScoredChunk]: ...

    # Ingestion uses these to embed only new chunks and drop stale ones.
    def ids(self, filters: Filters) -> set[str]: ...

    def delete(self, chunk_ids: set[str]) -> None: ...


class KeywordIndex(Protocol):
    """Keyword (BM25) search over the same chunks and chunk_ids as the VectorStore."""

    def upsert(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int, filters: Filters | None) -> list[ScoredChunk]: ...

    def ids(self, filters: Filters) -> set[str]: ...

    def delete(self, chunk_ids: set[str]) -> None: ...

    # The filings the index holds, sorted. Filter extraction matches questions against them.
    def catalog(self) -> list[FilingRef]: ...


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_n: int
    ) -> list[ScoredChunk]: ...
