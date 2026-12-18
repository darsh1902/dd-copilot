"""Ports: the interfaces business logic depends on. Implementations live in `adapters/`."""

from typing import Protocol, TypeVar

from pydantic import BaseModel

from core.domain import Chunk, FilingRef, Filters, ReasoningEffort, ScoredChunk

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    """Structured output from the model. The user message is `prefix + user`.

    `prefix` is for text that later calls repeat word for word (a whole filing in the
    long-context baseline): the adapter marks where it ends so the provider can cache it, and
    calls that share it but ask different questions can reuse that cache.
    """

    def parse(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        effort: ReasoningEffort,
        prefix: str = "",
    ) -> T: ...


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
    """Rescores candidates against the query and returns the top_n, best first."""

    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_n: int
    ) -> list[ScoredChunk]: ...


class ResultCache(Protocol):
    """String values by key (the result cache, `core.cache`). Implementations treat their own
    storage failures as a miss: a broken cache must never fail a request."""

    def get(self, key: str) -> str | None: ...

    def put(self, key: str, value: str) -> None: ...
