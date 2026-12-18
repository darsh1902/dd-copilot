"""Ports: the interfaces business logic depends on. Implementations live in `adapters/`."""

from typing import Protocol, TypeVar

from pydantic import BaseModel

from core.domain import Chunk, Filters, ReasoningEffort, ScoredChunk

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    def parse(
        self, *, system: str, user: str, schema: type[T], effort: ReasoningEffort
    ) -> T: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def search(
        self, vector: list[float], k: int, filters: Filters | None
    ) -> list[ScoredChunk]: ...


class KeywordIndex(Protocol):
    def search(self, query: str, k: int, filters: Filters | None) -> list[ScoredChunk]: ...


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_n: int
    ) -> list[ScoredChunk]: ...
