"""Qdrant adapter for the `VectorStore` port (see docs/adr/0003-vector-database.md).

- Point IDs are UUIDs derived from the chunk's sha256 chunk_id, so upserting the same chunk again
  overwrites it instead of adding a duplicate. The full chunk is stored as the payload.
- The collection is created on first upsert, sized from the first vector, with cosine distance
  and payload indexes on the fields retrieval filters use.
- Qdrant exceptions are wrapped: IngestionError on writes, RetrievalError on reads.
"""

import uuid
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import structlog
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from core.domain import Chunk, Filters, ScoredChunk
from core.errors import CopilotError, IngestionError, RetrievalError

log = structlog.get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

_UPSERT_BATCH = 256
_SCROLL_PAGE = 1000
_INDEXED_FIELDS = {
    "ticker": models.PayloadSchemaType.KEYWORD,
    "form": models.PayloadSchemaType.KEYWORD,
    "item": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
}


def point_id(chunk_id: str) -> str:
    """Qdrant accepts only unsigned ints or UUIDs as IDs: use the first 128 bits of the sha256."""
    return str(uuid.UUID(hex=chunk_id[:32]))


def to_qdrant_filter(filters: Filters | None) -> models.Filter | None:
    if filters is None:
        return None
    must: list[models.Condition] = []
    for key, value in (
        ("ticker", filters.ticker),
        ("fiscal_year", filters.fiscal_year),
        ("form", filters.form),
    ):
        if value is not None:
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    if filters.items is not None:
        must.append(models.FieldCondition(key="item", match=models.MatchAny(any=filters.items)))
    return models.Filter(must=must) if must else None


class QdrantVectorStore:
    """Implements `core.ports.VectorStore`. Built only by `core.container`."""

    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    def _call(
        self,
        error: type[CopilotError],
        fn: Callable[P, R],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        """Call a client method, wrapping Qdrant errors in `error`."""
        what = getattr(fn, "__name__", "call")
        try:
            return fn(*args, **kwargs)
        except ApiException as exc:
            log.error("qdrant_error", op=what, collection=self.collection, error=str(exc))
            raise error(f"Qdrant {what} failed ({self.collection}): {exc}") from exc

    def _exists(self, error: type[CopilotError]) -> bool:
        return self._call(error, self.client.collection_exists, self.collection)

    def _ensure_collection(self, dim: int) -> None:
        if self._exists(IngestionError):
            info = self._call(IngestionError, self.client.get_collection, self.collection)
            params = info.config.params.vectors
            size = params.size if isinstance(params, models.VectorParams) else None
            if size is not None and size != dim:
                raise IngestionError(
                    f"Collection {self.collection!r} holds {size}-dim vectors but the embedder "
                    f"returned {dim}-dim ones (did EMBEDDING_MODEL change?). Use a new "
                    "QDRANT_COLLECTION or delete the old collection."
                )
            return
        log.info("qdrant_create_collection", collection=self.collection, dim=dim)
        self._call(
            IngestionError,
            self.client.create_collection,
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        for field, schema in _INDEXED_FIELDS.items():
            self._call(
                IngestionError,
                self.client.create_payload_index,
                self.collection,
                field_name=field,
                field_schema=schema,
            )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return
        self._ensure_collection(len(vectors[0]))
        points = [
            models.PointStruct(id=point_id(c.chunk_id), vector=v, payload=c.model_dump())
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), _UPSERT_BATCH):
            self._call(
                IngestionError,
                self.client.upsert,
                self.collection,
                points=points[i : i + _UPSERT_BATCH],
                wait=True,
            )

    def search(self, vector: list[float], k: int, filters: Filters | None) -> list[ScoredChunk]:
        if not self._exists(RetrievalError):
            return []
        response = self._call(
            RetrievalError,
            self.client.query_points,
            self.collection,
            query=vector,
            limit=k,
            query_filter=to_qdrant_filter(filters),
            with_payload=True,
        )
        return [
            ScoredChunk(chunk=Chunk.model_validate(p.payload), score=p.score)
            for p in response.points
        ]

    def ids(self, filters: Filters) -> set[str]:
        if not self._exists(RetrievalError):
            return set()
        found: set[str] = set()
        offset: models.ExtendedPointId | None = None
        while True:
            records, offset = self._call(
                RetrievalError,
                self.client.scroll,
                self.collection,
                scroll_filter=to_qdrant_filter(filters),
                limit=_SCROLL_PAGE,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False,
            )
            found.update(str(r.payload["chunk_id"]) for r in records if r.payload)
            if offset is None:
                return found

    def delete(self, chunk_ids: set[str]) -> None:
        if not chunk_ids or not self._exists(IngestionError):
            return
        selector = models.PointIdsList(points=[point_id(c) for c in sorted(chunk_ids)])
        self._call(
            IngestionError, self.client.delete, self.collection, points_selector=selector, wait=True
        )
