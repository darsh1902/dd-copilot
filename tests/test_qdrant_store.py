"""Qdrant adapter, run against qdrant-client's in-process local mode (`QdrantClient(":memory:")`).

Local mode is pure Python: no server and no network. It exercises the adapter's real calls
(collection setup, point IDs, payloads, filters, scrolling, deletes). Chunk text is invented.
"""

import hashlib

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from adapters.qdrant_store import QdrantVectorStore, point_id
from core.domain import Chunk, Filters
from core.errors import IngestionError, RetrievalError
from core.ports import VectorStore
from tests.fakes import FakeEmbedder


def chunk(cid: str, text: str, *, ticker: str = "AAA", year: int = 2026, item: str = "1A") -> Chunk:
    return Chunk(
        chunk_id=cid * 64 if len(cid) == 1 else cid,
        ticker=ticker,
        company=f"{ticker} Inc.",
        form="10-K",
        fiscal_year=year,
        item=item,
        page_start=1,
        page_end=2,
        text=text,
    )


CHUNKS = [
    chunk("a", "supplier concentration could disrupt manufacturing"),
    chunk("b", "foreign currency exchange rates reduce revenue", item="7A"),
    chunk("c", "supplier concentration in a different company", ticker="BBB"),
    chunk("d", "supplier concentration in an earlier year", year=2025),
]
EMBEDDER = FakeEmbedder(dim=16)


@pytest.fixture
def store() -> QdrantVectorStore:
    return QdrantVectorStore(QdrantClient(":memory:"), "test")


def fill(store: VectorStore, chunks: list[Chunk] = CHUNKS) -> None:
    store.upsert(chunks, EMBEDDER.embed([c.text for c in chunks]))


def query(store: VectorStore, text: str, filters: Filters | None = None, k: int = 10) -> list[str]:
    return [h.chunk.chunk_id[0] for h in store.search(EMBEDDER.embed([text])[0], k, filters)]


def test_point_id_is_a_stable_uuid() -> None:
    assert point_id("a" * 64) == point_id("a" * 64) == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def test_search_returns_full_chunks_ranked_by_similarity(store: QdrantVectorStore) -> None:
    fill(store)
    hits = store.search(EMBEDDER.embed(["foreign currency exchange rates"])[0], 1, None)
    assert hits[0].chunk == CHUNKS[1]
    assert 0 < hits[0].score <= 1.0


def test_upsert_is_idempotent(store: QdrantVectorStore) -> None:
    fill(store)
    fill(store)
    assert store.ids(Filters()) == {c.chunk_id for c in CHUNKS}
    assert len(query(store, "supplier")) == len(CHUNKS)


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (Filters(ticker="AAA"), {"a", "b", "d"}),
        (Filters(ticker="AAA", fiscal_year=2026), {"a", "b"}),
        (Filters(items=["7A"]), {"b"}),
        (Filters(form="10-Q"), set()),
        (Filters.for_filing("BBB", 2026, "10-K"), {"c"}),
    ],
)
def test_filters(store: QdrantVectorStore, filters: Filters, expected: set[str]) -> None:
    fill(store)
    assert set(query(store, "supplier concentration", filters)) == expected
    assert {cid[0] for cid in store.ids(filters)} == expected


def test_delete(store: QdrantVectorStore) -> None:
    fill(store)
    store.delete({CHUNKS[0].chunk_id})
    assert CHUNKS[0].chunk_id not in store.ids(Filters())
    assert len(store.ids(Filters())) == len(CHUNKS) - 1


def test_ids_pages_through_large_collections(store: QdrantVectorStore) -> None:
    many = [
        chunk(hashlib.sha256(str(i).encode()).hexdigest(), f"invented text number {i}")
        for i in range(1200)
    ]
    fill(store, many)
    assert len(store.ids(Filters())) == 1200


def test_empty_store_is_safe(store: QdrantVectorStore) -> None:
    assert store.search([0.1] * 16, 5, None) == []
    assert store.ids(Filters()) == set()
    store.delete({"x" * 64})  # no collection yet: nothing to do
    store.upsert([], [])


def test_dimension_change_is_a_clear_error(store: QdrantVectorStore) -> None:
    fill(store)
    with pytest.raises(IngestionError, match="EMBEDDING_MODEL"):
        store.upsert([CHUNKS[0]], [[0.1] * 8])


def test_mismatched_lengths_rejected(store: QdrantVectorStore) -> None:
    with pytest.raises(ValueError):
        store.upsert(CHUNKS, [])


class _DownClient:
    def collection_exists(self, name: str) -> bool:
        raise ResponseHandlingException(ConnectionError("connection refused"))


def test_server_errors_are_wrapped() -> None:
    store = QdrantVectorStore(_DownClient(), "test")  # type: ignore[arg-type]
    with pytest.raises(RetrievalError, match="collection_exists"):
        store.search([0.1], 1, None)
    with pytest.raises(IngestionError):
        store.upsert([CHUNKS[0]], [[0.1]])
