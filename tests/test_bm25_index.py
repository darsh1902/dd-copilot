"""BM25 adapter: ranking, filters, persistence and deletes. Chunk text is invented test data."""

from pathlib import Path

import pytest

from adapters.bm25_index import BM25Index
from core.domain import Chunk, FilingRef, Filters
from core.errors import RetrievalError


def chunk(cid: str, text: str, *, ticker: str = "AAA", item: str = "1A") -> Chunk:
    return Chunk(
        chunk_id=cid,
        ticker=ticker,
        company=f"{ticker} Inc.",
        form="10-K",
        fiscal_year=2026,
        item=item,
        page_start=1,
        page_end=1,
        text=text,
    )


CHUNKS = [
    chunk("supply", "A disruption at a sole supplier of components could halt production."),
    chunk("currency", "Foreign currency exchange rate changes could reduce net sales.", item="7A"),
    chunk("tax", "Changes in tax law could increase the effective tax rate."),
    chunk("other", "A sole supplier disruption at another company.", ticker="BBB"),
    chunk("filler", "The company sells products through retail and online channels."),
]


@pytest.fixture
def index(tmp_path: Path) -> BM25Index:
    idx = BM25Index(tmp_path / "index" / "bm25.json")
    idx.upsert(CHUNKS)
    return idx


def test_ranks_by_keyword_match(index: BM25Index) -> None:
    hits = index.search("sole supplier disruption", k=2, filters=None)
    assert {h.chunk.chunk_id for h in hits} == {"supply", "other"}
    assert hits[0].score >= hits[1].score > 0


def test_filters(index: BM25Index) -> None:
    hits = index.search("sole supplier disruption", k=5, filters=Filters(ticker="AAA"))
    assert [h.chunk.chunk_id for h in hits] == ["supply"]
    assert index.search("currency", k=5, filters=Filters(items=["1A"])) == []


def test_no_match_and_empty_query(index: BM25Index) -> None:
    assert index.search("blockchain", k=5, filters=None) == []
    assert index.search("   ", k=5, filters=None) == []


def test_persists_and_reloads(index: BM25Index) -> None:
    reloaded = BM25Index(index.path)
    assert len(reloaded) == len(CHUNKS)
    assert reloaded.ids(Filters(ticker="BBB")) == {"other"}
    assert reloaded.search("tax law", k=1, filters=None)[0].chunk == CHUNKS[2]


def test_upsert_is_idempotent(index: BM25Index) -> None:
    index.upsert(CHUNKS)
    assert len(BM25Index(index.path)) == len(CHUNKS)


def test_delete_persists_and_updates_search(index: BM25Index) -> None:
    index.search("tax", k=1, filters=None)  # build the model, then change the corpus
    index.delete({"tax", "not-there"})
    assert index.search("tax law", k=5, filters=None) == []
    assert "tax" not in BM25Index(index.path).ids(Filters())


def test_missing_file_is_an_empty_index(tmp_path: Path) -> None:
    idx = BM25Index(tmp_path / "nope.json")
    assert len(idx) == 0
    assert idx.search("anything", k=3, filters=None) == []


def test_corrupt_file_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "bm25.json"
    path.write_text("{not json")
    with pytest.raises(RetrievalError, match="re-run ingestion"):
        BM25Index(path)


def test_catalog_lists_each_filing_once_and_survives_reload(index: BM25Index) -> None:
    expected = [
        FilingRef(ticker="AAA", company="AAA Inc.", form="10-K", fiscal_year=2026),
        FilingRef(ticker="BBB", company="BBB Inc.", form="10-K", fiscal_year=2026),
    ]
    assert index.catalog() == expected
    assert BM25Index(index.path).catalog() == expected
