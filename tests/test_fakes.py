"""The fakes must honour the port contracts, or tests built on them prove nothing."""

import pytest

from core.domain import Chunk, FilingRef, Filters
from core.ports import Embedder, KeywordIndex, LLMClient, Reranker, VectorStore
from core.schemas import Answer, CompanySnapshot
from tests.fakes import (
    FakeEmbedder,
    FakeKeywordIndex,
    FakeLLMClient,
    IdentityReranker,
    InMemoryVectorStore,
)


def chunk(
    chunk_id: str, text: str, ticker: str = "AAPL", year: int = 2026, item: str = "1A"
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        ticker=ticker,
        company="Apple Inc.",
        form="10-K",
        fiscal_year=year,
        item=item,
        page_start=1,
        page_end=1,
        text=text,
    )


CHUNKS = [
    chunk("a", "supply chain disruption risk"),
    chunk("b", "foreign currency exchange risk", item="7A"),
    chunk("c", "supply chain risk", ticker="MSFT"),
]


def test_fakes_satisfy_ports() -> None:
    # The real check is mypy: each annotated assignment fails if a fake drifts from its port.
    llm: LLMClient = FakeLLMClient()
    embedder: Embedder = FakeEmbedder()
    store: VectorStore = InMemoryVectorStore()
    keywords: KeywordIndex = FakeKeywordIndex()
    reranker: Reranker = IdentityReranker()
    assert all(p is not None for p in (llm, embedder, store, keywords, reranker))


def test_filters_match_on_every_set_field() -> None:
    c = CHUNKS[0]
    assert Filters().matches(c)
    assert Filters(ticker="AAPL", fiscal_year=2026, items=["1", "1A"]).matches(c)
    assert not Filters(ticker="MSFT").matches(c)
    assert not Filters(fiscal_year=2025).matches(c)
    assert not Filters(items=["7"]).matches(c)


def test_embedder_is_deterministic_and_normalised() -> None:
    e = FakeEmbedder()
    [v1, v2] = e.embed(["supply chain risk", "supply chain risk"])
    assert v1 == v2
    assert sum(x * x for x in v1) == pytest.approx(1.0)


def test_vector_store_upsert_is_idempotent_and_search_filters() -> None:
    e, store = FakeEmbedder(), InMemoryVectorStore()
    vectors = e.embed([c.text for c in CHUNKS])
    store.upsert(CHUNKS, vectors)
    store.upsert(CHUNKS, vectors)
    assert len(store) == 3

    [query] = e.embed(["supply chain"])
    hits = store.search(query, k=5, filters=Filters(ticker="AAPL"))
    assert [h.chunk.chunk_id for h in hits] == ["a", "b"]


def test_keyword_index_ranks_by_overlap_and_filters() -> None:
    index = FakeKeywordIndex(CHUNKS)
    hits = index.search("supply chain", k=5, filters=None)
    assert [h.chunk.chunk_id for h in hits] == ["a", "c"]  # tie broken by chunk_id
    assert index.search("supply chain", k=5, filters=Filters(items=["7A"])) == []


def test_keyword_index_catalog_lists_each_filing_once() -> None:
    assert FakeKeywordIndex(CHUNKS).catalog() == [
        FilingRef(ticker="AAPL", company="Apple Inc.", form="10-K", fiscal_year=2026),
        FilingRef(ticker="MSFT", company="Apple Inc.", form="10-K", fiscal_year=2026),
    ]


def test_identity_reranker_keeps_order() -> None:
    hits = FakeKeywordIndex(CHUNKS).search("risk", k=3, filters=None)
    assert IdentityReranker().rerank("risk", hits, top_n=2) == hits[:2]


def test_fake_llm_returns_scripted_outputs_and_records_calls() -> None:
    answer = Answer(answer="x", found=False, citations=[])
    llm = FakeLLMClient([answer])
    assert llm.parse(system="s", user="u", schema=Answer, effort="low") == answer
    assert llm.calls[0].effort == "low"


def test_fake_llm_rejects_wrong_schema() -> None:
    llm = FakeLLMClient([Answer(answer="x", found=False, citations=[])])
    with pytest.raises(AssertionError, match="CompanySnapshot"):
        llm.parse(system="s", user="u", schema=CompanySnapshot, effort="low")
