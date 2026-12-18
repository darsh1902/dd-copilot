"""Ingest pipeline over fakes: idempotency, batching, stale-chunk removal, cost logging.

Filing text is invented test data.
"""

import structlog

from core.domain import Filing, Filters, Page
from core.pipelines.ingest_pipeline import IngestPipeline
from tests.fakes import FakeEmbedder, FakeKeywordIndex, InMemoryVectorStore

MODEL = "text-embedding-3-small"


def prose(topic: str, sentences: int = 20) -> str:
    return "\n".join(f"Sentence {n} about {topic} is invented test text." for n in range(sentences))


def make_filing(risk_topic: str = "supply risk", year: int = 2026) -> Filing:
    return Filing(
        ticker="TEST",
        company="Test Co.",
        form="10-K",
        fiscal_year=year,
        pages=[
            Page(page=1, text="ITEM 1. BUSINESS\n" + prose("the business")),
            Page(page=2, text="ITEM 1A. RISK FACTORS\n" + prose(risk_topic)),
        ],
    )


class Rig:
    def __init__(self, *, batch_size: int = 3, cost: float | None = 0.02) -> None:
        self.embedder = FakeEmbedder()
        self.store = InMemoryVectorStore()
        self.keywords = FakeKeywordIndex()
        self.pipeline = IngestPipeline(
            embedder=self.embedder,
            vector_store=self.store,
            keyword_index=self.keywords,
            embedding_model=MODEL,
            chunk_tokens=60,
            overlap_tokens=9,
            batch_size=batch_size,
            embedding_cost_per_mtok=cost,
        )


def test_ingests_into_vector_store_and_keyword_index() -> None:
    rig = Rig()
    result = rig.pipeline.run(make_filing())
    chunks = rig.pipeline.chunk(make_filing())
    assert result.chunks == result.embedded == len(chunks) == len(rig.store) == len(rig.keywords)
    assert result.unchanged == result.removed == 0
    ids = {c.chunk_id for c in chunks}
    scope = Filters.for_filing("TEST", 2026, "10-K")
    assert rig.store.ids(scope) == rig.keywords.ids(scope) == ids


def test_reingesting_is_idempotent_and_embeds_nothing() -> None:
    rig = Rig()
    first = rig.pipeline.run(make_filing())
    calls_after_first = len(rig.embedder.calls)
    second = rig.pipeline.run(make_filing())
    assert len(rig.embedder.calls) == calls_after_first  # no new embedding requests
    assert second.embedded == 0
    assert second.unchanged == first.chunks
    assert second.embedding_tokens == 0
    assert len(rig.store) == len(rig.keywords) == first.chunks  # no duplicates


def test_embeds_in_batches() -> None:
    rig = Rig(batch_size=3)
    result = rig.pipeline.run(make_filing())
    sizes = [len(call) for call in rig.embedder.calls]
    assert sum(sizes) == result.chunks
    assert all(size <= 3 for size in sizes)
    assert len(sizes) == -(-result.chunks // 3)


def test_resumes_after_an_interrupted_run() -> None:
    rig = Rig(batch_size=2)
    chunks = rig.pipeline.chunk(make_filing())
    # Simulate a crash after the first batch: two chunks are already stored.
    rig.store.upsert(chunks[:2], rig.embedder.embed([c.text for c in chunks[:2]]))
    result = rig.pipeline.run(make_filing())
    assert result.unchanged == 2
    assert result.embedded == len(chunks) - 2
    assert len(rig.store) == len(chunks)


def test_stale_chunks_are_removed_from_both_indexes() -> None:
    rig = Rig()
    rig.pipeline.run(make_filing("supply risk"))
    result = rig.pipeline.run(make_filing("currency risk"))  # Item 1A text changed
    current = {c.chunk_id for c in rig.pipeline.chunk(make_filing("currency risk"))}
    scope = Filters.for_filing("TEST", 2026, "10-K")
    assert result.removed > 0
    assert rig.store.ids(scope) == rig.keywords.ids(scope) == current


def test_other_filings_are_untouched() -> None:
    rig = Rig()
    rig.pipeline.run(make_filing(year=2025))
    before = rig.store.ids(Filters(fiscal_year=2025))
    rig.pipeline.run(make_filing("currency risk", year=2026))
    assert rig.store.ids(Filters(fiscal_year=2025)) == before


def test_keyword_index_is_repaired_when_it_lost_chunks() -> None:
    rig = Rig()
    rig.pipeline.run(make_filing())
    rig.keywords.delete(set(list(rig.keywords.ids(Filters()))[:3]))  # e.g. index file was lost
    rig.pipeline.run(make_filing())
    assert len(rig.keywords) == len(rig.store)


def test_logs_embedding_tokens_and_cost() -> None:
    rig = Rig(cost=0.02)
    with structlog.testing.capture_logs() as logs:
        result = rig.pipeline.run(make_filing())
    assert result.embedding_tokens > 0
    assert result.est_cost_usd == result.embedding_tokens * 0.02 / 1_000_000
    [done] = [e for e in logs if e["event"] == "ingest_done"]
    assert done["embedding_tokens"] == result.embedding_tokens
    assert done["est_cost_usd"] == result.est_cost_usd
    assert any(e["event"] == "embed_progress" for e in logs)


def test_cost_is_none_without_a_configured_price() -> None:
    assert Rig(cost=None).pipeline.run(make_filing()).est_cost_usd is None
