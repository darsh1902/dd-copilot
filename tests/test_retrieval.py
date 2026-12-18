"""Hybrid retrieval over fakes: RRF arithmetic, the three modes, filters, tracing.

Chunk text is invented test data.
"""

import pytest

from core.domain import Filters, ScoredChunk
from core.errors import RetrievalError
from core.retrieval import RetrievalConfig, Retriever, reciprocal_rank_fusion
from core.tracing import start_trace
from tests.fakes import (
    FakeEmbedder,
    FakeKeywordIndex,
    IdentityReranker,
    InMemoryVectorStore,
    make_chunk,
)


def hits(*ids: str) -> list[ScoredChunk]:
    return [ScoredChunk(chunk=make_chunk(i, f"text {i}"), score=0.0) for i in ids]


def ids(results: list[ScoredChunk]) -> list[str]:
    return [h.chunk.chunk_id for h in results]


# --- RRF ----------------------------------------------------------------------------------------


def test_rrf_scores_are_sums_of_reciprocal_ranks() -> None:
    fused = reciprocal_rank_fusion([hits("a", "b", "c"), hits("b", "d")], k=60)
    scores = {h.chunk.chunk_id: h.score for h in fused}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert scores["d"] == pytest.approx(1 / 62)
    assert ids(fused) == ["b", "a", "d", "c"]


def test_rrf_rewards_agreement_over_one_top_rank() -> None:
    # "x" is second in both lists; "a" and "b" are each first in only one.
    fused = reciprocal_rank_fusion([hits("a", "x"), hits("b", "x")])
    assert ids(fused)[0] == "x"


def test_rrf_ignores_input_scores() -> None:
    dense = [ScoredChunk(chunk=make_chunk("a", "t"), score=0.99)]
    bm25 = [ScoredChunk(chunk=make_chunk("b", "t"), score=1234.0)]
    fused = reciprocal_rank_fusion([dense, bm25])
    assert fused[0].score == fused[1].score  # both rank 1 in one list


def test_rrf_ties_break_by_chunk_id_and_duplicates_count_once() -> None:
    fused = reciprocal_rank_fusion([hits("b", "b"), hits("a")])
    assert ids(fused) == ["a", "b"]
    assert fused[0].score == fused[1].score == pytest.approx(1 / 61)


def test_rrf_of_nothing_is_empty() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


# --- Retriever ----------------------------------------------------------------------------------

CORPUS = [
    make_chunk("supply", "suppliers in asia could disrupt manufacturing of components"),
    make_chunk("currency", "foreign currency exchange rates reduce reported revenue", item="7A"),
    make_chunk("tax", "changes in tax law could increase the effective tax rate"),
    make_chunk("other_co", "suppliers could disrupt manufacturing", ticker="OTHER"),
    make_chunk("old_year", "suppliers could disrupt manufacturing", year=2025),
]


class Rig:
    def __init__(self, **config: object) -> None:
        self.embedder = FakeEmbedder()
        self.store = InMemoryVectorStore()
        self.store.upsert(CORPUS, self.embedder.embed([c.text for c in CORPUS]))
        self.keywords = FakeKeywordIndex(CORPUS)
        self.reranker = IdentityReranker()
        self.retriever = Retriever(
            embedder=self.embedder,
            vector_store=self.store,
            keyword_index=self.keywords,
            reranker=self.reranker,
            config=RetrievalConfig(**config),  # type: ignore[arg-type]
        )


def test_dense_mode_skips_keyword_search_and_reranking() -> None:
    rig = Rig(mode="dense", top_n=2)
    result = rig.retriever.retrieve("suppliers disrupt manufacturing")
    assert len(result.chunks) == 2
    assert result.chunks == result.dense
    assert result.keyword == result.fused == []
    assert rig.reranker.calls == []


def test_hybrid_mode_returns_fused_top_n_without_reranking() -> None:
    rig = Rig(mode="hybrid", top_n=3)
    result = rig.retriever.retrieve("suppliers disrupt manufacturing")
    assert result.chunks == result.fused[:3]
    assert {h.chunk.chunk_id for h in result.keyword} <= {c.chunk_id for c in CORPUS}
    assert rig.reranker.calls == []


def test_hybrid_rerank_sends_fused_candidates_to_reranker() -> None:
    rig = Rig(mode="hybrid_rerank", rerank_candidates=3, top_n=2)
    result = rig.retriever.retrieve("suppliers disrupt manufacturing")
    [(query, candidate_ids, top_n)] = rig.reranker.calls
    assert query == "suppliers disrupt manufacturing"
    assert candidate_ids == ids(result.fused[:3])
    assert top_n == 2
    assert ids(result.chunks) == candidate_ids[:2]


def test_call_overrides_beat_config() -> None:
    rig = Rig(mode="hybrid_rerank", rerank_candidates=50, top_n=8)
    rig.retriever.retrieve("suppliers", top_n=1, rerank_candidates=2)
    [(_, candidate_ids, top_n)] = rig.reranker.calls
    assert len(candidate_ids) <= 2 and top_n == 1
    assert rig.retriever.retrieve("suppliers", mode="dense").mode == "dense"


def test_filters_reach_both_searches() -> None:
    rig = Rig(mode="hybrid")
    result = rig.retriever.retrieve(
        "suppliers disrupt manufacturing", Filters(ticker="TEST", fiscal_year=2026, items=["1A"])
    )
    every = result.dense + result.keyword + result.chunks
    assert every
    assert all(
        h.chunk.ticker == "TEST" and h.chunk.fiscal_year == 2026 and h.chunk.item == "1A"
        for h in every
    )


def test_no_matches_gives_empty_result_without_reranking() -> None:
    rig = Rig(mode="hybrid_rerank")
    result = rig.retriever.retrieve("suppliers", Filters(ticker="NOPE"))
    assert result.chunks == []
    assert rig.reranker.calls == []


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected(query: str) -> None:
    with pytest.raises(RetrievalError, match="empty"):
        Rig().retriever.retrieve(query)


def test_each_stage_is_traced() -> None:
    rig = Rig(mode="hybrid_rerank")
    with start_trace("test") as trace:
        rig.retriever.retrieve("suppliers")
    stages = [e.stage for e in trace.events]
    assert stages == ["embed_query", "dense_search", "keyword_search", "fuse", "rerank"]
    fuse = trace.events[3]
    assert {"fused", "overlap", "rrf_k"} <= fuse.counts.keys()
    assert all(e.latency_ms >= 0 for e in trace.events)
