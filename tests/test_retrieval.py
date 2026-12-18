"""Hybrid retrieval over fakes: RRF arithmetic, the three modes, filters, per-company search,
tracing.

Chunk text is invented test data.
"""

import pytest

from core.domain import Filters, ScoredChunk
from core.errors import RetrievalError
from core.retrieval import RetrievalConfig, Retriever, merge_by_rank, reciprocal_rank_fusion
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


# --- Per-company retrieval ----------------------------------------------------------------------


def scored(cid: str, score: float, ticker: str = "TEST") -> ScoredChunk:
    return ScoredChunk(chunk=make_chunk(cid, f"text {cid}", ticker=ticker), score=score)


def test_merge_by_rank_takes_each_lists_best_first() -> None:
    a = [scored("a1", 0.9), scored("a2", 0.8), scored("a3", 0.7)]
    b = [scored("b1", 0.5), scored("b2", 0.4)]
    c = [scored("c1", 0.95)]
    merged = merge_by_rank([a, b, c], top_n=10)
    # Round 1 (a1, b1, c1) ordered by score, then round 2 (a2, b2), then round 3 (a3).
    assert ids(merged) == ["c1", "a1", "b1", "a2", "b2", "a3"]


def test_merge_by_rank_cuts_the_weakest_of_the_last_round() -> None:
    a = [scored("a1", 0.9), scored("a2", 0.1)]
    b = [scored("b1", 0.5), scored("b2", 0.6)]
    assert ids(merge_by_rank([a, b], top_n=3)) == ["a1", "b1", "b2"]


def test_merge_by_rank_skips_repeats_and_empty_lists() -> None:
    assert ids(merge_by_rank([[scored("x", 1.0)], [], [scored("x", 1.0)]], top_n=5)) == ["x"]
    assert merge_by_rank([], top_n=5) == []


# Invented test data: company "BIG" matches the query's words much better than the others, so a
# single global ranking gives it every slot.
MULTI = [
    *(
        make_chunk(f"big{i}", f"suppliers suppliers disrupt manufacturing plant {i}", ticker="BIG")
        for i in range(6)
    ),
    make_chunk("mid1", "suppliers could matter", ticker="MID"),
    make_chunk("mid2", "manufacturing in one plant", ticker="MID"),
    make_chunk("mid_old", "suppliers disrupt manufacturing", ticker="MID", year=2025),
    make_chunk("small1", "a supplier issue", ticker="SMALL"),
    make_chunk("small2", "disrupt operations", ticker="SMALL"),
]


class MultiRig(Rig):
    def __init__(self, **config: object) -> None:
        self.embedder = FakeEmbedder()
        self.store = InMemoryVectorStore()
        self.store.upsert(MULTI, self.embedder.embed([c.text for c in MULTI]))
        self.keywords = FakeKeywordIndex(MULTI)
        self.reranker = IdentityReranker()
        self.retriever = Retriever(
            embedder=self.embedder,
            vector_store=self.store,
            keyword_index=self.keywords,
            reranker=self.reranker,
            config=RetrievalConfig(**config),  # type: ignore[arg-type]
        )


QUERY = "suppliers disrupt manufacturing"


def tickers_of(result: list[ScoredChunk]) -> list[str]:
    return [h.chunk.ticker for h in result]


def test_global_search_lets_one_company_take_every_slot() -> None:
    result = MultiRig(mode="hybrid", top_n=4).retriever.retrieve(QUERY, Filters(fiscal_year=2026))
    assert set(tickers_of(result.chunks)) == {"BIG"}
    assert result.companies == []


@pytest.mark.parametrize("mode", ["dense", "hybrid", "hybrid_rerank"])
def test_per_company_search_gives_every_company_a_share(mode: str) -> None:
    rig = MultiRig(mode=mode, top_n=4)
    rig.embedder.calls.clear()  # forget the corpus embedding done by the rig
    result = rig.retriever.retrieve(
        QUERY, Filters(fiscal_year=2026), companies=["BIG", "MID", "SMALL"]
    )
    assert result.companies == ["BIG", "MID", "SMALL"]
    assert len(result.chunks) == 4
    # Every company's best chunk comes first, in some order; the 4th slot is a second chunk.
    assert set(tickers_of(result.chunks[:3])) == {"BIG", "MID", "SMALL"}
    assert all(h.chunk.fiscal_year == 2026 for h in result.chunks)  # the year filter stays
    assert "mid_old" not in ids(result.chunks + result.dense + result.keyword)
    assert len(rig.embedder.calls) == 1  # the query is embedded once, not per company


def test_per_company_search_splits_the_budgets() -> None:
    rig = MultiRig(mode="hybrid_rerank", top_n=8, rerank_candidates=9)
    rig.retriever.retrieve(QUERY, companies=["BIG", "MID", "SMALL"])
    # ceil(8 / 3) = 3 chunks and 9 / 3 = 3 rerank candidates per company.
    assert [top_n for _, _, top_n in rig.reranker.calls] == [3, 3, 3]
    assert all(len(candidate_ids) <= 3 for _, candidate_ids, _ in rig.reranker.calls)
    by_id = {c.chunk_id: c.ticker for c in MULTI}
    assert [{by_id[i] for i in cands} for _, cands, _ in rig.reranker.calls] == [
        {"BIG"},
        {"MID"},
        {"SMALL"},
    ]


def test_company_ticker_replaces_a_ticker_filter() -> None:
    rig = MultiRig(mode="hybrid", top_n=4)
    result = rig.retriever.retrieve(QUERY, Filters(ticker="BIG"), companies=["MID", "SMALL"])
    assert set(tickers_of(result.chunks)) == {"MID", "SMALL"}


def test_one_company_is_an_ordinary_search() -> None:
    rig = MultiRig(mode="hybrid", top_n=4)
    one = rig.retriever.retrieve(QUERY, companies=["BIG", "BIG"])
    plain = rig.retriever.retrieve(QUERY)
    assert one.companies == [] and ids(one.chunks) == ids(plain.chunks)


def test_per_company_stages_are_traced_with_the_company() -> None:
    rig = MultiRig(mode="hybrid", top_n=4)
    with start_trace("test") as trace:
        rig.retriever.retrieve(QUERY, companies=["BIG", "MID"])
    stages = [(e.stage, e.counts.get("company")) for e in trace.events]
    assert stages == [
        ("embed_query", None),
        ("dense_search", "BIG"),
        ("keyword_search", "BIG"),
        ("fuse", "BIG"),
        ("dense_search", "MID"),
        ("keyword_search", "MID"),
        ("fuse", "MID"),
        ("merge", None),
    ]
    assert trace.events[-1].counts["kept"] == 4
