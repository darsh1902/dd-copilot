"""Hybrid retrieval: dense + BM25 search, Reciprocal Rank Fusion, cross-encoder reranking.

Depends only on the `Embedder`, `VectorStore`, `KeywordIndex` and `Reranker` ports.
See docs/adr/0004-rrf-fusion.md and docs/adr/0005-cross-encoder-reranking.md.

Three modes, so the ablation can compare them with everything else held fixed. `dense` is the
default (highest Recall@8 in the ablation; see docs/adr/0005-cross-encoder-reranking.md).

- `dense`: dense top-`top_n`.
- `hybrid`: dense top-`dense_k` and BM25 top-`bm25_k`, fused with RRF; fused top-`top_n`.
- `hybrid_rerank`: as `hybrid`, then the fused top-`rerank_candidates` are rescored by the
  cross-encoder and its top-`top_n` are kept. The cross-encoder reads at most 512 tokens per
  (query, chunk) pair, so the end of a long chunk does not count. (A windowed variant that
  scored every part of the chunk did worse and was removed; see ADR 0005.)

Questions about several companies (`companies`, from `core.filters.companies_to_compare`) are
searched once per company, each with the same filters plus that company's ticker, and the
per-company rankings are merged: every company's best chunk first, then every company's second,
and so on, up to `top_n` in all. One global ranking would let the company whose filing matches
the wording best take every slot. The query is embedded once; the `top_n` and
`rerank_candidates` budgets are split evenly across the companies, so a comparison costs about
the same reranking time as a single-company question.

Every stage logs a trace event (stage, latency, counts) through `core.tracing`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

from pydantic import BaseModel

from core.domain import Filters, ScoredChunk
from core.errors import RetrievalError
from core.ports import Embedder, KeywordIndex, Reranker, VectorStore
from core.tracing import Trace, TraceValue, start_trace

RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]
RETRIEVAL_MODES: tuple[RetrievalMode, ...] = get_args(RetrievalMode)
RERANK_MODES: frozenset[RetrievalMode] = frozenset({"hybrid_rerank"})  # need the cross-encoder


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredChunk]], k: int = 60
) -> list[ScoredChunk]:
    """Fuse ranked lists: each chunk scores sum(1 / (k + rank)) over the lists it appears in.

    Ranks are 1-based. Only ranks are used, never the input scores, so cosine similarities and
    BM25 scores (on unrelated scales) need no normalising. Ties are broken by chunk_id so the
    output is deterministic.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, hit in enumerate(ranking, start=1):
            cid = hit.chunk.chunk_id
            if cid in seen:  # a list should not repeat a chunk; count only its best rank
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            chunks.setdefault(cid, hit)
    fused = [ScoredChunk(chunk=chunks[cid].chunk, score=s) for cid, s in scores.items()]
    return sorted(fused, key=lambda h: (-h.score, h.chunk.chunk_id))


def merge_by_rank(rankings: Sequence[Sequence[ScoredChunk]], top_n: int) -> list[ScoredChunk]:
    """Interleave rankings round by round: every list's 1st hit, then every list's 2nd, ...

    Within a round, hits are ordered by score (then chunk_id), so when `top_n` cuts a round
    short it drops the weakest hits of that round. A chunk already taken is skipped.
    """
    merged: list[ScoredChunk] = []
    seen: set[str] = set()
    depth = max((len(r) for r in rankings), default=0)
    for rank in range(depth):
        round_hits = [r[rank] for r in rankings if rank < len(r)]
        for hit in sorted(round_hits, key=lambda h: (-h.score, h.chunk.chunk_id)):
            if len(merged) == top_n:
                return merged
            if hit.chunk.chunk_id not in seen:
                seen.add(hit.chunk.chunk_id)
                merged.append(hit)
    return merged


@dataclass(frozen=True)
class RetrievalConfig:
    mode: RetrievalMode = "dense"  # highest Recall@8 in the ablation; see ADR 0005
    dense_k: int = 50
    bm25_k: int = 50
    rrf_k: int = 60
    rerank_candidates: int = 50
    top_n: int = 8


class RetrievalResult(BaseModel):
    """The chunks for the model (`chunks`) plus every intermediate list, for debugging and
    evaluation (the UI's "scores before and after rerank" view reads `fused` and `chunks`).

    For a per-company search, `companies` lists the tickers searched, and `dense`, `keyword`
    and `fused` are each company's list in turn."""

    query: str
    filters: Filters | None
    mode: RetrievalMode
    chunks: list[ScoredChunk]  # final ranking: what the model sees
    dense: list[ScoredChunk]
    keyword: list[ScoredChunk] = []  # empty in dense mode
    fused: list[ScoredChunk] = []  # RRF ranking before reranking; empty in dense mode
    companies: list[str] = []  # tickers searched one at a time; empty for one global search


@dataclass
class _Ranked:
    final: list[ScoredChunk]
    dense: list[ScoredChunk]
    keyword: list[ScoredChunk]
    fused: list[ScoredChunk]


class Retriever:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        keyword_index: KeywordIndex,
        reranker: Reranker,
        config: RetrievalConfig,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.keyword_index = keyword_index
        self.reranker = reranker
        self.config = config

    def retrieve(
        self,
        query: str,
        filters: Filters | None = None,
        *,
        top_n: int | None = None,
        rerank_candidates: int | None = None,
        mode: RetrievalMode | None = None,
        companies: Sequence[str] = (),
    ) -> RetrievalResult:
        """Retrieve chunks for `query`. Keyword arguments override the configured defaults for
        this call (agents use them to take a few chunks per sub-query).

        With two or more `companies`, each is searched separately (its ticker replaces any
        ticker in `filters`) and the results are merged with `merge_by_rank`.
        """
        if not query.strip():
            raise RetrievalError("Cannot retrieve for an empty query")
        cfg = self.config
        mode = mode or cfg.mode
        top_n = top_n or cfg.top_n
        rerank_candidates = rerank_candidates or cfg.rerank_candidates
        tickers = list(dict.fromkeys(companies))  # unique, in the caller's order

        with start_trace("retrieve") as trace:
            with trace.stage("embed_query"):
                [vector] = self.embedder.embed([query])

            if len(tickers) < 2:
                r = self._rank(trace, query, vector, filters, mode, top_n, rerank_candidates)
                return RetrievalResult(
                    query=query,
                    filters=filters,
                    mode=mode,
                    chunks=r.final,
                    dense=r.dense,
                    keyword=r.keyword,
                    fused=r.fused,
                )

            per_company = math.ceil(top_n / len(tickers))
            candidates_each = math.ceil(rerank_candidates / len(tickers))
            base = filters or Filters()
            parts = [
                self._rank(
                    trace,
                    query,
                    vector,
                    base.model_copy(update={"ticker": ticker}),
                    mode,
                    per_company,
                    candidates_each,
                    company=ticker,
                )
                for ticker in tickers
            ]
            with trace.stage("merge", companies=len(tickers), per_company=per_company) as info:
                final = merge_by_rank([p.final for p in parts], top_n)
                info["kept"] = len(final)
            return RetrievalResult(
                query=query,
                filters=filters,
                mode=mode,
                chunks=final,
                dense=[h for p in parts for h in p.dense],
                keyword=[h for p in parts for h in p.keyword],
                fused=[h for p in parts for h in p.fused],
                companies=tickers,
            )

    def _rank(
        self,
        trace: Trace,
        query: str,
        vector: list[float],
        filters: Filters | None,
        mode: RetrievalMode,
        top_n: int,
        rerank_candidates: int,
        *,
        company: str | None = None,
    ) -> _Ranked:
        """One search with one set of filters: dense, then (by mode) BM25, RRF and reranking."""
        cfg = self.config
        scope: dict[str, TraceValue] = {"company": company} if company else {}
        dense_k = top_n if mode == "dense" else cfg.dense_k
        with trace.stage("dense_search", k=dense_k, **scope) as info:
            dense = self.vector_store.search(vector, dense_k, filters)
            info["hits"] = len(dense)
        if mode == "dense":
            return _Ranked(final=dense, dense=dense, keyword=[], fused=[])

        with trace.stage("keyword_search", k=cfg.bm25_k, **scope) as info:
            keyword = self.keyword_index.search(query, cfg.bm25_k, filters)
            info["hits"] = len(keyword)
        with trace.stage("fuse", rrf_k=cfg.rrf_k, **scope) as info:
            fused = reciprocal_rank_fusion([dense, keyword], k=cfg.rrf_k)
            info["fused"] = len(fused)
            info["overlap"] = len(dense) + len(keyword) - len(fused)

        if mode not in RERANK_MODES:
            final = fused[:top_n]
        else:
            candidates = fused[:rerank_candidates]
            with trace.stage("rerank", candidates=len(candidates), top_n=top_n, **scope) as info:
                final = self.reranker.rerank(query, candidates, top_n) if candidates else []
                info["kept"] = len(final)
        return _Ranked(final=final, dense=dense, keyword=keyword, fused=fused)
