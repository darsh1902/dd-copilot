"""Hybrid retrieval: dense + BM25 search, Reciprocal Rank Fusion, cross-encoder reranking.

Depends only on the `Embedder`, `VectorStore`, `KeywordIndex` and `Reranker` ports.
See docs/adr/0004-rrf-fusion.md and docs/adr/0005-cross-encoder-reranking.md.

Three modes, so the ablation can compare them with everything else held fixed:

- `dense`: dense top-`top_n`.
- `hybrid`: dense top-`dense_k` and BM25 top-`bm25_k`, fused with RRF; fused top-`top_n`.
- `hybrid_rerank`: as `hybrid`, then the fused top-`rerank_candidates` are rescored by the
  cross-encoder and its top-`top_n` are kept.

Every stage logs a trace event (stage, latency, counts) through `core.tracing`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from core.domain import Filters, ScoredChunk
from core.errors import RetrievalError
from core.ports import Embedder, KeywordIndex, Reranker, VectorStore
from core.tracing import start_trace

RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]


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


@dataclass(frozen=True)
class RetrievalConfig:
    mode: RetrievalMode = "hybrid_rerank"
    dense_k: int = 50
    bm25_k: int = 50
    rrf_k: int = 60
    rerank_candidates: int = 50
    top_n: int = 8


class RetrievalResult(BaseModel):
    """The chunks for the model (`chunks`) plus every intermediate list, for debugging and
    evaluation (the UI's "scores before and after rerank" view reads `fused` and `chunks`)."""

    query: str
    filters: Filters | None
    mode: RetrievalMode
    chunks: list[ScoredChunk]  # final ranking: what the model sees
    dense: list[ScoredChunk]
    keyword: list[ScoredChunk] = []  # empty in dense mode
    fused: list[ScoredChunk] = []  # RRF ranking before reranking; empty in dense mode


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
    ) -> RetrievalResult:
        """Retrieve chunks for `query`. Keyword arguments override the configured defaults for
        this call (agents use them to take a few chunks per sub-query)."""
        if not query.strip():
            raise RetrievalError("Cannot retrieve for an empty query")
        cfg = self.config
        mode = mode or cfg.mode
        top_n = top_n or cfg.top_n
        rerank_candidates = rerank_candidates or cfg.rerank_candidates

        with start_trace("retrieve") as trace:
            with trace.stage("embed_query"):
                [vector] = self.embedder.embed([query])
            dense_k = top_n if mode == "dense" else cfg.dense_k
            with trace.stage("dense_search", k=dense_k) as info:
                dense = self.vector_store.search(vector, dense_k, filters)
                info["hits"] = len(dense)
            if mode == "dense":
                return RetrievalResult(
                    query=query, filters=filters, mode=mode, chunks=dense, dense=dense
                )

            with trace.stage("keyword_search", k=cfg.bm25_k) as info:
                keyword = self.keyword_index.search(query, cfg.bm25_k, filters)
                info["hits"] = len(keyword)
            with trace.stage("fuse", rrf_k=cfg.rrf_k) as info:
                fused = reciprocal_rank_fusion([dense, keyword], k=cfg.rrf_k)
                info["fused"] = len(fused)
                info["overlap"] = len(dense) + len(keyword) - len(fused)

            if mode == "hybrid":
                final = fused[:top_n]
            else:
                candidates = fused[:rerank_candidates]
                with trace.stage("rerank", candidates=len(candidates), top_n=top_n) as info:
                    final = self.reranker.rerank(query, candidates, top_n) if candidates else []
                    info["kept"] = len(final)
            return RetrievalResult(
                query=query,
                filters=filters,
                mode=mode,
                chunks=final,
                dense=dense,
                keyword=keyword,
                fused=fused,
            )
