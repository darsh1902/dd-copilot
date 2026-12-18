"""Conversions between domain results (`core`) and API schemas (`api/schemas.py`).

Pure functions with no business logic: they copy fields and shape them for display (for
example, ranking each retrieved chunk at every retrieval stage for the debug view).
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from api.schemas import (
    AnalyzeResponse,
    AskRequest,
    AskResponse,
    CitationOut,
    FilingOut,
    FiltersOut,
    IngestFileResult,
    MemoOut,
    MemoResponse,
    RetrievalDebug,
    RetrievalRow,
    RiskOut,
    SnapshotOut,
    SourceChunk,
    StageOut,
    UsageOut,
)
from core.agents import Analysis, MemoResult, RiskFinding
from core.domain import Chunk, FilingRef, Filters, ScoredChunk
from core.pipelines.answer_pipeline import AnswerResult
from core.pipelines.ingest_pipeline import IngestResult
from core.tracing import StageEvent, Usage
from core.verify import CitationCheck

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def to_filters(request: AskRequest) -> Filters | None:
    """The caller's filters, or None so the pipeline infers them from the question."""
    if request.ticker is None and request.fiscal_year is None and request.items is None:
        return None
    return Filters(ticker=request.ticker, fiscal_year=request.fiscal_year, items=request.items)


def usage_out(usage: Usage) -> UsageOut:
    return UsageOut(
        llm_calls=usage.llm_calls,
        input_tokens=usage.input_tokens,
        cached_input_tokens=usage.cached_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        embedding_tokens=usage.embedding_tokens,
        cost_usd=usage.cost,
    )


def stages_out(events: Iterable[StageEvent]) -> list[StageOut]:
    return [StageOut(stage=e.stage, latency_ms=e.latency_ms) for e in events]


def citation_out(check: CitationCheck, chunks: Mapping[str, Chunk]) -> CitationOut:
    """A citation for display. For a chunk without page numbers (HTML filing) the page the
    model gave means nothing, so it is dropped and the Item identifies the source."""
    c = check.citation
    chunk = chunks.get(c.chunk_id)
    return CitationOut(
        chunk_id=c.chunk_id,
        page=c.page if chunk is None or chunk.paginated else None,
        item=chunk.item if chunk else None,
        quote=c.quote,
        verified=check.verified,
        outcome=check.outcome,
        score=round(check.score, 4),
    )


def source_out(chunk: Chunk) -> SourceChunk:
    return SourceChunk(**chunk.model_dump())


def filters_out(filters: Filters | None) -> FiltersOut | None:
    if filters is None:
        return None
    return FiltersOut(ticker=filters.ticker, fiscal_year=filters.fiscal_year, items=filters.items)


def pages(chunk: Chunk) -> str | None:
    if not chunk.paginated:
        return None
    if chunk.page_start == chunk.page_end:
        return str(chunk.page_start)
    return f"{chunk.page_start}-{chunk.page_end}"


def _ranks(hits: Sequence[ScoredChunk], per_company: bool) -> dict[str, tuple[int, float]]:
    """chunk_id -> (1-based rank, score). With `per_company`, ranks count within each ticker,
    because a per-company search concatenates one list per company."""
    ranks: dict[str, tuple[int, float]] = {}
    seen: Counter[str] = Counter()
    for hit in hits:
        group = hit.chunk.ticker if per_company else ""
        seen[group] += 1
        ranks.setdefault(hit.chunk.chunk_id, (seen[group], hit.score))
    return ranks


def retrieval_debug(result: AnswerResult) -> RetrievalDebug:
    r = result.retrieval
    per_company = bool(r.companies)
    fused = _ranks(r.fused, per_company)
    dense = _ranks(r.dense, per_company)
    keyword = _ranks(r.keyword, per_company)
    rows = []
    for rank, hit in enumerate(r.chunks, start=1):
        cid = hit.chunk.chunk_id
        f, d, k = fused.get(cid), dense.get(cid), keyword.get(cid)
        rows.append(
            RetrievalRow(
                rank=rank,
                chunk_id=cid,
                ticker=hit.chunk.ticker,
                fiscal_year=hit.chunk.fiscal_year,
                item=hit.chunk.item,
                pages=pages(hit.chunk),
                score=hit.score,
                fused_rank=f[0] if f else None,
                fused_score=f[1] if f else None,
                dense_rank=d[0] if d else None,
                dense_score=d[1] if d else None,
                keyword_rank=k[0] if k else None,
                keyword_score=k[1] if k else None,
            )
        )
    return RetrievalDebug(
        mode=r.mode,
        filters=filters_out(result.filters),
        filter_source=result.filter_source,
        companies=result.companies,
        candidates=len(r.fused) if r.fused else len(r.dense),
        rows=rows,
    )


def ask_response(result: AnswerResult) -> AskResponse:
    chunks = {h.chunk.chunk_id: h.chunk for h in result.retrieval.chunks}
    return AskResponse(
        question=result.question,
        answer=result.answer.answer,
        found=result.answer.found,
        status=result.status,
        citations=[citation_out(c, chunks) for c in result.checks],
        sources=[source_out(h.chunk) for h in result.retrieval.chunks],
        retrieval=retrieval_debug(result),
        cached=result.cached,
        prompt_id=result.prompt_id,
        trace_id=result.trace_id,
        stages=stages_out(result.stages),
        usage=usage_out(result.usage),
    )


def risk_out(finding: RiskFinding, chunks: Mapping[str, Chunk]) -> RiskOut:
    f = finding.flag
    return RiskOut(
        category=f.category,
        severity=f.severity,
        summary=f.summary,
        verified=f.verified,
        citations=[citation_out(c, chunks) for c in finding.checks],
    )


def memo_out(result: MemoResult) -> MemoOut:
    m = result.memo
    return MemoOut(
        ticker=result.ticker,
        fiscal_year=result.fiscal_year,
        overview=m.overview,
        key_risks=m.key_risks,
        open_questions=m.open_questions,
        recommendation=m.recommendation,
        markdown=result.markdown,
    )


def cited_sources(analysis: Analysis) -> list[SourceChunk]:
    """The chunks that the snapshot's and risks' citations point to, in citation order."""
    by_id = {c.chunk_id: c for c in [*analysis.snapshot.chunks, *analysis.risks.chunks]}
    checks = [*analysis.snapshot.checks, *(c for r in analysis.risks.risks for c in r.checks)]
    cited = dict.fromkeys(c.citation.chunk_id for c in checks if c.citation.chunk_id in by_id)
    return [source_out(by_id[cid]) for cid in cited]


def analyze_response(analysis: Analysis) -> AnalyzeResponse:
    snap = analysis.snapshot
    s = snap.snapshot
    chunks = {c.chunk_id: c for c in [*snap.chunks, *analysis.risks.chunks]}
    risks = sorted(analysis.risks.risks, key=lambda r: SEVERITY_ORDER[r.flag.severity])
    return AnalyzeResponse(
        ticker=snap.ticker,
        fiscal_year=snap.fiscal_year,
        snapshot=SnapshotOut(
            name=s.name,
            sector=s.sector,
            revenue=s.revenue,
            key_customers=s.key_customers,
            competitors=s.competitors,
            citations=[citation_out(c, chunks) for c in snap.checks],
            verified=snap.verified,
        ),
        risks=[risk_out(r, chunks) for r in risks],
        memo=memo_out(analysis.memo),
        sources=cited_sources(analysis),
        cached=analysis.cached,
        trace_id=analysis.trace_id,
        stages=stages_out(analysis.stages),
        usage=usage_out(analysis.usage),
    )


def memo_response(analysis: Analysis) -> MemoResponse:
    return MemoResponse(
        memo=memo_out(analysis.memo), cached=analysis.cached, usage=usage_out(analysis.usage)
    )


def ingest_ok(file: str, result: IngestResult) -> IngestFileResult:
    return IngestFileResult(
        file=file,
        ok=True,
        ticker=result.ticker,
        fiscal_year=result.fiscal_year,
        form=result.form,
        chunks=result.chunks,
        embedded=result.embedded,
        unchanged=result.unchanged,
        removed=result.removed,
        embedding_tokens=result.embedding_tokens,
        est_cost_usd=result.est_cost_usd,
        seconds=result.seconds,
    )


def ingest_failed(file: str, error: str) -> IngestFileResult:
    return IngestFileResult(file=file, ok=False, error=error)


def filing_out(ref: FilingRef) -> FilingOut:
    return FilingOut(
        ticker=ref.ticker, company=ref.company, form=ref.form, fiscal_year=ref.fiscal_year
    )
