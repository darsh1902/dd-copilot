"""Agents: company snapshot, risk flags, Q&A and the diligence memo.

Depends on the `LLMClient` port, `core.retrieval.Retriever` and the answer pipeline.

Each agent retrieves only from the 10-K Items where its information lives (targeted retrieval),
with several sub-queries so the context covers each thing it must extract:

- snapshot: cover page and Item 1 (business), Item 7 (MD&A) for revenue;
- risks: Item 1A (risk factors), Item 3 (legal proceedings), Item 7A (market risk), one
  sub-query per risk category;
- memo: no retrieval. It is written from the snapshot and risk flags after they are verified,
  so it only restates findings that were checked against the filing.

Prompts load from `prompts/` (`snapshot`, `risks`, `memo`; Q&A uses `answer`).

With a result cache (`core.cache`), each model output is reused when its inputs are unchanged:
snapshot and risks are keyed by their task, filing, retrieved chunk IDs and prompt version; the
memo by its task, filing, prompt version and a hash of the findings it is written from.
Citations are verified again on every cache hit.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace

import structlog
from pydantic import BaseModel

from core.cache import CacheKey, LLMResultCache, cached_parse, hash_text
from core.domain import Chunk, Filters, ReasoningEffort
from core.errors import RetrievalError
from core.pipelines.answer_pipeline import AnswerPipeline, AnswerResult
from core.ports import LLMClient
from core.prompts import Prompt, PromptLibrary, neutralize, render_context, user_message
from core.retrieval import Retriever
from core.schemas import CompanySnapshot, DiligenceMemo, RiskFlag, RiskFlagDrafts
from core.tracing import StageEvent, Trace, Usage, start_trace
from core.verify import CitationCheck, check_citations, verify_risk_flag


@dataclass(frozen=True)
class TargetedQuery:
    query: str
    items: tuple[str, ...]
    top_n: int


SNAPSHOT_QUERIES: tuple[TargetedQuery, ...] = (
    TargetedQuery(
        "company name, business overview, principal products and services, industry",
        ("cover", "1"),
        4,
    ),
    TargetedQuery(
        "total net sales or total revenue for the fiscal year and change from the prior year",
        ("7",),
        4,
    ),
    TargetedQuery(
        "significant customers, customer concentration, distribution channels", ("1", "1A", "7"), 3
    ),
    TargetedQuery("competition and competitors in the company's markets", ("1", "1A"), 3),
)

_RISK_ITEMS = ("1A", "3", "7A")
RISK_QUERIES: tuple[TargetedQuery, ...] = (
    TargetedQuery(
        "financial risks: liquidity, debt, interest rates, foreign currency exchange, "
        "impairment, tax",
        _RISK_ITEMS,
        4,
    ),
    TargetedQuery(
        "legal and regulatory risks: litigation, investigations, government regulation, "
        "compliance, intellectual property",
        _RISK_ITEMS,
        4,
    ),
    TargetedQuery(
        "operational risks: supply chain, manufacturing, cybersecurity, data privacy, "
        "key personnel",
        _RISK_ITEMS,
        4,
    ),
    TargetedQuery(
        "market risks: competition, demand, macroeconomic and geopolitical conditions, "
        "pricing pressure",
        _RISK_ITEMS,
        4,
    ),
    TargetedQuery(
        "governance risks: internal controls, management and board, shareholder rights, "
        "anti-takeover provisions",
        _RISK_ITEMS,
        4,
    ),
)


class SnapshotResult(BaseModel):
    ticker: str
    fiscal_year: int
    snapshot: CompanySnapshot
    checks: list[CitationCheck]
    chunks: list[Chunk]
    cached: bool = False  # the model's output came from the result cache

    @property
    def verified(self) -> bool:
        return bool(self.checks) and all(c.verified for c in self.checks)


class RiskFinding(BaseModel):
    flag: RiskFlag
    checks: list[CitationCheck]


class RisksResult(BaseModel):
    ticker: str
    fiscal_year: int
    risks: list[RiskFinding]
    chunks: list[Chunk]
    cached: bool = False


class MemoResult(BaseModel):
    ticker: str
    fiscal_year: int
    memo: DiligenceMemo
    markdown: str
    cached: bool = False


class Analysis(BaseModel):
    snapshot: SnapshotResult
    risks: RisksResult
    memo: MemoResult
    trace_id: str
    stages: list[StageEvent]
    usage: Usage

    @property
    def cached(self) -> bool:
        """True when no model call was made: all three outputs came from the cache."""
        return self.snapshot.cached and self.risks.cached and self.memo.cached


def render_memo(memo: DiligenceMemo, snapshot: SnapshotResult, risks: RisksResult) -> str:
    verified_risks = sum(r.flag.verified for r in risks.risks)
    verified_quotes = sum(c.verified for c in snapshot.checks)
    lines = [
        f"# Diligence memo: {snapshot.snapshot.name} ({snapshot.ticker}), "
        f"fiscal {snapshot.fiscal_year} 10-K",
        "",
        "## Overview",
        memo.overview,
        "",
        "## Key Risks",
        *(f"- {r}" for r in memo.key_risks),
        "",
        "## Open Questions",
        *(f"- {q}" for q in memo.open_questions),
        "",
        "## Recommendation",
        memo.recommendation,
        "",
        f"_Written from verified findings only: {verified_risks} of {len(risks.risks)} risk "
        f"flags verified; {verified_quotes} of {len(snapshot.checks)} snapshot quotes verified._",
    ]
    return "\n".join(lines) + "\n"


class Agents:
    def __init__(
        self,
        *,
        retriever: Retriever,
        llm: LLMClient,
        answer_pipeline: AnswerPipeline,
        prompts: PromptLibrary,
        extraction_effort: ReasoningEffort,
        analysis_effort: ReasoningEffort,
        rerank_candidates: int = 30,
        cache: LLMResultCache | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.answer_pipeline = answer_pipeline
        self.prompts = prompts
        self.extraction_effort = extraction_effort
        self.analysis_effort = analysis_effort
        # Agents run several sub-queries, so each reranks fewer candidates than a question does.
        self.rerank_candidates = rerank_candidates
        self.cache = cache

    def _key(
        self,
        kind: str,
        request: str,
        ticker: str,
        year: int,
        prompt: Prompt,
        effort: ReasoningEffort,
        *,
        chunks: Sequence[Chunk] = (),
        inputs: str = "",
    ) -> CacheKey:
        return CacheKey(
            kind=kind,
            question=request,
            filters=Filters(ticker=ticker, fiscal_year=year),
            chunk_ids=tuple(c.chunk_id for c in chunks),
            prompt=prompt.fingerprint,
            effort=effort,
            inputs=inputs,
        )

    def _gather(
        self, trace: Trace, ticker: str, year: int, queries: Sequence[TargetedQuery]
    ) -> list[Chunk]:
        """Run each sub-query against its Items and merge the results, first-seen order."""
        chunks: dict[str, Chunk] = {}
        with trace.stage("gather", queries=len(queries)) as info:
            for q in queries:
                filters = Filters(ticker=ticker, fiscal_year=year, items=list(q.items))
                result = self.retriever.retrieve(
                    q.query, filters, top_n=q.top_n, rerank_candidates=self.rerank_candidates
                )
                for hit in result.chunks:
                    chunks.setdefault(hit.chunk.chunk_id, hit.chunk)
            info["chunks"] = len(chunks)
        if not chunks:
            raise RetrievalError(f"No indexed chunks for {ticker} fiscal {year}. Ingest it first.")
        return list(chunks.values())

    def extract_snapshot(self, ticker: str, fiscal_year: int) -> SnapshotResult:
        prompt = self.prompts.get("snapshot")
        with start_trace("snapshot") as trace:
            chunks = self._gather(trace, ticker, fiscal_year, SNAPSHOT_QUERIES)
            request = f"Task: extract the company snapshot for {ticker}, fiscal year {fiscal_year}."
            with (
                trace.stage("generate", agent="snapshot", prompt=prompt.id, chunks=len(chunks)),
                structlog.contextvars.bound_contextvars(call="extract_snapshot", prompt=prompt.id),
            ):
                key = self._key(
                    "snapshot",
                    request,
                    ticker,
                    fiscal_year,
                    prompt,
                    self.extraction_effort,
                    chunks=chunks,
                )
                snapshot, cached = cached_parse(
                    self.cache,
                    key,
                    CompanySnapshot,
                    lambda: self.llm.parse(
                        system=prompt.text,
                        user=user_message(render_context(chunks), request),
                        schema=CompanySnapshot,
                        effort=self.extraction_effort,
                    ),
                )
            with trace.stage("verify", agent="snapshot") as info:
                checks = check_citations(snapshot.citations, {c.chunk_id: c for c in chunks})
                info["citations"] = len(checks)
                info["verified"] = sum(c.verified for c in checks)
        return SnapshotResult(
            ticker=ticker,
            fiscal_year=fiscal_year,
            snapshot=snapshot,
            checks=checks,
            chunks=chunks,
            cached=cached,
        )

    def find_risks(self, ticker: str, fiscal_year: int) -> RisksResult:
        prompt = self.prompts.get("risks")
        with start_trace("risks") as trace:
            chunks = self._gather(trace, ticker, fiscal_year, RISK_QUERIES)
            request = f"Task: identify the risk flags for {ticker}, fiscal year {fiscal_year}."
            with (
                trace.stage("generate", agent="risks", prompt=prompt.id, chunks=len(chunks)),
                structlog.contextvars.bound_contextvars(call="find_risks", prompt=prompt.id),
            ):
                key = self._key(
                    "risks",
                    request,
                    ticker,
                    fiscal_year,
                    prompt,
                    self.analysis_effort,
                    chunks=chunks,
                )
                drafts, cached = cached_parse(
                    self.cache,
                    key,
                    RiskFlagDrafts,
                    lambda: self.llm.parse(
                        system=prompt.text,
                        user=user_message(render_context(chunks), request),
                        schema=RiskFlagDrafts,
                        effort=self.analysis_effort,
                    ),
                )
            by_id = {c.chunk_id: c for c in chunks}
            with trace.stage("verify", agent="risks") as info:
                findings = [
                    RiskFinding(
                        flag=verify_risk_flag(d, by_id), checks=check_citations(d.citations, by_id)
                    )
                    for d in drafts.risks
                ]
                info["risks"] = len(findings)
                info["verified"] = sum(f.flag.verified for f in findings)
        return RisksResult(
            ticker=ticker, fiscal_year=fiscal_year, risks=findings, chunks=chunks, cached=cached
        )

    def answer(self, question: str, filters: Filters | None = None) -> AnswerResult:
        return self.answer_pipeline.run(question, filters)

    def write_memo(self, snapshot: SnapshotResult, risks: RisksResult) -> MemoResult:
        prompt = self.prompts.get("memo")
        snap = snapshot.snapshot.model_dump(exclude={"citations"})
        snap["citations_verified"] = (
            f"{sum(c.verified for c in snapshot.checks)} of {len(snapshot.checks)}"
        )
        verified = [r.flag for r in risks.risks if r.flag.verified]
        unverified = [r.flag for r in risks.risks if not r.flag.verified]
        context = "\n".join(
            [
                "<context>",
                f"<snapshot>{neutralize(_json(snap))}</snapshot>",
                f"<verified_risks>{neutralize(_risks_json(verified))}</verified_risks>",
                f"<unverified_risks>{neutralize(_risks_json(unverified))}</unverified_risks>",
                "</context>",
            ]
        )
        request = (
            f"Task: write the diligence memo for {snapshot.ticker}, "
            f"fiscal year {snapshot.fiscal_year}."
        )
        with (
            start_trace("memo") as trace,
            trace.stage("generate", agent="memo", prompt=prompt.id, risks=len(verified)),
            structlog.contextvars.bound_contextvars(call="write_memo", prompt=prompt.id),
        ):
            key = self._key(
                "memo",
                request,
                snapshot.ticker,
                snapshot.fiscal_year,
                prompt,
                self.analysis_effort,
                inputs=hash_text(context),
            )
            memo, cached = cached_parse(
                self.cache,
                key,
                DiligenceMemo,
                lambda: self.llm.parse(
                    system=prompt.text,
                    user=user_message(context, request),
                    schema=DiligenceMemo,
                    effort=self.analysis_effort,
                ),
            )
        return MemoResult(
            ticker=snapshot.ticker,
            fiscal_year=snapshot.fiscal_year,
            memo=memo,
            markdown=render_memo(memo, snapshot, risks),
            cached=cached,
        )

    def analyze(self, ticker: str, fiscal_year: int) -> Analysis:
        """Snapshot, risks and memo for one filing, in one trace."""
        with start_trace("analyze") as trace:
            snapshot = self.extract_snapshot(ticker, fiscal_year)
            risks = self.find_risks(ticker, fiscal_year)
            memo = self.write_memo(snapshot, risks)
            return Analysis(
                snapshot=snapshot,
                risks=risks,
                memo=memo,
                trace_id=trace.trace_id,
                stages=list(trace.events),
                usage=replace(trace.usage),
            )


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False)


def _risks_json(flags: list[RiskFlag]) -> str:
    return _json([f.model_dump(include={"category", "severity", "summary"}) for f in flags])
