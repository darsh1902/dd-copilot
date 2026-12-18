"""Answer pipeline: filters -> retrieve -> generate -> verify.

Depends on the `LLMClient` and `KeywordIndex` ports and on `core.retrieval.Retriever`.

1. Filters: if the caller gives none, ticker and fiscal year are inferred from the question
   with rules (`core.filters`), matched against the filings the index holds. Unless the filters
   fix one ticker, a question about several companies (two or more named, or "compare",
   "all three", ...) is searched once per company (`core.filters.search_companies`).
2. Retrieve: the configured retrieval mode; the top chunks become the context.
   If nothing is retrieved, the answer is "not found" and the model is not called.
3. Generate: the model answers from the `<context>` block only, citing chunk_ids. With a result
   cache (`core.cache`), an earlier answer to the same question over the same chunks, filters
   and prompt version is reused instead (`cached` is then True).
4. Verify: every citation is checked against the chunk it cites (`core.verify`). The answer's
   `status` says how much of it was verified; callers must show unverified answers as such.

Each stage logs a trace event; the result carries the trace ID, stage timings and usage.
"""

from dataclasses import replace
from typing import Literal

import structlog
from pydantic import BaseModel

from core.cache import CacheKey, LLMResultCache, cached_parse
from core.domain import Filters, ReasoningEffort
from core.filters import infer_filters, search_companies
from core.ports import KeywordIndex, LLMClient
from core.prompts import PromptLibrary, render_context, user_message
from core.retrieval import RetrievalResult, Retriever
from core.schemas import Answer
from core.tracing import StageEvent, Usage, start_trace
from core.verify import CitationCheck, check_citations

AnswerStatus = Literal["verified", "partially_verified", "unverified", "not_found"]
FilterSource = Literal["caller", "inferred", "none"]

NOT_FOUND = "Not found in the filings."


class AnswerResult(BaseModel):
    question: str
    filters: Filters | None
    filter_source: FilterSource
    companies: list[str]  # tickers searched one at a time; empty for one global search
    answer: Answer
    status: AnswerStatus
    checks: list[CitationCheck]
    retrieval: RetrievalResult
    prompt_id: str
    trace_id: str
    stages: list[StageEvent]
    usage: Usage
    cached: bool = False  # the model's answer came from the result cache


def answer_status(answer: Answer, checks: list[CitationCheck]) -> AnswerStatus:
    """verified: found, cited, and every citation checks out. partially_verified: some do.
    unverified: found but no citation checks out (or none given). not_found: found is False."""
    if not answer.found:
        return "not_found"
    passed = sum(c.verified for c in checks)
    if checks and passed == len(checks):
        return "verified"
    return "partially_verified" if passed else "unverified"


class AnswerPipeline:
    def __init__(
        self,
        *,
        retriever: Retriever,
        llm: LLMClient,
        keyword_index: KeywordIndex,
        prompts: PromptLibrary,
        effort: ReasoningEffort,
        cache: LLMResultCache | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.keyword_index = keyword_index
        self.prompts = prompts
        self.effort = effort
        self.cache = cache

    def run(self, question: str, filters: Filters | None = None) -> AnswerResult:
        prompt = self.prompts.get("answer")
        with start_trace("answer") as trace:
            source: FilterSource = "caller"
            with trace.stage("filters") as info:
                catalog = self.keyword_index.catalog()
                if filters is None:
                    filters = infer_filters(question, catalog)
                    source = "inferred" if filters else "none"
                companies = search_companies(question, filters, catalog)
                info["source"] = source
                info["ticker"] = filters.ticker if filters else None
                info["fiscal_year"] = filters.fiscal_year if filters else None
                info["companies"] = ",".join(companies) or None

            retrieval = self.retriever.retrieve(question, filters, companies=companies)
            chunks = [h.chunk for h in retrieval.chunks]

            cached = False
            if not chunks:
                answer = Answer(answer=NOT_FOUND, found=False, citations=[])
            else:
                key = CacheKey(
                    kind="answer",
                    question=question,
                    filters=filters,
                    chunk_ids=tuple(c.chunk_id for c in chunks),
                    prompt=prompt.fingerprint,
                    effort=self.effort,
                )
                with (
                    trace.stage("generate", prompt=prompt.id, chunks=len(chunks)) as info,
                    structlog.contextvars.bound_contextvars(call="answer", prompt=prompt.id),
                ):
                    answer, cached = cached_parse(
                        self.cache,
                        key,
                        Answer,
                        lambda: self.llm.parse(
                            system=prompt.text,
                            user=user_message(render_context(chunks), f"Question: {question}"),
                            schema=Answer,
                            effort=self.effort,
                        ),
                    )
                    info["cached"] = cached
                    info["found"] = answer.found
                    info["citations"] = len(answer.citations)

            if not answer.found:
                # One wording for "not found", and no citations: there is nothing to support.
                answer = Answer(answer=NOT_FOUND, found=False, citations=[])

            with trace.stage("verify", citations=len(answer.citations)) as info:
                checks = check_citations(answer.citations, {c.chunk_id: c for c in chunks})
                status = answer_status(answer, checks)
                info["verified"] = sum(c.verified for c in checks)
                info["status"] = status

            return AnswerResult(
                question=question,
                filters=filters,
                filter_source=source,
                companies=retrieval.companies,
                answer=answer,
                status=status,
                checks=checks,
                retrieval=retrieval,
                prompt_id=prompt.id,
                trace_id=trace.trace_id,
                stages=list(trace.events),
                usage=replace(trace.usage),  # a copy: the trace may go on
                cached=cached,
            )
