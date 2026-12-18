"""Long-context baseline: answer from one whole filing, with no retrieval.

Depends on the `LLMClient` port. Kept as an evaluation baseline for the ablation, not the main path.

Each non-empty PDF page becomes one context entry: a `Chunk` whose page range is that single page.
The model therefore gets the same answer prompt, `<context>` layout, `Answer` schema and citation
verifier as the RAG path, so the only thing the ablation varies is what goes into `<context>`.
The filing comes first in the user message and the question last, so repeated questions about the
same filing share a long prompt prefix. That alone is not enough for a cache hit: the filing is
passed as the `prefix` of `LLMClient.parse`, which marks where it ends, so the next question
about the same filing can read it from the cache (see adapters/openai_llm.py).
"""

from dataclasses import replace

import structlog
from pydantic import BaseModel

from core.domain import Chunk, Filing, ReasoningEffort
from core.errors import DocumentTooLargeError
from core.pipelines.answer_pipeline import NOT_FOUND, AnswerStatus, answer_status
from core.ports import LLMClient
from core.prompts import PromptLibrary, render_context, user_message_parts
from core.schemas import Answer
from core.tokens import count_tokens
from core.tracing import StageEvent, Usage, start_trace
from core.verify import CitationCheck, check_citations


class LongContextResult(BaseModel):
    question: str
    ticker: str
    fiscal_year: int
    answer: Answer
    status: AnswerStatus
    checks: list[CitationCheck]
    context_tokens: int
    prompt_id: str
    trace_id: str
    stages: list[StageEvent]
    usage: Usage


def page_chunks(filing: Filing) -> list[Chunk]:
    """One single-page chunk per non-empty page, with an ID the model can cite."""
    return [
        Chunk(
            chunk_id=f"{filing.ticker}-{filing.fiscal_year}-p{p.page}",
            ticker=filing.ticker,
            company=filing.company,
            form=filing.form,
            fiscal_year=filing.fiscal_year,
            item="page",
            page_start=p.page,
            page_end=p.page,
            text=p.text.strip(),
        )
        for p in filing.pages
        if p.text.strip()
    ]


class LongContextPipeline:
    def __init__(
        self,
        *,
        llm: LLMClient,
        prompts: PromptLibrary,
        effort: ReasoningEffort,
        model: str,
        max_doc_tokens: int,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.effort = effort
        self.model = model
        self.max_doc_tokens = max_doc_tokens

    def run(self, question: str, filing: Filing) -> LongContextResult:
        """Answer `question` from the whole `filing`. Raises DocumentTooLargeError if the filing
        is over MAX_DOC_TOKENS, before any call is made."""
        prompt = self.prompts.get("answer")
        chunks = page_chunks(filing)
        context = render_context(chunks)
        tokens = count_tokens(context, self.model)
        if tokens > self.max_doc_tokens:
            raise DocumentTooLargeError(tokens, self.max_doc_tokens)

        with start_trace("long_context") as trace:
            with (
                trace.stage("generate", prompt=prompt.id, pages=len(chunks), tokens=tokens) as info,
                structlog.contextvars.bound_contextvars(call="long_context", prompt=prompt.id),
            ):
                document, request = user_message_parts(context, f"Question: {question}")
                answer = self.llm.parse(
                    system=prompt.text,
                    user=request,
                    schema=Answer,
                    effort=self.effort,
                    prefix=document,
                )
                info["found"] = answer.found
                info["citations"] = len(answer.citations)

            if not answer.found:
                answer = Answer(answer=NOT_FOUND, found=False, citations=[])

            with trace.stage("verify", citations=len(answer.citations)) as info:
                checks = check_citations(answer.citations, {c.chunk_id: c for c in chunks})
                status = answer_status(answer, checks)
                info["verified"] = sum(c.verified for c in checks)
                info["status"] = status

            return LongContextResult(
                question=question,
                ticker=filing.ticker,
                fiscal_year=filing.fiscal_year,
                answer=answer,
                status=status,
                checks=checks,
                context_tokens=tokens,
                prompt_id=prompt.id,
                trace_id=trace.trace_id,
                stages=list(trace.events),
                usage=replace(trace.usage),  # a copy: the trace may go on
            )
