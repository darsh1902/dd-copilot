"""Long-context baseline over fakes: one entry per page, verification, not-found, budget."""

import pytest

from core.domain import Citation, Filing, Page
from core.errors import DocumentTooLargeError
from core.pipelines.answer_pipeline import NOT_FOUND
from core.pipelines.long_context_pipeline import LongContextPipeline, page_chunks
from core.schemas import Answer
from tests.fakes import FakeLLMClient
from tests.rigs import PROMPTS

# Invented test data for a fictional company.
QUOTE = "a disruption at our single supplier of widgets could halt production"
FILING = Filing(
    ticker="ACME",
    company="Acme Corp.",
    form="10-K",
    fiscal_year=2026,
    pages=[
        Page(page=1, text="Annual report of Acme Corp."),
        Page(page=2, text="   "),
        Page(page=3, text=f"Risk factors. We rely on one supplier, and {QUOTE}."),
    ],
)


def pipeline(llm: FakeLLMClient, max_doc_tokens: int = 100_000) -> LongContextPipeline:
    return LongContextPipeline(
        llm=llm, prompts=PROMPTS, effort="low", model="gpt-4o", max_doc_tokens=max_doc_tokens
    )


def test_page_chunks_skip_empty_pages() -> None:
    chunks = page_chunks(FILING)
    assert [c.chunk_id for c in chunks] == ["ACME-2026-p1", "ACME-2026-p3"]
    assert all(c.page_start == c.page_end for c in chunks)


def test_whole_filing_in_context_and_citation_verified() -> None:
    cite = Citation(chunk_id="ACME-2026-p3", page=3, quote=QUOTE)
    llm = FakeLLMClient([Answer(answer="One supplier.", found=True, citations=[cite])])
    result = pipeline(llm).run("What supplier risk?", FILING)

    assert result.status == "verified"
    assert [e.stage for e in result.stages] == ["generate", "verify"]
    assert result.usage.llm_calls == 1
    [call] = llm.calls
    assert call.message.index("ACME-2026-p1") < call.message.index("ACME-2026-p3")
    assert call.message.rstrip().endswith("Question: What supplier risk?")


def test_filing_is_the_cacheable_prefix_and_the_question_comes_after_it() -> None:
    cite = Citation(chunk_id="ACME-2026-p3", page=3, quote=QUOTE)
    llm = FakeLLMClient([Answer(answer="x", found=True, citations=[cite])] * 2)
    lc = pipeline(llm)
    lc.run("What supplier risk?", FILING)
    lc.run("Who is the auditor?", FILING)

    first, second = llm.calls
    # The whole filing is the prefix, identical for both questions, so the second call can
    # read it from the provider's cache; only the part after it differs.
    assert first.prefix == second.prefix
    assert first.prefix.startswith("<context>") and first.prefix.rstrip().endswith("</context>")
    assert QUOTE in first.prefix
    assert "Question" not in first.prefix
    assert first.user == "Question: What supplier risk?"
    assert second.user == "Question: Who is the auditor?"
    assert first.system == second.system


def test_wrong_page_is_not_verified() -> None:
    cite = Citation(chunk_id="ACME-2026-p1", page=1, quote=QUOTE)
    llm = FakeLLMClient([Answer(answer="One supplier.", found=True, citations=[cite])])
    assert pipeline(llm).run("What supplier risk?", FILING).status == "unverified"


def test_not_found_drops_citations() -> None:
    cite = Citation(chunk_id="ACME-2026-p3", page=3, quote=QUOTE)
    llm = FakeLLMClient([Answer(answer="unclear", found=False, citations=[cite])])
    result = pipeline(llm).run("What is the CEO's salary?", FILING)
    assert result.status == "not_found"
    assert result.answer == Answer(answer=NOT_FOUND, found=False, citations=[])


def test_over_budget_raises_before_calling_the_model() -> None:
    llm = FakeLLMClient([])
    with pytest.raises(DocumentTooLargeError):
        pipeline(llm, max_doc_tokens=5).run("anything", FILING)
    assert llm.calls == []
