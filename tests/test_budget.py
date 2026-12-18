"""Per-request token budget around the LLMClient port."""

import pytest

from core.budget import BudgetedLLMClient, token_budget
from core.errors import BudgetExceededError
from core.schemas import Answer
from core.tokens import count_tokens
from core.tracing import start_trace
from tests.fakes import FakeLLMClient

MODEL = "gpt-6-luna"
SYSTEM = "Answer only from the provided context."
USER = "<context>\n</context>\n\nQuestion: what were total net sales?"
ANSWER = Answer(answer="Not found in the filings.", found=False, citations=[])
ESTIMATE = count_tokens(SYSTEM + USER, MODEL)


def call(llm: BudgetedLLMClient) -> Answer:
    return llm.parse(system=SYSTEM, user=USER, schema=Answer, effort="low")


def test_no_budget_passes_every_call_through() -> None:
    inner = FakeLLMClient([ANSWER])
    assert call(BudgetedLLMClient(inner, tokenizer_model=MODEL)) == ANSWER
    assert len(inner.calls) == 1


def test_call_within_the_budget_is_made() -> None:
    inner = FakeLLMClient([ANSWER])
    with token_budget(ESTIMATE):
        assert call(BudgetedLLMClient(inner, tokenizer_model=MODEL)) == ANSWER


def test_call_over_the_budget_is_refused_before_it_is_made() -> None:
    inner = FakeLLMClient([ANSWER])
    with (
        token_budget(ESTIMATE - 1),
        pytest.raises(BudgetExceededError, match="REQUEST_TOKEN_BUDGET"),
    ):
        call(BudgetedLLMClient(inner, tokenizer_model=MODEL))
    assert inner.calls == []


def test_tokens_already_spent_in_the_request_count() -> None:
    inner = FakeLLMClient([ANSWER, ANSWER], tokens=(1000, 100))
    llm = BudgetedLLMClient(inner, tokenizer_model=MODEL)
    with token_budget(1100 + ESTIMATE - 1), start_trace("request"):
        call(llm)  # spends 1,100 tokens (the fake's usage)
        with pytest.raises(BudgetExceededError, match="1,100 spent"):
            call(llm)
    assert len(inner.calls) == 1


def test_budget_ends_with_its_block() -> None:
    inner = FakeLLMClient([ANSWER])
    with token_budget(1):
        pass
    assert call(BudgetedLLMClient(inner, tokenizer_model=MODEL)) == ANSWER
