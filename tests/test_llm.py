"""OpenAI LLM adapter tests, using FakeOpenAI in place of the SDK client. No network calls."""

from typing import Any, cast

import httpx2 as httpx  # openai>=3 uses httpx2
import pytest
import structlog
from openai import APITimeoutError, BadRequestError, InternalServerError, OpenAI, RateLimitError
from pydantic import SecretStr

from adapters.openai_llm import OpenAILLMClient, build_input, estimate_cost
from core.config import Settings
from core.errors import EmptyResponseError, LLMError
from core.ports import LLMClient
from core.schemas import Answer
from core.tracing import start_trace
from tests.fakes import FakeOpenAI, FakeParsedResponse, make_usage

ANSWER = Answer(answer="x", found=True, citations=[])
REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")


def settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {"openai_api_key": SecretStr("test-key"), "max_attempts": 3}
    base.update(overrides)
    return Settings(_env_file=None, **base)


def status_error(cls: type[Exception], code: int) -> Exception:
    return cls("err", response=httpx.Response(code, request=REQUEST), body=None)  # type: ignore[call-arg]


def adapter(fake: FakeOpenAI, **overrides: Any) -> OpenAILLMClient:
    return OpenAILLMClient(settings(**overrides), cast(OpenAI, fake))


def call(llm: LLMClient) -> Answer:
    return llm.parse(system="sys", user="question", schema=Answer, effort="low")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)


def test_sends_system_as_instructions_and_returns_parsed_output() -> None:
    fake = FakeOpenAI(FakeParsedResponse(ANSWER))
    llm = adapter(fake)

    assert call(llm) == ANSWER
    [kwargs] = fake.responses.calls
    assert kwargs["model"] == "gpt-6-luna"
    assert kwargs["instructions"] == "sys"
    assert kwargs["input"] == "question"
    assert kwargs["reasoning"] == {"effort": "low"}
    assert kwargs["text_format"] is Answer
    assert kwargs["timeout"] == 120.0


def test_prefix_is_a_separate_block_ending_in_a_cache_breakpoint() -> None:
    fake = FakeOpenAI(FakeParsedResponse(ANSWER))
    adapter(fake).parse(
        system="sys", user="Question: q?", schema=Answer, effort="low", prefix="<context>doc"
    )
    [kwargs] = fake.responses.calls
    assert kwargs["instructions"] == "sys"
    assert kwargs["input"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "<context>doc",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                },
                {"type": "input_text", "text": "Question: q?"},
            ],
        }
    ]


def test_no_prefix_sends_plain_text_without_breakpoints() -> None:
    assert build_input("question") == "question"
    assert build_input("question", prefix="") == "question"


def test_tracks_usage_totals() -> None:
    fake = FakeOpenAI(FakeParsedResponse(ANSWER), FakeParsedResponse(ANSWER))
    llm = adapter(fake, input_cost_per_mtok=1.0, output_cost_per_mtok=1.0)
    call(llm)
    call(llm)
    assert llm.totals.calls == 2
    assert llm.totals.input_tokens == 2000
    assert llm.totals.output_tokens == 200
    assert llm.totals.cost_known
    assert llm.totals.cost_usd == pytest.approx(2 * 1100 / 1e6)


def test_missing_usage_marks_cost_unknown() -> None:
    llm = adapter(FakeOpenAI(FakeParsedResponse(ANSWER, usage=None)))
    call(llm)
    assert not llm.totals.cost_known


def test_usage_is_added_to_the_current_trace() -> None:
    fake = FakeOpenAI(
        FakeParsedResponse(ANSWER, usage=make_usage(inp=1000, cached=400, out=50)),
        FakeParsedResponse(ANSWER, usage=None),
    )
    llm = adapter(fake, input_cost_per_mtok=1.0, output_cost_per_mtok=1.0)
    with start_trace("t") as trace:
        call(llm)
    assert trace.usage.llm_calls == 1
    assert (trace.usage.input_tokens, trace.usage.cached_tokens) == (1000, 400)
    assert trace.usage.output_tokens == 50
    assert trace.usage.cost == pytest.approx(1050 / 1e6)
    with start_trace("t2") as trace2:
        call(llm)  # no usage reported: counted, cost unknown
    assert trace2.usage.llm_calls == 1 and trace2.usage.cost is None


def test_log_line_carries_contextvar_call_label() -> None:
    llm = adapter(FakeOpenAI(FakeParsedResponse(ANSWER)))
    merge = structlog.contextvars.merge_contextvars
    with (
        structlog.testing.capture_logs(processors=[merge]) as logs,
        structlog.contextvars.bound_contextvars(call="answer"),
    ):
        call(llm)

    [line] = [e for e in logs if e["event"] == "llm_call"]
    assert line["call"] == "answer"
    assert line["input_tokens"] == 1000
    assert line["attempts"] == 1


@pytest.mark.parametrize(
    "transient",
    [
        status_error(RateLimitError, 429),
        status_error(InternalServerError, 500),
        APITimeoutError(request=REQUEST),
    ],
    ids=["429", "500", "timeout"],
)
def test_retries_transient_errors_then_succeeds(transient: Exception) -> None:
    fake = FakeOpenAI(transient, FakeParsedResponse(ANSWER))
    assert call(adapter(fake)) == ANSWER
    assert len(fake.responses.calls) == 2


def test_bad_request_is_not_retried_and_is_wrapped() -> None:
    fake = FakeOpenAI(status_error(BadRequestError, 400))
    with pytest.raises(LLMError) as exc_info:
        call(adapter(fake))
    assert isinstance(exc_info.value.__cause__, BadRequestError)
    assert len(fake.responses.calls) == 1


def test_gives_up_after_max_attempts_and_wraps_error() -> None:
    fake = FakeOpenAI(*(status_error(RateLimitError, 429) for _ in range(3)))
    with pytest.raises(LLMError) as exc_info:
        call(adapter(fake))
    assert isinstance(exc_info.value.__cause__, RateLimitError)
    assert len(fake.responses.calls) == 3


def test_empty_output_raises() -> None:
    with pytest.raises(EmptyResponseError):
        call(adapter(FakeOpenAI(FakeParsedResponse(None))))


def test_cost_is_none_without_prices() -> None:
    assert estimate_cost(make_usage(), settings()) is None


def test_cost_uses_cached_price() -> None:
    s = settings(input_cost_per_mtok=2.0, cached_input_cost_per_mtok=0.5, output_cost_per_mtok=8.0)
    cost = estimate_cost(make_usage(inp=1_000_000, cached=400_000, out=100_000), s)
    assert cost == pytest.approx(600_000 * 2.0 / 1e6 + 400_000 * 0.5 / 1e6 + 100_000 * 8.0 / 1e6)


def test_cached_price_falls_back_to_input_price() -> None:
    s = settings(input_cost_per_mtok=2.0, output_cost_per_mtok=8.0)
    cost = estimate_cost(make_usage(inp=1_000_000, cached=400_000, out=0), s)
    assert cost == pytest.approx(2.0)
