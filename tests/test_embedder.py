"""OpenAI embeddings adapter, using FakeOpenAI in place of the SDK client. No network calls."""

from typing import Any, cast

import httpx2 as httpx  # openai>=3 uses httpx2
import pytest
import structlog
from openai import BadRequestError, OpenAI, RateLimitError
from pydantic import SecretStr

from adapters.openai_embedder import OpenAIEmbedder
from core.config import Settings
from core.errors import LLMError
from core.ports import Embedder
from core.tracing import start_trace
from tests.fakes import FakeEmbedder, FakeOpenAI

REQUEST = httpx.Request("POST", "https://api.openai.com/v1/embeddings")


def status_error(cls: type[Exception], code: int) -> Exception:
    return cls("err", response=httpx.Response(code, request=REQUEST), body=None)  # type: ignore[call-arg]


def embedder(fake: FakeOpenAI, **overrides: Any) -> OpenAIEmbedder:
    base: dict[str, Any] = {"openai_api_key": SecretStr("test-key"), "max_attempts": 3}
    base.update(overrides)
    return OpenAIEmbedder(Settings(_env_file=None, **base), cast(OpenAI, fake))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)


def test_returns_vectors_in_input_order() -> None:
    fake = FakeOpenAI()
    texts = ["first text", "second text", "third text"]
    vectors = embedder(fake).embed(texts)
    # The fake returns data reversed; the adapter must reorder by `index`.
    assert vectors == FakeEmbedder(dim=8).embed(texts)
    [call] = fake.embeddings.calls
    assert call["model"] == "text-embedding-3-small"
    assert call["timeout"] == 120.0


def test_batches_requests() -> None:
    fake = FakeOpenAI()
    texts = [f"text {i}" for i in range(250)]
    e: Embedder = embedder(fake, embedding_batch_size=100)
    assert len(e.embed(texts)) == 250
    assert [len(c["input"]) for c in fake.embeddings.calls] == [100, 100, 50]


def test_retries_rate_limits() -> None:
    fake = FakeOpenAI(embedding_errors=[status_error(RateLimitError, 429)])
    assert len(embedder(fake).embed(["text"])) == 1
    assert len(fake.embeddings.calls) == 2


def test_does_not_retry_bad_requests_and_wraps_errors() -> None:
    fake = FakeOpenAI(embedding_errors=[status_error(BadRequestError, 400)])
    with pytest.raises(LLMError, match="1 attempt"):
        embedder(fake).embed(["text"])
    assert len(fake.embeddings.calls) == 1


def test_logs_tokens_and_cost_and_tracks_totals() -> None:
    fake = FakeOpenAI()
    e = embedder(fake, embedding_cost_per_mtok=0.02)
    with structlog.testing.capture_logs() as logs:
        e.embed(["one two three", "four five"])
    [line] = [x for x in logs if x["event"] == "embedding_call"]
    assert line["tokens"] == 5
    assert line["est_cost_usd"] == 5 * 0.02 / 1_000_000
    assert (e.totals.requests, e.totals.texts, e.totals.tokens) == (1, 2, 5)


def test_tokens_and_cost_are_added_to_the_current_trace() -> None:
    emb = embedder(FakeOpenAI(), embedding_cost_per_mtok=0.5)
    with start_trace("t") as trace:
        emb.embed(["supply chain risk", "currency risk"])
    assert trace.usage.embedding_tokens == 5  # FakeOpenAI counts words
    assert trace.usage.cost == pytest.approx(5 * 0.5 / 1e6)
    assert trace.usage.llm_calls == 0


def test_empty_input_makes_no_request() -> None:
    fake = FakeOpenAI()
    assert embedder(fake).embed([]) == []
    assert fake.embeddings.calls == []
