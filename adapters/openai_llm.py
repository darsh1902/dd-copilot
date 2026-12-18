"""OpenAI Responses API adapter for the `LLMClient` port.

Structured parsing, retries (429/5xx/timeouts only), a request timeout, and one structured log
line per call with token usage and estimated cost. Usage is also added to the current trace
(`core.tracing`), if one is open. OpenAI exceptions never leave this module:
they are wrapped in `LLMError`.

Prompt caching: OpenAI places one cache breakpoint by itself (an "implicit" one), and a later
call only reuses a prefix that ends at a breakpoint. When the caller passes a `prefix` (a whole
filing, repeated across questions), it is sent as its own content block marked with an explicit
`prompt_cache_breakpoint`, so a different question about the same filing still reads the
filing from the cache. Without that mark, the long-context baseline got no cache hits between
questions within a run (evals/results.md, v1 run).

The log line's call label comes from structlog contextvars, so the port stays vendor- and
logging-neutral. Callers bind it like this:

    with structlog.contextvars.bound_contextvars(call="extract_snapshot"):
        llm.parse(system=..., user=..., schema=CompanySnapshot, effort="low")
"""

import time
from dataclasses import dataclass
from typing import TypeVar

import structlog
from openai import OpenAI, OpenAIError
from openai.types.responses import (
    EasyInputMessageParam,
    ResponseInputParam,
    ResponseInputTextParam,
    ResponseUsage,
)
from openai.types.shared_params import Reasoning
from pydantic import BaseModel

from adapters.openai_retry import openai_retrying
from core.config import Settings
from core.domain import ReasoningEffort
from core.errors import EmptyResponseError, LLMError
from core.tracing import record_llm_usage, record_unpriced_llm_call

log = structlog.get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


@dataclass
class UsageTotals:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_known: bool = True  # False once any call's cost could not be priced


@dataclass
class CallUsage:
    input_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float | None = None


def estimate_cost(usage: ResponseUsage, settings: Settings) -> float | None:
    """USD cost from configured per-1M-token prices, or None if prices are not configured."""
    if settings.input_cost_per_mtok is None or settings.output_cost_per_mtok is None:
        return None
    cached = usage.input_tokens_details.cached_tokens
    cached_price = settings.cached_input_cost_per_mtok
    if cached_price is None:
        cached_price = settings.input_cost_per_mtok
    uncached = usage.input_tokens - cached
    return (
        uncached * settings.input_cost_per_mtok
        + cached * cached_price
        + usage.output_tokens * settings.output_cost_per_mtok
    ) / 1_000_000


def build_input(user: str, prefix: str = "") -> str | ResponseInputParam:
    """The Responses API `input`: the user text as is, or, with a prefix, one user message of
    two text blocks (`prefix`, then `user`) with a cache breakpoint at the end of the prefix."""
    if not prefix:
        return user
    cached: ResponseInputTextParam = {
        "type": "input_text",
        "text": prefix,
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }
    rest: ResponseInputTextParam = {"type": "input_text", "text": user}
    message: EasyInputMessageParam = {"role": "user", "content": [cached, rest]}
    return [message]


class OpenAILLMClient:
    """Implements `core.ports.LLMClient`. Built only by `core.container`."""

    def __init__(self, settings: Settings, client: OpenAI) -> None:
        self.settings = settings
        self.client = client
        self.totals = UsageTotals()

    def parse(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        effort: ReasoningEffort,
        prefix: str = "",
    ) -> T:
        """Call the model with a Pydantic output schema and return the parsed object.

        `system` goes first as `instructions` and should be identical across calls so prompt
        caching applies; `user` carries the question and any `<context>`-wrapped chunks.
        `prefix`, if given, comes before `user` and is marked as a reusable cache prefix.
        """
        # Typed as the SDK's TypedDict so mypy checks our ReasoningEffort against the SDK's
        # (tenacity passes kwargs through untyped, so the call below would not check it).
        reasoning: Reasoning = {"effort": effort}
        retrying = openai_retrying(self.settings.max_attempts, "llm_retry")
        start = time.perf_counter()
        try:
            response = retrying(
                self.client.responses.parse,
                model=self.settings.model_name,
                instructions=system,
                input=build_input(user, prefix),
                text_format=schema,
                reasoning=reasoning,
                timeout=self.settings.request_timeout_s,
            )
        except OpenAIError as exc:
            attempts = retrying.statistics.get("attempt_number")
            log.error("llm_call_failed", error=type(exc).__name__, attempts=attempts)
            raise LLMError(f"OpenAI call failed after {attempts} attempt(s): {exc}") from exc
        latency_ms = round((time.perf_counter() - start) * 1000)

        usage = self._record_usage(response.usage)
        log.info(
            "llm_call",
            model=self.settings.model_name,
            effort=effort,
            input_tokens=usage.input_tokens if usage else None,
            cached_tokens=usage.cached_tokens if usage else None,
            cache_write_tokens=usage.cache_write_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            reasoning_tokens=usage.reasoning_tokens if usage else None,
            est_cost_usd=usage.cost_usd if usage else None,
            latency_ms=latency_ms,
            attempts=retrying.statistics.get("attempt_number"),
        )

        parsed = response.output_parsed
        if not isinstance(parsed, schema):
            raise EmptyResponseError(f"{schema.__name__}: model returned no parseable output")
        return parsed

    def _record_usage(self, usage: ResponseUsage | None) -> CallUsage | None:
        if usage is None:
            self.totals.cost_known = False
            record_unpriced_llm_call()
            return None
        cost = estimate_cost(usage, self.settings)
        self.totals.calls += 1
        self.totals.input_tokens += usage.input_tokens
        self.totals.output_tokens += usage.output_tokens
        if cost is None:
            self.totals.cost_known = False
        else:
            self.totals.cost_usd += cost
        record_llm_usage(
            input_tokens=usage.input_tokens,
            cached_tokens=usage.input_tokens_details.cached_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.output_tokens_details.reasoning_tokens,
            cost_usd=cost,
        )
        return CallUsage(
            input_tokens=usage.input_tokens,
            cached_tokens=usage.input_tokens_details.cached_tokens,
            cache_write_tokens=usage.input_tokens_details.cache_write_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.output_tokens_details.reasoning_tokens,
            cost_usd=cost,
        )
