"""Per-request token budget for LLM calls.

`BudgetedLLMClient` wraps an `LLMClient`. Inside `with token_budget(limit):`, before each call
it estimates the call's input tokens (tiktoken; see `core.tokens`) and adds the LLM tokens the
request has already spent (input + output, from the current trace). If the sum is over
`limit`, it raises `BudgetExceededError` and the call is not made. Outside `token_budget`
(scripts, the ablation) it passes every call straight through.

The check runs before a call, when its output size is not yet known, so a request can end at
most one call's output over the limit. The API opens a budget around each request.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

import structlog
from pydantic import BaseModel

from core.domain import ReasoningEffort
from core.errors import BudgetExceededError
from core.ports import LLMClient
from core.tokens import count_tokens
from core.tracing import current_trace

log = structlog.get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

_limit: ContextVar[int | None] = ContextVar("dd_copilot_token_budget", default=None)


@contextmanager
def token_budget(limit: int | None) -> Iterator[None]:
    """Limit the LLM tokens spent inside the block (None: no limit)."""
    token = _limit.set(limit)
    try:
        yield
    finally:
        _limit.reset(token)


def spent_tokens() -> int:
    """LLM tokens (input + output) recorded in the current trace so far."""
    trace = current_trace()
    return trace.usage.input_tokens + trace.usage.output_tokens if trace else 0


class BudgetedLLMClient:
    """Implements `core.ports.LLMClient` by delegating to `inner` within the active budget."""

    def __init__(self, inner: LLMClient, *, tokenizer_model: str) -> None:
        self.inner = inner
        self.tokenizer_model = tokenizer_model

    def parse(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        effort: ReasoningEffort,
        prefix: str = "",
    ) -> T:
        limit = _limit.get()
        if limit is not None:
            estimate = count_tokens(system + prefix + user, self.tokenizer_model)
            spent = spent_tokens()
            if spent + estimate > limit:
                log.warning("token_budget_exceeded", limit=limit, spent=spent, next_call=estimate)
                raise BudgetExceededError(
                    f"This request would use about {spent + estimate:,} LLM tokens "
                    f"({spent:,} spent, about {estimate:,} for the next call), over the "
                    f"per-request budget of {limit:,} (REQUEST_TOKEN_BUDGET)."
                )
        return self.inner.parse(
            system=system, user=user, schema=schema, effort=effort, prefix=prefix
        )
