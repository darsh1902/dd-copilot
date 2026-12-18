"""Per-request tracing: one structured `trace` log event per pipeline stage, plus usage totals.

A trace is opened with `start_trace()` around one request (a question, an analysis). Inside it:

- `trace.stage("retrieve", ...)` times a stage and logs one `trace` event with its latency,
  the counts the stage sets, and the tokens and cost spent during it;
- adapters call `record_llm_usage` / `record_embedding_usage` after each API call. These add to
  the current trace's usage, if there is one, and do nothing otherwise.

The current trace lives in a contextvar, so ports keep their vendor-neutral signatures
(`LLMClient.parse` returns only the parsed object) and usage still reaches the trace. The trace
ID is also bound into structlog's contextvars, so every log line inside the request carries it.
"""

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

import structlog

log = structlog.get_logger(__name__)

TraceValue = str | int | float | bool | None


@dataclass
class Usage:
    """Tokens and estimated cost. `unpriced` counts calls whose cost could not be estimated
    (no prices configured, or no usage reported); while it is non-zero, the cost is unknown."""

    llm_calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    embedding_tokens: int = 0
    cost_usd: float = 0.0
    unpriced: int = 0

    def _add_cost(self, cost: float | None) -> None:
        if cost is None:
            self.unpriced += 1
        else:
            self.cost_usd += cost

    def minus(self, earlier: "Usage") -> "Usage":
        """Usage spent since `earlier` (a snapshot of this object)."""
        return Usage(
            llm_calls=self.llm_calls - earlier.llm_calls,
            input_tokens=self.input_tokens - earlier.input_tokens,
            cached_tokens=self.cached_tokens - earlier.cached_tokens,
            output_tokens=self.output_tokens - earlier.output_tokens,
            reasoning_tokens=self.reasoning_tokens - earlier.reasoning_tokens,
            embedding_tokens=self.embedding_tokens - earlier.embedding_tokens,
            cost_usd=self.cost_usd - earlier.cost_usd,
            unpriced=self.unpriced - earlier.unpriced,
        )

    @property
    def cost(self) -> float | None:
        """Estimated USD cost, or None if any call in it could not be priced."""
        return None if self.unpriced else self.cost_usd


def format_usage(usage: Usage, indent: str = "") -> str:
    """Two human-readable lines: tokens, then estimated cost (or why it is unknown)."""
    tokens = (
        f"{usage.llm_calls} LLM call(s): {usage.input_tokens:,} input tokens "
        f"({usage.cached_tokens:,} cached), {usage.output_tokens:,} output tokens "
        f"({usage.reasoning_tokens:,} reasoning); {usage.embedding_tokens:,} embedding tokens"
    )
    if usage.cost is None:
        cost = (
            "cost unknown: set INPUT_COST_PER_MTOK, OUTPUT_COST_PER_MTOK and "
            "EMBEDDING_COST_PER_MTOK in .env"
        )
    else:
        cost = (
            "estimated cost < $0.000001"
            if 0 < usage.cost < 0.000001
            else f"estimated cost ${usage.cost:.6f}"
        )
    return f"{tokens}\n{indent}{cost}"


@dataclass
class StageEvent:
    stage: str
    latency_ms: int
    counts: dict[str, TraceValue]
    usage: Usage


@dataclass
class Trace:
    name: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    usage: Usage = field(default_factory=Usage)
    events: list[StageEvent] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str, **counts: TraceValue) -> Iterator[dict[str, TraceValue]]:
        """Time a stage. Set more counts on the yielded dict; they are logged when it ends.

        The event is logged even if the stage raises, with `error` set to the exception type.
        """
        info: dict[str, TraceValue] = dict(counts)
        before = replace(self.usage)
        start = time.perf_counter()
        try:
            yield info
        except BaseException as exc:
            info["error"] = type(exc).__name__
            raise
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000)
            spent = self.usage.minus(before)
            self.events.append(StageEvent(name, latency_ms, info, spent))
            tokens: dict[str, TraceValue] = {}
            if spent.llm_calls:
                tokens.update(
                    input_tokens=spent.input_tokens,
                    output_tokens=spent.output_tokens,
                    cost_usd=spent.cost,
                )
            if spent.embedding_tokens:
                tokens["embedding_tokens"] = spent.embedding_tokens
                tokens.setdefault("cost_usd", spent.cost)
            log.info("trace", stage=name, latency_ms=latency_ms, **info, **tokens)


_current: ContextVar[Trace | None] = ContextVar("dd_copilot_trace", default=None)


def current_trace() -> Trace | None:
    return _current.get()


@contextmanager
def start_trace(name: str) -> Iterator[Trace]:
    """Open a trace, or join the one already open (so nested pipelines share one trace)."""
    existing = _current.get()
    if existing is not None:
        yield existing
        return
    trace = Trace(name)
    token = _current.set(trace)
    start = time.perf_counter()
    with structlog.contextvars.bound_contextvars(trace_id=trace.trace_id):
        try:
            yield trace
        finally:
            _current.reset(token)
            log.info(
                "trace_done",
                name=name,
                latency_ms=round((time.perf_counter() - start) * 1000),
                llm_calls=trace.usage.llm_calls,
                input_tokens=trace.usage.input_tokens,
                output_tokens=trace.usage.output_tokens,
                embedding_tokens=trace.usage.embedding_tokens,
                cost_usd=trace.usage.cost,
            )


def record_llm_usage(
    *,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    cost_usd: float | None,
) -> None:
    trace = _current.get()
    if trace is None:
        return
    u = trace.usage
    u.llm_calls += 1
    u.input_tokens += input_tokens
    u.cached_tokens += cached_tokens
    u.output_tokens += output_tokens
    u.reasoning_tokens += reasoning_tokens
    u._add_cost(cost_usd)


def record_unpriced_llm_call() -> None:
    """An LLM call whose usage the API did not report: count it, mark cost unknown."""
    trace = _current.get()
    if trace is not None:
        trace.usage.llm_calls += 1
        trace.usage.unpriced += 1


def record_embedding_usage(*, tokens: int, cost_usd: float | None) -> None:
    trace = _current.get()
    if trace is None:
        return
    trace.usage.embedding_tokens += tokens
    trace.usage._add_cost(cost_usd)
