"""Per-request traces: stage events, usage per stage, nesting, and no-trace behaviour."""

import pytest
import structlog

from core.tracing import (
    Usage,
    current_trace,
    format_usage,
    record_embedding_usage,
    record_llm_usage,
    record_unpriced_llm_call,
    start_trace,
)


def llm(cost: float | None = 0.01) -> None:
    record_llm_usage(
        input_tokens=100, cached_tokens=40, output_tokens=10, reasoning_tokens=5, cost_usd=cost
    )


def test_stage_events_carry_counts_latency_and_the_usage_spent_in_them() -> None:
    with start_trace("t") as trace:
        with trace.stage("retrieve", k=5) as info:
            record_embedding_usage(tokens=12, cost_usd=0.0001)
            info["hits"] = 3
        with trace.stage("generate"):
            llm()
    retrieve, generate = trace.events
    assert retrieve.counts == {"k": 5, "hits": 3}
    assert retrieve.usage.embedding_tokens == 12 and retrieve.usage.llm_calls == 0
    assert generate.usage.input_tokens == 100 and generate.usage.cost == pytest.approx(0.01)
    assert trace.usage.cost == pytest.approx(0.0101)
    assert trace.usage.cached_tokens == 40 and trace.usage.reasoning_tokens == 5


def test_stage_logs_one_trace_event_with_the_trace_id() -> None:
    with (
        structlog.testing.capture_logs() as logs,
        start_trace("t") as trace,
        trace.stage("fuse", fused=7),
    ):
        pass
    [event] = [e for e in logs if e["event"] == "trace"]
    assert event["stage"] == "fuse" and event["fused"] == 7 and "latency_ms" in event


def test_failed_stage_is_still_recorded_with_its_error() -> None:
    with start_trace("t") as trace, pytest.raises(ValueError), trace.stage("rerank"):
        raise ValueError("boom")
    [event] = trace.events
    assert event.counts["error"] == "ValueError"


def test_nested_traces_join_the_outer_one() -> None:
    with start_trace("outer") as outer:
        with start_trace("inner") as inner:
            llm()
        assert inner is outer
    assert outer.usage.llm_calls == 1
    assert current_trace() is None


def test_recording_without_a_trace_does_nothing() -> None:
    llm()
    record_embedding_usage(tokens=5, cost_usd=None)
    record_unpriced_llm_call()
    assert current_trace() is None


def test_unpriced_calls_make_cost_unknown_only_where_they_happen() -> None:
    with start_trace("t") as trace:
        with trace.stage("priced"):
            llm(0.01)
        with trace.stage("unpriced"):
            llm(None)
        with trace.stage("missing_usage"):
            record_unpriced_llm_call()
    priced, unpriced, missing = trace.events
    assert priced.usage.cost == pytest.approx(0.01)
    assert unpriced.usage.cost is None and missing.usage.cost is None
    assert trace.usage.cost is None and trace.usage.llm_calls == 3


def test_format_usage() -> None:
    usage = Usage(llm_calls=1, input_tokens=1200, output_tokens=30, cost_usd=0.0012)
    assert "1,200 input tokens" in format_usage(usage)
    assert "$0.001200" in format_usage(usage)
    assert "cost unknown" in format_usage(Usage(unpriced=1))
    assert "< $0.000001" in format_usage(Usage(embedding_tokens=7, cost_usd=1.4e-7))
