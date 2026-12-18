"""Result cache: keys, hits and misses, pipeline and agent integration, and the SQLite adapter."""

import sqlite3
from pathlib import Path

import pytest

from adapters.sqlite_cache import SQLiteResultCache
from core.cache import CacheKey, LLMResultCache, cached_parse
from core.domain import Chunk, Citation, Filters
from core.prompts import Prompt
from core.schemas import Answer
from tests.fakes import FakeLLMClient, InMemoryResultCache
from tests.rigs import CORPUS, MEMO, RISKS, SNAPSHOT, SUPPLY_QUOTE, Rig, acme

KEY = CacheKey(
    kind="answer",
    question="What supplier risk does Acme describe?",
    filters=Filters(ticker="ACME", fiscal_year=2026),
    chunk_ids=("supply", "fx"),
    prompt="answer_v1@abc",
    effort="low",
)
ANSWER = Answer(
    answer="Acme relies on one widget supplier.",
    found=True,
    citations=[Citation(chunk_id="supply", page=10, quote=SUPPLY_QUOTE)],
)


@pytest.mark.parametrize(
    "change",
    [
        {"question": "What supplier risks does Acme describe?"},
        {"filters": Filters(ticker="ACME", fiscal_year=2025)},
        {"filters": None},
        {"chunk_ids": ("supply",)},
        {"chunk_ids": ("fx", "supply")},  # context order changes the prompt
        {"prompt": "answer_v2@abc"},
        {"prompt": "answer_v1@def"},  # same version, edited text
        {"effort": "medium"},
        {"kind": "snapshot"},
    ],
)
def test_every_key_part_changes_the_digest(change: dict[str, object]) -> None:
    assert KEY.model_copy(update=change).digest("m") != KEY.digest("m")


def test_digest_is_stable_and_namespaced_by_model() -> None:
    assert KEY.digest("gpt-6-luna") == KEY.model_copy().digest("gpt-6-luna")
    assert KEY.digest("gpt-6-luna") != KEY.digest("other-model")


def test_miss_then_hit() -> None:
    cache = LLMResultCache(InMemoryResultCache(), namespace="m")
    calls: list[int] = []

    def create() -> Answer:
        calls.append(1)
        return ANSWER

    assert cache.get_or_create(KEY, Answer, create) == (ANSWER, False)
    assert cache.get_or_create(KEY, Answer, create) == (ANSWER, True)
    assert len(calls) == 1


def test_entry_that_no_longer_fits_the_schema_is_a_miss() -> None:
    store = InMemoryResultCache()
    cache = LLMResultCache(store, namespace="m")
    store.put(KEY.digest("m"), '{"unexpected": true}')
    value, hit = cache.get_or_create(KEY, Answer, lambda: ANSWER)
    assert (value, hit) == (ANSWER, False)
    assert Answer.model_validate_json(store.entries[KEY.digest("m")]) == ANSWER


def test_cached_parse_without_a_cache_always_calls() -> None:
    assert cached_parse(None, KEY, Answer, lambda: ANSWER) == (ANSWER, False)


def test_prompt_fingerprint_follows_the_text() -> None:
    first = Prompt(name="answer", version="v1", text="Answer only from the context.")
    edited = Prompt(name="answer", version="v1", text="Answer only from the context. Quote.")
    assert first.fingerprint.startswith("answer_v1@")
    assert first.fingerprint != edited.fingerprint


# --- Pipelines ---------------------------------------------------------------------------------


def cached_rig(llm: FakeLLMClient, store: InMemoryResultCache, corpus: list[Chunk] = CORPUS) -> Rig:
    rig = Rig(llm, corpus=corpus)
    cache = LLMResultCache(store, namespace="test-model")
    rig.pipeline.cache = cache
    rig.agents.cache = cache
    return rig


def test_answer_is_reused_and_verified_again() -> None:
    store = InMemoryResultCache()
    rig = cached_rig(FakeLLMClient([ANSWER]), store)
    acme = Filters(ticker="ACME", fiscal_year=2026)
    first = rig.pipeline.run(KEY.question, acme)
    second = rig.pipeline.run(KEY.question, acme)

    assert len(rig.llm.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.status == "verified" and second.checks == first.checks
    assert second.usage.llm_calls == 0
    generate = next(e for e in second.stages if e.stage == "generate")
    assert generate.counts["cached"] is True


def test_new_chunks_miss_the_cache() -> None:
    store = InMemoryResultCache()
    acme_filters = Filters(ticker="ACME", fiscal_year=2026)
    cached_rig(FakeLLMClient([ANSWER]), store).pipeline.run(KEY.question, acme_filters)

    # The filing was re-ingested and a chunk's text changed: its chunk_id changes too.
    corpus = [c for c in CORPUS if c.chunk_id != "supply"]
    corpus.append(
        acme("supply-v2", "1A", f"Risk factors. We rely on one supplier; {SUPPLY_QUOTE}.")
    )
    rig = cached_rig(FakeLLMClient([ANSWER]), store, corpus)
    result = rig.pipeline.run(KEY.question, acme_filters)
    assert len(rig.llm.calls) == 1 and not result.cached


def test_analysis_is_reused_without_model_calls() -> None:
    store = InMemoryResultCache()
    rig = cached_rig(FakeLLMClient([SNAPSHOT, RISKS, MEMO]), store)
    first = rig.agents.analyze("ACME", 2026)
    second = rig.agents.analyze("ACME", 2026)

    assert len(rig.llm.calls) == 3 and len(store) == 3
    assert not first.cached and second.cached
    assert second.memo.markdown == first.memo.markdown
    assert [r.flag.verified for r in second.risks.risks] == [True, False]
    assert second.usage.llm_calls == 0


# --- SQLite adapter ----------------------------------------------------------------------------


def test_sqlite_round_trip_and_persistence(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "results.sqlite"
    cache = SQLiteResultCache(path)
    assert cache.get("k") is None
    cache.put("k", "v1")
    cache.put("k", "v2")  # replaces
    assert cache.get("k") == "v2"
    assert SQLiteResultCache(path).get("k") == "v2"  # a new process sees it


def test_sqlite_errors_are_a_miss_not_a_failure(tmp_path: Path) -> None:
    path = tmp_path / "results.sqlite"
    path.write_text("this is not a database", encoding="utf-8")
    cache = SQLiteResultCache(path)
    cache.put("k", "v")  # logged, not raised
    assert cache.get("k") is None
    with pytest.raises(sqlite3.DatabaseError):
        sqlite3.connect(path).execute("SELECT 1 FROM results")
