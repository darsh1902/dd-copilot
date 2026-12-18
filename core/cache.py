"""Result cache for LLM outputs.

Depends on the `ResultCache` port (a string key-value store).

The key covers what decides the model's output: the question (or an agent's task), the
filters, the retrieved chunk IDs in context order, the prompt version, the reasoning effort,
and the model (the cache's namespace). Re-ingesting a filing with changed text changes its
chunk IDs, and a new prompt version (or an edit to a prompt file) changes the prompt
fingerprint, so stale results are never served; nothing has to be invalidated by hand.

The cache stores the model's structured output only. Citations are verified again on every
hit, so what callers see has always been checked against the chunks the model was given.
"""

import hashlib
import json
from collections.abc import Callable
from typing import TypeVar

import structlog
from pydantic import BaseModel, ValidationError

from core.domain import Filters
from core.ports import ResultCache

log = structlog.get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class CacheKey(BaseModel, frozen=True):
    kind: str  # answer, snapshot, risks, memo
    question: str  # the user's question, or the agent's task
    filters: Filters | None
    chunk_ids: tuple[str, ...]  # retrieved chunks, in the order the model saw them
    prompt: str  # Prompt.fingerprint: version id plus a hash of the text
    effort: str
    inputs: str = ""  # hash of any other model input (the memo's findings)

    def digest(self, namespace: str) -> str:
        payload = {"namespace": namespace, **self.model_dump(mode="json")}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class LLMResultCache:
    """Caches structured LLM outputs in a `ResultCache`, namespaced by model name."""

    def __init__(self, store: ResultCache, namespace: str) -> None:
        self.store = store
        self.namespace = namespace

    def get_or_create(
        self, key: CacheKey, schema: type[T], create: Callable[[], T]
    ) -> tuple[T, bool]:
        """The cached value for `key`, or `create()`'s result (then stored). The bool is True
        for a cache hit. An entry that no longer fits `schema` is treated as a miss."""
        digest = key.digest(self.namespace)
        raw = self.store.get(digest)
        if raw is not None:
            try:
                value = schema.model_validate_json(raw)
            except ValidationError:
                log.warning("result_cache_stale_entry", kind=key.kind, key=digest[:12])
            else:
                log.info("result_cache", kind=key.kind, hit=True, key=digest[:12])
                return value, True
        value = create()
        self.store.put(digest, value.model_dump_json())
        log.info("result_cache", kind=key.kind, hit=False, key=digest[:12])
        return value, False


def cached_parse(
    cache: LLMResultCache | None, key: CacheKey, schema: type[T], create: Callable[[], T]
) -> tuple[T, bool]:
    """`cache.get_or_create`, or just `create()` when caching is off."""
    if cache is None:
        return create(), False
    return cache.get_or_create(key, schema, create)
