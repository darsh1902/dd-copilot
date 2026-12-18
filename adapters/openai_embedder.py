"""OpenAI embeddings adapter for the `Embedder` port.

Sends at most `embedding_batch_size` texts per request (default 100), with the shared retry
policy and request timeout, and logs one line per request with token usage and estimated cost,
which is also added to the current trace (`core.tracing`), if one is open. OpenAI exceptions
are wrapped in `LLMError`.
"""

import time
from dataclasses import dataclass

import structlog
from openai import OpenAI, OpenAIError

from adapters.openai_retry import openai_retrying
from core.config import Settings
from core.errors import LLMError
from core.tracing import record_embedding_usage

log = structlog.get_logger(__name__)


@dataclass
class EmbeddingTotals:
    requests: int = 0
    texts: int = 0
    tokens: int = 0


class OpenAIEmbedder:
    """Implements `core.ports.Embedder`. Built only by `core.container`."""

    def __init__(self, settings: Settings, client: OpenAI) -> None:
        self.settings = settings
        self.client = client
        self.totals = EmbeddingTotals()

    def embed(self, texts: list[str]) -> list[list[float]]:
        size = self.settings.embedding_batch_size
        vectors: list[list[float]] = []
        for i in range(0, len(texts), size):
            vectors.extend(self._embed_batch(texts[i : i + size]))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        retrying = openai_retrying(self.settings.max_attempts, "embedding_retry")
        start = time.perf_counter()
        try:
            response = retrying(
                self.client.embeddings.create,
                model=self.settings.embedding_model,
                input=batch,
                timeout=self.settings.request_timeout_s,
            )
        except OpenAIError as exc:
            attempts = retrying.statistics.get("attempt_number")
            log.error("embedding_call_failed", error=type(exc).__name__, attempts=attempts)
            raise LLMError(f"Embedding call failed after {attempts} attempt(s): {exc}") from exc

        if len(response.data) != len(batch):
            raise LLMError(f"Asked for {len(batch)} embeddings, got {len(response.data)}")
        tokens = response.usage.prompt_tokens
        self.totals.requests += 1
        self.totals.texts += len(batch)
        self.totals.tokens += tokens
        price = self.settings.embedding_cost_per_mtok
        cost = tokens * price / 1_000_000 if price is not None else None
        record_embedding_usage(tokens=tokens, cost_usd=cost)
        log.info(
            "embedding_call",
            model=self.settings.embedding_model,
            texts=len(batch),
            tokens=tokens,
            est_cost_usd=cost,
            latency_ms=round((time.perf_counter() - start) * 1000),
            attempts=retrying.statistics.get("attempt_number"),
        )
        # The API returns items with an `index`; sort rather than trust the order.
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
