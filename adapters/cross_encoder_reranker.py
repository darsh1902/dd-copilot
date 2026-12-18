"""Cross-encoder adapter for the `Reranker` port (see docs/adr/0005-cross-encoder-reranking.md).

Scores each (query, chunk text) pair with a sentence-transformers `CrossEncoder`
(default `BAAI/bge-reranker-base`), locally, on CPU by default, and returns the top_n by that
score. The model is loaded on the first rerank, not at construction, so commands that never
rerank (ingestion, dense-only evaluation) do not import torch or download the model. The first
load downloads it from Hugging Face (about 1.1 GB) into the local Hugging Face cache.

Pairs longer than `max_length` tokens (512 for this model) are truncated, so the end of an
~800-token chunk does not count toward its score. (Scoring overlapping windows and keeping the
best was tried and lowered Recall@8, so it was removed: see docs/adr/0005.)

`sentence-transformers` (and torch) are an optional extra: `pip install -e ".[rerank]"`. Without
it, the first rerank raises `RetrievalError` saying so; `reranker_available()` lets the
container check up front.

Model-loading and inference errors are wrapped in `RetrievalError`.
"""

import importlib.util
import time
from collections.abc import Callable, Sequence

import structlog

from core.domain import ScoredChunk
from core.errors import RetrievalError

log = structlog.get_logger(__name__)

# Scores a batch of (query, passage) pairs; higher means more relevant.
PairScorer = Callable[[list[tuple[str, str]]], Sequence[float]]

INSTALL_HINT = 'Reranking needs the optional "rerank" extra: pip install -e ".[rerank]"'


def reranker_available() -> bool:
    """True if sentence-transformers (the "rerank" extra) is installed. Imports nothing."""
    return importlib.util.find_spec("sentence_transformers") is not None


class CrossEncoderReranker:
    """Implements `core.ports.Reranker`. Built only by `core.container`.

    `scorer` replaces the model (tests pass a deterministic one); by default the CrossEncoder
    named by `model_name` is loaded on first use.
    """

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 16,
        scorer: PairScorer | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self._scorer = scorer

    def _load(self) -> PairScorer:
        # Imported here: importing sentence_transformers loads torch, which takes seconds.
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RetrievalError(f"{INSTALL_HINT} ({exc})") from exc

        start = time.perf_counter()
        try:
            model = CrossEncoder(self.model_name, device=self.device, max_length=self.max_length)
        except (OSError, ValueError) as exc:  # Hugging Face download and config errors
            raise RetrievalError(
                f"Could not load reranker model {self.model_name!r}: {exc}"
            ) from exc
        log.info(
            "reranker_loaded",
            model=self.model_name,
            device=self.device,
            seconds=round(time.perf_counter() - start, 2),
        )

        def score(pairs: list[tuple[str, str]]) -> Sequence[float]:
            scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
            return [float(s) for s in scores]

        return score

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        if not candidates or top_n <= 0:
            return []
        if self._scorer is None:
            self._scorer = self._load()
        pairs = [(query, c.chunk.text) for c in candidates]
        try:
            scores = self._scorer(pairs)
        except (RuntimeError, ValueError) as exc:  # torch and tokenizer errors
            raise RetrievalError(f"Reranking failed ({self.model_name}): {exc}") from exc
        if len(scores) != len(candidates):
            raise RetrievalError(f"Reranker returned {len(scores)} scores for {len(pairs)} pairs")
        rescored = [
            ScoredChunk(chunk=c.chunk, score=float(s))
            for c, s in zip(candidates, scores, strict=True)
        ]
        # Ties broken by chunk_id so results are deterministic.
        return sorted(rescored, key=lambda h: (-h.score, h.chunk.chunk_id))[:top_n]
