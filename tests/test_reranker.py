"""Cross-encoder reranker adapter, with a deterministic scorer in place of the model.

The real model is never loaded here (it would need a 1 GB download and torch inference).
"""

import builtins
from collections.abc import Sequence
from typing import Any

import pytest

from adapters.cross_encoder_reranker import CrossEncoderReranker, reranker_available
from core.domain import ScoredChunk
from core.errors import RetrievalError
from core.ports import Reranker
from tests.fakes import make_chunk


def candidates(*texts: str) -> list[ScoredChunk]:
    return [ScoredChunk(chunk=make_chunk(f"c{i}", t), score=0.0) for i, t in enumerate(texts)]


def word_overlap(pairs: list[tuple[str, str]]) -> Sequence[float]:
    """Scores a pair by how many query words its passage contains."""
    return [float(len(set(q.split()) & set(p.split()))) for q, p in pairs]


def reranker(scorer: object = word_overlap) -> CrossEncoderReranker:
    return CrossEncoderReranker("test-model", scorer=scorer)  # type: ignore[arg-type]


def test_implements_port() -> None:
    _: Reranker = reranker()


def test_reorders_by_score_and_keeps_top_n() -> None:
    cands = candidates("nothing relevant", "supply chain risk", "supply risk")
    result = reranker().rerank("supply chain risk", cands, top_n=2)
    assert [h.chunk.chunk_id for h in result] == ["c1", "c2"]
    assert [h.score for h in result] == [3.0, 2.0]


def test_scores_pairs_of_query_and_chunk_text() -> None:
    seen: list[list[tuple[str, str]]] = []

    def record(pairs: list[tuple[str, str]]) -> Sequence[float]:
        seen.append(pairs)
        return [0.0] * len(pairs)

    reranker(record).rerank("q", candidates("a", "b"), top_n=5)
    assert seen == [[("q", "a"), ("q", "b")]]


def test_ties_break_by_chunk_id() -> None:
    result = reranker(lambda pairs: [1.0] * len(pairs)).rerank("q", candidates("x", "y"), 2)
    assert [h.chunk.chunk_id for h in result] == ["c0", "c1"]


def test_no_candidates_means_no_scoring() -> None:
    def fail(pairs: list[tuple[str, str]]) -> Sequence[float]:
        raise AssertionError("should not be called")

    assert reranker(fail).rerank("q", [], top_n=8) == []


def test_model_errors_become_retrieval_errors() -> None:
    def broken(pairs: list[tuple[str, str]]) -> Sequence[float]:
        raise RuntimeError("out of memory")

    with pytest.raises(RetrievalError, match="out of memory"):
        reranker(broken).rerank("q", candidates("a"), top_n=1)


def test_wrong_number_of_scores_is_an_error() -> None:
    with pytest.raises(RetrievalError, match="1 scores for 2 pairs"):
        reranker(lambda pairs: [1.0]).rerank("q", candidates("a", "b"), top_n=1)


def test_model_is_not_loaded_at_construction() -> None:
    lazy = CrossEncoderReranker("not-a-real/model")
    assert lazy._scorer is None  # loading happens on the first rerank


def test_missing_rerank_extra_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def no_sentence_transformers(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("sentence_transformers"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sentence_transformers)
    with pytest.raises(RetrievalError, match=r'pip install -e "\.\[rerank\]"'):
        CrossEncoderReranker("some/model").rerank("q", candidates("a"), top_n=1)


def test_reranker_available_checks_without_importing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert reranker_available() is False
