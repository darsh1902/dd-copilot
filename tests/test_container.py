"""Composition root and settings: the API key is optional until an OpenAI client is needed."""

from pathlib import Path

import pytest
from pydantic import SecretStr

from adapters.bm25_index import BM25Index
from adapters.cross_encoder_reranker import CrossEncoderReranker
from adapters.openai_embedder import OpenAIEmbedder
from adapters.qdrant_store import QdrantVectorStore
from core.config import Settings
from core.container import Container, build_container, build_qdrant_client
from core.domain import Chunk
from core.errors import ConfigurationError

CHUNK = Chunk(
    chunk_id="a" * 64,
    ticker="TEST",
    company="Test Co.",
    form="10-K",
    fiscal_year=2026,
    item="1A",
    page_start=1,
    page_end=1,
    text="Invented test text.",
)


def test_settings_load_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.openai_api_key is None
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.chunk_overlap_tokens == 120


def test_missing_key_fails_only_when_openai_is_used(tmp_path: Path) -> None:
    container = build_container(Settings(_env_file=None, bm25_path=str(tmp_path / "bm25.json")))
    assert isinstance(container.keyword_index, BM25Index)  # needs no key
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        _ = container.embedder


def test_qdrant_client_gets_the_cloud_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, object]] = []
    monkeypatch.setattr("core.container.QdrantClient", lambda **kw: built.append(kw))
    monkeypatch.setenv("QDRANT_URL", "https://example.cloud.qdrant.io:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "qdrant-test-key")
    settings = Settings(_env_file=None)
    assert "qdrant-test-key" not in repr(settings)  # SecretStr
    build_qdrant_client(settings)
    build_qdrant_client(Settings(_env_file=None, qdrant_api_key=None))
    assert [(kw["url"], kw["api_key"]) for kw in built] == [
        ("https://example.cloud.qdrant.io:6333", "qdrant-test-key"),
        ("https://example.cloud.qdrant.io:6333", None),  # local Qdrant: no key
    ]


def test_qdrant_path_runs_qdrant_embedded(tmp_path: Path) -> None:
    """QDRANT_PATH: qdrant-client's local mode, no server (the hosted app)."""
    settings = Settings(
        _env_file=None,
        qdrant_url="http://unreachable.invalid:6333",  # ignored when QDRANT_PATH is set
        qdrant_path=str(tmp_path / "qdrant"),
        bm25_path=str(tmp_path / "bm25.json"),
    )
    store = build_container(settings).vector_store
    assert isinstance(store, QdrantVectorStore)
    store.upsert([CHUNK], [[1.0, 0.0, 0.0]])
    [hit] = store.search([1.0, 0.0, 0.0], k=1, filters=None)
    assert hit.chunk == CHUNK
    store.client.close()
    assert (tmp_path / "qdrant").is_dir()


def test_builds_openai_adapters_with_key() -> None:
    container = build_container(Settings(_env_file=None, openai_api_key=SecretStr("test-key")))
    assert isinstance(container.embedder, OpenAIEmbedder)
    assert container.embedder is container.embedder  # built once
    assert container.openai.max_retries == 0  # tenacity is the only retry layer


def test_builds_retrieval_and_answering_without_loading_the_reranker(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key=SecretStr("test-key"),
        bm25_path=str(tmp_path / "bm25.json"),
        retrieval_mode="hybrid",
        top_n=5,
        reranker_model="some/model",
    )
    container = build_container(settings)
    assert container.retriever.config.mode == "hybrid"
    assert container.retriever.config.top_n == 5
    assert container.answer_pipeline.retriever is container.retriever
    assert container.agents.answer_pipeline is container.answer_pipeline
    reranker = container.reranker
    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker.model_name == "some/model" and reranker.device == "cpu"
    assert reranker._scorer is None  # the model loads on first rerank
    assert container.prompts.get("answer").id == "answer_v1"


def test_rerank_mode_without_the_extra_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("core.container.reranker_available", lambda: False)

    def build(mode: str) -> Container:
        return build_container(
            Settings(
                _env_file=None,
                openai_api_key=SecretStr("test-key"),
                bm25_path=str(tmp_path / "bm25.json"),
                retrieval_mode=mode,
            )
        )

    with pytest.raises(ConfigurationError, match=r'pip install -e "\.\[rerank\]"'):
        _ = build("hybrid_rerank").answer_pipeline
    assert build("dense").retriever.config.mode == "dense"  # no extra needed
    assert build("hybrid").retriever.config.mode == "hybrid"
