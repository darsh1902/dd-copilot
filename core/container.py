"""Composition root: the only place that builds vendor clients and wires adapters to ports.

Components are built lazily on first use, so commands that need only some of them (for example
ingestion without the LLM) do not require configuration for the rest. A missing OPENAI_API_KEY
raises ConfigurationError only when an OpenAI-backed component is first used.
"""

from functools import cached_property
from pathlib import Path

from openai import OpenAI
from qdrant_client import QdrantClient

from adapters.bm25_index import BM25Index
from adapters.openai_embedder import OpenAIEmbedder
from adapters.openai_llm import OpenAILLMClient
from adapters.qdrant_store import QdrantVectorStore
from core.config import Settings, get_settings
from core.errors import ConfigurationError
from core.pipelines.ingest_pipeline import IngestPipeline
from core.ports import Embedder, KeywordIndex, LLMClient, VectorStore


def build_openai_client(settings: Settings) -> OpenAI:
    if settings.openai_api_key is None:
        raise ConfigurationError("OPENAI_API_KEY is not set. Add it to .env (see .env.example).")
    # SDK retries are off so tenacity (in the adapters) is the only retry layer.
    return OpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.request_timeout_s,
        max_retries=0,
    )


class Container:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @cached_property
    def openai(self) -> OpenAI:
        return build_openai_client(self.settings)

    @cached_property
    def llm(self) -> LLMClient:
        return OpenAILLMClient(self.settings, self.openai)

    @cached_property
    def embedder(self) -> Embedder:
        return OpenAIEmbedder(self.settings, self.openai)

    @cached_property
    def vector_store(self) -> VectorStore:
        client = QdrantClient(
            url=self.settings.qdrant_url, timeout=int(self.settings.request_timeout_s)
        )
        return QdrantVectorStore(client, self.settings.qdrant_collection)

    @cached_property
    def keyword_index(self) -> KeywordIndex:
        return BM25Index(Path(self.settings.bm25_path))

    @cached_property
    def ingest_pipeline(self) -> IngestPipeline:
        return IngestPipeline(
            embedder=self.embedder,
            vector_store=self.vector_store,
            keyword_index=self.keyword_index,
            embedding_model=self.settings.embedding_model,
            chunk_tokens=self.settings.chunk_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
            batch_size=self.settings.embedding_batch_size,
            embedding_cost_per_mtok=self.settings.embedding_cost_per_mtok,
        )


def build_container(settings: Settings | None = None) -> Container:
    return Container(settings or get_settings())
