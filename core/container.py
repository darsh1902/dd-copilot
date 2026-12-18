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
from adapters.cross_encoder_reranker import INSTALL_HINT, CrossEncoderReranker, reranker_available
from adapters.openai_embedder import OpenAIEmbedder
from adapters.openai_llm import OpenAILLMClient
from adapters.qdrant_store import QdrantVectorStore
from adapters.sqlite_cache import SQLiteResultCache
from core.agents import Agents
from core.budget import BudgetedLLMClient
from core.cache import LLMResultCache
from core.config import Settings, get_settings
from core.errors import ConfigurationError
from core.judge import AnswerJudge
from core.pipelines.answer_pipeline import AnswerPipeline
from core.pipelines.ingest_pipeline import IngestPipeline
from core.pipelines.long_context_pipeline import LongContextPipeline
from core.ports import (
    Embedder,
    KeywordIndex,
    LLMClient,
    Reranker,
    ResultCache,
    VectorStore,
)
from core.prompts import PromptLibrary
from core.retrieval import RERANK_MODES, RetrievalConfig, Retriever


def build_openai_client(settings: Settings) -> OpenAI:
    if settings.openai_api_key is None:
        raise ConfigurationError(
            "OPENAI_API_KEY is not set. Add it to .env (see .env.example), or to the hosting "
            "service's environment variables."
        )
    # SDK retries are off so tenacity (in the adapters) is the only retry layer.
    return OpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.request_timeout_s,
        max_retries=0,
    )


def build_qdrant_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_path:
        return QdrantClient(path=settings.qdrant_path)  # embedded: no server
    key = settings.qdrant_api_key
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=key.get_secret_value() if key is not None else None,
        timeout=int(settings.request_timeout_s),
    )


class Container:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @cached_property
    def openai(self) -> OpenAI:
        return build_openai_client(self.settings)

    @cached_property
    def llm_adapter(self) -> LLMClient:
        return OpenAILLMClient(self.settings, self.openai)

    @cached_property
    def llm(self) -> LLMClient:
        """The adapter behind the per-request token budget (a no-op outside the API)."""
        return BudgetedLLMClient(self.llm_adapter, tokenizer_model=self.settings.model_name)

    @cached_property
    def result_cache(self) -> ResultCache:
        return SQLiteResultCache(Path(self.settings.result_cache_path))

    @cached_property
    def llm_cache(self) -> LLMResultCache | None:
        """None when RESULT_CACHE_ENABLED is false."""
        if not self.settings.result_cache_enabled:
            return None
        return LLMResultCache(self.result_cache, namespace=self.settings.model_name)

    @cached_property
    def embedder(self) -> Embedder:
        return OpenAIEmbedder(self.settings, self.openai)

    @cached_property
    def vector_store(self) -> VectorStore:
        return QdrantVectorStore(
            build_qdrant_client(self.settings), self.settings.qdrant_collection
        )

    @cached_property
    def keyword_index(self) -> KeywordIndex:
        return BM25Index(Path(self.settings.bm25_path))

    @cached_property
    def reranker(self) -> Reranker:
        # Loads the model on first rerank, not here.
        s = self.settings
        return CrossEncoderReranker(
            s.reranker_model,
            device=s.reranker_device,
            max_length=s.reranker_max_length,
            batch_size=s.reranker_batch_size,
        )

    @cached_property
    def prompts(self) -> PromptLibrary:
        s = self.settings
        return PromptLibrary(Path(s.prompts_dir), s.prompt_version, s.prompt_versions)

    @cached_property
    def retriever(self) -> Retriever:
        s = self.settings
        if s.retrieval_mode in RERANK_MODES and not reranker_available():
            raise ConfigurationError(
                f"RETRIEVAL_MODE={s.retrieval_mode} reranks with a cross-encoder. {INSTALL_HINT}, "
                "or use RETRIEVAL_MODE=dense (the default) or hybrid."
            )
        return Retriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            keyword_index=self.keyword_index,
            reranker=self.reranker,
            config=RetrievalConfig(
                mode=s.retrieval_mode,
                dense_k=s.dense_k,
                bm25_k=s.bm25_k,
                rrf_k=s.rrf_k,
                rerank_candidates=s.rerank_candidates,
                top_n=s.top_n,
            ),
        )

    @cached_property
    def answer_pipeline(self) -> AnswerPipeline:
        return AnswerPipeline(
            retriever=self.retriever,
            llm=self.llm,
            keyword_index=self.keyword_index,
            prompts=self.prompts,
            effort=self.settings.reasoning_effort_extraction,
            cache=self.llm_cache,
        )

    @cached_property
    def long_context_pipeline(self) -> LongContextPipeline:
        """The no-retrieval baseline, used by the ablation (evals/run_ablation.py)."""
        return LongContextPipeline(
            llm=self.llm,
            prompts=self.prompts,
            effort=self.settings.reasoning_effort_extraction,
            model=self.settings.model_name,
            max_doc_tokens=self.settings.max_doc_tokens,
        )

    @cached_property
    def judge(self) -> AnswerJudge:
        """Grades answers for the ablation (evals/run_ablation.py); not used by the app."""
        return AnswerJudge(
            llm=self.llm, prompts=self.prompts, effort=self.settings.reasoning_effort_analysis
        )

    @cached_property
    def agents(self) -> Agents:
        return Agents(
            retriever=self.retriever,
            llm=self.llm,
            answer_pipeline=self.answer_pipeline,
            prompts=self.prompts,
            extraction_effort=self.settings.reasoning_effort_extraction,
            analysis_effort=self.settings.reasoning_effort_analysis,
            cache=self.llm_cache,
        )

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
