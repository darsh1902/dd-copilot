"""Application settings, loaded from the environment (and `.env`) via pydantic-settings."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.domain import ReasoningEffort
from core.retrieval import RetrievalMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # blank values in .env fall back to defaults
        extra="ignore",
    )

    # SecretStr keeps the key out of reprs and logs. Optional so that commands which never call
    # OpenAI (tests, `ingest_corpus.py --dry-run`) work without it; the container raises
    # ConfigurationError when an OpenAI client is built without a key.
    openai_api_key: SecretStr | None = None
    model_name: str = "gpt-6-luna"
    max_doc_tokens: int = Field(default=300_000, gt=0)

    # Embeddings
    embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = Field(default=100, ge=1, le=2048)  # 2048 = API input limit

    # Chunking: token windows inside each 10-K Item, with overlap between neighbours.
    chunk_tokens: int = Field(default=800, ge=50)
    chunk_overlap: float = Field(default=0.15, ge=0.0, lt=0.5)

    # Indexes
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "filings"
    bm25_path: str = "data/index/bm25.json"

    # Retrieval (see docs/adr/0004-rrf-fusion.md and 0005-cross-encoder-reranking.md).
    # dense: dense top-n. hybrid: dense + BM25 fused with RRF, top-n. hybrid_rerank: RRF
    # candidates reranked by the cross-encoder (first 512 tokens of each chunk), top-n; needs
    # the "rerank" extra. The ablation compares all three. Default: the highest Recall@8 in the
    # ablation (see ADR 0005).
    retrieval_mode: RetrievalMode = "dense"
    dense_k: int = Field(default=50, ge=1)
    bm25_k: int = Field(default=50, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rerank_candidates: int = Field(default=50, ge=1)  # fused candidates sent to the reranker
    top_n: int = Field(default=8, ge=1)  # chunks given to the model
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"
    reranker_max_length: int = Field(default=512, ge=16)  # tokens per (query, chunk) pair
    reranker_batch_size: int = Field(default=16, ge=1)

    # Versioned prompt files: prompts/<name>_<version>.md
    prompts_dir: str = "prompts"
    prompt_version: str = "v1"

    reasoning_effort_extraction: ReasoningEffort = "low"
    reasoning_effort_analysis: ReasoningEffort = "medium"

    request_timeout_s: float = Field(default=120.0, gt=0)
    max_attempts: int = Field(default=4, ge=1)

    # USD per 1M tokens. No defaults: prices must come from the user's config, not be guessed.
    input_cost_per_mtok: float | None = Field(default=None, ge=0)
    cached_input_cost_per_mtok: float | None = Field(default=None, ge=0)
    output_cost_per_mtok: float | None = Field(default=None, ge=0)
    embedding_cost_per_mtok: float | None = Field(default=None, ge=0)

    @property
    def chunk_overlap_tokens(self) -> int:
        return round(self.chunk_tokens * self.chunk_overlap)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # values come from the environment
