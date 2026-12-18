"""Application settings, loaded from the environment (and `.env`) via pydantic-settings."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.domain import ReasoningEffort
from core.retrieval import RetrievalMode

# Prompts on a newer version than PROMPT_VERSION. snapshot_v2: "Not named in the filing"
# instead of generic descriptions of customers and competitors.
DEFAULT_PROMPT_VERSIONS: dict[str, str] = {"snapshot": "v2"}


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
    # Needed for Qdrant Cloud (and any Qdrant with auth); not for the local Docker one.
    qdrant_api_key: SecretStr | None = None
    # If set, Qdrant runs embedded in this process (qdrant-client's local mode), storing its data
    # in this folder, and QDRANT_URL is ignored. Used by the single-container hosted app (Render);
    # one process at a time can open the folder.
    qdrant_path: str | None = None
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

    # Versioned prompt files: prompts/<name>_<version>.md. Every prompt uses PROMPT_VERSION
    # unless PROMPT_VERSIONS (JSON, e.g. {"snapshot": "v2"}) pins it to another version.
    prompts_dir: str = "prompts"
    prompt_version: str = "v1"
    prompt_versions: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_PROMPT_VERSIONS))

    reasoning_effort_extraction: ReasoningEffort = "low"
    reasoning_effort_analysis: ReasoningEffort = "medium"

    request_timeout_s: float = Field(default=120.0, gt=0)
    max_attempts: int = Field(default=4, ge=1)

    # USD per 1M tokens. No defaults: prices must come from the user's config, not be guessed.
    input_cost_per_mtok: float | None = Field(default=None, ge=0)
    cached_input_cost_per_mtok: float | None = Field(default=None, ge=0)
    output_cost_per_mtok: float | None = Field(default=None, ge=0)
    embedding_cost_per_mtok: float | None = Field(default=None, ge=0)

    # Result cache (core/cache.py): LLM outputs keyed by question, filters, retrieved chunk IDs
    # and prompt version. The ablation turns it off so it measures real calls.
    result_cache_enabled: bool = True
    result_cache_path: str = "data/cache/results.sqlite"

    # API (api/main.py). The token budget caps the LLM tokens (input + output) one request may
    # spend; it is checked before each LLM call. A measured full analysis (snapshot, risks,
    # memo) used about 31k tokens. Rate limits use the `limits` syntax, per
    # client IP; /analyze and /memo share one limit.
    corpus_dir: str = "corpus"  # the committed sample filings
    # At API startup, ingest every PDF in CORPUS_DIR if the keyword index is empty (a fresh
    # container, e.g. on Render, whose free disk does not survive restarts). Runs in
    # the background; chunks already in Qdrant are not re-embedded.
    auto_ingest: bool = False
    request_token_budget: int = Field(default=60_000, ge=1)
    rate_limit_ask: str = "30/minute"
    rate_limit_analyze: str = "6/minute"
    rate_limit_ingest: str = "2/minute"
    # Limits are per UI session (X-Session-ID header), else per IP. This per-IP cap on each
    # endpoint backs them up, since a client could send a new session ID with every request.
    rate_limit_per_ip: str = "120/minute"
    # PDF uploads to POST /ingest: largest file, and most pages, accepted.
    max_upload_mb: float = Field(default=30.0, gt=0)
    max_upload_pages: int = Field(default=500, ge=1)

    @property
    def chunk_overlap_tokens(self) -> int:
        return round(self.chunk_tokens * self.chunk_overlap)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # values come from the environment
