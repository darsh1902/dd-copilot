"""API request and response schemas: the HTTP contract.

Separate from the domain models (`core/domain.py`) and the LLM output models (`core/schemas.py`),
so either side can change without breaking the other. `api/mapping.py` converts between them.
"""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

TICKER_PATTERN = r"^[A-Za-z.]{1,10}$"
MIN_YEAR, MAX_YEAR = 1990, 2100
FORM_PATTERN = r"^[0-9A-Za-z-]{1,10}$"

Ticker = Annotated[
    str, StringConstraints(strip_whitespace=True, to_upper=True, pattern=TICKER_PATTERN)
]
FiscalYear = Annotated[int, Field(ge=MIN_YEAR, le=MAX_YEAR)]


def _item_label(value: str) -> str:
    """10-K Item labels as the chunker writes them: "1", "1A", "7A", "cover", "unknown"."""
    lowered = value.lower()
    return lowered if lowered in ("cover", "unknown") else value.upper()


Item = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"(?i)^(?:\d{1,2}[a-c]?|cover|unknown)$"),
    AfterValidator(_item_label),
]
# TICKER_YEAR_FORM.pdf, a bare name inside the corpus folder (no paths).
FilingFileName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, pattern=r"^[A-Za-z.]{1,10}_\d{4}_[0-9A-Za-z-]{1,10}\.pdf$"
    ),
]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Requests ------------------------------------------------------------------------------------


class AskRequest(_Request):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)
    ]
    ticker: Ticker | None = None
    fiscal_year: FiscalYear | None = None
    items: Annotated[list[Item], Field(min_length=1, max_length=20)] | None = None


class IngestRequest(_Request):
    """Files in the corpus folder to ingest. Omit `files` to ingest every PDF there."""

    files: Annotated[list[FilingFileName], Field(min_length=1, max_length=50)] | None = None


class UploadFields(_Request):
    """Optional form fields sent with an uploaded PDF. Each one that is missing is read from the
    PDF's cover page, then from a TICKER_YEAR_FORM.pdf file name."""

    ticker: Ticker | None = None
    fiscal_year: FiscalYear | None = None
    form: Annotated[str, StringConstraints(strip_whitespace=True, pattern=FORM_PATTERN)] | None = (
        None
    )


# --- Shared parts --------------------------------------------------------------------------------


class UsageOut(BaseModel):
    """Tokens and estimated cost of one request. `cost_usd` is None when it could not be
    estimated (prices not configured)."""

    llm_calls: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    embedding_tokens: int
    cost_usd: float | None


class StageOut(BaseModel):
    stage: str
    latency_ms: int


class CitationOut(BaseModel):
    chunk_id: str
    page: int | None  # None when the cited chunk has no page numbers (HTML filing)
    item: str | None  # the cited chunk's 10-K Item; None if the chunk is unknown
    quote: str
    verified: bool
    outcome: str  # the verifier's outcome: exact, fuzzy, no_match, unknown_chunk, ...
    score: float


class SourceChunk(BaseModel):
    chunk_id: str
    ticker: str
    company: str
    form: str
    fiscal_year: int
    item: str
    page_start: int | None  # None for filings without page numbers (EDGAR HTML)
    page_end: int | None
    text: str


class FiltersOut(BaseModel):
    ticker: str | None
    fiscal_year: int | None
    items: list[str] | None


# --- /ask ----------------------------------------------------------------------------------------


class RetrievalRow(BaseModel):
    """One chunk the model saw, with its rank and score at each retrieval stage (rank 1 is
    best; None when the chunk was not in that list). For a per-company search, dense, keyword
    and fused ranks are within that chunk's company."""

    rank: int
    chunk_id: str
    ticker: str
    fiscal_year: int
    item: str
    pages: str | None  # "12" or "12-13"; None without page numbers
    score: float  # final score: rerank score, RRF score or cosine, depending on the mode
    fused_rank: int | None
    fused_score: float | None
    dense_rank: int | None
    dense_score: float | None
    keyword_rank: int | None
    keyword_score: float | None


class RetrievalDebug(BaseModel):
    mode: str
    filters: FiltersOut | None
    filter_source: Literal["caller", "inferred", "none"]
    companies: list[str]  # tickers searched one at a time; empty for one global search
    candidates: int  # chunks considered before the final cut (fused list, or dense in dense mode)
    rows: list[RetrievalRow]


class AskResponse(BaseModel):
    question: str
    answer: str
    found: bool
    status: Literal["verified", "partially_verified", "unverified", "not_found"]
    citations: list[CitationOut]
    sources: list[SourceChunk]  # the retrieved chunks, best first
    retrieval: RetrievalDebug
    cached: bool
    prompt_id: str
    trace_id: str
    stages: list[StageOut]
    usage: UsageOut


# --- /analyze and /memo --------------------------------------------------------------------------


class SnapshotOut(BaseModel):
    name: str
    sector: str
    revenue: str | None
    key_customers: list[str]
    competitors: list[str]
    citations: list[CitationOut]
    verified: bool  # every citation checks out


class RiskOut(BaseModel):
    category: str
    severity: Literal["low", "medium", "high"]
    summary: str
    verified: bool
    citations: list[CitationOut]


class MemoOut(BaseModel):
    ticker: str
    fiscal_year: int
    overview: str
    key_risks: list[str]
    open_questions: list[str]
    recommendation: str
    markdown: str


class AnalyzeResponse(BaseModel):
    ticker: str
    fiscal_year: int
    snapshot: SnapshotOut
    risks: list[RiskOut]  # high severity first
    memo: MemoOut
    sources: list[SourceChunk]  # the chunks that citations point to
    cached: bool  # every model output came from the result cache
    trace_id: str
    stages: list[StageOut]
    usage: UsageOut


class MemoResponse(BaseModel):
    memo: MemoOut
    cached: bool
    usage: UsageOut


# --- /ingest, /filings, /health ------------------------------------------------------------------


class IngestFileResult(BaseModel):
    file: str
    ok: bool
    error: str | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    form: str | None = None
    chunks: int = 0
    embedded: int = 0
    unchanged: int = 0
    removed: int = 0
    embedding_tokens: int = 0
    est_cost_usd: float | None = None
    seconds: float = 0.0


class IngestResponse(BaseModel):
    results: list[IngestFileResult]
    failed: int


class FilingOut(BaseModel):
    ticker: str
    company: str
    form: str
    fiscal_year: int


class FilingsResponse(BaseModel):
    filings: list[FilingOut]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model: str
    retrieval_mode: str
    prompts: dict[str, str]  # prompt name -> version in use, e.g. {"snapshot": "v2"}
    filings: int
    result_cache: bool
    request_token_budget: int
    ingesting: bool  # an ingestion (an upload, or AUTO_INGEST at startup) is running


class ErrorResponse(BaseModel):
    error: str  # machine-readable code, e.g. budget_exceeded, rate_limited, not_found
    detail: str
