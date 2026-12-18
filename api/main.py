"""FastAPI backend.

    uvicorn api.main:app --reload

Endpoints (OpenAPI docs at /docs):

- GET  /health                   liveness, configuration, the number of indexed filings and
                                 whether an ingestion is running
- GET  /filings                  the indexed filings (ticker, company, form, fiscal year)
- POST /ask                      answer a question with verified citations and retrieval debug info
- POST /analyze/{ticker}/{year}  company snapshot, risk flags and diligence memo for one filing
- GET  /memo/{ticker}/{year}     the memo only (served from the result cache after /analyze)
- POST /ingest                   JSON: ingest PDFs from the corpus folder (CORPUS_DIR);
                                 multipart/form-data: ingest one uploaded PDF

The API layer only validates input, runs a use case and maps the result: the logic lives in
`core`, and the object graph comes from the composition root (`core.container`). Pipelines are
synchronous (the OpenAI and Qdrant clients are), so each request runs in a worker thread while
the event loop keeps serving others.

Guards: request bodies and path parameters are validated (`api/schemas.py`); each request that
calls the model runs inside a per-request token budget (REQUEST_TOKEN_BUDGET, `core.budget`);
expensive endpoints are rate limited (slowapi) per UI session (the X-Session-ID header the UI
sends, else per client IP), with a per-IP cap behind that; uploads must be PDFs within
MAX_UPLOAD_MB and MAX_UPLOAD_PAGES. Errors come back
as `{"error": code, "detail": message}` with a matching status code.
"""

import re
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, TypeVar

import structlog
from fastapi import FastAPI, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from api import mapping
from api.schemas import (
    MAX_YEAR,
    MIN_YEAR,
    TICKER_PATTERN,
    AnalyzeResponse,
    AskRequest,
    AskResponse,
    ErrorResponse,
    FilingsResponse,
    HealthResponse,
    IngestFileResult,
    IngestRequest,
    IngestResponse,
    MemoResponse,
    UploadFields,
)
from core.agents import Analysis
from core.budget import token_budget
from core.container import Container, build_container
from core.domain import FilingRef
from core.errors import (
    BudgetExceededError,
    ConfigurationError,
    CopilotError,
    IngestionError,
    LLMError,
    RetrievalError,
)
from core.ingest import load_filing, load_filing_bytes
from core.log_config import configure_logging
from core.pipelines.bootstrap import ingest_corpus_if_empty
from core.pipelines.ingest_pipeline import IngestPipeline

log = structlog.get_logger(__name__)

R = TypeVar("R")

PROMPT_NAMES = ("answer", "snapshot", "risks", "memo")

TickerParam = Annotated[str, PathParam(pattern=TICKER_PATTERN, examples=["AAPL"])]
YearParam = Annotated[int, PathParam(ge=MIN_YEAR, le=MAX_YEAR, examples=[2026])]

# Most specific first: the first matching class decides the status code.
ERROR_STATUS: tuple[tuple[type[CopilotError], int, str], ...] = (
    (BudgetExceededError, 422, "budget_exceeded"),
    (IngestionError, 422, "ingestion_failed"),
    (ConfigurationError, 503, "not_configured"),
    (RetrievalError, 503, "retrieval_failed"),
    (LLMError, 502, "llm_failed"),
    (CopilotError, 500, "internal_error"),
)

SESSION_HEADER = "X-Session-ID"
_SESSION_ID = re.compile(r"[A-Za-z0-9-]{8,64}")


def client_key(request: Request) -> str:
    """Rate-limit key: the UI session (X-Session-ID), else the client IP. Behind docker-compose
    every UI request comes from the UI container's IP, so the IP alone would make all visitors
    share one limit."""
    session = request.headers.get(SESSION_HEADER, "")
    if _SESSION_ID.fullmatch(session):
        return f"session:{session}"
    return f"ip:{get_remote_address(request)}"


ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in (404, 409, 413, 415, 422, 429, 500, 502, 503)
}


class ApiError(Exception):
    """An error the API itself decides on (unknown filing, ingestion already running)."""

    def __init__(self, status: int, code: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail


def _error(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(ErrorResponse(error=code, detail=detail).model_dump(), status_code=status)


async def _copilot_error(request: Request, exc: Exception) -> JSONResponse:
    status, code = next((s, c) for cls, s, c in ERROR_STATUS if isinstance(exc, cls))
    log.warning("request_failed", path=request.url.path, error=code, status=status)
    return _error(status, code, str(exc))


async def _api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return _error(exc.status, exc.code, exc.detail)


async def _rate_limited(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RateLimitExceeded)
    log.warning("rate_limited", path=request.url.path, limit=str(exc.detail))
    return _error(429, "rate_limited", f"Rate limit exceeded: {exc.detail}")


def require_indexed(catalog: list[FilingRef], ticker: str | None, year: int | None) -> None:
    """ApiError 404 unless some indexed filing matches the ticker and year that are given."""
    if ticker is None and year is None:
        return
    if any(
        (ticker is None or f.ticker == ticker) and (year is None or f.fiscal_year == year)
        for f in catalog
    ):
        return
    what = " ".join(x for x in (ticker, f"fiscal {year}" if year else None) if x)
    raise ApiError(
        404,
        "not_found",
        f"No indexed filing for {what}. GET /filings lists them; POST /ingest adds one.",
    )


def ingest_files(pipeline: IngestPipeline, paths: list[Path]) -> list[IngestFileResult]:
    """Ingest each file; a file that cannot be read or indexed is reported, not fatal."""
    results = []
    for path in paths:
        try:
            results.append(mapping.ingest_ok(path.name, pipeline.run(load_filing(path))))
        except (IngestionError, RetrievalError) as exc:
            log.error("ingest_failed", file=path.name, error=str(exc))
            results.append(mapping.ingest_failed(path.name, str(exc)))
    return results


def corpus_paths(corpus: Path, files: list[str] | None) -> list[Path]:
    """The requested files inside `corpus` (all PDFs there if None). ApiError 404 if any is
    missing. File names are validated by the schema, so they cannot leave the folder."""
    if files is None:
        paths = sorted(corpus.glob("*.pdf"))
        if not paths:
            raise ApiError(404, "not_found", f"No PDFs in the corpus folder {corpus}.")
        return paths
    paths = [corpus / name for name in dict.fromkeys(files)]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise ApiError(404, "not_found", f"Not in the corpus folder {corpus}: {missing}")
    return paths


# Multipart framing around the file (boundaries, headers, the small form fields).
_FORM_OVERHEAD_BYTES = 64 * 1024

INGEST_BODY: dict[str, Any] = {
    "requestBody": {
        "required": False,
        "content": {
            "application/json": {"schema": IngestRequest.model_json_schema()},
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "ticker": {"type": "string", "examples": ["AAPL"]},
                        "fiscal_year": {"type": "integer", "examples": [2026]},
                        "form": {"type": "string", "examples": ["10-K"]},
                    },
                }
            },
        },
    }
}


@dataclass(frozen=True)
class Upload:
    filename: str
    data: bytes
    # Given as form fields, else read from the PDF's cover page (then its file name).
    ticker: str | None
    fiscal_year: int | None
    form: str | None


def validation_error(exc: ValidationError) -> RequestValidationError:
    """A pydantic error on a body the route parsed itself, reported like FastAPI's own 422s."""
    errors = exc.errors(include_url=False, include_context=False)
    return RequestValidationError([{**e, "loc": ("body", *e["loc"])} for e in errors])


async def json_body(request: Request) -> IngestRequest | None:
    content_type = request.headers.get("content-type", "")
    raw = await request.body()
    if not raw.strip():
        return None
    if content_type and not content_type.startswith("application/json"):
        raise ApiError(415, "unsupported_media_type", "Send JSON or multipart/form-data.")
    try:
        return IngestRequest.model_validate_json(raw)
    except ValidationError as exc:
        raise validation_error(exc) from exc


def too_large(max_bytes: int) -> ApiError:
    return ApiError(
        413, "too_large", f"Upload is over the {max_bytes / 2**20:g} MB limit (MAX_UPLOAD_MB)."
    )


async def read_upload(request: Request, max_bytes: int) -> Upload:
    """The uploaded PDF and any filing metadata sent with it as form fields."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > max_bytes + _FORM_OVERHEAD_BYTES:
        raise too_large(max_bytes)
    async with request.form(max_files=1, max_fields=10) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise ApiError(422, "invalid_upload", "Send the PDF in a form field named 'file'.")
        data = await file.read(max_bytes + 1)
        filename = Path(file.filename or "upload.pdf").name
        given = {
            k: v
            for k in ("ticker", "fiscal_year", "form")
            if isinstance(v := form.get(k), str) and v.strip()
        }
    if len(data) > max_bytes:
        raise too_large(max_bytes)
    if not data.startswith(b"%PDF-"):
        raise ApiError(415, "unsupported_media_type", "Only PDF files are accepted.")
    try:
        fields = UploadFields.model_validate(given)
    except ValidationError as exc:
        raise validation_error(exc) from exc

    return Upload(filename, data, fields.ticker, fields.fiscal_year, fields.form)


def ingest_upload(pipeline: IngestPipeline, upload: Upload, max_pages: int) -> IngestFileResult:
    """Ingest one uploaded PDF. Unlike a corpus batch, its errors fail the request."""
    filing = load_filing_bytes(
        upload.data,
        ticker=upload.ticker,
        fiscal_year=upload.fiscal_year,
        form=upload.form,
        max_pages=max_pages,
        source=upload.filename,
    )
    return mapping.ingest_ok(upload.filename, pipeline.run(filing))


def create_app(container: Container | None = None, *, configure_logs: bool = True) -> FastAPI:
    """Build the app around a container (the composition root). Tests pass one wired with
    fakes; `configure_logs` sets up structlog when the server starts."""
    services = container or build_container()
    settings = services.settings
    limiter = Limiter(key_func=client_key)  # in-memory counters, per process
    per_ip = limiter.limit(settings.rate_limit_per_ip, key_func=get_remote_address)
    ingest_lock = threading.Lock()

    def auto_ingest() -> None:
        """AUTO_INGEST: index the corpus folder if the index is empty. Holds the ingest lock, so
        uploads get 409 until it is done; /health reports `ingesting` meanwhile."""
        with ingest_lock:
            try:
                ingest_corpus_if_empty(services.ingest_pipeline, Path(settings.corpus_dir))
            except CopilotError as exc:
                log.error("auto_ingest_failed", error=str(exc))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if configure_logs:
            configure_logging(verbose=True)
        if settings.auto_ingest:
            # In the background, so the API serves (and reports progress) while it runs.
            app.state.auto_ingest = threading.Thread(
                target=auto_ingest, name="auto-ingest", daemon=True
            )
            app.state.auto_ingest.start()
        yield

    app = FastAPI(
        title="Due Diligence Co-Pilot API",
        version="0.1.0",
        summary="Verified, cited answers and risk analysis over SEC 10-K filings.",
        lifespan=lifespan,
        responses=ERROR_RESPONSES,
    )
    app.state.limiter = limiter
    app.add_exception_handler(CopilotError, _copilot_error)
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RateLimitExceeded, _rate_limited)

    async def budgeted(fn: Callable[[], R]) -> R:
        """Run a model-calling use case in a worker thread, inside the token budget."""

        def call() -> R:
            with token_budget(settings.request_token_budget):
                return fn()

        return await run_in_threadpool(call)

    async def exclusive(job: Callable[[], R]) -> R:
        """Run an ingestion in a worker thread; one at a time (they write the same indexes)."""
        if not ingest_lock.acquire(blocking=False):
            raise ApiError(409, "busy", "An ingestion is already running. Try again later.")
        try:
            return await run_in_threadpool(job)
        finally:
            ingest_lock.release()

    async def catalog() -> list[FilingRef]:
        return await run_in_threadpool(services.keyword_index.catalog)

    async def analysis(ticker: str, year: int) -> Analysis:
        ticker = ticker.upper()
        require_indexed(await catalog(), ticker, year)
        return await budgeted(lambda: services.agents.analyze(ticker, year))

    @app.get("/health")
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model=settings.model_name,
            retrieval_mode=settings.retrieval_mode,
            prompts={name: services.prompts.version_of(name) for name in PROMPT_NAMES},
            filings=len(await catalog()),
            result_cache=settings.result_cache_enabled,
            request_token_budget=settings.request_token_budget,
            ingesting=ingest_lock.locked(),
        )

    @app.get("/filings")
    async def filings() -> FilingsResponse:
        return FilingsResponse(filings=[mapping.filing_out(f) for f in await catalog()])

    @app.post("/ask")
    @limiter.limit(settings.rate_limit_ask)
    @per_ip
    async def ask(request: Request, body: AskRequest) -> AskResponse:
        """Answer from the filings with verified citations. Without ticker or fiscal_year,
        both are inferred from the question when it names one company or year."""
        require_indexed(await catalog(), body.ticker, body.fiscal_year)
        filters = mapping.to_filters(body)
        result = await budgeted(lambda: services.answer_pipeline.run(body.question, filters))
        return mapping.ask_response(result)

    @app.post("/analyze/{ticker}/{year}")
    @limiter.shared_limit(settings.rate_limit_analyze, scope="analysis")
    @per_ip
    async def analyze(request: Request, ticker: TickerParam, year: YearParam) -> AnalyzeResponse:
        """Snapshot, risk flags and memo for one filing. Repeat calls are served from the
        result cache while the filing and prompts are unchanged."""
        return mapping.analyze_response(await analysis(ticker, year))

    @app.get("/memo/{ticker}/{year}")
    @limiter.shared_limit(settings.rate_limit_analyze, scope="analysis")
    @per_ip
    async def memo(request: Request, ticker: TickerParam, year: YearParam) -> MemoResponse:
        """The diligence memo. Runs the analysis if needed, so after POST /analyze it costs
        only retrieval (no model calls)."""
        return mapping.memo_response(await analysis(ticker, year))

    @app.post("/ingest", openapi_extra=INGEST_BODY)
    @limiter.shared_limit(settings.rate_limit_ingest, scope="ingest")
    @per_ip
    async def ingest(request: Request) -> IngestResponse:
        """Parse, chunk, embed and index filings. Idempotent: unchanged chunks are not
        re-embedded. One ingestion runs at a time.

        - JSON `{"files": [...]}` (or no body): PDFs from the corpus folder. A file that cannot
          be read is reported in its result; the others are still ingested.
        - multipart/form-data: one uploaded PDF in `file`. Ticker, fiscal year and form are read
          from its cover page; optional `ticker`, `fiscal_year` and `form` fields override them.
          It replaces any indexed filing with the same ticker, year and form.
        """
        job: Callable[[], list[IngestFileResult]]
        if request.headers.get("content-type", "").startswith("multipart/form-data"):
            upload = await read_upload(request, int(settings.max_upload_mb * 2**20))
            max_pages = settings.max_upload_pages

            def job() -> list[IngestFileResult]:
                return [ingest_upload(services.ingest_pipeline, upload, max_pages)]
        else:
            body = await json_body(request)
            paths = corpus_paths(Path(settings.corpus_dir), body.files if body else None)

            def job() -> list[IngestFileResult]:
                return ingest_files(services.ingest_pipeline, paths)

        results = await exclusive(job)
        return IngestResponse(results=results, failed=sum(not r.ok for r in results))

    return app


app = create_app()
