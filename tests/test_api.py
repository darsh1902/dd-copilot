"""The API over fakes: the real app and composition root, with every port replaced by a fake.

The container builds the real retriever, pipelines and agents from `tests/fakes.py`, so these
tests cover the wiring as well as the HTTP layer. No network, no OpenAI, no Qdrant.
"""

import threading
from pathlib import Path
from typing import Any, TypeVar

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from api.main import create_app
from core.config import Settings
from core.container import Container
from core.domain import Chunk, Citation, ReasoningEffort
from core.errors import LLMError
from core.ingest import load_filing_html
from core.schemas import Answer
from tests.fakes import (
    FILING_HTML,
    FakeEmbedder,
    FakeKeywordIndex,
    FakeLLMClient,
    IdentityReranker,
    InMemoryResultCache,
    InMemoryVectorStore,
)
from tests.rigs import CORPUS, MEMO, PROMPTS, RISKS, SNAPSHOT, SUPPLY_QUOTE
from tests.test_ingest import make_pdf

T = TypeVar("T", bound=BaseModel)

QUESTION = "What supplier risk does Acme describe?"
ANSWER = Answer(
    answer="Acme relies on one widget supplier.",
    found=True,
    citations=[Citation(chunk_id="supply", page=10, quote=SUPPLY_QUOTE)],
)


class Api:
    def __init__(
        self,
        tmp_path: Path,
        outputs: list[BaseModel] | None = None,
        *,
        llm: Any = None,
        fakes: bool = True,
        corpus: list[Chunk] = CORPUS,
        **overrides: Any,
    ) -> None:
        settings = Settings(
            _env_file=None,
            openai_api_key=None,
            prompts_dir=str(PROMPTS.directory),
            bm25_path=str(tmp_path / "bm25.json"),
            corpus_dir=str(tmp_path / "corpus"),
            result_cache_path=str(tmp_path / "cache.sqlite"),
            retrieval_mode="hybrid",
            top_n=4,
            **overrides,
        )
        self.container = Container(settings)
        self.llm = llm or FakeLLMClient(outputs or [])
        self.container.keyword_index = FakeKeywordIndex(corpus)
        if fakes:
            embedder = FakeEmbedder()
            store = InMemoryVectorStore()
            store.upsert(corpus, embedder.embed([c.text for c in corpus]))
            self.container.embedder = embedder
            self.container.vector_store = store
            self.container.reranker = IdentityReranker()
            self.container.llm_adapter = self.llm
            self.container.result_cache = InMemoryResultCache()
        self.app = create_app(self.container, configure_logs=False)
        self.client = TestClient(self.app)

    @property
    def calls(self) -> int:
        return len(self.llm.calls)


class FailingLLM:
    """`LLMClient` whose every call fails the way the adapter reports exhausted retries."""

    def __init__(self) -> None:
        self.calls: list[object] = []

    def parse(
        self, *, system: str, user: str, schema: type[T], effort: ReasoningEffort, prefix: str = ""
    ) -> T:
        raise LLMError("OpenAI call failed after 4 attempt(s): 503 Service Unavailable")


def ask(api: Api, **body: Any) -> Any:
    return api.client.post("/ask", json={"question": QUESTION, **body})


# --- /health and /filings -----------------------------------------------------------------------


def test_health_and_filings(tmp_path: Path) -> None:
    api = Api(tmp_path)
    health = api.client.get("/health")
    assert health.status_code == 200
    assert health.json() | {"filings": 2} == {
        "status": "ok",
        "model": "gpt-6-luna",
        "retrieval_mode": "hybrid",
        "prompts": {"answer": "v1", "snapshot": "v2", "risks": "v1", "memo": "v1"},
        "filings": 2,
        "result_cache": True,
        "request_token_budget": 60_000,
        "ingesting": False,
    }
    filings = api.client.get("/filings").json()["filings"]
    assert [(f["ticker"], f["company"], f["fiscal_year"]) for f in filings] == [
        ("ACME", "Acme Corp.", 2026),
        ("TEST", "Test Co.", 2026),
    ]


# --- /ask ---------------------------------------------------------------------------------------


def test_ask_returns_a_verified_answer_with_sources_and_debug_view(tmp_path: Path) -> None:
    api = Api(tmp_path, [ANSWER])
    response = ask(api, ticker="acme", fiscal_year=2026)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "verified" and body["found"] is True
    [citation] = body["citations"]
    assert citation["verified"] is True and citation["outcome"] == "exact"
    assert body["cached"] is False and body["prompt_id"] == "answer_v1"
    assert body["usage"]["llm_calls"] == 1 and body["usage"]["cost_usd"] == pytest.approx(0.001)

    sources = [s["chunk_id"] for s in body["sources"]]
    assert "supply" in sources and len(sources) == 4
    debug = body["retrieval"]
    assert debug["mode"] == "hybrid" and debug["filter_source"] == "caller"
    assert debug["filters"] == {"ticker": "ACME", "fiscal_year": 2026, "items": None}
    assert [r["rank"] for r in debug["rows"]] == [1, 2, 3, 4]
    assert [r["chunk_id"] for r in debug["rows"]] == sources
    assert all(r["fused_rank"] is not None for r in debug["rows"])
    supply = next(r for r in debug["rows"] if r["chunk_id"] == "supply")
    assert supply["pages"] == "10-11" and supply["item"] == "1A"
    assert {s["stage"] for s in body["stages"]} >= {"filters", "dense_search", "generate", "verify"}


def test_repeat_question_is_served_from_the_cache(tmp_path: Path) -> None:
    api = Api(tmp_path, [ANSWER])  # one scripted output: a second model call would fail
    first, second = ask(api, ticker="ACME").json(), ask(api, ticker="ACME").json()
    assert (first["cached"], second["cached"]) == (False, True)
    assert second["status"] == "verified" and second["usage"]["llm_calls"] == 0
    assert api.calls == 1


def test_filters_are_inferred_when_not_given(tmp_path: Path) -> None:
    api = Api(tmp_path, [ANSWER])
    debug = ask(api).json()["retrieval"]
    assert debug["filter_source"] == "inferred" and debug["filters"]["ticker"] == "ACME"


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "  hi  "},
        {"question": "x" * 1001},
        {"question": QUESTION, "ticker": "AC ME"},
        {"question": QUESTION, "fiscal_year": 1800},
        {"question": QUESTION, "items": ["99Z"]},
        {"question": QUESTION, "items": []},
        {"question": QUESTION, "top_n": 50},  # unknown fields are rejected
        {"ticker": "ACME"},
    ],
)
def test_invalid_questions_are_rejected(tmp_path: Path, body: dict[str, Any]) -> None:
    api = Api(tmp_path)
    assert api.client.post("/ask", json=body).status_code == 422
    assert api.calls == 0


def test_unknown_filing_is_404(tmp_path: Path) -> None:
    api = Api(tmp_path)
    response = ask(api, ticker="ZZZ")
    assert response.status_code == 404 and response.json()["error"] == "not_found"
    assert ask(api, ticker="ACME", fiscal_year=2019).status_code == 404


def test_request_over_the_token_budget_is_refused(tmp_path: Path) -> None:
    api = Api(tmp_path, [ANSWER], request_token_budget=100)
    response = ask(api, ticker="ACME")
    assert response.status_code == 422
    assert response.json()["error"] == "budget_exceeded"
    assert "REQUEST_TOKEN_BUDGET" in response.json()["detail"]
    assert api.calls == 0


def test_ask_is_rate_limited(tmp_path: Path) -> None:
    api = Api(tmp_path, [ANSWER], rate_limit_ask="2/minute")
    assert [ask(api, ticker="ACME").status_code for _ in range(3)] == [200, 200, 429]
    assert ask(api).json()["error"] == "rate_limited"


def test_model_failure_is_502(tmp_path: Path) -> None:
    api = Api(tmp_path, llm=FailingLLM())
    response = ask(api, ticker="ACME")
    assert response.status_code == 502 and response.json()["error"] == "llm_failed"


def test_missing_api_key_is_503(tmp_path: Path) -> None:
    api = Api(tmp_path, fakes=False)  # real OpenAI adapters, no key
    response = ask(api, ticker="ACME")
    assert response.status_code == 503
    assert response.json()["error"] == "not_configured"
    assert "OPENAI_API_KEY" in response.json()["detail"]


# --- /analyze and /memo -------------------------------------------------------------------------


def test_analyze_then_memo_from_the_cache(tmp_path: Path) -> None:
    api = Api(tmp_path, [SNAPSHOT, RISKS, MEMO])
    response = api.client.post("/analyze/acme/2026")

    assert response.status_code == 200
    body = response.json()
    assert body["ticker"] == "ACME" and body["cached"] is False
    assert body["snapshot"]["name"] == "Acme Corp." and body["snapshot"]["verified"] is True
    assert [(r["severity"], r["verified"]) for r in body["risks"]] == [
        ("high", True),
        ("medium", False),  # its quote is not in the cited chunk
    ]
    assert body["risks"][1]["citations"][0]["outcome"] == "no_match"
    assert {s["chunk_id"] for s in body["sources"]} == {"business", "supply", "fx"}
    assert body["memo"]["markdown"].startswith("# Diligence memo: Acme Corp. (ACME)")
    assert body["usage"]["llm_calls"] == 3

    memo = api.client.get("/memo/ACME/2026")
    assert memo.status_code == 200
    assert memo.json()["cached"] is True and memo.json()["usage"]["llm_calls"] == 0
    assert memo.json()["memo"]["markdown"] == body["memo"]["markdown"]
    assert api.calls == 3


def test_analyze_and_memo_share_a_rate_limit(tmp_path: Path) -> None:
    api = Api(tmp_path, [SNAPSHOT, RISKS, MEMO], rate_limit_analyze="1/minute")
    assert api.client.post("/analyze/ACME/2026").status_code == 200
    assert api.client.get("/memo/ACME/2026").status_code == 429


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/analyze/ZZZ/2026", 404),
        ("/analyze/ACME/2025", 404),
        ("/analyze/AC1/2026", 422),
        ("/analyze/ACME/1800", 422),
        ("/memo/ZZZ/2026", 404),
    ],
)
def test_analyze_rejects_bad_or_unknown_filings(tmp_path: Path, path: str, status: int) -> None:
    api = Api(tmp_path)
    method = api.client.get if path.startswith("/memo") else api.client.post
    assert method(path).status_code == status
    assert api.calls == 0


# --- /ingest ------------------------------------------------------------------------------------

FILING_TEXT = [
    "ZETA WIDGETS INC.\n(Exact name of registrant as specified in its charter)\nForm 10-K",
    "Item 1. Business\nZeta Widgets makes industrial widgets for factories.",
    "Item 1A. Risk Factors\nWe depend on a single supplier of widget parts.",
]


def write_pdf(path: Path, pages: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(make_pdf(pages))


def test_ingest_indexes_a_filing_idempotently(tmp_path: Path) -> None:
    api = Api(tmp_path)
    write_pdf(tmp_path / "corpus" / "ZETA_2026_10K.pdf", FILING_TEXT)

    first = api.client.post("/ingest", json={"files": ["ZETA_2026_10K.pdf"]}).json()
    [result] = first["results"]
    assert first["failed"] == 0 and result["ok"] is True
    assert (result["ticker"], result["fiscal_year"], result["form"]) == ("ZETA", 2026, "10-K")
    assert result["chunks"] > 0 and result["embedded"] == result["chunks"]
    filings = api.client.get("/filings").json()["filings"]
    assert ("ZETA", "ZETA WIDGETS INC.") in {(f["ticker"], f["company"]) for f in filings}

    [again] = api.client.post("/ingest").json()["results"]  # no body: the whole corpus folder
    assert again["embedded"] == 0 and again["unchanged"] == result["chunks"]


def test_unreadable_file_is_reported_not_fatal(tmp_path: Path) -> None:
    api = Api(tmp_path)
    write_pdf(tmp_path / "corpus" / "ZETA_2026_10K.pdf", FILING_TEXT)
    (tmp_path / "corpus" / "BAD_2026_10K.pdf").write_bytes(b"not a pdf")

    body = api.client.post("/ingest").json()
    assert body["failed"] == 1
    assert {r["file"]: r["ok"] for r in body["results"]} == {
        "BAD_2026_10K.pdf": False,
        "ZETA_2026_10K.pdf": True,
    }


@pytest.mark.parametrize(
    ("files", "status"),
    [
        (["../secrets_2026_10K.pdf"], 422),
        (["notes.txt"], 422),
        (["ZETA_2026_10K.pdf"], 404),  # valid name, not in the folder
        ([], 422),
    ],
)
def test_ingest_validates_file_names(tmp_path: Path, files: list[str], status: int) -> None:
    api = Api(tmp_path)
    assert api.client.post("/ingest", json={"files": files}).status_code == status


def test_ingest_with_an_empty_corpus_is_404(tmp_path: Path) -> None:
    assert Api(tmp_path).client.post("/ingest").status_code == 404


class BlockingEmbedder(FakeEmbedder):
    """Holds each call until `release` is set, so a test can look at a running ingestion."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.started.set()
        assert self.release.wait(timeout=30)
        return super().embed(texts)


def test_auto_ingest_indexes_the_corpus_at_startup(tmp_path: Path) -> None:
    write_pdf(tmp_path / "corpus" / "ZETA_2026_10K.pdf", FILING_TEXT)
    api = Api(tmp_path, corpus=[], auto_ingest=True)
    embedder = BlockingEmbedder()
    api.container.embedder = embedder
    with api.client:  # runs the lifespan, which starts the ingestion in the background
        assert embedder.started.wait(timeout=30)
        assert api.client.get("/health").json()["ingesting"] is True
        assert api.client.post("/ingest").status_code == 409  # one ingestion at a time
        embedder.release.set()
        api.app.state.auto_ingest.join(timeout=30)
        assert api.client.get("/health").json()["ingesting"] is False
        filings = api.client.get("/filings").json()["filings"]
    assert [f["ticker"] for f in filings] == ["ZETA"]


def test_auto_ingest_is_off_by_default(tmp_path: Path) -> None:
    write_pdf(tmp_path / "corpus" / "ZETA_2026_10K.pdf", FILING_TEXT)
    api = Api(tmp_path, corpus=[])
    with api.client:
        assert api.client.get("/filings").json()["filings"] == []
    assert not hasattr(api.app.state, "auto_ingest")


# --- /ingest: PDF upload ------------------------------------------------------------------------


def upload(api: Api, name: str, data: bytes, **fields: str) -> Any:
    return api.client.post("/ingest", files={"file": (name, data, "application/pdf")}, data=fields)


def test_upload_reads_metadata_from_the_file_name(tmp_path: Path) -> None:
    api = Api(tmp_path)
    response = upload(api, "ZETA_2026_10K.pdf", make_pdf(FILING_TEXT))
    assert response.status_code == 200
    [result] = response.json()["results"]
    assert result["ok"] and result["file"] == "ZETA_2026_10K.pdf"
    assert (result["ticker"], result["fiscal_year"], result["form"]) == ("ZETA", 2026, "10-K")
    assert result["chunks"] > 0
    tickers = {f["ticker"] for f in api.client.get("/filings").json()["filings"]}
    assert "ZETA" in tickers
    assert not (tmp_path / "corpus").exists()  # indexed, not saved


def test_upload_form_fields_override_the_file_name(tmp_path: Path) -> None:
    api = Api(tmp_path)
    response = upload(
        api,
        "annual report.pdf",
        make_pdf(FILING_TEXT),
        ticker="zeta",
        fiscal_year="2025",
        form="10k",
    )
    assert response.status_code == 200
    [result] = response.json()["results"]
    assert (result["ticker"], result["fiscal_year"], result["form"]) == ("ZETA", 2025, "10-K")


def test_upload_fills_missing_fields_from_the_file_name(tmp_path: Path) -> None:
    api = Api(tmp_path)
    response = upload(api, "ZETA_2026_10K.pdf", make_pdf(FILING_TEXT), fiscal_year="2024")
    [result] = response.json()["results"]
    assert (result["ticker"], result["fiscal_year"]) == ("ZETA", 2024)


COVER_PAGE = (
    "FORM 10-K\nFor the fiscal year ended January 31, 2026\n"
    "ZETA WIDGETS INC.\n(Exact name of registrant as specified in its charter)\n"
    "Securities registered pursuant to Section 12(b) of the Act:\n"
    "Common Stock\nZETA\nNew York Stock Exchange\n"
    "Securities registered pursuant to Section 12(g) of the Act: None"
)


def test_upload_reads_metadata_from_the_cover_page(tmp_path: Path) -> None:
    # Any file name: what a user gets when they save a 10-K from EDGAR.
    pdf = make_pdf([COVER_PAGE, *FILING_TEXT[1:]])
    response = upload(Api(tmp_path), "zeta-20260131.pdf", pdf)
    assert response.status_code == 200
    [result] = response.json()["results"]
    assert (result["ticker"], result["fiscal_year"], result["form"]) == ("ZETA", 2026, "10-K")


def test_upload_without_metadata_is_rejected(tmp_path: Path) -> None:
    # No ticker or fiscal year on the cover page, and a file name that does not give them.
    response = upload(Api(tmp_path), "annual report.pdf", make_pdf(FILING_TEXT))
    assert response.status_code == 422
    assert response.json()["error"] == "ingestion_failed"
    assert "ticker and fiscal year" in response.json()["detail"]


@pytest.mark.parametrize(
    "fields",
    [{"ticker": "ZE TA"}, {"fiscal_year": "1800"}, {"fiscal_year": "soon"}, {"form": "10/K"}],
)
def test_upload_with_invalid_fields_is_422(tmp_path: Path, fields: dict[str, str]) -> None:
    response = upload(Api(tmp_path), "ZETA_2026_10K.pdf", make_pdf(FILING_TEXT), **fields)
    assert response.status_code == 422


def test_upload_must_be_a_pdf(tmp_path: Path) -> None:
    # The client's content type says PDF; the bytes do not.
    response = upload(Api(tmp_path), "ZETA_2026_10K.pdf", b"<html>not a pdf</html>")
    assert response.status_code == 415 and response.json()["error"] == "unsupported_media_type"


def test_upload_over_the_size_limit_is_413(tmp_path: Path) -> None:
    api = Api(tmp_path, max_upload_mb=0.001)  # about 1 KB
    response = upload(api, "ZETA_2026_10K.pdf", b"%PDF-1.7\n" + b"0" * 5000)
    assert response.status_code == 413 and response.json()["error"] == "too_large"


def test_upload_over_the_page_limit_is_422(tmp_path: Path) -> None:
    api = Api(tmp_path, max_upload_pages=2)
    response = upload(api, "ZETA_2026_10K.pdf", make_pdf(FILING_TEXT))  # 3 pages
    assert response.status_code == 422
    assert "MAX_UPLOAD_PAGES" in response.json()["detail"]
    assert "ZETA" not in {f["ticker"] for f in api.client.get("/filings").json()["filings"]}


def test_upload_needs_a_file_field(tmp_path: Path) -> None:
    response = Api(tmp_path).client.post(
        "/ingest", files={"document": ("ZETA_2026_10K.pdf", make_pdf(FILING_TEXT))}
    )
    assert response.status_code == 422 and response.json()["error"] == "invalid_upload"


def test_other_content_types_are_415(tmp_path: Path) -> None:
    response = Api(tmp_path).client.post(
        "/ingest", content=b"ZETA_2026_10K.pdf", headers={"content-type": "text/plain"}
    )
    assert response.status_code == 415


# --- Filings without page numbers (HTML) ------------------------------------------------------


def test_html_citations_name_the_item_instead_of_a_page(tmp_path: Path) -> None:
    api = Api(tmp_path)
    filing = load_filing_html(FILING_HTML.encode(), ticker="ZETA", fiscal_year=2026, form="10-K")
    api.container.ingest_pipeline.run(filing)
    risk = next(c for c in api.container.ingest_pipeline.chunk(filing) if c.item == "1A")
    quote = "a disruption at that supplier could halt our production"
    answer = Answer(
        answer="Zeta depends on one supplier.",
        found=True,
        citations=[Citation(chunk_id=risk.chunk_id, page=7, quote=quote)],  # a made-up page
    )
    api.container.llm_adapter = FakeLLMClient([answer])  # the model is first used below
    body = ask(api, ticker="ZETA", question="What supplier risk does Zeta describe?").json()
    assert body["status"] == "verified"
    [citation] = body["citations"]
    assert (citation["page"], citation["item"], citation["verified"]) == (None, "1A", True)
    source = next(s for s in body["sources"] if s["chunk_id"] == risk.chunk_id)
    assert source["page_start"] is None and source["page_end"] is None
    row = next(r for r in body["retrieval"]["rows"] if r["chunk_id"] == risk.chunk_id)
    assert row["pages"] is None


# --- Rate limits by session ---------------------------------------------------------------------


def session(sid: str) -> dict[str, str]:
    return {"X-Session-ID": sid}


def test_rate_limits_are_per_ui_session(tmp_path: Path) -> None:
    api = Api(tmp_path, [ANSWER], rate_limit_ask="1/minute")
    body = {"question": QUESTION, "ticker": "ACME"}

    def post(sid: str) -> int:
        return api.client.post("/ask", json=body, headers=session(sid)).status_code

    assert post("session-aaaa") == 200
    assert post("session-aaaa") == 429
    assert post("session-bbbb") == 200  # another visitor is not affected


def test_per_ip_cap_backs_up_session_limits(tmp_path: Path) -> None:
    api = Api(tmp_path, [ANSWER], rate_limit_ask="10/minute", rate_limit_per_ip="2/minute")
    body = {"question": QUESTION, "ticker": "ACME"}
    codes = [
        api.client.post("/ask", json=body, headers=session(f"session-{n:04d}")).status_code
        for n in range(3)
    ]
    assert codes == [200, 200, 429]  # new session IDs do not get around the IP cap


def test_malformed_session_ids_fall_back_to_the_ip(tmp_path: Path) -> None:
    api = Api(tmp_path, [ANSWER], rate_limit_ask="1/minute")
    body = {"question": QUESTION, "ticker": "ACME"}
    assert api.client.post("/ask", json=body, headers=session("x")).status_code == 200
    assert api.client.post("/ask", json=body).status_code == 429  # same IP, same bucket
