"""The UI's sample-filing button, run with Streamlit's AppTest against a scripted API."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
APPLE = {"ticker": "AAPL", "company": "Apple Inc.", "form": "10-K", "fiscal_year": 2026}
NIKE = {"ticker": "NKE", "company": "NIKE, Inc.", "form": "10-K", "fiscal_year": 2026}
ACME = {"ticker": "AAA", "company": "Acme", "form": "10-K", "fiscal_year": 2025}
BUTTON = "Try this file: Apple 10-K"


class FakeApi:
    def __init__(self) -> None:
        self.filings: list[dict[str, Any]] = []
        self.busy = False  # an ingestion that includes Apple is running
        self.error: str | None = None
        self.ingests: list[Any] = []

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        path = httpx.URL(url).path
        if path == "/health":
            info = {"model": "m", "retrieval_mode": "dense", "prompts": {}, "ingesting": self.busy}
            return httpx.Response(200, json=info)
        if path == "/filings":
            return httpx.Response(200, json={"filings": self.filings})
        assert (method, path) == ("POST", "/ingest")
        self.ingests.append(kwargs["json"])
        if self.busy:
            self.filings = [*self.filings, APPLE]  # the running ingestion gets to it
            return httpx.Response(409, json={"detail": "busy"})
        if self.error:
            return httpx.Response(200, json={"results": [{"ok": False, "error": self.error}]})
        self.filings = [*self.filings, APPLE]
        result = {"ok": True, "embedding_tokens": 10, "est_cost_usd": None}
        return httpx.Response(200, json={"results": [result]})


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeApi]:
    fake = FakeApi()
    monkeypatch.setattr(httpx, "request", fake.request)
    st.cache_data.clear()
    yield fake
    st.cache_data.clear()


def open_app() -> AppTest:
    app = AppTest.from_file(str(ROOT / "ui/app.py"), default_timeout=20).run()
    assert not app.exception
    return app


def click_sample(app: AppTest) -> AppTest:
    next(b for b in app.button if b.label == BUTTON).click().run()
    assert not app.exception
    return app


def assert_apple_ready(app: AppTest) -> None:
    assert app.selectbox(key="ticker_choice").value == "AAPL"
    assert app.selectbox(key="year_choice").value == 2026
    assert any("click **Analyze**" in s.value for s in app.success)
    assert any(b.label == "Analyze" for b in app.button)


@pytest.mark.parametrize("filings", [[], [ACME, NIKE]])
def test_sample_is_indexed_and_selected(api: FakeApi, filings: list[dict[str, Any]]) -> None:
    api.filings = filings
    assert_apple_ready(click_sample(open_app()))
    assert api.ingests == [{"files": ["AAPL_2026_10K.pdf"]}]


def test_indexed_sample_is_only_selected(api: FakeApi) -> None:
    api.filings = [ACME, APPLE]
    app = open_app()
    assert app.selectbox(key="ticker_choice").value == "AAA"
    assert_apple_ready(click_sample(app))
    assert api.ingests == []


def test_waits_for_a_running_ingestion(api: FakeApi) -> None:
    api.busy = True
    assert_apple_ready(click_sample(open_app()))
    assert len(api.ingests) == 1


def test_ingest_failure_is_shown(api: FakeApi) -> None:
    api.error = "unreadable"
    app = click_sample(open_app())
    assert any("unreadable" in e.value for e in app.error)
    assert not app.success


def test_sample_file_is_bundled() -> None:
    assert (ROOT / "corpus/AAPL_2026_10K.pdf").is_file()
