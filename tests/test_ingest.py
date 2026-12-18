from pathlib import Path

import pymupdf
import pytest

from core.domain import Page
from core.errors import BudgetExceededError, DocumentTooLargeError, IngestionError
from core.ingest import (
    company_name,
    estimate_tokens,
    extract_pages,
    load_document,
    load_filing,
    parse_filing_name,
)
from core.tokens import count_tokens

MODEL = "gpt-6-luna"


def make_pdf(texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def test_extracts_pages_numbered_from_one() -> None:
    pages = extract_pages(make_pdf(["First page", "Second page"]))
    assert [p.page for p in pages] == [1, 2]
    assert "Second page" in pages[1].text


def test_tagged_text_has_page_tags() -> None:
    doc = load_document(make_pdf(["Alpha", "Beta"]), max_tokens=10_000, model=MODEL)
    assert doc.tagged_text.startswith("[PAGE 1]\nAlpha")
    assert "[PAGE 2]\nBeta" in doc.tagged_text
    assert doc.estimated_tokens == estimate_tokens(doc.tagged_text, MODEL)


def test_over_budget_raises_clear_error() -> None:
    with pytest.raises(DocumentTooLargeError, match="MAX_DOC_TOKENS") as exc_info:
        load_document(make_pdf(["word " * 100]), max_tokens=10, model=MODEL)
    assert isinstance(exc_info.value, BudgetExceededError)


def test_invalid_pdf_raises() -> None:
    with pytest.raises(IngestionError):
        extract_pages(b"not a pdf")


def test_pdf_without_text_raises() -> None:
    with pytest.raises(IngestionError, match="no extractable text"):
        extract_pages(make_pdf([""]))


def test_reads_from_path(tmp_path: Path) -> None:
    pdf = tmp_path / "AAPL_2026_10K.pdf"
    pdf.write_bytes(make_pdf(["From disk"]))
    assert "From disk" in extract_pages(pdf)[0].text


def test_empty_file_raises_ingestion_error(tmp_path: Path) -> None:
    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(b"")
    with pytest.raises(IngestionError, match="Could not open PDF"):
        extract_pages(pdf)


def test_token_counts_use_tiktoken() -> None:
    # A model tiktoken cannot map falls back to o200k_base; embedding models map exactly.
    assert estimate_tokens("Risk factors", MODEL) == count_tokens("Risk factors", "gpt-4o")
    assert count_tokens("", MODEL) == 0
    assert count_tokens("hello <|endoftext|>", MODEL) > 0  # special tokens counted, not rejected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("AAPL_2026_10K.pdf", ("AAPL", 2026, "10-K")),
        ("msft_2025_10q.pdf", ("MSFT", 2025, "10-Q")),
        ("BRK.B_2024_10-K.pdf", ("BRK.B", 2024, "10-K")),
    ],
)
def test_parse_filing_name(name: str, expected: tuple[str, int, str]) -> None:
    assert parse_filing_name(Path(name)) == expected


@pytest.mark.parametrize("name", ["AAPL_10K.pdf", "AAPL_26_10K.pdf", "AAPL_2026_10K.txt", "x.pdf"])
def test_parse_filing_name_rejects_other_names(name: str) -> None:
    with pytest.raises(IngestionError, match="TICKER_YEAR_FORM"):
        parse_filing_name(Path(name))


@pytest.mark.parametrize(
    ("cover", "expected"),
    [
        ("File Number: 001-0000\nTest Co.\n(Exact name of Registrant as specified)", "Test Co."),
        ("Commission File Number 1 \n\n  TEST\u00a0CORPORATION\nDELAWARE", "TEST CORPORATION"),
        ("No registrant name here", None),
    ],
    ids=["exact-name-label", "after-file-number", "missing"],
)
def test_company_name_from_cover_page(cover: str, expected: str | None) -> None:
    assert company_name([Page(page=1, text=cover)]) == expected


def test_load_filing_reads_metadata(tmp_path: Path) -> None:
    pdf = tmp_path / "TEST_2026_10K.pdf"
    pdf.write_bytes(make_pdf(["Commission File Number 1\nTest Co.", "ITEM 1. BUSINESS"]))
    filing = load_filing(pdf)
    assert (filing.ticker, filing.company, filing.form, filing.fiscal_year) == (
        "TEST",
        "Test Co.",
        "10-K",
        2026,
    )
    assert len(filing.pages) == 2


def test_load_filing_falls_back_to_ticker_for_company(tmp_path: Path) -> None:
    pdf = tmp_path / "TEST_2026_10K.pdf"
    pdf.write_bytes(make_pdf(["No cover page"]))
    assert load_filing(pdf).company == "TEST"
