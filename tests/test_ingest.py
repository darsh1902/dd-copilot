from pathlib import Path

import pymupdf
import pytest

from core.domain import Page
from core.errors import BudgetExceededError, DocumentTooLargeError, IngestionError
from core.ingest import (
    company_name,
    cover_metadata,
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


# Cover-page layouts as PyMuPDF extracts them from real 10-Ks (company and figures invented).
TABLE_ROW_COVER = (
    "FORM 10-K\n(Mark One)\nFor the fiscal year ended September\u00a026, 2026\n"
    "Securities registered pursuant to Section 12(b) of the Act:\n"
    "Title of each class\nTrading\nsymbol(s)\nName of each exchange on which registered\n"
    "Common Stock, $0.00001 par value per share\nACME\nThe Nasdaq Stock Market LLC\n"
    "1.625% Notes due 2030\n\u2014\nThe Nasdaq Stock Market LLC\n"
    "Securities registered pursuant to Section 12(g) of the Act: None"
)
SPACED_COVER = (
    "FORM 10-K\n\u00a0\nFor the Fiscal Year Ended June 30, 2026\n\u00a0\n"
    "Securities registered pursuant to Section 12(b) of the Act:\n\u00a0\n"
    "Title of each class\n\u00a0\nTrading Symbol \u00a0\n"
    "Common stock\n\u00a0\nACME\n\u00a0\nNASDAQ\n"
    "Securities registered pursuant to Section 12(g) of the Act:\nNone"
)
UPPERCASE_COVER = (
    "FORM 10-K\nFOR THE FISCAL YEAR ENDED MAY 31, 2026\n"
    "SECURITIES REGISTERED PURSUANT TO SECTION 12(B) OF THE ACT:\n"
    "Class B Common Stock\nACME\nNew York Stock Exchange\n(Title of each class)\n"
    "SECURITIES REGISTERED PURSUANT TO SECTION 12(G) OF THE ACT:\nNONE"
)


@pytest.mark.parametrize(
    "cover",
    [TABLE_ROW_COVER, SPACED_COVER, UPPERCASE_COVER],
    ids=["table-rows", "spaced-cells", "uppercase"],
)
def test_cover_metadata_reads_ticker_year_and_form(cover: str) -> None:
    assert cover_metadata([Page(page=1, text=cover)]) == ("ACME", 2026, "10-K")


def test_cover_metadata_is_none_for_what_the_cover_omits() -> None:
    assert cover_metadata([Page(page=1, text="Annual report of Acme")]) == (None, None, None)


def test_load_filing_needs_no_special_file_name(tmp_path: Path) -> None:
    pdf = tmp_path / "acme-annual-report.pdf"
    pdf.write_bytes(make_pdf([UPPERCASE_COVER, "ITEM 1. BUSINESS"]))
    filing = load_filing(pdf)
    assert (filing.ticker, filing.fiscal_year, filing.form) == ("ACME", 2026, "10-K")


def test_cover_page_wins_over_the_file_name(tmp_path: Path) -> None:
    pdf = tmp_path / "ACME_2025_10K.pdf"  # a wrong year in the name
    pdf.write_bytes(make_pdf([UPPERCASE_COVER]))
    assert load_filing(pdf).fiscal_year == 2026


def test_unreadable_metadata_names_what_is_missing(tmp_path: Path) -> None:
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(make_pdf(["FORM 10-K\nFor the fiscal year ended May 31, 2026"]))
    with pytest.raises(IngestionError, match="could not read the ticker from the cover page"):
        load_filing(pdf)
