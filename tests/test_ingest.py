from pathlib import Path

import pymupdf
import pytest

from core.errors import BudgetExceededError, DocumentTooLargeError, IngestionError
from core.ingest import estimate_tokens, extract_pages, load_document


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
    doc = load_document(make_pdf(["Alpha", "Beta"]), max_tokens=10_000)
    assert doc.tagged_text.startswith("[PAGE 1]\nAlpha")
    assert "[PAGE 2]\nBeta" in doc.tagged_text
    assert doc.estimated_tokens == estimate_tokens(doc.tagged_text)


def test_over_budget_raises_clear_error() -> None:
    with pytest.raises(DocumentTooLargeError, match="MAX_DOC_TOKENS") as exc_info:
        load_document(make_pdf(["x" * 400]), max_tokens=10)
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
