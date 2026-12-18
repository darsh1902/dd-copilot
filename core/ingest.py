"""PDF ingestion: page-by-page text extraction, filing metadata, and the long-context token budget.

Filings are named `TICKER_YEAR_FORM.pdf` (e.g. `AAPL_2026_10K.pdf`); ticker, fiscal year and form
come from the name. The company name comes from the cover page.
"""

import re
from pathlib import Path

import pymupdf
import structlog

from core.domain import Document, Filing, Page
from core.errors import DocumentTooLargeError, IngestionError
from core.tokens import count_tokens

log = structlog.get_logger(__name__)

_FILENAME = re.compile(r"^(?P<ticker>[A-Za-z.]{1,10})_(?P<year>\d{4})_(?P<form>[0-9A-Za-z-]+)$")

# Cover page: "<Name>\n(Exact name of registrant as specified in its charter)".
_EXACT_NAME = re.compile(r"([^\n]*\S[^\n]*)\n\s*\(exact name of registrant", re.IGNORECASE)
# Some cover pages (e.g. Microsoft's) omit that label; the name is then the first non-blank line
# after the commission file number.
_AFTER_FILE_NUMBER = re.compile(
    r"commission file number[^\n]*\n(?:\s*\n)*\s*([^\n]*\S)", re.IGNORECASE
)
_COVER_PAGES = 2


def extract_pages(source: bytes | Path) -> list[Page]:
    """Extract text from each page. Pages are numbered from 1."""
    try:
        if isinstance(source, bytes):
            doc = pymupdf.open(stream=source, filetype="pdf")
        else:
            doc = pymupdf.open(source)
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        raise IngestionError(f"Could not open PDF: {exc}") from exc

    with doc:
        pages = [Page(page=i + 1, text=doc[i].get_text("text")) for i in range(doc.page_count)]

    if not any(p.text.strip() for p in pages):
        raise IngestionError(
            "PDF has no extractable text (it may be scanned; OCR is not supported)."
        )
    return pages


def parse_filing_name(path: Path) -> tuple[str, int, str]:
    """`AAPL_2026_10K.pdf` -> ("AAPL", 2026, "10-K"). Raises IngestionError on other names."""
    match = _FILENAME.match(path.stem)
    if match is None or path.suffix.lower() != ".pdf":
        raise IngestionError(
            f"Unexpected filename {path.name!r}: expected TICKER_YEAR_FORM.pdf, "
            "e.g. AAPL_2026_10K.pdf"
        )
    form = match["form"].upper()
    if "-" not in form:
        form = re.sub(r"^(\d+)([A-Z]+)$", r"\1-\2", form)  # 10K -> 10-K, 10Q -> 10-Q
    return match["ticker"].upper(), int(match["year"]), form


def company_name(pages: list[Page]) -> str | None:
    """The registrant's name from the cover page, or None if it cannot be found."""
    cover = "\n".join(p.text for p in pages[:_COVER_PAGES])
    for pattern in (_EXACT_NAME, _AFTER_FILE_NUMBER):
        match = pattern.search(cover)
        if match:
            return " ".join(match.group(1).split())  # collapse NBSPs and runs of spaces
    return None


def load_filing(path: Path) -> Filing:
    """Read a filing PDF and its metadata. Raises IngestionError if either is unusable."""
    ticker, year, form = parse_filing_name(path)
    pages = extract_pages(path)
    company = company_name(pages)
    if company is None:
        log.warning("company_name_not_found", file=path.name, fallback=ticker)
        company = ticker
    return Filing(ticker=ticker, company=company, form=form, fiscal_year=year, pages=pages)


def estimate_tokens(text: str, model: str) -> int:
    """Token count with tiktoken (an estimate for models tiktoken cannot map; see core.tokens)."""
    return count_tokens(text, model)


def tag_pages(pages: list[Page]) -> str:
    """Join pages into one string, each prefixed with a [PAGE n] tag the model cites."""
    return "\n\n".join(f"[PAGE {p.page}]\n{p.text.strip()}" for p in pages)


def load_document(source: bytes | Path, *, max_tokens: int, model: str) -> Document:
    """Extract, tag, and budget-check a PDF. Raises DocumentTooLargeError if over budget.

    Used by the long-context baseline; the RAG path chunks the pages instead.
    """
    pages = extract_pages(source)
    tagged = tag_pages(pages)
    tokens = estimate_tokens(tagged, model)
    if tokens > max_tokens:
        raise DocumentTooLargeError(tokens, max_tokens)
    return Document(pages=pages, tagged_text=tagged, estimated_tokens=tokens)
