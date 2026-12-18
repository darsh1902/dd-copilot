"""PDF and HTML ingestion: text extraction, filing metadata, and the long-context token budget.

Filings are named `TICKER_YEAR_FORM.pdf` (e.g. `AAPL_2026_10K.pdf`); ticker, fiscal year and form
come from the name. The company name comes from the cover page.
"""

import re
from pathlib import Path

import pymupdf
import structlog

from core.domain import Document, Filing, Page
from core.errors import DocumentTooLargeError, IngestionError
from core.html_text import decode_html, html_to_text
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


def extract_pages(source: bytes | Path, *, max_pages: int | None = None) -> list[Page]:
    """Extract text from each page. Pages are numbered from 1. With `max_pages`, a longer PDF
    is rejected before any text is extracted."""
    try:
        if isinstance(source, bytes):
            doc = pymupdf.open(stream=source, filetype="pdf")
        else:
            doc = pymupdf.open(source)
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        raise IngestionError(f"Could not open PDF: {exc}") from exc

    with doc:
        if max_pages is not None and doc.page_count > max_pages:
            raise IngestionError(
                f"PDF has {doc.page_count} pages, over the limit of {max_pages} (MAX_UPLOAD_PAGES)."
            )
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
    return match["ticker"].upper(), int(match["year"]), normalize_form(match["form"])


def normalize_form(form: str) -> str:
    """Canonical form name: "10k" -> "10-K", "10-q" -> "10-Q"."""
    form = form.strip().upper()
    if "-" not in form:
        form = re.sub(r"^(\d+)([A-Z]+)$", r"\1-\2", form)
    return form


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
    return _filing(extract_pages(path), ticker, year, form, source=path.name)


def load_filing_bytes(
    data: bytes,
    *,
    ticker: str,
    fiscal_year: int,
    form: str,
    max_pages: int | None = None,
    source: str = "upload",
) -> Filing:
    """A filing from PDF bytes (an upload) with its metadata given by the caller."""
    pages = extract_pages(data, max_pages=max_pages)
    return _filing(pages, ticker.upper(), fiscal_year, normalize_form(form), source=source)


def load_filing_html(
    data: bytes,
    *,
    ticker: str,
    fiscal_year: int,
    form: str,
    company: str | None = None,
    source: str = "html",
) -> Filing:
    """A filing from an HTML document (an EDGAR primary document). HTML has no page numbers,
    so the filing is one unpaginated page and its chunks are cited by Item. `company` is used
    when the cover page does not state the registrant's name."""
    text = html_to_text(decode_html(data))
    if not text.strip():
        raise IngestionError(f"{source}: the HTML document has no text.")
    pages = [Page(page=1, text=text)]
    name = company_name(pages) or company or ticker.upper()
    return Filing(
        ticker=ticker.upper(),
        company=name,
        form=normalize_form(form),
        fiscal_year=fiscal_year,
        pages=pages,
        paginated=False,
    )


def _filing(pages: list[Page], ticker: str, year: int, form: str, *, source: str) -> Filing:
    company = company_name(pages)
    if company is None:
        log.warning("company_name_not_found", file=source, fallback=ticker)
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
