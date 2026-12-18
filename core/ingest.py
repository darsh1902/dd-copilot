"""PDF and HTML ingestion: text extraction, filing metadata, and the long-context token budget.

A filing's ticker, fiscal year, form and company name are read from its cover page, so any 10-K
PDF works as it is downloaded. A `TICKER_YEAR_FORM.pdf` name (e.g. `AAPL_2026_10K.pdf`) fills in
whatever the cover page does not state.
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

# "For the fiscal year ended September 26, 2026": the fiscal year is the year it ends in.
_FISCAL_YEAR = re.compile(r"fiscal\s+year\s+ended\s+[a-z]+\.?\s*\d{1,2},?\s*(\d{4})", re.IGNORECASE)
# "FORM 10-K" at the top of the cover page.
_FORM = re.compile(r"\bform\s+(\d{1,2}-[a-z]{1,2})\b", re.IGNORECASE)
# The ticker is the first short all-caps line of the securities table, which sits between
# "Section 12(b)" and "Section 12(g)" ("Common Stock ...\nAAPL\nThe Nasdaq Stock Market LLC").
_SECURITIES_TABLE = re.compile(r"12\(b\)(.*?)12\(g\)", re.IGNORECASE | re.DOTALL)
_TICKER_LINE = re.compile(r"[A-Z]{1,5}(?:\.[A-Z])?")
_NOT_TICKERS = frozenset({"NONE", "NYSE", "LLC", "INC", "THE", "ACT", "OF", "N/A"})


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


def cover_metadata(pages: list[Page]) -> tuple[str | None, int | None, str | None]:
    """(ticker, fiscal year, form) from the cover page; None for each one it does not state."""
    cover = "\n".join(p.text for p in pages[:_COVER_PAGES])
    year_match = _FISCAL_YEAR.search(cover)
    form_match = _FORM.search(cover)
    ticker = None
    if table := _SECURITIES_TABLE.search(cover):
        lines = (line.strip() for line in table.group(1).splitlines())
        ticker = next(
            (s for s in lines if _TICKER_LINE.fullmatch(s) and s not in _NOT_TICKERS), None
        )
    return (
        ticker,
        int(year_match.group(1)) if year_match else None,
        normalize_form(form_match.group(1)) if form_match else None,
    )


def filing_metadata(
    pages: list[Page],
    source: str,
    *,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    form: str | None = None,
) -> tuple[str, int, str]:
    """(ticker, fiscal year, form): the values given, else the cover page's, else the ones in a
    TICKER_YEAR_FORM.pdf file name. Raises IngestionError if any is still unknown."""
    cover_ticker, cover_year, cover_form = cover_metadata(pages)
    ticker, fiscal_year, form = (
        ticker or cover_ticker,
        fiscal_year or cover_year,
        form or cover_form,
    )
    if ticker is None or fiscal_year is None or form is None:
        try:
            name_ticker, name_year, name_form = parse_filing_name(Path(source))
        except IngestionError:
            missing = [
                what
                for what, value in (
                    ("ticker", ticker),
                    ("fiscal year", fiscal_year),
                    ("form", form),
                )
                if value is None
            ]
            raise IngestionError(
                f"{source}: could not read the {' and '.join(missing)} from the cover page. "
                "Is this a 10-K? If it is, rename it like AAPL_2026_10K.pdf and upload it again."
            ) from None
        ticker, fiscal_year, form = (
            ticker or name_ticker,
            fiscal_year or name_year,
            form or name_form,
        )
    return ticker.upper(), fiscal_year, normalize_form(form)


def load_filing(path: Path) -> Filing:
    """Read a filing PDF and its metadata. Raises IngestionError if either is unusable."""
    pages = extract_pages(path)
    return _filing(pages, *filing_metadata(pages, path.name), source=path.name)


def load_filing_bytes(
    data: bytes,
    *,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    form: str | None = None,
    max_pages: int | None = None,
    source: str = "upload",
) -> Filing:
    """A filing from PDF bytes (an upload). Metadata the caller does not give is read from the
    cover page, then from the file name (`source`)."""
    pages = extract_pages(data, max_pages=max_pages)
    metadata = filing_metadata(pages, source, ticker=ticker, fiscal_year=fiscal_year, form=form)
    return _filing(pages, *metadata, source=source)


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
