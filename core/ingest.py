"""PDF ingestion: page-by-page text extraction with [PAGE n] tags and a token budget check."""

import math
from pathlib import Path

import pymupdf

from core.domain import Document, Page
from core.errors import DocumentTooLargeError, IngestionError

# Rough heuristic for English text (~4 characters per token). It is an estimate for the
# budget check only; real counts come back in the API usage and are logged by the LLM adapter.
CHARS_PER_TOKEN = 4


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


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def tag_pages(pages: list[Page]) -> str:
    """Join pages into one string, each prefixed with a [PAGE n] tag the model cites."""
    return "\n\n".join(f"[PAGE {p.page}]\n{p.text.strip()}" for p in pages)


def load_document(source: bytes | Path, max_tokens: int) -> Document:
    """Extract, tag, and budget-check a PDF. Raises DocumentTooLargeError if over budget.

    Used by the long-context baseline; the RAG path chunks the pages instead.
    """
    pages = extract_pages(source)
    tagged = tag_pages(pages)
    tokens = estimate_tokens(tagged)
    if tokens > max_tokens:
        raise DocumentTooLargeError(tokens, max_tokens)
    return Document(pages=pages, tagged_text=tagged, estimated_tokens=tokens)
