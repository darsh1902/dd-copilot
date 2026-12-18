"""Section-aware chunker for 10-K filings (see docs/adr/0002-section-aware-chunking.md).

1. Join the filing's pages into one text, remembering where each page starts.
2. Find 10-K "Item" headings ("Item 1A.", "ITEM 1A —", "Item 1A: Risk Factors", NBSP-separated
   variants) and split the text into one section per Item. Text before the first heading (cover
   page, table of contents) becomes the "cover" section.
3. Split each section into token windows (default ~800 tokens, ~15% overlap). Windows never cross
   a section boundary, and each chunk's text is an exact slice of the extracted page text, so
   quotes from it can be verified against it.

If no Item headings are found, the whole filing is split into fixed-size windows with item
"unknown" and a warning is logged.
"""

import hashlib
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import structlog
import tiktoken

from core.domain import Chunk, Filing
from core.tokens import encoding_for

log = structlog.get_logger(__name__)

COVER_ITEM = "cover"
UNKNOWN_ITEM = "unknown"

# Line-initial "Item <n><letter>" followed by a separator or the end of the line. Requiring the
# separator rejects line-initial cross-references such as "Item 1A of this Form 10-K".
# [^\S\n] is horizontal whitespace, including the NBSPs PDF extraction produces.
_HEADING = re.compile(
    r"^[^\S\n]*item[^\S\n]+(?P<num>\d{1,2})(?P<letter>[a-c])?[^\S\n]*(?:[.:\u2014\u2013-]|$)",
    re.IGNORECASE | re.MULTILINE,
)
_MAX_ITEM_NUMBER = 16

# A heading followed by at least this many characters before the next heading candidate is
# "substantial". Table-of-contents entries are a line or two apart, so they never are.
_SUBSTANTIAL_SECTION_CHARS = 500

# When a window must end mid-section, look for a sentence end (or failing that, whitespace) in
# its last 20% so chunks do not stop mid-sentence or mid-word.
_SNAP_FRACTION = 0.2
_SENTENCE_END = re.compile(r"[.!?][\"'\u201d\u2019)]?\s")
_MAX_START_SNAP_CHARS = 40


@dataclass(frozen=True)
class Section:
    item: str
    start: int  # character offsets into the joined filing text
    end: int


@dataclass(frozen=True)
class _Heading:
    pos: int
    rank: tuple[int, str]  # (1, "A") for Item 1A; orders Items as they appear in a 10-K

    @property
    def item(self) -> str:
        return f"{self.rank[0]}{self.rank[1]}"


def join_pages(filing: Filing) -> tuple[str, list[int]]:
    """The filing's pages joined by newlines, and the character offset where each page starts."""
    starts: list[int] = []
    parts: list[str] = []
    offset = 0
    for page in filing.pages:
        starts.append(offset)
        parts.append(page.text)
        offset += len(page.text) + 1  # +1 for the joining newline
    return "\n".join(parts), starts


def _heading_candidates(text: str) -> list[_Heading]:
    found = []
    for match in _HEADING.finditer(text):
        num = int(match["num"])
        if 1 <= num <= _MAX_ITEM_NUMBER:
            letter = (match["letter"] or "").upper()
            found.append(_Heading(pos=match.start(), rank=(num, letter)))
    return found


def _select_headings(candidates: list[_Heading], text_len: int) -> list[_Heading]:
    """The chain of headings, in strictly increasing Item order, with the most substantial
    headings (then the most headings, then the earliest positions).

    A heading is substantial if at least _SUBSTANTIAL_SECTION_CHARS of text follow it before the
    next candidate. Table-of-contents entries are a line apart, so a chain through the TOC loses
    to the chain through the body. Running page headers (e.g. "Item 7" atop every page of MD&A)
    are duplicates of one Item; ties go to the earliest, which is where the section starts. A
    stray line-start cross-reference cannot break the order, because including it would mean
    skipping real headings.
    """
    n = len(candidates)
    if n == 0:
        return []
    bounds = [c.pos for c in candidates[1:]] + [text_len]
    substantial = [
        int(end - c.pos >= _SUBSTANTIAL_SECTION_CHARS)
        for c, end in zip(candidates, bounds, strict=True)
    ]
    # score[i]: best (substantial headings, headings) for a chain starting at candidate i.
    score: list[tuple[int, int]] = [(0, 0)] * n
    nxt = [-1] * n
    for i in reversed(range(n)):
        best_tail, best_j = (0, 0), -1
        for j in range(i + 1, n):
            # Strictly better only, so ties keep the earliest j.
            if candidates[j].rank > candidates[i].rank and score[j] > best_tail:
                best_tail, best_j = score[j], j
        score[i] = (substantial[i] + best_tail[0], 1 + best_tail[1])
        nxt[i] = best_j
    start = max(range(n), key=lambda i: (score[i], -i))
    chain = []
    while start != -1:
        chain.append(candidates[start])
        start = nxt[start]
    return chain


def find_sections(text: str) -> list[Section]:
    """Split filing text into Item sections. Empty if no Item headings are found."""
    headings = _select_headings(_heading_candidates(text), len(text))
    if not headings:
        return []
    sections = []
    if text[: headings[0].pos].strip():
        sections.append(Section(COVER_ITEM, 0, headings[0].pos))
    bounds = [h.pos for h in headings[1:]] + [len(text)]
    for heading, end in zip(headings, bounds, strict=True):
        sections.append(Section(heading.item, heading.pos, end))
    return sections


def _snap_start(text: str, start: int) -> int:
    """Move a mid-word start forward to the next word start (within a short distance)."""
    if start == 0 or text[start - 1].isspace() or text[start].isspace():
        return start
    for i in range(start, min(len(text), start + _MAX_START_SNAP_CHARS)):
        if text[i].isspace():
            return i
    return start


def _snap_end(text: str, start: int, end: int) -> int:
    """Move an end back to the last sentence end, else whitespace, in the window's last 20%."""
    floor = end - int((end - start) * _SNAP_FRACTION)
    tail = text[floor:end]
    sentence_ends = list(_SENTENCE_END.finditer(tail))
    if sentence_ends:
        return floor + sentence_ends[-1].end()
    for i in range(end - 1, floor - 1, -1):
        if text[i].isspace():
            return i + 1
    return end


def token_windows(
    text: str, enc: tiktoken.Encoding, max_tokens: int, overlap_tokens: int
) -> list[tuple[int, int]]:
    """Character spans of windows of at most `max_tokens` tokens; neighbours share about
    `overlap_tokens` tokens."""
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")
    tokens = enc.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return [(0, len(text))]
    _, offsets = enc.decode_with_offsets(tokens)
    spans = []
    t = 0
    while True:
        start = _snap_start(text, offsets[t])
        if t + max_tokens >= len(tokens):
            spans.append((start, len(text)))
            return spans
        end = _snap_end(text, start, offsets[t + max_tokens])
        spans.append((start, end))
        covered = bisect_left(offsets, end)  # tokens [t, covered) are in this window
        t = max(t + 1, covered - overlap_tokens)


def _strip_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def make_chunk_id(ticker: str, fiscal_year: int, item: str, text: str) -> str:
    return hashlib.sha256(f"{ticker}|{fiscal_year}|{item}|{text}".encode()).hexdigest()


def chunk_filing(
    filing: Filing, *, max_tokens: int, overlap_tokens: int, tokenizer_model: str
) -> list[Chunk]:
    """Section-aware chunks for one filing. Deterministic: same input, same chunks and IDs.

    `tokenizer_model` picks the tiktoken encoding used to measure windows (the embedding model,
    so chunk sizes are exact for it).
    """
    text, page_starts = join_pages(filing)
    sections = find_sections(text)
    if not sections:
        log.warning(
            "no_item_headings_found",
            ticker=filing.ticker,
            fiscal_year=filing.fiscal_year,
            fallback="fixed-size chunks",
        )
        sections = [Section(UNKNOWN_ITEM, 0, len(text))]

    enc = encoding_for(tokenizer_model)
    chunks: dict[str, Chunk] = {}  # keyed by chunk_id: identical text in one Item is kept once

    def page_at(pos: int) -> int | None:
        if not filing.paginated:
            return None
        return filing.pages[bisect_right(page_starts, pos) - 1].page

    for section in sections:
        body = text[section.start : section.end]
        for w_start, w_end in token_windows(body, enc, max_tokens, overlap_tokens):
            start, end = _strip_span(text, section.start + w_start, section.start + w_end)
            if start == end:
                continue
            chunk_text = text[start:end]
            chunk_id = make_chunk_id(filing.ticker, filing.fiscal_year, section.item, chunk_text)
            chunks.setdefault(
                chunk_id,
                Chunk(
                    chunk_id=chunk_id,
                    ticker=filing.ticker,
                    company=filing.company,
                    form=filing.form,
                    fiscal_year=filing.fiscal_year,
                    item=section.item,
                    page_start=page_at(start),
                    page_end=page_at(end - 1),
                    text=chunk_text,
                ),
            )
    return list(chunks.values())
