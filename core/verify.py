"""Citation verifier: checks every quote the model returns against the chunk it cites.

A citation is verified when its chunk_id exists, its page lies inside that chunk's page range
(skipped for chunks without page numbers, from HTML filings), and
its quote appears in the chunk's text, either exactly or (after normalizing whitespace and case)
with a difflib similarity of at least FUZZY_THRESHOLD against the best-aligned window of the chunk.

Numbers must be right. A fuzzy match whose quote contains a number the chunk does not contain
fails as `number_mismatch`, so changing one digit of a figure is never "close enough".

Tables: PDF extraction lays table cells out one per line, often column by column, so a row the
model quotes ("Total net sales $1,514.7 $1,390.8") is not a contiguous passage of the chunk.
A quote containing numbers is therefore also accepted as a `numeric` match when:
- every number in it appears in the chunk, in the same order, within NUMERIC_SPAN_FACTOR times
  the quote's length (other cells may sit in between; "$", "%", parentheses and thousands
  separators are ignored, and so is whitespace after a thousands comma, "1, 514.7");
- and at least MIN_WORD_COVERAGE of its words (3+ letters) appear in the chunk, so the right
  figures attached to a different label ("net losses" for "net sales") do not pass.
Numbers are compared whole: 391,035 does not match 1,391,035 or 391,036.

Quotes shorter than MIN_QUOTE_WORDS words are rejected as `too_short`: a fragment like "supply
chain risks" appears in many chunks, so finding it proves little about the claim it supports.
The exception is a short quote that passes the numeric match above: a labeled figure
("Total net sales 478,834") is specific because of its numbers.
"""

import re
from collections.abc import Mapping
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel

from core.domain import Chunk, Citation
from core.schemas import RiskFlag, RiskFlagDraft

FUZZY_THRESHOLD = 0.90

# Quotes with fewer words than this (after normalizing) are too generic to count as evidence.
MIN_QUOTE_WORDS = 6

# Numeric (table) matches: how far apart the quote's numbers may lie in the chunk, as a multiple
# of the quote's length (at least NUMERIC_MIN_SPAN characters), and the share of its words that
# must appear in the chunk.
NUMERIC_SPAN_FACTOR = 4
NUMERIC_MIN_SPAN = 300
MIN_WORD_COVERAGE = 0.8

# Matching blocks shorter than this are too common (single letters, spaces) to anchor a window.
_MIN_ANCHOR = 4

_WHITESPACE = re.compile(r"\s+")
# A number not glued to a word or another number: "1,514.7", "$391,035" (the "$" is outside it).
_NUMBER = re.compile(r"(?<![\w.,])\d[\d,]*(?:\.\d+)?")
# "1, 514.7": whitespace after a thousands comma, a PDF line or column artifact.
_SPLIT_THOUSANDS = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})*),\s+(?=\d{3}(?![\d]))")
_WORD = re.compile(r"[a-z]{3,}")

Outcome = Literal[
    "exact",
    "fuzzy",
    "numeric",
    "no_match",
    "number_mismatch",
    "empty_quote",
    "too_short",
    "unknown_chunk",
    "page_mismatch",
]
VERIFIED_OUTCOMES: frozenset[Outcome] = frozenset({"exact", "fuzzy", "numeric"})


class CitationCheck(BaseModel):
    citation: Citation
    verified: bool
    outcome: Outcome
    # Best similarity found, 0.0-1.0 (1.0 for an exact match). For a numeric match: the share
    # of the quote's words found in the chunk.
    score: float


def normalize(text: str) -> str:
    """Lowercase and collapse all whitespace runs (including PDF line breaks) to one space."""
    return _WHITESPACE.sub(" ", text).strip().lower()


def numbers(text: str) -> list[tuple[str, int, int]]:
    """(number without separators, start, end) for each number in normalized `text`, in order.
    Separators are dropped, so "1,514.7" and "1514.7" are the same number."""
    return [(m.group().replace(",", ""), m.start(), m.end()) for m in _NUMBER.finditer(text)]


def numbers_in_order_span(quote_numbers: list[str], text: str) -> int | None:
    """Length of the shortest stretch of `text` holding `quote_numbers` in order (other numbers
    may sit between them), or None if they do not all appear in that order."""
    found = numbers(text)
    best: int | None = None
    for i, (value, start, end) in enumerate(found):
        if value != quote_numbers[0]:
            continue
        matched, last_end = 1, end
        for later, _, later_end in found[i + 1 :]:
            if matched == len(quote_numbers):
                break
            if later == quote_numbers[matched]:
                matched, last_end = matched + 1, later_end
        if matched == len(quote_numbers):
            best = last_end - start if best is None else min(best, last_end - start)
    return best


def word_coverage(quote: str, text: str) -> float:
    """Share of the quote's words (3+ letters) that appear anywhere in `text`."""
    words = set(_WORD.findall(quote))
    if not words:
        return 0.0
    return len(words & set(_WORD.findall(text))) / len(words)


def numeric_match(quote: str, text: str) -> float | None:
    """Word coverage if `quote` passes as a numeric (table) match against `text`, else None.
    Both arguments are normalized text."""
    quote_numbers = [n for n, _, _ in numbers(quote)]
    if not quote_numbers:
        return None
    span = numbers_in_order_span(quote_numbers, text)
    if span is None or span > max(NUMERIC_MIN_SPAN, NUMERIC_SPAN_FACTOR * len(quote)):
        return None
    coverage = word_coverage(quote, text)
    return coverage if coverage >= MIN_WORD_COVERAGE else None


def best_window_ratio(quote: str, text: str, threshold: float = FUZZY_THRESHOLD) -> float:
    """Highest difflib ratio between `quote` and a window of `text` aligned to it.

    Scoring against the whole chunk would punish a short quote for the chunk's length, so each
    matching block difflib finds proposes where the quote would start and end in `text` if that
    block were correctly aligned. Every start/end pair is scored, so a quote with words added or
    dropped still meets its source passage. Windows whose length alone rules out reaching
    `threshold` are skipped (difflib's ratio is at most 2*min(a, b) / (a + b)).

    Scores below `threshold` are a lower bound on the true best, which is all a pass/fail
    decision needs.
    """
    if not quote or not text:
        return 0.0
    # autojunk=False: with it on, characters common in long texts (spaces, 'e') are treated as
    # junk, which breaks alignment on ordinary prose.
    matcher = SequenceMatcher(None, quote, text, autojunk=False)
    anchors = [b for b in matcher.get_matching_blocks() if b.size >= _MIN_ANCHOR]
    starts = {max(0, b.b - b.a) for b in anchors}
    ends = {min(len(text), b.b + len(quote) - b.a) for b in anchors}
    ends |= {b.b + b.size for b in anchors}

    min_len = len(quote) * threshold / (2 - threshold)
    max_len = len(quote) * (2 - threshold) / threshold
    best = 0.0
    for start in starts:
        for end in ends:
            if min_len <= end - start <= max_len:
                window = text[start:end]
                best = max(best, SequenceMatcher(None, quote, window, autojunk=False).ratio())
    return best


def check_citation(
    citation: Citation, chunks: Mapping[str, Chunk], threshold: float = FUZZY_THRESHOLD
) -> CitationCheck:
    def result(outcome: Outcome, score: float = 0.0) -> CitationCheck:
        verified = outcome in VERIFIED_OUTCOMES
        return CitationCheck(citation=citation, verified=verified, outcome=outcome, score=score)

    chunk = chunks.get(citation.chunk_id)
    if chunk is None:
        return result("unknown_chunk")
    # Filings without page numbers (EDGAR HTML) are cited by section: no page to check.
    if (
        chunk.page_start is not None
        and chunk.page_end is not None
        and not chunk.page_start <= citation.page <= chunk.page_end
    ):
        return result("page_mismatch")

    quote = _SPLIT_THOUSANDS.sub(r"\1,", normalize(citation.quote))
    if not quote:
        return result("empty_quote")
    text = _SPLIT_THOUSANDS.sub(r"\1,", normalize(chunk.text))
    if len(quote.split()) < MIN_QUOTE_WORDS:
        # A short table row ("Total net sales 478,834") is specific because of its figures:
        # it may still pass the numeric match, never the exact or fuzzy one.
        coverage = numeric_match(quote, text)
        return result("numeric", coverage) if coverage is not None else result("too_short")
    if quote in text:
        return result("exact", 1.0)

    score = best_window_ratio(quote, text, threshold)
    if score >= threshold:
        chunk_numbers = {n for n, _, _ in numbers(text)}
        if any(n not in chunk_numbers for n, _, _ in numbers(quote)):
            return result("number_mismatch", score)
        return result("fuzzy", score)

    coverage = numeric_match(quote, text)
    if coverage is not None:
        return result("numeric", coverage)
    return result("no_match", score)


def check_citations(
    citations: list[Citation], chunks: Mapping[str, Chunk], threshold: float = FUZZY_THRESHOLD
) -> list[CitationCheck]:
    return [check_citation(c, chunks, threshold) for c in citations]


def verify_risk_flag(
    draft: RiskFlagDraft, chunks: Mapping[str, Chunk], threshold: float = FUZZY_THRESHOLD
) -> RiskFlag:
    """A risk is verified only if it has at least one citation and every citation verifies."""
    checks = check_citations(draft.citations, chunks, threshold)
    verified = bool(checks) and all(c.verified for c in checks)
    return RiskFlag(**draft.model_dump(), verified=verified)
