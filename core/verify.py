"""Citation verifier: checks every quote the model returns against the chunk it cites.

A citation is verified when its chunk_id exists, its page lies inside that chunk's page range, and
its quote appears in the chunk's text, either exactly or (after normalizing whitespace and case)
with a difflib similarity of at least FUZZY_THRESHOLD against the best-aligned window of the chunk.

Quotes shorter than MIN_QUOTE_WORDS words are rejected as `too_short`: a fragment like "supply
chain risks" appears in many chunks, so finding it proves little about the claim it supports.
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

# Matching blocks shorter than this are too common (single letters, spaces) to anchor a window.
_MIN_ANCHOR = 4

_WHITESPACE = re.compile(r"\s+")

Outcome = Literal[
    "exact", "fuzzy", "no_match", "empty_quote", "too_short", "unknown_chunk", "page_mismatch"
]


class CitationCheck(BaseModel):
    citation: Citation
    verified: bool
    outcome: Outcome
    score: float  # best similarity found, 0.0-1.0 (1.0 for an exact match)


def normalize(text: str) -> str:
    """Lowercase and collapse all whitespace runs (including PDF line breaks) to one space."""
    return _WHITESPACE.sub(" ", text).strip().lower()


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
        verified = outcome in ("exact", "fuzzy")
        return CitationCheck(citation=citation, verified=verified, outcome=outcome, score=score)

    chunk = chunks.get(citation.chunk_id)
    if chunk is None:
        return result("unknown_chunk")
    if not chunk.page_start <= citation.page <= chunk.page_end:
        return result("page_mismatch")

    quote = normalize(citation.quote)
    if not quote:
        return result("empty_quote")
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return result("too_short")
    text = normalize(chunk.text)
    if quote in text:
        return result("exact", 1.0)

    score = best_window_ratio(quote, text, threshold)
    return result("fuzzy" if score >= threshold else "no_match", score)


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
