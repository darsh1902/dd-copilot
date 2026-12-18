"""Citation verifier: exact, fuzzy, hallucinated quote, wrong chunk, and edge cases.

The chunk text below is invented test data, not a quote from a real filing.
"""

import pytest

from core.domain import Chunk, Citation
from core.schemas import RiskFlagDraft
from core.verify import best_window_ratio, check_citation, normalize, verify_risk_flag

SUPPLY = Chunk(
    chunk_id="supply",
    ticker="TEST",
    company="Test Co.",
    form="10-K",
    fiscal_year=2026,
    item="1A",
    page_start=12,
    page_end=13,
    text=(
        "Item 1A. Risk Factors\n"
        "The Company depends on a limited number of\n"
        "suppliers for certain components, and a disruption at any of\n"
        "these suppliers could materially harm the Company's operations."
    ),
)
CURRENCY = Chunk(
    chunk_id="currency",
    ticker="TEST",
    company="Test Co.",
    form="10-K",
    fiscal_year=2026,
    item="7A",
    page_start=40,
    page_end=40,
    text="Changes in foreign currency exchange rates may reduce reported revenue.",
)
CHUNKS = {c.chunk_id: c for c in (SUPPLY, CURRENCY)}


def cite(quote: str, chunk_id: str = "supply", page: int = 12) -> Citation:
    return Citation(chunk_id=chunk_id, page=page, quote=quote)


def test_normalize_collapses_whitespace_and_case() -> None:
    assert normalize("  The Company\n depends\t ON ") == "the company depends on"


def test_exact_quote_verifies() -> None:
    check = check_citation(cite("a disruption at any of these suppliers"), CHUNKS)
    assert check.verified
    assert check.outcome == "exact"
    assert check.score == 1.0


def test_exact_match_ignores_line_breaks_and_case() -> None:
    check = check_citation(cite("THE COMPANY DEPENDS ON A LIMITED NUMBER OF SUPPLIERS"), CHUNKS)
    assert check.outcome == "exact"


def test_fuzzy_quote_with_small_differences_verifies() -> None:
    # Typographic apostrophe (U+2019) and a dropped word, as PDF extraction and models produce.
    quote = "a disruption at any of these suppliers could harm the Company\u2019s operations"
    check = check_citation(cite(quote), CHUNKS)
    assert check.verified
    assert check.outcome == "fuzzy"
    assert 0.90 <= check.score < 1.0


def test_hallucinated_quote_fails() -> None:
    quote = "The Company expects supplier concentration to improve gross margin next year"
    check = check_citation(cite(quote), CHUNKS)
    assert not check.verified
    assert check.outcome == "no_match"
    assert check.score < 0.90


def test_real_quote_cited_to_wrong_chunk_fails() -> None:
    check = check_citation(cite("a disruption at any of these suppliers", "currency", 40), CHUNKS)
    assert not check.verified
    assert check.outcome == "no_match"


def test_unknown_chunk_id_fails() -> None:
    check = check_citation(cite("anything", chunk_id="does-not-exist"), CHUNKS)
    assert not check.verified
    assert check.outcome == "unknown_chunk"


def test_page_outside_chunk_range_fails() -> None:
    check = check_citation(cite("a disruption at any of these suppliers", page=99), CHUNKS)
    assert check.outcome == "page_mismatch"


def test_empty_quote_fails() -> None:
    assert check_citation(cite("   "), CHUNKS).outcome == "empty_quote"


def test_quote_under_six_words_is_too_short_and_unverified() -> None:
    # Five words, present verbatim in the chunk: still rejected as too generic to be evidence.
    check = check_citation(cite("a disruption at any of"), CHUNKS)
    assert not check.verified
    assert check.outcome == "too_short"


def test_six_word_quote_is_long_enough() -> None:
    check = check_citation(cite("a disruption at any of these"), CHUNKS)
    assert check.verified
    assert check.outcome == "exact"


def test_threshold_is_configurable() -> None:
    quote = "a disruption at any of these suppliers could harm the Company\u2019s operations"
    assert not check_citation(cite(quote), CHUNKS, threshold=0.99).verified


def test_window_ratio_beats_whole_chunk_ratio() -> None:
    # Guards the design choice: a near-perfect quote must not be penalised by chunk length.
    quote = normalize("a disruption at any of these supplier could materially harm")
    assert best_window_ratio(quote, normalize(SUPPLY.text)) >= 0.90


@pytest.mark.parametrize(
    ("quotes", "expected"),
    [
        (["a disruption at any of these suppliers"], True),
        (["a disruption at any of these suppliers", "a made-up claim about gross margins"], False),
        ([], False),
    ],
    ids=["all-verified", "one-hallucinated", "no-citations"],
)
def test_risk_flag_verified_only_if_every_citation_verifies(
    quotes: list[str], expected: bool
) -> None:
    draft = RiskFlagDraft(
        category="operational",
        severity="high",
        summary="Supplier concentration",
        citations=[cite(q) for q in quotes],
    )
    flag = verify_risk_flag(draft, CHUNKS)
    assert flag.verified is expected
    assert flag.citations == draft.citations
