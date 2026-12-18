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


# --- Numbers and tables ------------------------------------------------------------------------

# A table as PDF extraction lays it out: one cell per line, labels first, then the values row by
# row, with "$" signs in their own cells and a whitespace artifact after a thousands comma.
# Invented test data.
TABLE = Chunk(
    chunk_id="table",
    ticker="TEST",
    company="Test Co.",
    form="10-K",
    fiscal_year=2026,
    item="7",
    page_start=31,
    page_end=31,
    text=(
        "Net sales by category (in millions):\n"
        "Products\nServices\nTotal net sales\n"
        "2026\n2025\n"
        "$\n1, 204.5\n$\n1,100.0\n"
        "310.2\n290.8\n"
        "$\n1,514.7\n$\n1,390.8\n"
    ),
)
PROSE = Chunk(
    chunk_id="prose",
    ticker="TEST",
    company="Test Co.",
    form="10-K",
    fiscal_year=2026,
    item="7",
    page_start=32,
    page_end=32,
    text="Total net sales increased 9% to $1,514.7 million in 2026 from $1,390.8 million in 2025.",
)
TABLES = {c.chunk_id: c for c in (TABLE, PROSE)}


def table_check(quote: str, chunk_id: str = "table", page: int = 31) -> str:
    return check_citation(Citation(chunk_id=chunk_id, page=page, quote=quote), TABLES).outcome


def test_table_row_quote_verifies_as_a_numeric_match() -> None:
    check = check_citation(
        Citation(chunk_id="table", page=31, quote="Total net sales 2026 2025 $1,514.7 $1,390.8"),
        TABLES,
    )
    assert check.verified and check.outcome == "numeric"
    assert check.score == 1.0  # every word found


def test_numeric_match_tolerates_split_thousands_and_dropped_symbols() -> None:
    # "1, 204.5" in the chunk is the same number as "1,204.5" or "1204.5" in the quote.
    assert table_check("Net sales by category Products 1204.5 1,100.0") == "numeric"


def test_invented_number_in_a_table_quote_fails() -> None:
    assert table_check("Total net sales 2026 2025 $1,514.7 $1,390.9") == "no_match"
    assert table_check("Total net sales 2026 2025 $1,514.7 $1,490.8") == "no_match"


def test_invented_number_in_a_near_exact_prose_quote_fails() -> None:
    # One digit changed: similar enough for the fuzzy threshold, but the figure is wrong.
    quote = "Total net sales increased 9% to $1,514.7 million in 2026 from $1,390.9 million in 2025"
    check = check_citation(Citation(chunk_id="prose", page=32, quote=quote), TABLES)
    assert check.score >= 0.9 and check.outcome == "number_mismatch" and not check.verified


def test_numbers_out_of_order_fail() -> None:
    assert table_check("Total net sales 2026 2025 $1,390.8 $1,514.7") == "no_match"


def test_numbers_are_compared_whole() -> None:
    assert table_check("Total net sales 2026 2025 $514.7 $1,390.8") == "no_match"
    assert table_check("Total net sales 2026 2025 $1,514 $1,390.8") == "no_match"


def test_right_numbers_with_a_different_label_fail() -> None:
    assert table_check("Total net losses and impairments 2026 2025 $1,514.7 $1,390.8") == "no_match"


def test_numbers_far_apart_in_the_chunk_fail() -> None:
    far = TABLE.model_copy(
        update={
            "text": "Total net sales were 1,514.7 in 2026. " + "Filler text. " * 100 + "1,390.8"
        }
    )
    quote = "Total net sales were 1,514.7 and 1,390.8"
    check = check_citation(Citation(chunk_id="table", page=31, quote=quote), {"table": far})
    assert check.outcome == "no_match"


def test_short_table_quote_verifies_as_a_numeric_match() -> None:
    # Under six words, but its label and figures are in the chunk in order: verified.
    check = check_citation(
        Citation(chunk_id="table", page=31, quote="Total net sales $1,514.7"), TABLES
    )
    assert check.verified and check.outcome == "numeric"


def test_short_quote_must_still_pass_the_numeric_match() -> None:
    assert table_check("Total net sales $1,514.9") == "too_short"  # invented figure
    assert table_check("Total net losses $1,514.7") == "too_short"  # wrong label
    assert table_check("$1,390.8 $1,514.7") == "too_short"  # numbers alone, no label
    assert table_check("Total net sales") == "too_short"  # no numbers


def test_quote_without_numbers_gets_no_numeric_path() -> None:
    assert table_check("Total net sales products services category millions") == "no_match"
