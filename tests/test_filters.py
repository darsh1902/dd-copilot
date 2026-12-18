"""Rule-based ticker and fiscal-year filters from a question, and multi-company detection."""

import pytest

from core.domain import FilingRef, Filters
from core.filters import (
    companies_to_compare,
    company_alias,
    infer_filters,
    search_companies,
    years_in,
)

CATALOG = [
    FilingRef(ticker="AAPL", company="Apple Inc.", form="10-K", fiscal_year=2025),
    FilingRef(ticker="AAPL", company="Apple Inc.", form="10-K", fiscal_year=2026),
    FilingRef(ticker="MSFT", company="MICROSOFT CORPORATION", form="10-K", fiscal_year=2026),
    FilingRef(ticker="NKE", company="NIKE, Inc.", form="10-K", fiscal_year=2026),
]


@pytest.mark.parametrize(
    ("company", "alias"),
    [
        ("Apple Inc.", "apple"),
        ("MICROSOFT CORPORATION", "microsoft"),
        ("NIKE, Inc.", "nike"),
        ("The Coca-Cola Company", "coca-cola"),
        ("", None),
    ],
)
def test_company_alias(company: str, alias: str | None) -> None:
    assert company_alias(company) == alias


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What are AAPL's supply chain risks?", Filters(ticker="AAPL")),
        ("What does $MSFT say about AI?", Filters(ticker="MSFT")),
        ("How does Nike describe tariffs?", Filters(ticker="NKE")),
        ("apple's revenue in fiscal 2025", Filters(ticker="AAPL", fiscal_year=2025)),
        ("Microsoft FY2026 cloud revenue", Filters(ticker="MSFT", fiscal_year=2026)),
        ("Microsoft FY26 cloud revenue", Filters(ticker="MSFT", fiscal_year=2026)),
        ("What changed in 2026?", Filters(fiscal_year=2026)),
    ],
)
def test_infers_one_company_and_year(question: str, expected: Filters) -> None:
    assert infer_filters(question, CATALOG) == expected


def test_two_companies_means_no_ticker_filter() -> None:
    assert infer_filters("Compare Apple and Microsoft on AI", CATALOG) is None


def test_year_without_a_filing_for_that_company_is_ignored() -> None:
    # Only Apple has a 2025 filing, so a Nike question about 2025 keeps no year filter.
    assert infer_filters("Nike revenue in 2025", CATALOG) == Filters(ticker="NKE")


def test_two_years_means_no_year_filter() -> None:
    assert infer_filters("Apple 2025 vs 2026", CATALOG) == Filters(ticker="AAPL")


def test_unknown_names_and_lowercase_tickers_do_not_match() -> None:
    assert infer_filters("what about tsla or aapl?", CATALOG) is None
    assert infer_filters("pineapple demand", CATALOG) is None  # alias must be a whole word


def test_nothing_named_gives_none() -> None:
    assert infer_filters("What are the main risks?", CATALOG) is None
    assert infer_filters("anything", []) is None


def test_years_in() -> None:
    assert years_in("FY 2024, fiscal year 2025, FY'26, 1999 and 123456") == {
        2024,
        2025,
        2026,
        1999,
    }


# --- Questions about several companies ------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Rank Apple, Microsoft and Nike by fiscal 2026 revenue.", ["AAPL", "MSFT", "NKE"]),
        ("Compare Apple's and Nike's performance in Greater China.", ["AAPL", "NKE"]),
        ("Where is AI spending hitting AAPL and MSFT?", ["AAPL", "MSFT"]),
        ("Which of the three companies has the most employees?", ["AAPL", "MSFT", "NKE"]),
        ("How do all three describe tariff risk?", ["AAPL", "MSFT", "NKE"]),
        ("Compare gross margins.", ["AAPL", "MSFT", "NKE"]),
        ("Which company spends the most on R&D?", ["AAPL", "MSFT", "NKE"]),
        ("What does each company say about AI?", ["AAPL", "MSFT", "NKE"]),
    ],
)
def test_questions_about_several_companies(question: str, expected: list[str]) -> None:
    assert companies_to_compare(question, CATALOG) == expected


@pytest.mark.parametrize(
    "question",
    [
        "What are Apple's supply chain risks?",  # one company
        "Compare Apple's 2025 and 2026 gross margin.",  # "compare", but one company
        "What are the main risks?",  # no company, no comparison
        "How did the company compete?",  # "company" alone is not a comparison
    ],
)
def test_questions_about_one_company_or_none_are_not_split(question: str) -> None:
    assert companies_to_compare(question, CATALOG) == []


def test_a_catalog_of_one_company_is_never_split() -> None:
    one = [ref for ref in CATALOG if ref.ticker == "AAPL"]
    assert companies_to_compare("Compare all three companies", one) == []


def test_filters_that_fix_a_ticker_turn_off_the_split() -> None:
    question = "Compare Apple and Microsoft on AI"
    assert search_companies(question, None, CATALOG) == ["AAPL", "MSFT"]
    assert search_companies(question, Filters(fiscal_year=2026), CATALOG) == ["AAPL", "MSFT"]
    assert search_companies(question, Filters(ticker="AAPL"), CATALOG) == []
