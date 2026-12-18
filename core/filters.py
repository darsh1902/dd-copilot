"""Rule-based metadata filters from a question: which company and fiscal year it asks about.

Matches against the filings that are actually indexed (`KeywordIndex.catalog()`), so only
tickers, company names and years that exist can become filters:

- a ticker as a whole upper-case word ("AAPL", "$AAPL");
- a company's first name word, any case ("Apple", "apple's", "NIKE", "Microsoft");
- a fiscal year ("2026", "FY2026", "FY 2026", "FY26", "fiscal 2026") that some matched filing has.

A filter is set only when the question names exactly one company (or one year): a question that
names two companies is a comparison, so it searches both. No LLM fallback yet: these rules cover
the corpus, and the ablation will show whether misses justify one.

`companies_to_compare` says when a question is about several companies, so that retrieval can
search each one separately (`Retriever.retrieve(companies=...)`) instead of letting the company
whose filing matches best take every slot:

- the companies the question names, when it names two or more;
- every indexed company, when it names none but asks about several ("all three", "compare",
  "each company", "the three companies", ...).
"""

import re
from collections.abc import Sequence

import structlog

from core.domain import FilingRef, Filters

log = structlog.get_logger(__name__)

_YEAR = re.compile(
    r"\b(?:fy\s?'?(?P<short>\d{2})|(?:fy\s?|fiscal\s+(?:year\s+)?)?(?P<full>(?:19|20)\d{2}))\b",
    re.IGNORECASE,
)
_NAME_WORD = re.compile(r"[A-Za-z][A-Za-z&.\-]*")
_GENERIC_NAME_WORDS = {"the", "a", "an"}
_MIN_ALIAS_LEN = 3
# Words that make a question with no company named about all of them.
_SEVERAL_COMPANIES = re.compile(
    r"\b(?:compar(?:e|es|ed|ing|ison)"
    r"|all (?:three|of them)"
    r"|which (?:of the )?(?:compan(?:y|ies)|firms?)"
    r"|(?:all|each|both|every|the (?:two|three)) (?:of the )?(?:compan(?:y|ies)|firms?)"
    r"|across (?:the )?(?:compan(?:y|ies)|firms))\b",
    re.IGNORECASE,
)


def company_alias(company: str) -> str | None:
    """The first distinctive word of a company name, lower-cased: "NIKE, Inc." -> "nike"."""
    for match in _NAME_WORD.finditer(company):
        word = match.group().strip(".-&").lower()
        if word not in _GENERIC_NAME_WORDS and len(word) >= _MIN_ALIAS_LEN:
            return word
    return None


def _mentions(question: str, ref: FilingRef) -> bool:
    if re.search(rf"(?<![A-Za-z0-9])\$?{re.escape(ref.ticker)}\b", question):
        return True
    alias = company_alias(ref.company)
    return alias is not None and re.search(rf"\b{re.escape(alias)}\b", question.lower()) is not None


def years_in(question: str) -> set[int]:
    years: set[int] = set()
    for m in _YEAR.finditer(question):
        years.add(int(m["full"]) if m["full"] else 2000 + int(m["short"]))
    return years


def tickers_named(question: str, catalog: Sequence[FilingRef]) -> list[str]:
    return sorted({ref.ticker for ref in catalog if _mentions(question, ref)})


def companies_to_compare(question: str, catalog: Sequence[FilingRef]) -> list[str]:
    """Tickers to retrieve for one at a time, or [] for a question about one company or none.

    Two or more companies named: those. None named but the wording asks about several
    ("compare", "all three", "each company"): every company in the catalog. One named: [],
    even with "compare" ("compare Apple's 2025 and 2026 margins" is about one company).
    """
    named = tickers_named(question, catalog)
    if len(named) >= 2:
        return named
    if not named and _SEVERAL_COMPANIES.search(question):
        everyone = sorted({ref.ticker for ref in catalog})
        return everyone if len(everyone) >= 2 else []
    return []


def search_companies(
    question: str, filters: Filters | None, catalog: Sequence[FilingRef]
) -> list[str]:
    """`companies_to_compare`, unless the filters already fix one ticker."""
    if filters is not None and filters.ticker is not None:
        return []
    return companies_to_compare(question, catalog)


def infer_filters(question: str, catalog: Sequence[FilingRef]) -> Filters | None:
    """Ticker and fiscal-year filters named in the question, or None if it names neither."""
    tickers = tickers_named(question, catalog)
    ticker = tickers[0] if len(tickers) == 1 else None
    in_scope = [ref for ref in catalog if ticker is None or ref.ticker == ticker]
    years = sorted(years_in(question) & {ref.fiscal_year for ref in in_scope})
    year = years[0] if len(years) == 1 else None

    log.info("filters_inferred", tickers_named=tickers, years_named=years, ticker=ticker, year=year)
    if ticker is None and year is None:
        return None
    return Filters(ticker=ticker, fiscal_year=year)
