"""Rule-based metadata filters from a question: which company and fiscal year it asks about.

Matches against the filings that are actually indexed (`KeywordIndex.catalog()`), so only
tickers, company names and years that exist can become filters:

- a ticker as a whole upper-case word ("AAPL", "$AAPL");
- a company's first name word, any case ("Apple", "apple's", "NIKE", "Microsoft");
- a fiscal year ("2026", "FY2026", "FY 2026", "FY26", "fiscal 2026") that some matched filing has.

A filter is set only when the question names exactly one company (or one year): a question that
names two companies is a comparison, so it searches both. No LLM fallback yet: these rules cover
the corpus, and the ablation will show whether misses justify one.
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


def infer_filters(question: str, catalog: Sequence[FilingRef]) -> Filters | None:
    """Ticker and fiscal-year filters named in the question, or None if it names neither."""
    tickers = sorted({ref.ticker for ref in catalog if _mentions(question, ref)})
    ticker = tickers[0] if len(tickers) == 1 else None
    in_scope = [ref for ref in catalog if ticker is None or ref.ticker == ticker]
    years = sorted(years_in(question) & {ref.fiscal_year for ref in in_scope})
    year = years[0] if len(years) == 1 else None

    log.info("filters_inferred", tickers_named=tickers, years_named=years, ticker=ticker, year=year)
    if ticker is None and year is None:
        return None
    return Filters(ticker=ticker, fiscal_year=year)
