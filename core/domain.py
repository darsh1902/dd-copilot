"""Domain models. Independent of any vendor SDK and of the API's request/response schemas."""

from typing import Literal

from pydantic import BaseModel, Field

# Reasoning effort levels accepted in config. Kept here so core code never imports the OpenAI SDK.
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class Page(BaseModel):
    """One page of extracted filing text. `page` is 1-based."""

    page: int = Field(ge=1)
    text: str


class Filing(BaseModel):
    """One filing (e.g. a 10-K) with its identifying metadata and extracted pages.

    An HTML filing has no page numbers: it is one `Page` with `paginated` False, and its chunks
    carry no page range (citations point to the Item instead)."""

    ticker: str
    company: str
    form: str
    fiscal_year: int
    pages: list[Page]
    paginated: bool = True


class Document(BaseModel):
    """A whole filing prepared for the long-context baseline: page-tagged text plus its size."""

    pages: list[Page]
    tagged_text: str  # full text with [PAGE n] tags, sent to the model
    estimated_tokens: int


class Chunk(BaseModel):
    chunk_id: str
    ticker: str
    company: str
    form: str
    fiscal_year: int
    item: str
    page_start: int | None  # None for filings without page numbers (EDGAR HTML)
    page_end: int | None
    text: str

    @property
    def paginated(self) -> bool:
        return self.page_start is not None and self.page_end is not None


class ScoredChunk(BaseModel):
    """A chunk with the score from whichever stage produced it (dense, BM25, RRF or rerank)."""

    chunk: Chunk
    score: float


class Filters(BaseModel):
    """Metadata filters for retrieval. None means "do not filter on this field"."""

    ticker: str | None = None
    fiscal_year: int | None = None
    form: str | None = None
    items: list[str] | None = None

    @classmethod
    def for_filing(cls, ticker: str, fiscal_year: int, form: str) -> "Filters":
        """Selects every chunk of one filing."""
        return cls(ticker=ticker, fiscal_year=fiscal_year, form=form)

    def matches(self, chunk: Chunk) -> bool:
        """True if the chunk passes every filter that is set. Used by in-process indexes."""
        return (
            (self.ticker is None or chunk.ticker == self.ticker)
            and (self.fiscal_year is None or chunk.fiscal_year == self.fiscal_year)
            and (self.form is None or chunk.form == self.form)
            and (self.items is None or chunk.item in self.items)
        )


class FilingRef(BaseModel, frozen=True):
    """Identifies one indexed filing. Used to recognise tickers, company names and years in
    questions."""

    ticker: str
    company: str
    form: str
    fiscal_year: int


class Citation(BaseModel):
    chunk_id: str
    page: int
    quote: str  # must be exact text from the chunk
