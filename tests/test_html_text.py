"""HTML filings: text extraction, unpaginated chunks, and citations without page numbers.

The HTML is invented test data (tests/fakes.py), not a real filing.
"""

from core.chunking import chunk_filing
from core.domain import Citation, Filing
from core.html_text import decode_html, html_to_text
from core.ingest import load_filing_html
from core.prompts import render_chunk
from core.verify import check_citation
from tests.fakes import FILING_HTML

APOSTROPHE = chr(0x2019)  # right single quotation mark, as in "Management's"
NBSP = chr(0xA0)


def filing() -> Filing:
    return load_filing_html(
        FILING_HTML.encode(), ticker="zeta", fiscal_year=2026, form="10k", company="Fallback"
    )


def test_text_keeps_blocks_as_lines_and_drops_hidden_content() -> None:
    text = html_to_text(FILING_HTML)
    lines = text.split("\n")
    assert lines[0] == "ZETA WIDGETS INC."
    assert "Item 1A. Risk Factors" in lines  # one heading, though split across spans
    assert f"ITEM 7. Management{APOSTROPHE}s Discussion and Analysis" in lines
    assert "Total net sales $ 1,514.7 $ 1,390.8" in lines  # one table row per line
    assert "dei:EntityRegistrantName" not in text and "zeta-20261231" not in text
    assert "p {margin:0}" not in text
    assert NBSP not in text


def test_source_line_breaks_inside_a_paragraph_are_spaces() -> None:
    assert "a disruption at that supplier could halt our production" in html_to_text(FILING_HTML)


def test_nested_hidden_blocks_are_skipped_whole() -> None:
    html = '<div style="display: none"><div>a</div><div>b</div></div><p>shown</p>'
    assert html_to_text(html) == "shown"


def test_decode_falls_back_to_windows_1252() -> None:
    assert decode_html(f"Management{APOSTROPHE}s".encode("cp1252")) == f"Management{APOSTROPHE}s"


def test_html_filing_is_unpaginated_with_metadata() -> None:
    f = filing()
    assert (f.ticker, f.fiscal_year, f.form) == ("ZETA", 2026, "10-K")
    assert f.company == "ZETA WIDGETS INC." and not f.paginated


def test_company_falls_back_to_the_source_name() -> None:
    html = "<p>Item 1. Business</p><p>We make widgets for factories and many others.</p>"
    f = load_filing_html(
        html.encode(), ticker="zeta", fiscal_year=2026, form="10-K", company="Zeta Widgets Inc."
    )
    assert f.company == "Zeta Widgets Inc."


def test_html_chunks_have_items_and_no_pages() -> None:
    chunks = chunk_filing(
        filing(), max_tokens=200, overlap_tokens=20, tokenizer_model="text-embedding-3-small"
    )
    assert {c.item for c in chunks} >= {"1", "1A", "7"}
    assert all(c.page_start is None and c.page_end is None for c in chunks)
    assert 'pages="none"' in render_chunk(chunks[0])


def test_citations_of_html_chunks_skip_the_page_check() -> None:
    chunks = chunk_filing(
        filing(), max_tokens=200, overlap_tokens=20, tokenizer_model="text-embedding-3-small"
    )
    risk = next(c for c in chunks if c.item == "1A")
    quote = "a disruption at that supplier could halt our production"
    for page in (0, 1, 999):  # any page the model makes up
        check = check_citation(
            Citation(chunk_id=risk.chunk_id, page=page, quote=quote), {risk.chunk_id: risk}
        )
        assert check.verified and check.outcome == "exact"
    made_up = Citation(chunk_id=risk.chunk_id, page=1, quote="we have no suppliers at all today")
    assert not check_citation(made_up, {risk.chunk_id: risk}).verified
