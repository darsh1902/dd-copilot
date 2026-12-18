"""Section-aware chunker. All filing text here is invented test data, not from a real filing."""

import hashlib
from itertools import pairwise

import pytest
import structlog

from core.chunking import (
    COVER_ITEM,
    UNKNOWN_ITEM,
    chunk_filing,
    find_sections,
    join_pages,
    token_windows,
)
from core.domain import Chunk, Filing, Page
from core.tokens import count_tokens, encoding_for

MODEL = "text-embedding-3-small"


def prose(topic: str, sentences: int = 12) -> str:
    """Invented filler prose, long enough (> 500 chars) to make a section substantial."""
    return "\n".join(
        f"Sentence {n} about {topic} describes an invented matter in some detail."
        for n in range(sentences)
    )


def filing(*pages: str) -> Filing:
    return Filing(
        ticker="TEST",
        company="Test Co.",
        form="10-K",
        fiscal_year=2026,
        pages=[Page(page=i + 1, text=t) for i, t in enumerate(pages)],
    )


def chunks_of(f: Filing, max_tokens: int = 60, overlap: int = 9) -> list[Chunk]:
    return chunk_filing(f, max_tokens=max_tokens, overlap_tokens=overlap, tokenizer_model=MODEL)


def items(text: str) -> list[str]:
    return [s.item for s in find_sections(text)]


BODY = filing(
    "Test Co.\nAnnual Report\n",
    "ITEM 1. BUSINESS\n" + prose("the business"),
    "ITEM 1A. RISK FACTORS\n" + prose("supply risk") + "\n" + prose("currency risk"),
    "ITEM 1B. UNRESOLVED STAFF COMMENTS\nNone.\nITEM 7. MANAGEMENT'S DISCUSSION\n"
    + prose("results"),
)


# --- Section detection ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "heading",
    [
        "Item 1A.",
        "ITEM 1A —",
        "Item 1A: Risk Factors",
        "Item 1A. Risk Factors",
        "ITEM\u00a01A.\u00a0\u00a0RISK FACTORS",  # NBSPs, as PDF extraction produces
        "  Item 1A \u2013 Risk Factors",  # en dash, leading spaces
        "item 1a - risk factors",
        "ITEM 1A",  # bare, title on the next line
    ],
)
def test_heading_variants_are_detected(heading: str) -> None:
    text = f"{heading}\nRisk Factors\n{prose('risk')}\nITEM 2. PROPERTIES\n{prose('property')}"
    assert items(text) == ["1A", "2"]


@pytest.mark.parametrize(
    "line",
    [
        "Item 1A of this Form 10-K describes the risks.",  # line-start cross-reference
        "As discussed in Part I, Item 1A. Risk Factors, the risks are many.",  # mid-line
        "Item 101 of Regulation S-K applies.",  # not a 10-K Item number
        "Item 17. Not a 10-K item.",
    ],
)
def test_cross_references_are_not_headings(line: str) -> None:
    text = f"ITEM 1. BUSINESS\n{prose('business')}\n{line}\n{prose('more business')}"
    assert items(text) == ["1"]


def test_table_of_contents_is_skipped() -> None:
    toc = "TABLE OF CONTENTS\nItem 1.\nBusiness\n3\nItem 1A.\nRisk Factors\n9\nItem 7.\nMD&A\n30\n"
    text = (
        toc
        + f"ITEM 1. BUSINESS\n{prose('business')}\n"
        + f"ITEM 1A. RISK FACTORS\n{prose('risk')}\n"
        + f"ITEM 7. MD&A\n{prose('results')}"
    )
    sections = find_sections(text)
    assert [s.item for s in sections] == [COVER_ITEM, "1", "1A", "7"]
    assert text[sections[1].start :].startswith("ITEM 1. BUSINESS")
    assert "TABLE OF CONTENTS" in text[sections[0].start : sections[0].end]


def test_running_page_headers_start_section_at_first_occurrence() -> None:
    # Each page of Item 7 repeats a bare "Item 7" header; the section starts at the first.
    text = (
        f"ITEM 1. BUSINESS\n{prose('business')}\n"
        f"Item 7\nITEM 7. MD&A\n{prose('results')}\n"
        f"Item 7\n{prose('more results')}\n"
        f"Item 7\n{prose('even more results')}\n"
        f"Item 8\nITEM 8. FINANCIAL STATEMENTS\n{prose('statements')}"
    )
    sections = find_sections(text)
    assert [s.item for s in sections] == ["1", "7", "8"]
    item_7 = text[sections[1].start : sections[1].end]
    assert item_7.startswith("ITEM 7. MD&A")  # not a later page's header
    assert "even more results" in item_7


def test_out_of_order_stray_heading_is_ignored() -> None:
    # A wrapped cross-reference "Item 8." inside Item 7 would split it; the real Item 7A and 8
    # headings come later, so the ordered chain skips the stray one.
    text = (
        f"ITEM 7. MD&A\n{prose('results')}\nsee Part II,\nItem 8. for details.\n{prose('more')}\n"
        f"ITEM 7A. MARKET RISK\n{prose('rates')}\n"
        f"ITEM 8. FINANCIAL STATEMENTS\n{prose('statements')}"
    )
    sections = find_sections(text)
    assert [s.item for s in sections] == ["7", "7A", "8"]
    assert "Item 8. for details" in text[sections[0].start : sections[0].end]


def test_no_headings_gives_no_sections() -> None:
    assert find_sections(prose("anything")) == []


# --- Chunking ---------------------------------------------------------------------------------


def test_chunks_never_cross_a_section_boundary() -> None:
    text, _ = join_pages(BODY)
    sections = {s.item: s for s in find_sections(text)}
    for chunk in chunks_of(BODY):
        section = sections[chunk.item]
        start = text.index(chunk.text, section.start)
        assert start + len(chunk.text) <= section.end, chunk.item


def test_every_section_is_chunked_and_short_sections_are_kept() -> None:
    chunks = chunks_of(BODY)
    assert {c.item for c in chunks} == {COVER_ITEM, "1", "1A", "1B", "7"}
    [item_1b] = [c for c in chunks if c.item == "1B"]
    assert item_1b.text == "ITEM 1B. UNRESOLVED STAFF COMMENTS\nNone."


def test_metadata_and_page_ranges() -> None:
    # Item 1A spans pages 2-3 in this filing.
    f = filing(
        "ITEM 1. BUSINESS\n" + prose("business") + "\nITEM 1A. RISK FACTORS\n" + prose("risk", 3),
        prose("more risk", 3) + "\nITEM 2. PROPERTIES\n" + prose("property"),
    )
    chunks = chunks_of(f, max_tokens=1000, overlap=10)
    [risk] = [c for c in chunks if c.item == "1A"]
    assert (risk.page_start, risk.page_end) == (1, 2)
    assert risk.text.startswith("ITEM 1A. RISK FACTORS")
    assert risk.text.endswith("detail.")  # stops before the Item 2 heading
    assert (risk.ticker, risk.company, risk.form, risk.fiscal_year) == (
        "TEST",
        "Test Co.",
        "10-K",
        2026,
    )
    [props] = [c for c in chunks if c.item == "2"]
    assert (props.page_start, props.page_end) == (2, 2)


def test_chunk_text_is_an_exact_slice_of_the_pages() -> None:
    # Quotes are verified against chunk text, so it must be the extracted text unchanged.
    text, _ = join_pages(BODY)
    for chunk in chunks_of(BODY):
        assert chunk.text in text
        assert chunk.text == chunk.text.strip()


def test_windows_respect_max_tokens_and_overlap() -> None:
    chunks = [c for c in chunks_of(BODY, max_tokens=60, overlap=9) if c.item == "1A"]
    assert len(chunks) > 3
    for chunk in chunks:
        assert count_tokens(chunk.text, MODEL) <= 60
    for prev, nxt in pairwise(chunks):
        # Neighbouring windows share text: the start of the next one is inside the previous one.
        assert nxt.text[:20] in prev.text


def test_windows_do_not_start_or_end_mid_word() -> None:
    text, _ = join_pages(BODY)
    for chunk in chunks_of(BODY, max_tokens=60, overlap=9):
        start = text.index(chunk.text)
        end = start + len(chunk.text)
        assert start == 0 or text[start - 1].isspace()
        assert end == len(text) or text[end].isspace()


def test_token_windows_reject_overlap_not_smaller_than_window() -> None:
    with pytest.raises(ValueError, match="overlap"):
        token_windows("some text", encoding_for(MODEL), max_tokens=10, overlap_tokens=10)


def test_chunk_ids_are_deterministic_content_hashes() -> None:
    first, second = chunks_of(BODY), chunks_of(BODY)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    for c in first:
        expected = hashlib.sha256(f"TEST|2026|{c.item}|{c.text}".encode()).hexdigest()
        assert c.chunk_id == expected
    assert len({c.chunk_id for c in first}) == len(first)


def test_falls_back_to_fixed_size_chunks_with_a_warning() -> None:
    f = filing(prose("a document without Item headings", 30))
    with structlog.testing.capture_logs() as logs:
        chunks = chunks_of(f)
    assert len(chunks) > 1
    assert {c.item for c in chunks} == {UNKNOWN_ITEM}
    assert any(e["event"] == "no_item_headings_found" and e["log_level"] == "warning" for e in logs)
