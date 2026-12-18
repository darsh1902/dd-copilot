# ADR 0002: Section-aware chunking

- Status: Accepted
- Date: 2026-12-17

## Context

Retrieval quality depends on what a chunk is. A 10-K has a fixed legal structure: numbered Items
(1 Business, 1A Risk Factors, 7 MD&A, 7A Market Risk, 8 Financial Statements, and so on). The
agents that come later depend on that structure. Risk flags read Item 1A, and the snapshot reads
Items 1 and 7. Every answer cites a chunk by `chunk_id` and quotes it exactly, and
`core/verify.py` checks the quote against the chunk's text.

So chunks must:

1. Belong to exactly one Item, so retrieval can filter by `item` and a chunk never mixes, say,
   the end of Risk Factors with the start of Unresolved Staff Comments.
2. Contain the extracted page text unchanged, so a quote from a chunk can be verified against it.
3. Carry page numbers (`page_start`, `page_end`) for citations.
4. Have deterministic IDs, so re-ingesting is idempotent and unchanged chunks are not re-embedded.

The corpus (Apple, Microsoft and Nike 10-Ks, extracted with PyMuPDF) showed what heading detection
must cope with:

- Heading styles differ: `Item 1A.    Risk Factors` (NBSP-padded), `ITEM 1A. RISK FACTORS`, and
  `ITEM 1A.` with a non-breaking space after `ITEM`. The spec also asks for `ITEM 1A —` and `Item 1A: Risk Factors`.
- Two of the three filings start with a table of contents that repeats every heading.
- Microsoft's filing repeats a bare `Item 7` running header at the top of every page of an Item.
- Prose cross-references ("Part I, Item 1A of this Form 10-K") can wrap onto the start of a line.

## Decision

`core/chunking.py`, in three steps:

1. **Join pages** into one text and record where each page starts, so any character offset maps
   back to a page number.
2. **Find Item sections.**
   - A heading candidate is a line that starts with `Item <1-16><A-C optional>`, case-insensitive,
     followed by `.`, `:`, an em or en dash, a hyphen, or the end of the line. Whitespace may
     include NBSPs.
   - Requiring that separator rejects line-start cross-references like "Item 1A of this…".
   - From the candidates, choose the chain in strictly increasing Item order (1 < 1A < 1B < … <
     16) that has the most "substantial" headings. A heading is substantial when at least 500
     characters follow it before the next candidate. Ties go to more headings, then to earlier
     positions.
   - TOC entries are a line apart, so they are never substantial and the body chain wins.
   - Duplicates of one Item (running headers) resolve to the earliest one, where the section
     starts.
   - A stray out-of-order candidate can't join the chain without dropping real headings, so it
     loses.
   - Text before the first chosen heading becomes item `cover`.
3. **Window each section** with tiktoken.
   - Windows hold at most `CHUNK_TOKENS` (default 800) tokens, measured with the embedding model's
     encoding. Neighbouring windows overlap by `CHUNK_OVERLAP` (default 15%, so 120 tokens).
   - A window ending mid-section is moved back to the last sentence end in its final 20%, or
     else to whitespace. Windows don't start mid-word.
   - Windows never cross a section boundary. Each chunk's text is an exact, stripped slice of the
     joined page text.

- **IDs:** `chunk_id = sha256(ticker|fiscal_year|item|text)`, as the project spec requires.
- **Fallback:** if a filing has no Item headings, it is cut into fixed-size windows with item
  `unknown` and a `no_item_headings_found` warning is logged. Ingestion doesn't fail.

On the corpus, all 23 Items (1 to 16, including 1C and 9C) are found in each filing, on the pages
where their body headings are. With the defaults that gives 99 (AAPL), 149 (MSFT) and 151 (NKE)
chunks.

## Alternatives considered

- **Fixed-size chunks over the whole filing.** Simpler, but chunks straddle Items, Item filters
  become impossible, and the risk agent can't restrict itself to Item 1A.
- **First (or last) occurrence of each heading.** The first picks the table of contents. The
  last picks Microsoft's final running header, so most of Item 1 would be labelled "cover".
  Both failed on the real corpus.
- **Detect the table of contents explicitly** (for example, a page with many headings). Needs a
  threshold that is easy to get wrong: a body page can hold five short Items (Microsoft p. 129,
  Nike p. 124), and a TOC can span pages. The substantial-heading score handles both without a
  page-level rule.
- **Use the PDF's outline or bookmarks, or layout (font size, bold).** Not reliably present in
  filings printed from EDGAR HTML, and it couples chunking to PyMuPDF layout details.
- **Use the LLM to find sections.** Costs tokens per filing and isn't deterministic.
- **Character-based windows.** Cheaper, but token counts are what matter for the embedding limit
  and prompt cost; tiktoken gives them exactly for `text-embedding-3-small`.
- **Semantic or sentence-embedding chunking.** Needs embeddings at chunking time and makes IDs
  depend on a model. Possible later if the ablation shows chunk boundaries hurt recall.

## Consequences

- Retrieval can filter by `item`, and agents can target sections (Phase 3).
- Quotes from chunks verify against the stored text, because the text is unchanged.
- The heading regex and the 500-character threshold are heuristics. A filing with very unusual
  headings may fall back to `unknown` chunks. The warning makes that visible, and
  `scripts/ingest_corpus.py --dry-run` shows chunk counts per Item to check a new filing before
  paying for embeddings.
- The ID scheme leaves out `form`, so a 10-Q and a 10-K for the same year with identical text in
  the same Item would share an ID. That is harmless for this 10-K-only corpus. Revisit if 10-Qs
  are added.
- Changing chunking parameters changes the IDs. The ingest pipeline then embeds the new chunks and
  deletes the stale ones, which costs one re-embedding of the affected filings.
- The first use of a tiktoken encoding downloads its BPE file, which tiktoken then caches.
