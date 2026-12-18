# Limitations and future work

- **Uploads are shared.** Everything indexed is visible to every visitor,
  and an upload replaces an indexed filing with the same ticker, year and form. Uploads are not
  saved to `corpus/`, so `ingest_corpus.py` and the long-context baseline don't see them.
  On Render's free tier, whose disk is wiped on restart, uploads are gone after a restart or
  wake from sleep. Per-user workspaces and persistent storage would fix this.
- **The hosted app re-embeds the sample filings on every start** (about 271k embedding tokens),
  and the first visit after it sleeps takes about a minute. Embedded Qdrant keeps its data on
  the free tier's temporary disk. A Qdrant server (`QDRANT_URL`), or a paid Render plan with a
  persistent disk holding `QDRANT_PATH`, avoids the re-embedding.
- **Some table citations still fail verification.** Numeric matching accepts a table row whose
  numbers appear in order near each other, but a quote that mixes cells from different rows or
  reorders columns still fails (it is shown as unverified, never as fact).
- **Cross-company answers sometimes miss a company.** Per-company search covers 9 of 12
  company-question pairs in the evaluation; the rest lack a relevant chunk for one company.
- **The judge uses the same model** as the answers, so it may favor that model's phrasing. A
  different judge model, or human grading of a sample, would check it.
- **Guard rails, not measurements:** the upload limits (30 MB, 500 pages), the rate limits and
  the 6-per-minute analysis limit are reasonable defaults, not tuned on traffic. Only the token
  budget (60k) rests on a measurement (a full analysis used about 31k).
- **Cover-page metadata is read with simple rules**, tested on Apple, Microsoft and Nike
  layouts. A company with no listed stock has no ticker on its cover page; such an upload is
  rejected with a message asking to rename the file like `AAPL_2026_10K.pdf`.
- **Getting a filing takes a manual step**: find it on EDGAR and save it as a PDF. Ingesting
  EDGAR's HTML directly would remove the print-to-PDF step. The HTML text extractor and
  page-less citations (cited by Item) are already in `core/html_text.py` and tested, but no
  endpoint uses them now.
- **Rate limits live in process memory** and reset on restart. Several API replicas would need
  a shared store (slowapi supports Redis). There is no authentication: don't expose the API
  publicly as it is.
- **Dependencies are not locked.** The Docker image installed PyMuPDF 2.3 where the local venv
  had 2.2, and one MSFT chunk's text came out differently. A lock file (pip-tools or uv) would
  make ingestion reproducible.
- Not done yet: Langfuse tracing export, an LLM fallback for filter extraction, the demo GIF.
