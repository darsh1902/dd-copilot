"""Streamlit UI for the Due Diligence Co-Pilot. Talks only to the FastAPI backend over HTTP.

    uvicorn api.main:app --reload       # start the API first
    streamlit run ui/app.py

The API's address comes from DD_API_URL (default http://localhost:8000).
"""

import os
import re
import time
import uuid
from typing import Any, Literal

import httpx
import streamlit as st

SEC_SEARCH_URL = "https://www.sec.gov/search-filings"
API_URL = os.environ.get("DD_API_URL", "http://localhost:8000").rstrip("/")
# An analysis makes three model calls (two at medium reasoning effort), so allow minutes.
TIMEOUT = httpx.Timeout(10.0, read=600.0)

# The filing behind the "try this file" button: committed in corpus/, which the API can index.
SAMPLE_FILE = "AAPL_2026_10K.pdf"
SAMPLE_TICKER, SAMPLE_YEAR = "AAPL", 2026
SAMPLE_WAIT_S = 180.0  # how long to wait for an ingestion that is already running

Color = Literal["green", "orange", "red", "gray", "blue"]
STATUS: dict[str, tuple[str, Color, str]] = {
    "verified": ("✓ Verified", "green", "Every citation matches its source chunk."),
    "partially_verified": (
        "Partially verified",
        "orange",
        "Some citations do not match their source chunk. Treat those claims as unconfirmed.",
    ),
    "unverified": (
        "✗ Unverified",
        "red",
        "No citation matches its source chunk. Do not rely on this answer.",
    ),
    "not_found": ("Not found", "gray", "The retrieved filing excerpts do not contain this."),
}
SEVERITY_COLOR: dict[str, Color] = {"high": "red", "medium": "orange", "low": "gray"}
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|$~])")

Json = dict[str, Any]


# --- API client ----------------------------------------------------------------------------------


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # None if the API could not be reached


def call(method: str, path: str, *, session: bool = True, **kwargs: Any) -> Json:
    """Call the API. Requests carry this browser session's ID, which the API rate-limits on
    (cached, shared lookups pass session=False)."""
    headers = {"X-Session-ID": st.session_state.session_id} if session else {}
    try:
        response = httpx.request(method, API_URL + path, timeout=TIMEOUT, headers=headers, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL} ({exc}).") from exc
    if response.status_code >= 400:
        raise ApiError(error_text(response), response.status_code)
    body: Json = response.json()
    return body


def error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    detail = body.get("detail", body)
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in detail)
    return f"{detail} (HTTP {response.status_code})"


@st.cache_data(ttl=30, show_spinner=False)
def health() -> Json:
    return call("GET", "/health", session=False)


@st.cache_data(ttl=30, show_spinner=False)
def filings() -> list[Json]:
    result: list[Json] = call("GET", "/filings", session=False)["filings"]
    return result


# --- Formatting ----------------------------------------------------------------------------------


def esc(text: str) -> str:
    """Show filing text literally: no Markdown formatting, and no LaTeX from "$" signs."""
    return _MD_SPECIAL.sub(r"\\\1", " ".join(text.split()))


def money(value: float) -> str:
    return f"${value:.4f}" if value < 1 else f"${value:,.2f}"


def pages(chunk: Json) -> str:
    """Where a chunk is: its pages, or its Item for HTML filings (no page numbers)."""
    start, end = chunk["page_start"], chunk["page_end"]
    if start is None:
        return f"Item {chunk['item']}"
    return f"p. {start}" if start == end else f"pp. {start}-{end}"


def where(citation: Json) -> str:
    if citation["page"] is not None:
        return f"p. {citation['page']}"
    return f"Item {citation['item']}" if citation["item"] else "unknown source"


# --- Session cost --------------------------------------------------------------------------------


def init_state() -> None:
    st.session_state.setdefault("session_id", uuid.uuid4().hex)
    st.session_state.setdefault("analyses", {})
    st.session_state.setdefault("answer", None)
    st.session_state.setdefault("spend", new_spend())


def new_spend() -> Json:
    return {"requests": 0, "llm_calls": 0, "tokens": 0, "cost": 0.0, "unpriced": 0}


def record(usage: Json) -> None:
    spend = st.session_state.spend
    spend["requests"] += 1
    spend["llm_calls"] += usage["llm_calls"]
    spend["tokens"] += usage["input_tokens"] + usage["output_tokens"] + usage["embedding_tokens"]
    if usage["cost_usd"] is None:
        spend["unpriced"] += 1
    else:
        spend["cost"] += usage["cost_usd"]


def record_ingest(result: Json) -> None:
    """Count an ingestion's embedding spend in the session cost."""
    record(
        {
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "embedding_tokens": result["embedding_tokens"],
            "cost_usd": result["est_cost_usd"],
        }
    )


def sidebar_cost() -> None:
    spend = st.session_state.spend
    st.subheader("Session cost")
    st.metric("Estimated spend", money(spend["cost"]))
    st.caption(
        f"{spend['requests']} requests · {spend['llm_calls']} model calls · "
        f"{spend['tokens']:,} tokens"
    )
    if spend["unpriced"]:
        st.caption(
            f"{spend['unpriced']} response(s) had no price, so the total is a lower bound. "
            "Set INPUT_COST_PER_MTOK, OUTPUT_COST_PER_MTOK and EMBEDDING_COST_PER_MTOK in .env."
        )
    if st.button("Reset counter"):
        st.session_state.spend = new_spend()
        st.rerun()


# --- Citations -----------------------------------------------------------------------------------


def show_citations(citations: list[Json], sources: dict[str, Json]) -> None:
    if not citations:
        st.caption("No citations.")
        return
    for c in citations:
        mark = "✓" if c["verified"] else "✗"
        quote = c["quote"] if len(c["quote"]) <= 90 else c["quote"][:87] + "..."
        with st.expander(f"{mark} {where(c)}: “{esc(quote)}”"):
            if c["verified"]:
                st.caption(f"Verified: {c['outcome']} match (similarity {c['score']:.2f}).")
            else:
                st.warning(
                    f"Not verified ({c['outcome'].replace('_', ' ')}): this quote was not found "
                    "in the cited chunk. Treat the claim as unconfirmed."
                )
            st.markdown(f"> {esc(c['quote'])}")
            chunk = sources.get(c["chunk_id"])
            if chunk is None:
                st.caption(f"The cited chunk {c['chunk_id'][:12]} was not among the sources.")
                continue
            st.caption(
                f"Source: {chunk['company']} ({chunk['ticker']}) FY{chunk['fiscal_year']} "
                f"{chunk['form']} · Item {chunk['item']} · {pages(chunk)} · "
                f"chunk {chunk['chunk_id'][:12]}"
            )
            st.text(chunk["text"])


def by_id(sources: list[Json]) -> dict[str, Json]:
    return {s["chunk_id"]: s for s in sources}


# --- Tabs ----------------------------------------------------------------------------------------


def snapshot_tab(analysis: Json) -> None:
    s = analysis["snapshot"]
    st.subheader(s["name"])
    if s["verified"]:
        st.badge("✓ All citations verified", color="green")
    else:
        st.badge("Some citations not verified", color="orange")
    st.markdown(f"**Sector:** {esc(s['sector'])}")
    st.markdown(f"**Revenue:** {esc(s['revenue'] or 'Not found in the filing')}")
    for label, names in (("Key customers", s["key_customers"]), ("Competitors", s["competitors"])):
        st.markdown(f"**{label}:** {esc(', '.join(names) or 'Not named in the filing')}")
    st.markdown("**Citations**")
    show_citations(s["citations"], by_id(analysis["sources"]))


def risks_tab(analysis: Json) -> None:
    risks = analysis["risks"]
    verified = sum(r["verified"] for r in risks)
    st.caption(
        f"{verified} of {len(risks)} risk flags verified. A flag is verified when its quotes "
        "match the cited filing text; unverified flags are shown for review, not as findings."
    )
    show_unverified = st.toggle("Show unverified flags", value=True)
    sources = by_id(analysis["sources"])
    for r in risks:
        if not r["verified"] and not show_unverified:
            continue
        with st.container(border=True):
            row = st.container(horizontal=True)
            row.badge(r["severity"].upper(), color=SEVERITY_COLOR[r["severity"]])
            row.badge(r["category"], color="blue")
            if r["verified"]:
                row.badge("✓ Verified", color="green")
            else:
                row.badge("✗ Unverified", color="red")
            st.markdown(esc(r["summary"]))
            show_citations(r["citations"], sources)


def memo_tab(analysis: Json) -> None:
    markdown = analysis["memo"]["markdown"]
    st.download_button(
        "Download memo (.md)",
        markdown,
        file_name=f"{analysis['ticker']}_{analysis['fiscal_year']}_diligence_memo.md",
        mime="text/markdown",
    )
    with st.container(border=True):
        st.markdown(markdown.replace("$", r"\$"))


def ask_tab(ticker: str, year: int) -> None:
    with st.form("ask"):
        question = st.text_area(
            "Question", placeholder="What does the company say about supply chain risk?"
        )
        scope = st.radio(
            "Search",
            [f"{ticker} FY{year} only", "Infer company and year from the question"],
            horizontal=True,
        )
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted and question.strip():
        body: Json = {"question": question.strip()}
        if scope.endswith("only"):
            body |= {"ticker": ticker, "fiscal_year": year}
        try:
            with st.spinner("Retrieving and answering..."):
                st.session_state.answer = call("POST", "/ask", json=body)
            record(st.session_state.answer["usage"])
        except ApiError as exc:
            st.error(str(exc))
    if st.session_state.answer:
        show_answer(st.session_state.answer)


def show_answer(result: Json) -> None:
    label, color, meaning = STATUS[result["status"]]
    st.markdown(f"**Q:** {esc(result['question'])}")
    row = st.container(horizontal=True)
    row.badge(label, color=color)
    if result["cached"]:
        row.badge("cached", color="gray", help="Served from the result cache: no model call.")
    if result["status"] in ("unverified", "partially_verified"):
        st.warning(esc(result["answer"]))
    else:
        st.markdown(esc(result["answer"]))
    st.caption(meaning)
    if result["citations"]:
        st.markdown("**Citations**")
        show_citations(result["citations"], by_id(result["sources"]))
    with st.expander("Retrieval debug"):
        retrieval_debug(result)


def retrieval_debug(result: Json) -> None:
    r = result["retrieval"]
    filters = r["filters"] or {}
    scope = ", ".join(f"{k}={v}" for k, v in filters.items() if v) or "none"
    st.caption(
        f"Mode **{r['mode']}** · filters: {scope} ({r['filter_source']}) · "
        f"{r['candidates']} candidates"
        + (f" · searched per company: {', '.join(r['companies'])}" if r["companies"] else "")
    )
    reranked = r["mode"] == "hybrid_rerank"
    hybrid = r["mode"] != "dense"
    rows = []
    for row in r["rows"]:
        item: Json = {
            "rank": row["rank"],
            "chunk": row["chunk_id"][:10],
            "filing": f"{row['ticker']} FY{row['fiscal_year']}",
            "item": row["item"],
            "pages": row["pages"] or "n/a",
            "rerank score" if reranked else "score": row["score"],
        }
        if hybrid:
            item |= {
                "RRF rank": row["fused_rank"],
                "RRF score": row["fused_score"],
                "BM25 rank": row["keyword_rank"],
            }
        item["dense rank"] = row["dense_rank"]
        item["cosine"] = row["dense_score"]
        rows.append(item)
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            name: st.column_config.NumberColumn(format="%.4f")
            for name in ("score", "rerank score", "RRF score", "cosine")
        },
    )
    if reranked:
        st.caption("RRF rank is the position before reranking; rank is the position after.")
    sources = result["sources"]
    if sources:
        chosen = st.selectbox(
            "Chunk text",
            range(len(sources)),
            format_func=lambda i: (
                f"#{i + 1} · {sources[i]['ticker']} Item {sources[i]['item']} "
                f"· {pages(sources[i])} · {sources[i]['chunk_id'][:10]}"
            ),
        )
        st.text(sources[chosen]["text"])
    st.caption(
        " · ".join(f"{s['stage']} {s['latency_ms']} ms" for s in result["stages"])
        + f" · trace {result['trace_id']} · prompt {result['prompt_id']}"
    )


# --- Adding filings ------------------------------------------------------------------------------


def keep_valid(key: str, options: list[Any]) -> None:
    """Drop a remembered selection that is no longer among a selectbox's options."""
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]


def refresh_catalog() -> None:
    filings.clear()
    health.clear()


def select(ticker: str, year: int, message: str, *, notice: str = "notice") -> None:
    """Refresh the company list, select the filing and show `message` after the rerun."""
    refresh_catalog()
    # Applied at the start of the rerun: a selectbox's state cannot change once it is drawn.
    st.session_state.pending_filing = (ticker, year)
    st.session_state[notice] = message
    st.rerun()


def apply_pending_selection() -> None:
    if pending := st.session_state.pop("pending_filing", None):
        st.session_state.ticker_choice, st.session_state.year_choice = pending


def sample_indexed() -> bool:
    refresh_catalog()
    return any(f["ticker"] == SAMPLE_TICKER and f["fiscal_year"] == SAMPLE_YEAR for f in filings())


def index_sample() -> None:
    """Index the sample filing unless it already is. The API runs one ingestion at a time (409
    while busy, e.g. indexing the bundled filings at startup), so wait for that one, which may
    include the sample, before asking again."""
    deadline = time.monotonic() + SAMPLE_WAIT_S
    while not sample_indexed():
        try:
            body = call("POST", "/ingest", json={"files": [SAMPLE_FILE]})
        except ApiError as exc:
            if exc.status != 409:
                raise
            while health().get("ingesting") and not sample_indexed():
                if time.monotonic() > deadline:
                    raise ApiError("Still indexing other filings. Try again in a minute.") from exc
                time.sleep(2)
            continue
        [result] = body["results"]
        if not result["ok"]:
            raise ApiError(f"Could not index the sample filing: {result['error']}")
        record_ingest(result)
        return


def sample_button(row: Any) -> None:
    """One click to load Apple's 10-K, for visitors without a filing at hand."""
    if row.button("Try this file: Apple 10-K", icon=":material/description:"):
        try:
            with st.spinner("Loading and indexing Apple's 10-K..."):
                index_sample()
        except ApiError as exc:
            st.error(str(exc))
            return
        select(
            SAMPLE_TICKER,
            SAMPLE_YEAR,
            f"Apple's FY{SAMPLE_YEAR} 10-K is ready. Now click **Analyze**.",
            notice="sample_notice",
        )
    if notice := st.session_state.pop("sample_notice", None):
        st.success(notice)


def page_header() -> None:
    st.title("Due Diligence Co-Pilot")
    st.caption(
        "Answers from SEC 10-K filings. Every quote is checked against the chunk it cites: "
        "✓ found in the source, ✗ not found (treat as unconfirmed)."
    )


def find_card() -> None:
    with st.container(border=True):
        st.subheader("Find a 10-K")
        st.caption("Search any company's filings on SEC EDGAR")
        st.link_button("Open SEC EDGAR search", SEC_SEARCH_URL, icon=":material/open_in_new:")


def upload_section() -> None:
    with (
        st.expander("Upload your own PDF", expanded=True),
        st.form("upload", border=False, clear_on_submit=True),
    ):
        pdf = st.file_uploader("10-K as PDF", type=["pdf"])
        st.caption("Company and year are read from the filing. Uploads are visible to everyone.")
        submitted = st.form_submit_button("Upload and index")
    if notice := st.session_state.pop("notice", None):
        st.success(notice)
    if not (submitted and pdf):
        return
    try:
        with st.spinner(f"Indexing {pdf.name}..."):
            body = call(
                "POST",
                "/ingest",
                files={"file": (pdf.name, pdf.getvalue(), "application/pdf")},
            )
    except ApiError as exc:
        st.error(str(exc))
        return
    [result] = body["results"]
    record_ingest(result)
    select(
        result["ticker"],
        result["fiscal_year"],
        f"Indexed {result['ticker']} FY{result['fiscal_year']} from {pdf.name}: "
        f"{result['chunks']:,} chunks.",
    )


# --- Page ----------------------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Due Diligence Co-Pilot", page_icon="📑", layout="wide")
    init_state()
    apply_pending_selection()
    main_area = st.container()

    with st.sidebar:
        find_card()
        upload_section()
        st.divider()
        st.header("Filing")
        try:
            info, catalog = health(), filings()
        except ApiError as exc:
            st.error(f"{exc} Start it with `uvicorn api.main:app --reload`.")
            st.stop()
        if info.get("ingesting"):
            # e.g. AUTO_INGEST indexing the bundled filings after a (re)start
            st.info("Indexing filings: more will appear in a minute or two.")
            st.button("Check again", on_click=refresh_catalog)
        if not catalog:
            if not info.get("ingesting"):
                st.info("No filings indexed yet: upload a 10-K PDF above.")
            with main_area:
                page_header()
                st.caption("No filing at hand? Start with this one.")
                sample_button(st.container(horizontal=True))
            st.stop()
        companies = {f["ticker"]: f["company"] for f in catalog}
        tickers = sorted(companies)
        keep_valid("ticker_choice", tickers)
        ticker = st.selectbox(
            "Company", tickers, key="ticker_choice", format_func=lambda t: f"{t} · {companies[t]}"
        )
        years = sorted({f["fiscal_year"] for f in catalog if f["ticker"] == ticker}, reverse=True)
        keep_valid("year_choice", years)
        year = st.selectbox("Fiscal year", years, key="year_choice")
        st.divider()
        cost_slot = st.container()  # filled last, after this run's requests are counted
        st.divider()
        st.caption(
            f"API {API_URL} · model {info['model']} · retrieval {info['retrieval_mode']} · "
            "prompts " + ", ".join(f"{k} {v}" for k, v in info["prompts"].items())
        )

    page_header()

    key = f"{ticker}/{year}"
    analysis = st.session_state.analyses.get(key)
    row = st.container(horizontal=True, vertical_alignment="center")
    analyze_clicked = row.button("Analyze", type="primary")
    sample_button(row)
    if analyze_clicked:
        try:
            with st.spinner("Extracting the snapshot, risk flags and memo..."):
                analysis = call("POST", f"/analyze/{key}")
            st.session_state.analyses[key] = analysis
            record(analysis["usage"])
        except ApiError as exc:
            st.error(str(exc))
    if analysis:
        row.caption(analysis_note(analysis))

    snapshot, risks, ask, memo = st.tabs(["Snapshot", "Risk Flags", "Ask", "Memo"])
    with ask:
        ask_tab(ticker, year)
    hint = "Click **Analyze** above to run the analysis."
    for tab, render in ((snapshot, snapshot_tab), (risks, risks_tab), (memo, memo_tab)):
        with tab:
            if analysis:
                render(analysis)
            else:
                st.info(hint)
    with cost_slot:
        sidebar_cost()


def analysis_note(analysis: Json) -> str:
    if analysis["cached"]:
        return "Served from the result cache: no model calls."
    cost = analysis["usage"]["cost_usd"]
    return f"Analysis cost {money(cost)}." if cost is not None else "Analysis cost not priced."


main()
