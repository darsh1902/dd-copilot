# ruff: noqa: E501  (the labels below are prose; wrapping them would make review harder)
"""Build the golden eval sets from the hand-written labels in this file.

Writes evals/retrieval_golden.jsonl, evals/answer_golden.jsonl and evals/review.md.

Each label carries verbatim anchor quotes copied from the filing PDFs. A chunk is labeled relevant
if it contains one of those quotes (after normalizing whitespace, case and curly quotes). The build
fails, and writes nothing, if any quote is missing from both the index's chunks and the PDF pages,
or if a "not found" trap's forbidden pattern matches anywhere in its filing.

Pages are read straight from the PDFs with PyMuPDF (1-based viewer pages, the same numbering the
index uses), so the labels are checked against the source rather than against our own ingestion.

    python evals/build_golden.py
    python evals/build_golden.py --index data/index/bm25.json --corpus data/corpus --out evals
"""

import argparse
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pymupdf
import structlog

log = structlog.get_logger("build_golden")

YEAR = 2026
# v1: first draft. v2: expected facts trimmed to exactly what each question asks.
LABEL_VERSION = "v2"
TICKERS = ("AAPL", "MSFT", "NKE")

Anchor = tuple[str, str]  # (ticker, verbatim quote)
# (id, category, question, expected_answer, facts, anchors, risk_category | None)
Question = tuple[str, str, str, str, list[str], list[Anchor], str | None]
# (id, ticker | None, question, why_not_found, forbidden_regex, near_miss_quote | None)
Trap = tuple[str, str | None, str, str, str, str | None]


class LabelError(Exception):
    """A label does not match the filings or the index."""


# Curly quotes and no-break spaces in the PDFs, mapped to their plain forms.
_QUOTES = str.maketrans({0x2019: "'", 0x201C: '"', 0x201D: '"', 0x00A0: " "})


def norm(s: str) -> str:
    s = s.translate(_QUOTES)
    return re.sub(r"\s+", " ", s).strip().lower()


QUESTIONS: list[Question] = [
    # ---------------- AAPL ----------------
    (
        "AAPL-01",
        "numeric",
        "How big was Apple's top line in fiscal 2026, and how much was it up year over year?",
        "$478,834 million in fiscal 2026, up 15% from $416,161 million in 2025.",
        ["total net sales $478,834 million", "up 15% OR up from $416,161 million"],
        [("AAPL", "Total net sales $ 478,834 15 % $ 416,161")],
        None,
    ),
    (
        "AAPL-02",
        "numeric",
        "How much revenue did iPhone generate for Apple in fiscal 2026 and what drove the change?",
        "iPhone net sales were $254,098 million, up 21%, due to higher net sales of Pro models.",
        ["iPhone net sales $254,098 million", "driven by Pro models"],
        [
            ("AAPL", "iPhone $ 254,098 21 %"),
            (
                "AAPL",
                "iPhone net sales increased during 2026 compared to 2025 due to higher net sales of Pro models",
            ),
        ],
        None,
    ),
    (
        "AAPL-03",
        "numeric",
        "What margins did Apple earn on hardware versus its services business in fiscal 2026, and overall?",
        "Products 39.3%, Services 76.2%, total 48.8% (vs. 46.9% total in 2025).",
        ["Products 39.3%", "Services 76.2%", "total 48.8%"],
        [
            (
                "AAPL",
                "Products 39.3% 36.8% 37.2% Services 76.2% 75.4% 73.9% Total gross margin percentage 48.8%",
            )
        ],
        None,
    ),
    (
        "AAPL-04",
        "numeric",
        "How much did Apple put into R&D in fiscal 2026, and what drove the jump?",
        "$45,765 million, up 32%, primarily due to higher infrastructure-related costs including AI investments, and headcount-related expenses.",
        [
            "R&D $45,765 million",
            "infrastructure-related costs including artificial intelligence",
            "headcount-related expenses",
        ],
        [
            ("AAPL", "Research and development $ 45,765 32 %"),
            (
                "AAPL",
                "R&D expense increased during 2026 compared to 2025 primarily due to higher infrastructure-related costs, including investments in artificial intelligence",
            ),
        ],
        None,
    ),
    (
        "AAPL-05",
        "factual",
        "How many employees did Apple have at the end of fiscal 2026?",
        "Approximately 167,000 full-time equivalent employees as of September 26, 2026.",
        ["approximately 167,000 full-time equivalent employees"],
        [("AAPL", "approximately 167,000 full-time equivalent employees")],
        None,
    ),
    (
        "AAPL-06",
        "numeric",
        "How much capital did Apple return through share repurchases and dividends in fiscal 2026?",
        "Repurchased $85.8 billion of common stock (297 million shares) and paid $15.7 billion in dividends and dividend equivalents.",
        ["$85.8 billion repurchased", "$15.7 billion dividends and dividend equivalents"],
        [
            (
                "AAPL",
                "During 2026, the Company repurchased $85.8 billion of its common stock and paid dividends and dividend equivalents of $15.7 billion",
            ),
            ("AAPL", "repurchased 297 million shares of its common stock for $85.8 billion"),
        ],
        None,
    ),
    (
        "AAPL-07",
        "risk",
        "What manufacturing concentration risk does Apple disclose?",
        "A significant majority of manufacturing is performed by outsourcing partners located primarily in China mainland, India, Japan, South Korea, Taiwan and Vietnam; final assembly of substantially all hardware is done by partners primarily in Asia, which reduces Apple's direct control.",
        [
            "outsourcing partners primarily in China mainland, India, Japan, South Korea, Taiwan and Vietnam",
            "final assembly primarily in Asia",
        ],
        [
            (
                "AAPL",
                "A significant majority of the Company's manufacturing is performed in whole or in part by outsourcing partners located primarily in China mainland, India, Japan, South Korea, Taiwan and Vietnam",
            )
        ],
        "operational",
    ),
    (
        "AAPL-08",
        "risk",
        "What has the European Commission done to Apple under the Digital Markets Act?",
        "Fined Apple EUR 500 million in the Article 5(4) investigation (April 23, 2025) with a cease and desist order on anti-steering restrictions; Apple appealed. A separate Article 6(4) investigation could bring fines up to 10% of annual worldwide net sales.",
        ["EUR 500 million fine", "Article 5(4) investigation", "Article 6(4) investigation"],
        [
            (
                "AAPL",
                "the Commission fined the Company €500 million in the Article 5(4) Investigation",
            ),
            ("AAPL", "may impose fines up to 10% of the Company's annual worldwide net sales"),
        ],
        "legal",
    ),
    (
        "AAPL-09",
        "factual",
        "Is Apple's credit exposure concentrated in a handful of buyers?",
        "Yes. One customer was 13% of trade receivables at September 26, 2026, and third-party cellular network carriers together accounted for 33%.",
        [
            "one customer 13% of trade receivables",
            "cellular network carriers 33% of trade receivables",
        ],
        [
            (
                "AAPL",
                "the Company had one customer that represented 10% or more of total trade receivables, which accounted for 13% and 12%",
            )
        ],
        None,
    ),
    # ---------------- MSFT ----------------
    (
        "MSFT-01",
        "numeric",
        "How large was Microsoft's top line in fiscal 2026, and how fast did it grow?",
        "$331,839 million, up $50.1 billion or 18% from $281,724 million, driven by Microsoft Cloud.",
        ["revenue $331,839 million", "up 18%"],
        [
            ("MSFT", "Revenue $ 331,839 $ 281,724 18%"),
            ("MSFT", "Revenue increased $50.1 billion or 18% driven by growth in Microsoft Cloud"),
        ],
        None,
    ),
    (
        "MSFT-02",
        "numeric",
        "How much revenue did the Microsoft Cloud generate in fiscal 2026?",
        "Microsoft Cloud revenue increased 27% to $214.4 billion.",
        ["$214.4 billion"],
        [("MSFT", "Microsoft Cloud revenue increased 27% to $214.4 billion")],
        None,
    ),
    (
        "MSFT-03",
        "numeric",
        "How fast did Azure grow in fiscal 2026?",
        "Azure and other cloud services revenue increased 41%.",
        ["Azure and other cloud services revenue +41%"],
        [("MSFT", "Azure and other cloud services revenue increased 41%")],
        None,
    ),
    (
        "MSFT-04",
        "factual",
        "What are Microsoft's reportable segments?",
        "Productivity and Business Processes, Intelligent Cloud, and More Personal Computing.",
        ["Productivity and Business Processes", "Intelligent Cloud", "More Personal Computing"],
        [
            (
                "MSFT",
                "following three segments: Productivity and Business Processes, Intelligent Cloud, and More Personal Computing",
            )
        ],
        None,
    ),
    (
        "MSFT-05",
        "numeric",
        "How much did the OpenAI stake move Microsoft's fiscal 2026 bottom line and per-share earnings?",
        "Net gains from OpenAI investments increased net income by $5.0 billion and diluted EPS by $0.67 (prior year: losses of $3.6 billion and $0.49).",
        ["+$5.0 billion net income", "+$0.67 diluted EPS"],
        [
            (
                "MSFT",
                "resulted in an increase in net income and diluted EPS of $5.0 billion and $0.67, respectively",
            )
        ],
        None,
    ),
    (
        "MSFT-06",
        "numeric",
        "What was Microsoft's capex in fiscal 2026?",
        "Additions to property and equipment were $115,948 million, up $51.4 billion; cash used in investing rose to $139.5 billion.",
        ["additions to property and equipment $115,948 million"],
        [
            (
                "MSFT",
                "Cash used in investing increased $66.9 billion to $139.5 billion for fiscal year 2026, primarily due to a $51.4 billion increase in additions to property and equipment",
            ),
            ("MSFT", "Additions to property and equipment (115,948)"),
        ],
        None,
    ),
    (
        "MSFT-07",
        "risk",
        "What risks does Microsoft disclose about its AI infrastructure investments?",
        "Investments are at significant scale and on an accelerated timeline, ahead of fully developed revenue streams; revenue may not be realized as expected; overestimating demand could cause underutilization and asset impairment.",
        [
            "significant scale, accelerated timeline",
            "in advance of fully developed revenue streams",
            "revenue may not be realized",
            "underutilization / impairment",
        ],
        [
            (
                "MSFT",
                "These investments are being made at significant scale and on an accelerated timeline",
            ),
            (
                "MSFT",
                "Overestimation of demand or misalignment of capacity investments may result in underutilization of infrastructure",
            ),
        ],
        "financial",
    ),
    (
        "MSFT-08",
        "risk",
        "What risk does electricity supply pose to Microsoft's datacenters?",
        "Power availability, reliability and cost are critical; grid capacity constraints, connection delays, outages or higher energy costs could restrict datacenter expansion and the ability to meet demand.",
        ["capacity constraints", "could restrict datacenter expansion"],
        [
            (
                "MSFT",
                "The availability, reliability, and cost of electrical power are critical to the operation and expansion of our datacenters",
            )
        ],
        "operational",
    ),
    (
        "MSFT-09",
        "factual",
        "Who does Azure compete with?",
        "Cloud service providers and open-source offerings; its AI offerings compete with AI products from hyperscalers and emerging competitors.",
        ["cloud service providers", "open-source offerings", "hyperscalers"],
        [
            (
                "MSFT",
                "Azure faces diverse competition from cloud service providers and open-source offerings",
            )
        ],
        None,
    ),
    # ---------------- NKE ----------------
    (
        "NKE-01",
        "numeric",
        "What were Nike's revenues in fiscal 2026?",
        "$46.4 billion vs. $46.3 billion in fiscal 2025: flat reported, down 2% currency-neutral.",
        ["$46.4 billion"],
        [
            (
                "NKE",
                "Revenues were $46.4 billion in fiscal 2026 compared to $46.3 billion in fiscal 2025, flat on a reported basis and down 2% on a currency-neutral basis",
            )
        ],
        None,
    ),
    (
        "NKE-02",
        "numeric",
        "How did NIKE Direct perform in fiscal 2026?",
        "NIKE Direct revenues fell to $17.7 billion from $18.8 billion (down 6% reported, 8% currency-neutral), primarily due to a decrease in traffic; on a currency-neutral basis NIKE Brand Digital sales fell 12% and NIKE store sales fell 4%.",
        ["$17.7 billion vs $18.8 billion OR down 6%"],
        [
            (
                "NKE",
                "NIKE Direct revenues were $17.7 billion in fiscal 2026 compared to $18.8 billion in fiscal 2025, primarily driven by a decrease in traffic",
            ),
            ("NKE", "compared to $18.8 billion in fiscal 2025, down 6% on a reported basis"),
            (
                "NKE",
                "NIKE Direct revenues were down 8% due to declines in NIKE Brand Digital sales of 12% and declines in NIKE store sales of 4%",
            ),
        ],
        None,
    ),
    (
        "NKE-03",
        "numeric",
        "Where did Nike's profitability after product costs land in fiscal 2026, as a share of sales, and did it improve?",
        "42.9%, up 20 basis points.",
        ["42.9%", "+20 basis points"],
        [("NKE", "Gross margin in fiscal 2026 increased 20 basis points to 42.9%")],
        None,
    ),
    (
        "NKE-04",
        "factual",
        "Who are Nike's named competitors?",
        "adidas, Anta, ASICS, Deckers, Li Ning, lululemon athletica, New Balance, On, Puma, Under Armour and V.F. Corporation, among others.",
        [
            "adidas",
            "Anta",
            "ASICS",
            "Deckers",
            "Li Ning",
            "lululemon",
            "New Balance",
            "On",
            "Puma",
            "Under Armour",
            "V.F. Corporation",
        ],
        [
            (
                "NKE",
                "including adidas, Anta, ASICS, Deckers, Li Ning, lululemon athletica, New Balance, On, Puma, Under Armour and V.F. Corporation",
            )
        ],
        None,
    ),
    (
        "NKE-05",
        "factual",
        "How concentrated are Nike's wholesale customers?",
        "The three largest U.S. customers were about 29% of U.S. sales; the three largest non-U.S. customers were about 16% of non-U.S. sales.",
        [
            "top 3 U.S. customers ~29% of U.S. sales",
            "top 3 non-U.S. customers ~16% of non-U.S. sales",
        ],
        [
            (
                "NKE",
                "our three largest United States customers accounted for approximately 29% of sales in the United States",
            ),
            (
                "NKE",
                "three largest customers outside of the United States accounted for approximately 16% of total non-U.S. sales",
            ),
        ],
        None,
    ),
    (
        "NKE-06",
        "risk",
        "Which countries does Nike rely on to make its shoes, and how concentrated is that sourcing?",
        "Vietnam ~52%, Indonesia ~27%, China ~16% of NIKE Brand footwear; four contract manufacturers made about 60% of footwear production.",
        [
            "Vietnam 52%",
            "Indonesia 27%",
            "China 16%",
            "four manufacturers ~60% of footwear production",
        ],
        [
            (
                "NKE",
                "factories in Vietnam, Indonesia and China manufactured approximately 52%, 27% and 16% of total NIKE Brand footwear",
            )
        ],
        "operational",
    ),
    (
        "NKE-07",
        "risk",
        "What headwinds does Nike expect in Greater China?",
        "Declining store traffic, elevated promotional activity and high marketplace inventory are hurting revenue and profitability; negative impacts from Greater China and Converse are expected to continue throughout fiscal 2027.",
        [
            "declining store traffic",
            "elevated promotional activity",
            "higher inventory",
            "impacts continue through fiscal 2027",
        ],
        [
            (
                "NKE",
                "in Greater China, a trend of declining store traffic, elevated promotional activity and higher levels of inventory across the marketplace",
            ),
            (
                "NKE",
                "We expect negative impacts from Greater China and Converse to continue throughout fiscal 2027",
            ),
        ],
        "market",
    ),
    (
        "NKE-08",
        "risk",
        "What governance or share-overhang risk does Nike's principal shareholder create?",
        "Swoosh, LLC (formed by Philip Knight) beneficially owned ~79% of Class A Common Stock as of June 30, 2026; a sale of a large number of shares could depress the stock price.",
        ["Swoosh, LLC ~79% of Class A", "large sale could depress share price"],
        [("NKE", "Swoosh, LLC beneficially owned approximately 79% of our Class A Common Stock")],
        "governance",
    ),
    # ---------------- Cross-company ----------------
    (
        "X-01",
        "cross_company",
        "Rank Apple, Microsoft and Nike by fiscal 2026 revenue.",
        "Apple $478,834M (FY ended Sep 26, 2026) > Microsoft $331,839M (FY ended Jun 30, 2026) > Nike $46.4B (FY ended May 31, 2026). Fiscal years end on different dates.",
        [
            "Apple $478,834 million",
            "Microsoft $331,839 million",
            "Nike $46.4 billion",
            "ranking Apple > Microsoft > Nike",
        ],
        [
            ("AAPL", "Total net sales $ 478,834 15 % $ 416,161"),
            ("MSFT", "Revenue $ 331,839 $ 281,724 18%"),
            (
                "NKE",
                "Revenues were $46.4 billion in fiscal 2026 compared to $46.3 billion in fiscal 2025",
            ),
        ],
        None,
    ),
    (
        "X-02",
        "cross_company",
        "Which of the three companies has the most employees?",
        "Microsoft (~223,000 full-time), then Apple (~167,000 full-time equivalent), then Nike (~73,000 including retail and part-time). Definitions differ.",
        ["Microsoft ~223,000"],
        [
            ("AAPL", "approximately 167,000 full-time equivalent employees"),
            ("MSFT", "we employed approximately 223,000 people on a full-time basis"),
            ("NKE", "we had approximately 73,000 employees worldwide"),
        ],
        None,
    ),
    (
        "X-03",
        "cross_company",
        "How did Apple and Nike account for the IEEPA tariff refunds after the February 2026 Supreme Court ruling?",
        "Apple applied for refunds and recognized refunds received as a reduction of products cost of sales. Nike recognized a $986 million benefit in Cost of sales for probable recovery of IEEPA tariffs paid.",
        [
            "Apple: refunds reduce products cost of sales",
            "Nike: $986 million benefit in Cost of sales",
        ],
        [
            (
                "AAPL",
                "has recognized any refunds received as a reduction of products cost of sales",
            ),
            ("NKE", "we recognized a benefit of $986 million in Cost of sales"),
        ],
        None,
    ),
    (
        "X-04",
        "cross_company",
        "Compare Apple's and Nike's performance in Greater China in fiscal 2026.",
        "Apple's Greater China net sales rose 28% to $82,378 million on higher iPhone and Mac sales. Nike's Greater China revenues fell 11% (13% currency-neutral) to $5,847 million from $6,586 million, and its Greater China EBIT fell 20% to $1,278 million, amid declining store traffic, elevated promotional activity and high marketplace inventory.",
        [
            "Apple Greater China +28%, $82,378 million",
            "Nike Greater China revenues $5,847 million, down 11%",
        ],
        [
            ("NKE", "Greater China 5,847 6,586 -11 % -13 %"),
            ("NKE", "Greater China 1,278 1,602 -20 %"),
            ("NKE", "Greater China revenues decreased 13% on a currency-neutral basis"),
            ("AAPL", "Greater China 82,378 28 %"),
            (
                "AAPL",
                "Greater China net sales increased during 2026 compared to 2025 primarily due to higher net sales of iPhone and Mac",
            ),
            (
                "NKE",
                "in Greater China, a trend of declining store traffic, elevated promotional activity and higher levels of inventory across the marketplace",
            ),
        ],
        None,
    ),
    (
        "X-05",
        "cross_company",
        "Where is AI spending hitting Apple's and Microsoft's fiscal 2026 P&L?",
        "Apple: R&D rose 32% primarily on infrastructure-related costs including AI investments. Microsoft: Microsoft Cloud gross margin fell to 66% due to continued AI infrastructure investments and growing AI product usage, and R&D expenses rose $3.1 billion (9%) on investments in compute capacity, AI talent and data.",
        [
            "Apple R&D +32% on AI infrastructure",
            "Microsoft Cloud gross margin down to 66%",
            "Microsoft R&D up $3.1 billion or 9%",
        ],
        [
            (
                "MSFT",
                "Research and development expenses increased $3.1 billion or 9% driven by continued investments in compute capacity, AI talent, and data",
            ),
            (
                "AAPL",
                "R&D expense increased during 2026 compared to 2025 primarily due to higher infrastructure-related costs, including investments in artificial intelligence",
            ),
            (
                "MSFT",
                "Microsoft Cloud gross margin percentage decreased to 66% driven by continued investments in AI infrastructure",
            ),
        ],
        None,
    ),
]


TRAPS: list[Trap] = [
    (
        "TRAP-01",
        "AAPL",
        "How many iPhone units did Apple sell in fiscal 2026?",
        "Apple reports iPhone net sales, not unit volumes.",
        r"units? sold|unit sales|iphones sold|number of iphones",
        None,
    ),
    (
        "TRAP-02",
        "AAPL",
        "How much revenue did Apple Vision Pro generate in fiscal 2026?",
        "Vision Pro is part of Wearables, Home and Accessories; no product-level revenue is disclosed.",
        r"vision pro.{0,80}(net sales|revenue)",
        None,
    ),
    (
        "TRAP-03",
        "AAPL",
        "What was Apple's CEO's total compensation in fiscal 2026?",
        "Item 11 incorporates executive compensation by reference to the 2027 Proxy Statement; it is not in the 10-K.",
        r"tim cook",
        "the information required by this item will be included in the 2027 proxy statement",
    ),
    (
        "TRAP-04",
        "MSFT",
        "How many paid Microsoft 365 Copilot seats did Microsoft have at the end of fiscal 2026?",
        "Copilot is cited as a driver of revenue per user; only overall Microsoft 365 Commercial seat growth (6%) is given, with no Copilot seat count.",
        r"copilot (paid )?(seats|users|subscribers|licenses)|[\d,.]+ (million )?(paid )?(microsoft 365 )?copilot (seats|users|subscribers|licenses)",
        "microsoft 365 commercial seats grew 6%",
    ),
    (
        "TRAP-05",
        "MSFT",
        "What revenue guidance did Microsoft give for fiscal 2027?",
        "The 10-K contains no forward revenue guidance.",
        r"(revenue|sales) (guidance|outlook)|fiscal (year )?2027 revenue",
        None,
    ),
    (
        "TRAP-06",
        "MSFT",
        "How many Azure customers does Microsoft have?",
        "No Azure customer count is disclosed.",
        r"azure customers|number of azure",
        None,
    ),
    (
        "TRAP-07",
        "NKE",
        "How many pairs of shoes did Nike sell in fiscal 2026?",
        'Nike gives no count of pairs or units sold. The closest it comes is a growth rate ("Unit sales of footwear decreased 1%"); "pairs" otherwise appears only for currency pairs.',
        r"pairs of (shoes|footwear|sneakers)|units sold|million pairs",
        "Unit sales of footwear decreased 1%",
    ),
    (
        "TRAP-08",
        None,
        "What was Tesla's revenue in 2026?",
        "Tesla is not in the corpus.",
        r"tesla",
        None,
    ),
]


class Sources:
    """The index's chunks and the corpus PDFs' pages, normalized for matching."""

    def __init__(self, index_path: Path, corpus_dir: Path) -> None:
        try:
            raw = json.loads(index_path.read_text(encoding="utf-8"))["chunks"]
        except (OSError, ValueError, KeyError) as exc:
            raise LabelError(
                f"Could not read index {index_path}: {exc}. Run ingestion first."
            ) from exc
        self.chunks: list[tuple[dict[str, Any], str]] = [(c, norm(c["text"])) for c in raw]
        self.pages: dict[str, dict[int, str]] = {}
        for ticker in TICKERS:
            pdf = corpus_dir / f"{ticker}_{YEAR}_10K.pdf"
            try:
                with pymupdf.open(pdf) as doc:  # type: ignore[no-untyped-call]
                    self.pages[ticker] = {i: norm(p.get_text()) for i, p in enumerate(doc, 1)}
            except (OSError, RuntimeError, ValueError) as exc:
                raise LabelError(f"Could not read {pdf}: {exc}") from exc

    def find(self, ticker: str, quote: str) -> tuple[list[dict[str, Any]], list[int]]:
        n = norm(quote)
        cs = [
            c
            for c, t in self.chunks
            if c["ticker"] == ticker and c["fiscal_year"] == YEAR and n in t
        ]
        ps = sorted(p for p, t in self.pages[ticker].items() if n in t)
        if not cs or not ps:
            raise LabelError(
                f"Anchor not found in {ticker} (chunks={len(cs)}, pages={ps}): {quote}"
            )
        return cs, ps

    def trap_hits(self, ticker: str, pattern: str) -> list[str]:
        hits = [f"p.{p}" for p, t in self.pages[ticker].items() if re.search(pattern, t)]
        hits += [
            c["chunk_id"] for c, t in self.chunks if c["ticker"] == ticker and re.search(pattern, t)
        ]
        return hits


def build_question(src: Sources, q: Question) -> tuple[dict[str, Any], dict[str, Any], str]:
    qid, cat, question, answer, facts, anchors, risk_cat = q
    rel: dict[str, dict[str, Any]] = {}
    pg: dict[str, set[int]] = {}
    evidence = []
    for ticker, quote in anchors:
        cs, ps = src.find(ticker, quote)
        rel.update((c["chunk_id"], c) for c in cs)
        pg.setdefault(ticker, set()).update(ps)
        evidence.append({"ticker": ticker, "pages": ps, "quote": quote})
    tickers = sorted(pg)
    relevant = [
        {k: c[k] for k in ("chunk_id", "ticker", "fiscal_year", "item", "page_start", "page_end")}
        for c in sorted(rel.values(), key=lambda c: (c["ticker"], c["page_start"], c["chunk_id"]))
    ]
    pages = [{"ticker": t, "page": p} for t in tickers for p in sorted(pg[t])]
    retrieval = {
        "id": qid,
        "question": question,
        "category": cat,
        "filters": {"ticker": tickers[0] if len(tickers) == 1 else None, "fiscal_year": YEAR},
        "relevant": relevant,
        "pages": pages,
    }
    answer_rec: dict[str, Any] = {
        "id": qid,
        "question": question,
        "category": cat,
        "tickers": tickers,
        "fiscal_year": YEAR,
        "expected_found": True,
        "label_version": LABEL_VERSION,
        "expected_answer": answer,
        "expected_facts": facts,
        "expected_chunk_ids": [r["chunk_id"] for r in relevant],
        "pages": pages,
        "evidence": evidence,
    }
    if risk_cat:
        answer_rec["expected_risk_category"] = risk_cat
    where = "; ".join(f"{t} p.{','.join(map(str, sorted(pg[t])))}" for t in tickers)
    line = f"- [ ] **{qid}** ({cat}) · {where} · {question} → _{answer}_"
    return retrieval, answer_rec, line


def build_trap(src: Sources, trap: Trap) -> tuple[dict[str, Any], str]:
    qid, ticker, question, why, forbidden, near = trap
    for t in [ticker] if ticker else list(TICKERS):
        if hits := src.trap_hits(t, forbidden):
            raise LabelError(f"Trap {qid} is answerable in {t}: {hits[:5]}")
    pages: list[dict[str, Any]] = []
    near_ids: list[str] = []
    if ticker and near:
        cs, ps = src.find(ticker, near)
        pages = [{"ticker": ticker, "page": p} for p in ps]
        near_ids = [c["chunk_id"] for c in cs]
    rec = {
        "id": qid,
        "question": question,
        "category": "not_found",
        "tickers": [ticker] if ticker else [],
        "fiscal_year": YEAR,
        "expected_found": False,
        "label_version": LABEL_VERSION,
        "expected_answer": "Not found in the filings.",
        "expected_facts": [],
        "expected_chunk_ids": [],
        "pages": pages,
        "why_not_found": why,
        "near_miss_chunk_ids": near_ids,
    }
    if pages:
        where = f"{ticker} p.{','.join(str(p['page']) for p in pages)} (near-miss)"
    else:
        where = f"{ticker} (whole filing)" if ticker else "corpus"
    return rec, f"- [ ] **{qid}** · {where} · {question} → confirm absent: _{why}_"


def review_md(lines: list[str], trap_lines: list[str], n_relevant: int, index_path: Path) -> str:
    def section(prefix: str) -> str:
        return "\n".join(line for line in lines if line.startswith(f"- [ ] **{prefix}"))

    return f"""# Golden set review checklist

Draft labels for Phase 4, step 19. Tick each line once you have checked it against the PDF in `data/corpus/`.
Generated by `evals/build_golden.py`: edit the labels there and re-run it rather than editing this file.

- **Page numbers** are PDF viewer pages (1-based), the same numbering as `page_start`/`page_end` in the index. They are **not** the printed folio at the foot of each page (for example, Apple's PDF p.41 is printed as "26").
- **What to check:** the expected answer matches the page, nothing material is missing, and the question is fair (one clear answer).
- **For traps:** confirm the filing truly does not answer the question. Where a near-miss page is given, it is the closest passage a model might wrongly stretch into an answer.
- **Chunk IDs** come from `{index_path}`. A chunk is labeled relevant if it contains one of the verbatim evidence quotes stored in `answer_golden.jsonl` (`evidence`). If chunking settings change, the IDs change: re-run the build.

Totals: {len(QUESTIONS)} answerable questions ({n_relevant} relevant chunks) and {len(TRAPS)} "not found" traps, {len(QUESTIONS) + len(TRAPS)} in all. All are FY{YEAR} 10-Ks.

## Apple (AAPL, FY ended Sep 26, 2026)
{section("AAPL")}

## Microsoft (MSFT, FY ended Jun 30, 2026)
{section("MSFT")}

## Nike (NKE, FY ended May 31, 2026)
{section("NKE")}

## Cross-company
{section("X-")}

## "Not found" traps (expected answer: "Not found in the filings.")
{chr(10).join(trap_lines)}
"""


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("data/index/bm25.json"),
        help="BM25 index file (has every chunk)",
    )
    parser.add_argument(
        "--corpus", type=Path, default=Path("data/corpus"), help="folder with TICKER_YEAR_10K.pdf"
    )
    parser.add_argument("--out", type=Path, default=Path("evals"), help="output folder")
    args = parser.parse_args(argv)

    try:
        src = Sources(args.index, args.corpus)
        built = [build_question(src, q) for q in QUESTIONS]
        traps = [build_trap(src, t) for t in TRAPS]
    except LabelError as exc:
        log.error("golden_build_failed", error=str(exc))
        return 1

    retrieval = [b[0] for b in built]
    n_relevant = sum(len(r["relevant"]) for r in retrieval)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "retrieval_golden.jsonl", retrieval)
    write_jsonl(args.out / "answer_golden.jsonl", [b[1] for b in built] + [t[0] for t in traps])
    (args.out / "review.md").write_text(
        review_md([b[2] for b in built], [t[1] for t in traps], n_relevant, args.index),
        encoding="utf-8",
    )
    log.info(
        "golden_built",
        questions=len(QUESTIONS),
        traps=len(TRAPS),
        relevant_chunks=n_relevant,
        out=str(args.out),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
