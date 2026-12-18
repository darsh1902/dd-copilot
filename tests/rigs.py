"""Shared test wiring: a retriever, answer pipeline and agents built from the fakes.

The filing text is invented test data for a fictional company, not quotes from real filings.
"""

import re
from pathlib import Path

from core.agents import Agents
from core.config import DEFAULT_PROMPT_VERSIONS
from core.domain import Chunk, Citation
from core.pipelines.answer_pipeline import AnswerPipeline
from core.prompts import PromptLibrary
from core.retrieval import RetrievalConfig, Retriever
from core.schemas import CompanySnapshot, DiligenceMemo, RiskFlagDraft, RiskFlagDrafts
from tests.fakes import (
    FakeEmbedder,
    FakeKeywordIndex,
    FakeLLMClient,
    IdentityReranker,
    InMemoryVectorStore,
    make_chunk,
)

# The prompt versions the app uses by default.
PROMPTS = PromptLibrary(
    Path(__file__).resolve().parents[1] / "prompts", "v1", DEFAULT_PROMPT_VERSIONS
)


def acme(chunk_id: str, item: str, text: str, pages: tuple[int, int] = (1, 1)) -> Chunk:
    return make_chunk(chunk_id, text, ticker="ACME", company="Acme Corp.", item=item, pages=pages)


SUPPLY_QUOTE = "a disruption at our single supplier of widgets could halt production"
CORPUS = [
    acme("cover", "cover", "Annual report of Acme Corp. for the fiscal year 2026 on Form 10-K."),
    acme("business", "1", "Acme Corp. designs and sells industrial widgets to factories."),
    acme("compete", "1", "Acme Corp. competes with many regional widget makers on price."),
    acme(
        "supply",
        "1A",
        f"Risk factors. We rely on one supplier, and {SUPPLY_QUOTE} for several months.",
        pages=(10, 11),
    ),
    acme("lawsuit", "3", "Acme Corp. is defending a patent lawsuit filed by a widget competitor."),
    acme("sales", "7", "Total net sales were 12 widgets units of revenue for fiscal year 2026."),
    acme("fx", "7A", "Changes in foreign currency exchange rates could reduce widget revenue."),
    acme("tables", "8", "Consolidated statements of widget revenue and supplier costs."),
    make_chunk(
        "other", "Other Co. has a single supplier of widgets that could disrupt production."
    ),
]


# Scripted agent outputs. FAKE_RISK cites a quote that is not in its chunk.
SNAPSHOT_QUOTE = "Acme Corp. designs and sells industrial widgets to factories."
SNAPSHOT = CompanySnapshot(
    name="Acme Corp.",
    sector="Industrial widgets",
    revenue=None,
    key_customers=["factories"],
    competitors=["regional widget makers"],
    citations=[Citation(chunk_id="business", page=1, quote=SNAPSHOT_QUOTE)],
)
REAL_RISK = RiskFlagDraft(
    category="operational",
    severity="high",
    summary="Single-supplier dependence for widgets.",
    citations=[Citation(chunk_id="supply", page=11, quote=SUPPLY_QUOTE)],
)
FAKE_RISK = RiskFlagDraft(
    category="financial",
    severity="medium",
    summary="Debt covenants may be breached.",
    citations=[Citation(chunk_id="fx", page=1, quote="our lenders may accelerate all of our debt")],
)
RISKS = RiskFlagDrafts(risks=[REAL_RISK, FAKE_RISK])
MEMO = DiligenceMemo(
    overview="Acme Corp. sells industrial widgets.",
    key_risks=["Single-supplier dependence."],
    open_questions=["Confirm whether debt covenants exist."],
    recommendation="Review supplier contracts first.",
)


class Rig:
    def __init__(self, llm: FakeLLMClient, corpus: list[Chunk] = CORPUS, top_n: int = 4) -> None:
        embedder = FakeEmbedder()
        store = InMemoryVectorStore()
        store.upsert(corpus, embedder.embed([c.text for c in corpus]))
        self.keywords = FakeKeywordIndex(corpus)
        self.llm = llm
        self.retriever = Retriever(
            embedder=embedder,
            vector_store=store,
            keyword_index=self.keywords,
            reranker=IdentityReranker(),
            config=RetrievalConfig(mode="hybrid_rerank", top_n=top_n),  # the full path
        )
        self.pipeline = AnswerPipeline(
            retriever=self.retriever,
            llm=llm,
            keyword_index=self.keywords,
            prompts=PROMPTS,
            effort="low",
        )
        self.agents = Agents(
            retriever=self.retriever,
            llm=llm,
            answer_pipeline=self.pipeline,
            prompts=PROMPTS,
            extraction_effort="low",
            analysis_effort="medium",
        )


def context_ids(user_message: str) -> list[str]:
    """The chunk_ids rendered into a user message's <context> block."""
    return re.findall(r'<chunk chunk_id="([^"]+)"', user_message)


def items_of(ids: list[str]) -> set[str]:
    by_id = {c.chunk_id: c for c in CORPUS}
    return {by_id[i].item for i in ids}
