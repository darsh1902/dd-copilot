"""LLM output models: the structured outputs the agents ask the model for.

Domain models live in `core/domain.py`; API request/response schemas live in `api/schemas.py`.
"""

from typing import Literal

from pydantic import BaseModel

from core.domain import Citation


class CompanySnapshot(BaseModel):
    name: str
    sector: str
    revenue: str | None
    key_customers: list[str]
    competitors: list[str]
    citations: list[Citation]


RiskCategory = Literal["financial", "legal", "operational", "market", "governance"]
Severity = Literal["low", "medium", "high"]


class RiskFlagDraft(BaseModel):
    """A risk as the model returns it. Has no `verified` field, so the model cannot set it."""

    category: RiskCategory
    severity: Severity
    summary: str
    citations: list[Citation]


class RiskFlag(RiskFlagDraft):
    verified: bool = False  # set by verify.py, never by the model


class RiskFlagDrafts(BaseModel):
    """Top-level object for the risk agent's structured output (a schema must be an object)."""

    risks: list[RiskFlagDraft]


class Answer(BaseModel):
    answer: str
    found: bool
    citations: list[Citation]


JudgeGrade = Literal["correct", "partial", "incorrect"]


class JudgeVerdict(BaseModel):
    """The evaluation judge's grade for one answer (prompts/judge_v1.md). Evaluation only."""

    facts_stated: list[bool]  # one per expected fact, in order
    verdict: JudgeGrade
    reason: str


class DiligenceMemo(BaseModel):
    """The memo as the model returns it. Built from verified snapshot and risk findings, not
    from raw chunks, so it carries no citations of its own; agents render it to Markdown."""

    overview: str
    key_risks: list[str]
    open_questions: list[str]
    recommendation: str
