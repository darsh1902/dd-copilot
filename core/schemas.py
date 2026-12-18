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


class Answer(BaseModel):
    answer: str
    found: bool
    citations: list[Citation]
