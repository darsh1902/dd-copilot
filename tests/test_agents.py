"""Agents over fakes: targeted retrieval by Item, verification, the memo, and analyze()."""

import pytest

from core.domain import Citation
from core.errors import RetrievalError
from core.schemas import Answer, CompanySnapshot, DiligenceMemo, RiskFlagDraft, RiskFlagDrafts
from tests.fakes import FakeLLMClient
from tests.rigs import SUPPLY_QUOTE, Rig, context_ids, items_of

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


def test_snapshot_reads_only_its_target_items_and_verifies_citations() -> None:
    rig = Rig(FakeLLMClient([SNAPSHOT]))
    result = rig.agents.extract_snapshot("ACME", 2026)

    [call] = rig.llm.calls
    ids = context_ids(call.user)
    assert ids and items_of(ids) <= {"cover", "1", "1A", "7"}
    assert "tables" not in ids and "other" not in ids
    assert call.schema is CompanySnapshot and call.effort == "low"
    assert "extract the company snapshot for ACME, fiscal year 2026" in call.user
    assert result.verified and [c.outcome for c in result.checks] == ["exact"]


def test_risks_read_risk_items_and_flag_unverified_ones() -> None:
    rig = Rig(FakeLLMClient([RISKS]))
    result = rig.agents.find_risks("ACME", 2026)

    [call] = rig.llm.calls
    assert items_of(context_ids(call.user)) <= {"1A", "3", "7A"}
    assert call.schema is RiskFlagDrafts and call.effort == "medium"
    real, fake = result.risks
    assert real.flag.verified and real.checks[0].outcome == "exact"
    assert not fake.flag.verified and fake.checks[0].outcome == "no_match"


def test_memo_separates_verified_from_unverified_risks() -> None:
    rig = Rig(FakeLLMClient([SNAPSHOT, RISKS, MEMO]))
    snapshot = rig.agents.extract_snapshot("ACME", 2026)
    risks = rig.agents.find_risks("ACME", 2026)
    result = rig.agents.write_memo(snapshot, risks)

    user = rig.llm.calls[-1].user
    verified = user.split("<verified_risks>")[1].split("</verified_risks>")[0]
    unverified = user.split("<unverified_risks>")[1].split("</unverified_risks>")[0]
    assert "Single-supplier" in verified and "Debt covenants" not in verified
    assert "Debt covenants" in unverified
    assert '"citations_verified": "1 of 1"' in user
    assert "citations" not in user.split("<snapshot>")[1].split("</snapshot>")[0].replace(
        "citations_verified", ""
    )

    md = result.markdown
    assert md.startswith("# Diligence memo: Acme Corp. (ACME), fiscal 2026 10-K")
    for heading in ("## Overview", "## Key Risks", "## Open Questions", "## Recommendation"):
        assert heading in md
    assert "- Single-supplier dependence." in md
    assert "1 of 2 risk flags verified; 1 of 1 snapshot quotes verified" in md


def test_analyze_runs_all_agents_in_one_trace() -> None:
    rig = Rig(FakeLLMClient([SNAPSHOT, RISKS, MEMO], cost_usd=0.002))
    analysis = rig.agents.analyze("ACME", 2026)
    assert [c.schema for c in rig.llm.calls] == [CompanySnapshot, RiskFlagDrafts, DiligenceMemo]
    assert analysis.usage.llm_calls == 3
    assert analysis.usage.cost == pytest.approx(0.006)
    stages = {e.stage for e in analysis.stages}
    assert {"gather", "rerank", "generate", "verify"} <= stages


def test_unknown_filing_raises_before_calling_the_model() -> None:
    llm = FakeLLMClient([])
    with pytest.raises(RetrievalError, match="No indexed chunks for ACME fiscal 2030"):
        Rig(llm).agents.extract_snapshot("ACME", 2030)
    assert llm.calls == []


def test_answer_delegates_to_the_pipeline() -> None:
    reply = Answer(answer="x", found=False, citations=[])
    result = Rig(FakeLLMClient([reply])).agents.answer("Does Acme pay a dividend?")
    assert result.status == "not_found"
