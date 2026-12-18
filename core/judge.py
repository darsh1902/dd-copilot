"""LLM judge for the ablation's risk and cross-company answers. Evaluation only.

Depends on the `LLMClient` port.

The rule-based score (`core.evaluation.fact_recall`) checks numbers well but often misses a
paraphrase of a fact without numbers. Risk questions are mostly such facts, and cross-company
questions combine several facts across companies. For those two categories
(`JUDGED_CATEGORIES`), the ablation also has the model grade each answer against the label's
reference answer and expected facts, using the short rubric in `prompts/judge_v1.md`, and
reports the two scores side by side.

An answer that says "not found" is graded incorrect without a call: it states none of the facts.

Caveat: the judge is the same model that wrote the answers, so it may be lenient toward them.
Neither score is ground truth. Where they disagree, read the answer.
"""

import re
from collections.abc import Sequence

import structlog
from pydantic import BaseModel

from core.domain import ReasoningEffort
from core.ports import LLMClient
from core.prompts import PromptLibrary
from core.schemas import JudgeGrade, JudgeVerdict

JUDGED_CATEGORIES = frozenset({"risk", "cross_company"})

# Escapes "<" where it would open or close one of the judge's input blocks.
_TAG = re.compile(r"<(?=\s*/?\s*(?:question|reference|facts|answer)\b)", re.IGNORECASE)


class Judgement(BaseModel):
    verdict: JudgeGrade
    facts_stated: list[bool]
    # Share of facts stated; None if the judge did not return one check per fact.
    fact_recall: float | None
    reason: str
    called: bool  # False when the grade needed no model call


def _block(tag: str, text: str) -> str:
    return f"<{tag}>\n{_TAG.sub('&lt;', text.strip())}\n</{tag}>"


def judge_request(question: str, reference: str, facts: Sequence[str], answer: str) -> str:
    numbered = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, start=1))
    return "\n\n".join(
        [
            _block("question", question),
            _block("reference", reference),
            _block("facts", numbered),
            _block("answer", answer),
        ]
    )


class AnswerJudge:
    def __init__(self, *, llm: LLMClient, prompts: PromptLibrary, effort: ReasoningEffort) -> None:
        self.llm = llm
        self.prompts = prompts
        self.effort = effort

    def judge(
        self,
        *,
        question: str,
        reference: str,
        facts: Sequence[str],
        answer: str,
        found: bool,
    ) -> Judgement:
        if not found:
            return Judgement(
                verdict="incorrect",
                facts_stated=[False] * len(facts),
                fact_recall=0.0,
                reason="The answer says the information was not found.",
                called=False,
            )
        prompt = self.prompts.get("judge")
        with structlog.contextvars.bound_contextvars(call="judge", prompt=prompt.id):
            verdict = self.llm.parse(
                system=prompt.text,
                user=judge_request(question, reference, facts, answer),
                schema=JudgeVerdict,
                effort=self.effort,
            )
        complete = len(verdict.facts_stated) == len(facts) and len(facts) > 0
        return Judgement(
            verdict=verdict.verdict,
            facts_stated=verdict.facts_stated,
            fact_recall=sum(verdict.facts_stated) / len(facts) if complete else None,
            reason=verdict.reason,
            called=True,
        )
