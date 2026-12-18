"""Evaluation metrics for the ablation: retrieval ranking metrics, rule-based answer checks against
expected facts, latency percentiles, and a not-found threshold search. Pure functions, no I/O.

Answers are checked with rules instead of an LLM judge (no extra cost, and fully repeatable):

- A fact that contains numbers is judged on its numbers alone: each must appear in the answer.
  The words around them are labels ("total net sales"), and an answer may phrase them its own
  way. Values are compared after scaling (thousand/million/billion, M/B), so "$478,834 million"
  matches "$478.8 billion" within NUMBER_TOLERANCE; percentages only match percentages and
  basis points only basis points. Number words ("three") count as numbers. Bare years
  (1990-2039) are context, not numbers to match.
- A fact written as "A OR B" is stated if either alternative is.
- A fact with no numbers must have at least WORD_SHARE of its content words in the answer,
  compared on their first STEM_LEN letters so "reduced" matches "reduces".

The rules are deliberately simple. They can miss a correct paraphrase (for example "a fifth"
for "20%"), so treat fact recall as a lower bound.
"""

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

NUMBER_TOLERANCE = 0.005  # relative; allows rounding $478,834M to $478.8B
WORD_SHARE = 0.6
STEM_LEN = 4
ALTERNATIVE = " OR "  # separates acceptable forms of one fact

_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "m": 1e6, "b": 1e9, "bn": 1e9}
_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_NUMBER = re.compile(
    r"(?<![\w.])(?P<value>\d+(?:,\d{3})*(?:\.\d+)?(?!\d|[,.]\d)|(?:"
    + "|".join(_NUMBER_WORDS)
    + r")\b)\s*(?P<unit>"
    + r"%|percent\b|basis points?\b|bps\b|thousand\b|million\b|billion\b|bn\b|m\b|b\b)?",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z][a-z&'.-]*[a-z]|[a-z]")
_STOPWORDS = frozenset(
    {
        *("the", "and", "for", "from", "with", "that", "this", "was", "were", "are", "its"),
        *("his", "her", "their", "our", "than", "into", "over", "under", "per", "total"),
        *("about", "approximately", "around", "nearly", "vs", "versus", "also", "more", "most"),
    }
)


# --- Retrieval ----------------------------------------------------------------------------------


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the relevant IDs that appear in the top k."""
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant ID in the top k, or 0 if none is there."""
    for rank, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG: DCG of the top k over the DCG of an ideal ranking."""
    if not relevant:
        raise ValueError("nDCG is undefined without relevant items")
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


# --- Answers ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Number:
    value: float
    kind: str  # "pct", "bps" or "num" (money and plain counts are compared together)


def numbers_in(text: str, *, skip_years: bool = False) -> list[Number]:
    found = []
    for m in _NUMBER.finditer(text):
        raw, unit = m["value"].lower(), (m["unit"] or "").lower()
        value = float(_NUMBER_WORDS[raw]) if raw in _NUMBER_WORDS else float(raw.replace(",", ""))
        if unit in ("%", "percent"):
            found.append(Number(value, "pct"))
        elif unit.startswith("basis") or unit == "bps":
            found.append(Number(value, "bps"))
        else:
            if skip_years and not unit and raw.isdigit() and 1990 <= value <= 2039:
                continue
            found.append(Number(value * _SCALE.get(unit, 1.0), "num"))
    return found


def _same(a: Number, b: Number) -> bool:
    if a.kind != b.kind:
        return False
    if a.value == b.value:
        return True
    return abs(a.value - b.value) <= NUMBER_TOLERANCE * max(abs(a.value), abs(b.value))


def _stems(text: str) -> set[str]:
    text = _NUMBER.sub(" ", text.lower())
    return {w[:STEM_LEN] for w in _WORD.findall(text) if len(w) >= 3 and w not in _STOPWORDS}


def fact_matches(answer: str, fact: str) -> bool:
    """True if `answer` states `fact`: all of its numbers if it has any, else most of its words.

    A fact written as "A OR B" is stated if either alternative is, for questions with more than
    one correct form of answer ("up 15%" or "up from $416,161 million").
    """
    if ALTERNATIVE in fact:
        return any(fact_matches(answer, alt) for alt in fact.split(ALTERNATIVE))
    fact_numbers = numbers_in(fact, skip_years=True)
    if fact_numbers:
        answer_numbers = numbers_in(answer)
        return all(any(_same(n, a) for a in answer_numbers) for n in fact_numbers)
    fact_words = _stems(fact)
    if not fact_words:
        return True
    return len(fact_words & _stems(answer)) / len(fact_words) >= WORD_SHARE


def fact_recall(answer: str, facts: Sequence[str]) -> float:
    """Share of the expected facts the answer states. 1.0 when there are no facts."""
    if not facts:
        return 1.0
    return sum(fact_matches(answer, f) for f in facts) / len(facts)


# --- Summaries ----------------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile (0-100), linearly interpolated between the closest ranks."""
    if not values:
        raise ValueError("percentile of no values")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of no values")
    return sum(values) / len(values)


@dataclass(frozen=True)
class Threshold:
    """Answer "not found" when the top rerank score is below `value`."""

    value: float
    answerable_kept: int  # answerable questions at or above the threshold
    traps_rejected: int  # traps below it
    accuracy: float


def best_threshold(answerable: Sequence[float], traps: Sequence[float]) -> Threshold:
    """The cutoff that best separates answerable questions (keep) from traps (reject).

    Candidates are midpoints between adjacent observed scores. Ties on accuracy go to the
    lower cutoff, which rejects fewer answerable questions.
    """
    if not answerable or not traps:
        raise ValueError("need scores for both answerable and trap questions")
    scores = sorted({*answerable, *traps})
    candidates = [scores[0] - 1.0]
    candidates += [(a + b) / 2 for a, b in itertools.pairwise(scores)]
    candidates.append(scores[-1] + 1.0)
    best: Threshold | None = None
    total = len(answerable) + len(traps)
    for t in candidates:
        kept = sum(s >= t for s in answerable)
        rejected = sum(s < t for s in traps)
        result = Threshold(t, kept, rejected, (kept + rejected) / total)
        if best is None or result.accuracy > best.accuracy:
            best = result
    assert best is not None
    return best
