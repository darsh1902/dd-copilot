"""Evaluation metrics: ranking metrics, rule-based fact checks, percentiles, threshold search."""

import math

import pytest

from core.evaluation import (
    best_threshold,
    fact_matches,
    fact_recall,
    ndcg_at_k,
    numbers_in,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

RANKED = ["a", "b", "c", "d"]


def test_recall_at_k() -> None:
    assert recall_at_k(RANKED, {"b", "z"}, 4) == 0.5
    assert recall_at_k(RANKED, {"d"}, 3) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), 4)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(RANKED, {"c", "d"}, 4) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"d"}, 3) == 0.0


def test_ndcg() -> None:
    assert ndcg_at_k(RANKED, {"a"}, 4) == 1.0
    assert ndcg_at_k(RANKED, {"b"}, 4) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"z"}, 4) == 0.0


def test_numbers_scale_units_and_words() -> None:
    [n] = numbers_in("$478,834 million")
    assert (n.value, n.kind) == (478_834e6, "num")
    assert [x.kind for x in numbers_in("up 15% and 20 basis points")] == ["pct", "bps"]
    assert [x.value for x in numbers_in("its three largest customers")] == [3.0]
    assert numbers_in("in fiscal 2025", skip_years=True) == []


def test_fact_matches_numbers_across_scales() -> None:
    assert fact_matches("Total net sales were $478.8 billion.", "net sales $478,834 million")
    assert not fact_matches("Total net sales were $416.2 billion.", "net sales $478,834 million")


def test_fact_matches_requires_same_kind() -> None:
    assert not fact_matches("Margin rose 20%.", "+20 basis points")
    assert fact_matches("Margin rose 20 basis points.", "+20 basis points")


def test_fact_matches_words_with_stems() -> None:
    assert fact_matches("This reduces the company's direct control.", "reduced direct control")
    assert not fact_matches("Suppliers are in Asia.", "reduced direct control over production")


def test_fact_recall() -> None:
    answer = "iPhone net sales were $254,098 million, up 21%, driven by Pro models."
    assert fact_recall(answer, ["$254,098 million", "up 21%", "driven by Pro models"]) == 1.0
    assert fact_recall(answer, ["$254,098 million", "up 30%"]) == 0.5
    assert fact_recall("anything", []) == 1.0


def test_percentile() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    with pytest.raises(ValueError):
        percentile([], 50)


def test_best_threshold_separates_scores() -> None:
    t = best_threshold([0.9, 0.8, 0.7], [0.1, 0.2])
    assert 0.2 < t.value < 0.7
    assert (t.answerable_kept, t.traps_rejected, t.accuracy) == (3, 2, 1.0)


def test_best_threshold_with_overlap_prefers_lower_cutoff() -> None:
    t = best_threshold([0.9, 0.3], [0.5])
    assert t.accuracy == pytest.approx(2 / 3)
    assert t.value < 0.3  # keeps both answerable questions, misses the trap


def test_unit_suffixes() -> None:
    assert [n.value for n in numbers_in("$478,834M and $46.4B")] == [478_834e6, 46.4e9]
    assert fact_matches("Nike had $46.4B of revenue.", "Nike $46.4 billion")


def test_fact_alternatives() -> None:
    fact = "up 15% OR up from $416,161 million"
    assert fact_matches("Sales rose 15%.", fact)
    assert fact_matches("Sales rose from $416,161 million.", fact)
    assert not fact_matches("Sales rose 12%.", fact)
