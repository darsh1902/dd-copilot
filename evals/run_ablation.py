"""Ablation study: long-context baseline vs dense vs hybrid vs hybrid + rerank.

Reads the golden sets built by evals/build_golden.py and writes evals/results.md (tables) and
evals/ablation_details.jsonl (one record per question and system, for digging into misses).

Cost is kept low on purpose:

- Retrieval metrics (Recall@k, MRR, nDCG@k) for all three retrieval modes, on every answerable
  question. No LLM calls, only one query embedding per question and mode.
- Answer generation only in the configured default mode (`RETRIEVAL_MODE`), on every question.
- The long-context baseline only on a small subset (LC_SUBSET), since each call sends a whole
  filing. Questions about the same filing run back to back and the filing is sent as a cacheable
  prefix, so every question after the first reads it from the prompt cache; the report checks
  that it did.
- Answers are scored with rules against the expected facts (core.evaluation). Risk and
  cross-company answers are also graded by an LLM judge (core.judge), reported side by side.

Every question goes through the same filter inference and per-company scoping the app uses
(`core.filters`). Needs Qdrant running, the corpus ingested, and OPENAI_API_KEY set.

    python evals/run_ablation.py                  # everything above
    python evals/run_ablation.py --skip-answers   # retrieval only: embeddings, no LLM calls
    python evals/run_ablation.py --reuse-long-context evals/history/ablation_details_v2_labels.jsonl
                                                  # baseline answers read from that file (judged
                                                  # again), not re-run
    python evals/run_ablation.py --reuse-retrieval evals/history/ablation_details_v1_labels.jsonl
                                                  # answers only; retrieval read from that file

Sections in evals/history/*.md (results of earlier runs) are appended to the report, newest
(highest file name) first.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

# Quiet the Hugging Face progress bars and advisory warnings when the reranker loads.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from core.config import Settings, get_settings
from core.container import Container, build_container
from core.domain import Filing, Filters
from core.errors import CopilotError, DocumentTooLargeError
from core.evaluation import (
    Threshold,
    best_threshold,
    fact_recall,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from core.filters import infer_filters, search_companies
from core.ingest import load_filing
from core.judge import JUDGED_CATEGORIES
from core.log_config import configure_logging
from core.retrieval import RETRIEVAL_MODES, RetrievalMode
from core.tracing import Usage, format_usage, start_trace

MODES: tuple[RetrievalMode, ...] = RETRIEVAL_MODES
CACHE_HIT_SHARE = 0.9  # a repeat question "read the filing from the cache" above this share
CUTOFFS = (0.1, 0.25, 0.5, 0.75, 0.9)  # candidate not-found cutoffs on the top rerank score
# Ten single-filing questions for the long-context baseline: numeric, risk and two traps, across
# all three companies. Cross-company questions are left out: they would need several filings
# in one prompt, which the baseline (one filing per call) does not support.
LC_SUBSET = (
    "AAPL-01",
    "AAPL-07",
    "AAPL-08",
    "MSFT-02",
    "MSFT-06",
    "MSFT-07",
    "NKE-02",
    "NKE-07",
    "TRAP-01",
    "TRAP-07",
)

T = TypeVar("T")


@dataclass(frozen=True)
class Scope:
    """What retrieval searched for one question: its filters, and the companies searched one
    at a time (empty for one global search)."""

    filters: Filters | None
    companies: list[str]


@dataclass
class Run:
    """One system's output for one question."""

    system: str
    qid: str
    latency_ms: float
    usage: Usage
    data: dict[str, Any] = field(default_factory=dict)


def add_usage(usages: Iterable[Usage]) -> Usage:
    total = Usage()
    for u in usages:
        for f in fields(Usage):
            setattr(total, f.name, getattr(total, f.name) + getattr(u, f.name))
    return total


def timed(fn: Callable[[], T]) -> tuple[T, float]:
    start = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - start) * 1000


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --- Running ------------------------------------------------------------------------------------


def infer_scopes(c: Container, questions: Sequence[dict[str, Any]]) -> dict[str, Scope]:
    """Filters and per-company search for each question, by the rules the answer pipeline uses."""
    catalog = c.keyword_index.catalog()
    scopes = {}
    for q in questions:
        filters = infer_filters(q["question"], catalog)
        scopes[q["id"]] = Scope(filters, search_companies(q["question"], filters, catalog))
    return scopes


def retrieval_run(
    c: Container,
    system: str,
    q: dict[str, Any],
    scope: Scope,
    mode: RetrievalMode,
    k: int,
) -> Run:
    with start_trace("eval_retrieve") as trace:
        result, ms = timed(
            partial(
                c.retriever.retrieve,
                q["question"],
                scope.filters,
                mode=mode,
                top_n=k,
                companies=scope.companies,
            )
        )
        usage = replace(trace.usage)  # a copy: this question's usage only
    data = {
        "ranked": [h.chunk.chunk_id for h in result.chunks],
        "tickers": [h.chunk.ticker for h in result.chunks],
        "scores": [round(h.score, 6) for h in result.chunks],
        "companies": result.companies,
    }
    return Run(system, q["id"], ms, usage, data)


def run_retrieval(
    c: Container, questions: Sequence[dict[str, Any]], k: int
) -> tuple[list[Run], dict[str, Scope]]:
    """Every mode on every question, scoped as the app scopes it. Questions searched per company
    are also run as one global search (system "<mode>:global"), to measure what the split does."""
    scopes = infer_scopes(c, questions)
    # Warm up: the reranker model loads on its first call, which should not count as latency.
    c.retriever.retrieve("warm-up query", None, mode="hybrid_rerank")
    runs = []
    for mode in MODES:
        for q in questions:
            runs.append(retrieval_run(c, mode, q, scopes[q["id"]], mode, k))
        for q in questions:
            scope = scopes[q["id"]]
            if scope.companies:
                runs.append(
                    retrieval_run(c, f"{mode}:global", q, Scope(scope.filters, []), mode, k)
                )
        sys.stderr.write(f"retrieval: {mode} done\n")
    return runs, scopes


def reused_usage(row: dict[str, Any]) -> Usage:
    cost = row.get("cost_usd")
    return Usage(cost_usd=cost or 0.0, unpriced=0 if cost is not None else 1)


def load_retrieval(
    c: Container, questions: Sequence[dict[str, Any]], path: Path
) -> tuple[list[Run], dict[str, Scope]]:
    """Retrieval runs saved in an earlier details file, instead of running retrieval again.

    Their latency and cost are the earlier run's; they are marked `reused` and left out of this
    run's total cost. Every mode the file has is loaded. Scopes are inferred again (rules only,
    no cost) for the report.
    """
    wanted = {q["id"] for q in questions}
    runs = []
    systems = {*MODES, *(f"{m}:global" for m in MODES)}
    for row in load_jsonl(path):
        if row["system"] in systems and row["id"] in wanted:
            data = {
                "ranked": row["ranked"],
                "scores": row["scores"],
                "companies": row.get("companies", []),
                "reused": True,
            }
            runs.append(Run(row["system"], row["id"], row["latency_ms"], reused_usage(row), data))
    found = {(r.system, r.qid) for r in runs}
    modes = {r.system for r in runs if r.system in MODES}
    missing = [(m, q) for m in sorted(modes) for q in sorted(wanted) if (m, q) not in found]
    if missing or not runs:
        raise CopilotError(f"{path} has no retrieval run for {missing[:3] or 'any mode'}...")
    return runs, infer_scopes(c, questions)


def answer_record(answer: Any, status: str, checks: Sequence[Any]) -> dict[str, Any]:
    return {
        "found": answer.found,
        "answer": answer.answer,
        "status": status,
        "citations": len(checks),
        "citations_verified": sum(ch.verified for ch in checks),
        "outcomes": [ch.outcome for ch in checks],
    }


def answer_system(mode: str) -> str:
    return f"{mode}_answer"


def run_answers(c: Container, questions: Sequence[dict[str, Any]]) -> list[Run]:
    """Every question through the answer pipeline, in the configured retrieval mode."""
    system = answer_system(c.retriever.config.mode)
    runs = []
    for i, q in enumerate(questions, 1):
        result, ms = timed(partial(c.answer_pipeline.run, q["question"]))
        data = answer_record(result.answer, result.status, result.checks)
        data["filters"] = result.filters.model_dump() if result.filters else None
        data["companies"] = result.companies
        runs.append(Run(system, q["id"], ms, result.usage, data))
        sys.stderr.write(f"answers: {i}/{len(questions)} {q['id']} {result.status}\n")
    return runs


def run_long_context(
    c: Container, questions: Sequence[dict[str, Any]], corpus: Path, year: int
) -> list[Run]:
    filings: dict[str, Filing] = {}
    runs = []
    for q in sorted(questions, key=lambda q: (q["tickers"][0], q["id"])):  # same filing together
        ticker = q["tickers"][0]
        if ticker not in filings:
            filings[ticker] = load_filing(corpus / f"{ticker}_{year}_10K.pdf")
        try:
            result, ms = timed(partial(c.long_context_pipeline.run, q["question"], filings[ticker]))
        except DocumentTooLargeError as exc:
            sys.stderr.write(f"long-context: {q['id']} skipped: {exc}\n")
            runs.append(Run("long_context", q["id"], 0.0, Usage(), {"skipped": str(exc)}))
            continue
        data = answer_record(result.answer, result.status, result.checks)
        data["ticker"] = ticker
        data["context_tokens"] = result.context_tokens
        data["cached_tokens"] = result.usage.cached_tokens
        runs.append(Run("long_context", q["id"], ms, result.usage, data))
        sys.stderr.write(
            f"long-context: {q['id']} {result.status} "
            f"({result.usage.cached_tokens:,} of {result.usage.input_tokens:,} tokens cached)\n"
        )
    return runs


def load_long_context(path: Path, qids: Sequence[str]) -> list[Run]:
    """The baseline's runs from an earlier details file, instead of calling the model again.
    Marked `reused`: their latency, cost and cache figures are that run's."""
    runs = []
    for row in load_jsonl(path):
        if row["system"] == "long_context" and row["id"] in qids:
            keys = ("found", "answer", "status", "citations", "citations_verified", "outcomes")
            data: dict[str, Any] = {key: row[key] for key in keys}
            data.update(context_tokens=row["context_tokens"], reused=True)
            runs.append(Run("long_context", row["id"], row["latency_ms"], reused_usage(row), data))
    missing = sorted(set(qids) - {r.qid for r in runs})
    if missing:
        raise CopilotError(f"{path} has no long-context run for {missing}")
    return runs


def cache_reuse(lc_runs: Sequence[Run]) -> tuple[int, int]:
    """(repeat questions, how many read their filing from the cache), in run order. A repeat
    question is any after the first about the same filing."""
    seen: set[str] = set()
    repeats = hits = 0
    for r in lc_runs:
        if "skipped" in r.data:
            continue
        if r.data["ticker"] in seen:
            repeats += 1
            hits += r.data["cached_tokens"] >= CACHE_HIT_SHARE * r.data["context_tokens"]
        seen.add(r.data["ticker"])
    return repeats, hits


def run_judge(c: Container, runs: Sequence[Run], answers: dict[str, dict[str, Any]]) -> Usage:
    """LLM-judge grades for risk and cross-company answers, stored in each run's `judge`.
    Returns the judge's usage (its cost is this run's, even for reused answers)."""
    usages = []
    for r in runs:
        exp = answers[r.qid]
        if "skipped" in r.data or exp["category"] not in JUDGED_CATEGORIES:
            continue
        if not exp["expected_found"]:
            continue
        with start_trace("eval_judge") as trace:
            judgement = c.judge.judge(
                question=exp["question"],
                reference=exp["expected_answer"],
                facts=exp["expected_facts"],
                answer=r.data["answer"],
                found=r.data["found"],
            )
            usages.append(replace(trace.usage))
        r.data["judge"] = judgement.model_dump()
        sys.stderr.write(f"judge: {r.system} {r.qid} {judgement.verdict}\n")
    return add_usage(usages)


# --- Scoring ------------------------------------------------------------------------------------


def score_retrieval(runs: Sequence[Run], golden: dict[str, dict[str, Any]], k: int) -> None:
    for r in runs:
        g = golden.get(r.qid)
        if g is None:  # traps: nothing relevant to find
            continue
        relevant = {x["chunk_id"] for x in g["relevant"]}
        ranked = r.data["ranked"]
        r.data.update(
            recall=recall_at_k(ranked, relevant, k),
            rr=reciprocal_rank(ranked, relevant, k),
            ndcg=ndcg_at_k(ranked, relevant, k),
        )
        if g["category"] == "cross_company":
            # Companies with at least one relevant chunk in the top k, of those the label needs.
            ticker_of = {x["chunk_id"]: x["ticker"] for x in g["relevant"]}
            covered = {ticker_of[cid] for cid in ranked[:k] if cid in ticker_of}
            r.data["companies_covered"] = [len(covered), len(set(ticker_of.values()))]


def score_answers(runs: Sequence[Run], answers: dict[str, dict[str, Any]]) -> None:
    for r in runs:
        if "skipped" in r.data:
            continue
        exp = answers[r.qid]
        if exp["expected_found"]:
            recall = (
                fact_recall(r.data["answer"], exp["expected_facts"]) if r.data["found"] else 0.0
            )
            r.data.update(fact_recall=recall, correct=r.data["found"] and recall == 1.0)
        else:
            r.data.update(correct=not r.data["found"])


# --- Reporting ----------------------------------------------------------------------------------


def money(x: float | None) -> str:
    if x is None:
        return "unknown"
    return f"${x:.6f}" if x < 0.01 else f"${x:.4f}"


def cutoff_row(cut: float, pos: Sequence[float], neg: Sequence[float]) -> str:
    kept, rejected = sum(x >= cut for x in pos), sum(x < cut for x in neg)
    accuracy = (kept + rejected) / (len(pos) + len(neg))
    return f"| {cut:.2f} | {kept}/{len(pos)} | {rejected}/{len(neg)} | {accuracy:.0%} |"


def threshold_verdict(t: Threshold, n_pos: int, n_neg: int) -> str:
    if t.traps_rejected == 0:
        return (
            f"**No cutoff helps on this set.** Traps score as high as answerable questions, so "
            f"the best rule is to apply no threshold (answer all {n_pos} answerable questions, "
            f"reject 0/{n_neg} traps: {t.accuracy:.0%}). Any cutoff that rejects a trap rejects "
            "more answerable questions with it; not-found has to stay the model's decision."
        )
    return (
        f"Best single cutoff on this set: **{t.value:.3f}**. It keeps {t.answerable_kept}/{n_pos} "
        f"answerable questions and rejects {t.traps_rejected}/{n_neg} traps "
        f"(accuracy {t.accuracy:.0%}). With {n_neg} traps this is a starting point, not a tuned "
        "value."
    )


def per_query_cost(runs: Sequence[Run]) -> str:
    total = add_usage(r.usage for r in runs)
    return "unknown" if total.cost is None or not runs else money(total.cost / len(runs))


def latencies(runs: Sequence[Run]) -> tuple[str, str]:
    ms = [r.latency_ms for r in runs if "skipped" not in r.data]
    if not ms:
        return "n/a", "n/a"
    return f"{percentile(ms, 50):,.0f} ms", f"{percentile(ms, 95):,.0f} ms"


def modes_in(runs: Sequence[Run]) -> list[RetrievalMode]:
    return [m for m in MODES if any(r.system == m for r in runs)]


def mean_recall(runs: Sequence[Run], mode: str) -> float:
    return mean([r.data["recall"] for r in runs if r.system == mode and "recall" in r.data])


def best_modes(runs: Sequence[Run]) -> list[RetrievalMode]:
    """The modes with the highest mean Recall@k (several if tied)."""
    recalls = {m: round(mean_recall(runs, m), 9) for m in modes_in(runs)}
    top = max(recalls.values())
    return [m for m, v in recalls.items() if v == top]


def retrieval_table(runs: Sequence[Run], k: int) -> list[str]:
    lines = [
        f"| Mode | Recall@{k} | MRR@{k} | nDCG@{k} | No relevant chunk in top {k} "
        "| p50 latency | p95 latency | Cost/query |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode in modes_in(runs):
        rs = [r for r in runs if r.system == mode and "recall" in r.data]
        p50, p95 = latencies([r for r in runs if r.system == mode])
        misses = sum(r.data["recall"] == 0 for r in rs)
        lines.append(
            f"| {mode} | {mean([r.data['recall'] for r in rs]):.3f} | "
            f"{mean([r.data['rr'] for r in rs]):.3f} | {mean([r.data['ndcg'] for r in rs]):.3f} | "
            f"{misses}/{len(rs)} | {p50} | {p95} | "
            f"{per_query_cost([r for r in runs if r.system == mode])} |"
        )
    return lines


def recall_by_category(runs: Sequence[Run], golden: dict[str, dict[str, Any]], k: int) -> list[str]:
    cats = sorted({g["category"] for g in golden.values()})
    modes = modes_in(runs)
    lines = [
        f"| Category (n) | {' | '.join(modes)} |",
        "|---|" + "---|" * len(modes),
    ]
    for cat in cats:
        ids = {qid for qid, g in golden.items() if g["category"] == cat}
        cells = []
        for mode in modes:
            vals = [r.data["recall"] for r in runs if r.system == mode and r.qid in ids]
            cells.append(f"{mean(vals):.3f}")
        lines.append(f"| {cat} ({len(ids)}) | {' | '.join(cells)} |")
    return lines


def cross_company_table(runs: Sequence[Run], k: int) -> list[str]:
    """Global search vs per-company search on the cross-company questions, per mode."""
    rows = []
    for mode in modes_in(runs):
        split = [r for r in runs if r.system == mode and "companies_covered" in r.data]
        whole = [r for r in runs if r.system == f"{mode}:global" and "companies_covered" in r.data]
        if not split or not whole:
            continue
        cells = []
        for rs in (whole, split):
            covered = sum(r.data["companies_covered"][0] for r in rs)
            needed = sum(r.data["companies_covered"][1] for r in rs)
            cells.append(f"{mean([r.data['recall'] for r in rs]):.3f} | {covered}/{needed}")
        rows.append(f"| {mode} | {' | '.join(cells)} |")
    if not rows:
        return []
    return [
        f"Cross-company questions, one global search vs one search per company. **Companies "
        f"covered** counts, over these questions, the companies the label needs that have at "
        f"least one relevant chunk in the top {k}: the answer needs every one. Recall@{k} alone "
        "undercounts the split, because one company can have several relevant chunks (the same "
        "passage in overlapping chunks) and the split caps each company's share.",
        "",
        f"| Mode | Global: Recall@{k} | Global: companies covered | Per company: Recall@{k} | "
        "Per company: companies covered |",
        "|---|---|---|---|---|",
        *rows,
        "",
    ]


def answer_row(name: str, runs: Sequence[Run], answers: dict[str, dict[str, Any]]) -> str:
    done = [r for r in runs if "skipped" not in r.data]
    pos = [r for r in done if answers[r.qid]["expected_found"]]
    neg = [r for r in done if not answers[r.qid]["expected_found"]]
    cites = sum(r.data["citations"] for r in done)
    verified = sum(r.data["citations_verified"] for r in done)
    found = [r for r in done if r.data["found"]]
    fully = sum(r.data["status"] == "verified" for r in found)
    p50, p95 = latencies(done)

    def frac(a: int, b: int) -> str:
        return f"{a}/{b} ({a / b:.0%})" if b else "n/a"

    recall = f"{mean([r.data['fact_recall'] for r in pos]):.2f}" if pos else "n/a"
    return (
        f"| {name} | {len(done)} | {frac(sum(r.data['correct'] for r in done), len(done))} | "
        f"{frac(sum(r.data['correct'] for r in pos), len(pos))} | {recall} | "
        f"{frac(sum(r.data['correct'] for r in neg), len(neg))} | "
        f"{frac(sum(not r.data['found'] for r in pos), len(pos))} | "
        f"{frac(verified, cites)} | {frac(fully, len(found))} | "
        f"{per_query_cost(done)} | {p50} | {p95} |"
    )


def judged(runs: Sequence[Run]) -> list[Run]:
    return [r for r in runs if "judge" in r.data]


def judge_row(name: str, runs: Sequence[Run]) -> str:
    n = len(runs)
    rule_ok = sum(r.data["correct"] for r in runs)
    verdicts = [r.data["judge"]["verdict"] for r in runs]
    judge_recalls = [r.data["judge"]["fact_recall"] for r in runs]
    known = [x for x in judge_recalls if x is not None]
    agree = sum(r.data["correct"] == (v == "correct") for r, v in zip(runs, verdicts, strict=True))
    return (
        f"| {name} | {n} | {rule_ok}/{n} | {verdicts.count('correct')}/{n} | "
        f"{verdicts.count('partial')}/{n} | {verdicts.count('incorrect')}/{n} | "
        f"{mean([r.data['fact_recall'] for r in runs]):.2f} | "
        f"{f'{mean(known):.2f}' if known else 'n/a'} | {agree}/{n} |"
    )


def judge_section(
    systems: Sequence[tuple[str, Sequence[Run]]], settings: Settings, answers: dict[str, Any]
) -> list[str]:
    rows = [(name, judged(runs)) for name, runs in systems]
    rows = [(name, runs) for name, runs in rows if runs]
    if not rows:
        return []
    out = [
        "## LLM judge: risk and cross-company questions",
        "",
        "The rules above check numbers well but miss paraphrases, which matter most for risk "
        "answers (facts without numbers) and cross-company answers (several facts across "
        f"companies). For those questions, `{settings.model_name}` (reasoning effort "
        f"`{settings.reasoning_effort_analysis}`) also grades each answer against the label's "
        "reference answer and expected facts, with a short rubric (`prompts/judge_v1.md`): "
        "**correct** states every fact and contradicts nothing in the reference, **partial** "
        'states some, **incorrect** states none (an answer of "not found" is graded incorrect '
        "without a call). **Agree** counts questions where the rules and the judge give the same "
        "correct/not-correct call. The judge is the same model that wrote the answers and may be "
        "lenient; neither score is ground truth, so read the answers where they disagree.",
        "",
        "| System | n | Rules: correct | Judge: correct | Judge: partial | Judge: incorrect | "
        "Rules: fact recall | Judge: fact recall | Agree |",
        "|---|---|---|---|---|---|---|---|---|",
        *(judge_row(name, runs) for name, runs in rows),
        "",
        "| Question | Category | System | Rules: fact recall | Rules | Judge | Judge: facts "
        "| Judge's reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, runs in rows:
        for r in sorted(runs, key=lambda r: (answers[r.qid]["category"], r.qid)):
            j = r.data["judge"]
            facts = (
                f"{sum(j['facts_stated'])}/{len(j['facts_stated'])}"
                if j["fact_recall"] is not None
                else "n/a"
            )
            reason = j["reason"].replace("|", "\\|").replace("\n", " ")
            out.append(
                f"| {r.qid} | {answers[r.qid]['category']} | {name} | "
                f"{r.data['fact_recall']:.2f} | {'correct' if r.data['correct'] else 'wrong'} | "
                f"{j['verdict']} | {facts} | {reason} |"
            )
    out.append("")
    return out


def score_summary(values: Sequence[float]) -> str:
    return (
        f"{len(values)} | {min(values):.3f} | {percentile(values, 25):.3f} | "
        f"{percentile(values, 50):.3f} | {percentile(values, 75):.3f} | {max(values):.3f}"
    )


def cost_caveat(settings: Settings) -> str:
    if settings.cached_input_cost_per_mtok is not None:
        return ""
    return (
        "**Cost/query is an upper bound:** cached input tokens are priced at the full input price "
        "(`CACHED_INPUT_COST_PER_MTOK` is not set), which overstates the long-context baseline "
        "most."
    )


def write_report(
    path: Path,
    *,
    k: int,
    settings: Settings,
    retrieval_golden: dict[str, dict[str, Any]],
    answers: dict[str, dict[str, Any]],
    ret_runs: Sequence[Run],
    ans_runs: Sequence[Run],
    lc_runs: Sequence[Run],
    scopes: dict[str, Scope],
    total: Usage,
    reused_from: Path | None = None,
    lc_reused_from: Path | None = None,
    history: Sequence[str] = (),
) -> None:
    label_version = {a.get("label_version", "v1") for a in answers.values()}
    n_traps = sum(not a["expected_found"] for a in answers.values())
    answer_mode = settings.retrieval_mode
    answer_version = settings.prompt_versions.get("answer", settings.prompt_version)
    winners = best_modes(ret_runs)
    out = [
        "# Ablation results",
        "",
        f"Run on {date.today().isoformat()} by `evals/run_ablation.py`. Generated file: re-run the "
        "script rather than editing it.",
        "",
        "## Setup",
        "",
        f"- Corpus: FY2026 10-Ks for AAPL, MSFT, NKE. Golden sets: {len(retrieval_golden)} "
        f'answerable questions, {n_traps} "not found" traps (`evals/answer_golden.jsonl`).',
        f"- LLM `{settings.model_name}` "
        f"(reasoning effort `{settings.reasoning_effort_extraction}`), "
        f"embeddings `{settings.embedding_model}`, reranker `{settings.reranker_model}` on "
        f"{settings.reranker_device}. Prompt `answer_{answer_version}`.",
        f"- Retrieval: top {k} chunks; dense top-{settings.dense_k} + BM25 top-{settings.bm25_k}, "
        f"RRF k={settings.rrf_k}; {settings.rerank_candidates} fused candidates reranked (the "
        "cross-encoder reads the first 512 tokens of each question-chunk pair).",
        "- Filters: ticker and year inferred from each question by the app's rules, as in "
        'production. A question about several companies (two or more named, or "compare", '
        '"the three companies", ...) is searched once per company and the results merged by '
        f"rank: ceil({k} / companies) chunks and ceil({settings.rerank_candidates} / companies) "
        "rerank candidates per company.",
        "- One run per system. With 31 questions, a difference of one question is about 3 "
        "points of recall or accuracy, so small gaps are noise.",
        "",
        "## Retrieval (no LLM calls)",
        "",
        "Relevant chunks are those containing the label's verbatim evidence quote. Latency is the "
        "whole retrieval call (query embedding, searches, fusion, CPU reranking) after a warm-up. "
        "Cost is query embeddings only.",
        *(
            [
                "",
                f"Not re-run: these retrieval results are read from `{reused_from}`. Retrieval "
                "does not depend on the expected facts, and the relevant chunks are unchanged.",
            ]
            if reused_from
            else []
        ),
        "",
        *retrieval_table(ret_runs, k),
        "",
        f"Highest Recall@{k}: {' and '.join(f'`{m}`' for m in winners)} "
        f"({mean_recall(ret_runs, winners[0]):.3f}). The app's default mode "
        f"(`RETRIEVAL_MODE`) for this run: `{answer_mode}`.",
        "",
        f"Recall@{k} by question category:",
        "",
        *recall_by_category(ret_runs, retrieval_golden, k),
        "",
        *cross_company_table(ret_runs, k),
    ]
    if ans_runs or lc_runs:
        lc_ids = {r.qid for r in lc_runs}
        out += [
            f"## Answers ({', '.join(sorted(label_version))} labels)",
            "",
            f"Generated in the default retrieval mode, `{answer_mode}`. "
            "Scored with rules against each label's expected facts (`core.evaluation`). An "
            "answerable question is **correct** only if the answer says it was "
            "found and states every expected fact (all its numbers, or most of its words for a "
            'fact without numbers). A trap is correct if the answer is "not found". The rules '
            "can miss correct paraphrases, so read accuracy as a lower bound (the LLM judge below "
            "re-grades risk and cross-company answers). **Citations "
            "verified** counts every citation that `core.verify` matched to its source "
            "(chunk for RAG, page for long-context); **fully verified** is the share of found "
            "answers whose citations all verified.",
            *([] if not cost_caveat(settings) else ["", cost_caveat(settings)]),
            "",
            "| System | n | Accuracy | Answerable correct | Mean fact recall | Traps rejected | "
            'False "not found" | Citations verified | Fully verified answers | Cost/query | '
            "p50 latency | p95 latency |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        if ans_runs:
            out.append(answer_row(f"{answer_mode} (all questions)", ans_runs, answers))
        if lc_runs:
            same = [r for r in ans_runs if r.qid in lc_ids]
            if same:
                out.append(answer_row(f"{answer_mode} (long-context subset)", same, answers))
            out.append(answer_row("long-context baseline (subset)", lc_runs, answers))
            tokens = [r.data["context_tokens"] for r in lc_runs if "context_tokens" in r.data]
            out += [
                "",
                f"Long-context subset: {', '.join(sorted(lc_ids))}. Each call sends one whole "
                f"filing ({min(tokens):,} to {max(tokens):,} tokens of context).",
            ]
            if lc_reused_from:
                out.append(
                    f"Not re-run: the baseline's answers are read from `{lc_reused_from}`, with "
                    "that run's latency and cost; they are scored and judged again here."
                )
            else:
                repeats, hits = cache_reuse(lc_runs)
                cached = sum(r.data.get("cached_tokens", 0) for r in lc_runs)
                out.append(
                    f"Prompt cache: {hits}/{repeats} questions asked about a filing already sent "
                    f"in this run read it from the cache (at least {CACHE_HIT_SHARE:.0%} of the "
                    f"context cached); {cached:,} input tokens were cached across the subset."
                )
        wrong = [r for r in [*ans_runs, *lc_runs] if "correct" in r.data and not r.data["correct"]]
        if wrong:
            out += ["", "Incorrect answers (by the rules):", ""]
            for r in wrong:
                exp = answers[r.qid]
                if exp["expected_found"]:
                    why = (
                        "said not found"
                        if not r.data["found"]
                        else f"fact recall {r.data['fact_recall']:.2f}"
                    )
                else:
                    why = "answered a trap"
                if "judge" in r.data:
                    why += f"; judge: {r.data['judge']['verdict']}"
                answer = r.data["answer"].replace("|", "\\|").replace("\n", " ")
                out.append(f"- `{r.system}` **{r.qid}** ({why}): {answer}")
        out.append("")
        out += judge_section(
            [(answer_mode, ans_runs), ("long-context baseline", lc_runs)], settings, answers
        )

    score_mode = answer_mode if "rerank" in answer_mode else "hybrid_rerank"
    rerank = {
        r.qid: r.data["scores"][0] for r in ret_runs if r.system == score_mode and r.data["scores"]
    }
    pos = [s for qid, s in rerank.items() if answers[qid]["expected_found"]]
    neg = [s for qid, s in rerank.items() if not answers[qid]["expected_found"]]
    if pos and neg:
        t = best_threshold(pos, neg)
        out += [
            "## Rerank scores: answerable vs traps",
            "",
            f"Top-1 cross-encoder score per question (`{score_mode}`). A not-found threshold "
            "would skip the LLM call when the best chunk scores below it.",
            "",
            "| Group | n | min | p25 | median | p75 | max |",
            "|---|---|---|---|---|---|---|",
            f"| Answerable | {score_summary(pos)} |",
            f"| Traps | {score_summary(neg)} |",
            "",
            threshold_verdict(t, len(pos), len(neg)),
            "",
            "| Cutoff | Answerable kept | Traps rejected | Accuracy |",
            "|---|---|---|---|",
            *(cutoff_row(cut, pos, neg) for cut in CUTOFFS),
            "",
            "Per-trap top scores: "
            + ", ".join(
                f"{qid} {s:.3f}"
                for qid, s in sorted(rerank.items())
                if qid in {q for q, a in answers.items() if not a["expected_found"]}
            )
            + ".",
            "",
            "Lowest-scoring answerable questions: "
            + ", ".join(
                f"{qid} {s:.3f}"
                for qid, s in sorted(
                    ((q, s) for q, s in rerank.items() if answers[q]["expected_found"]),
                    key=lambda x: x[1],
                )[:5]
            )
            + ".",
            "",
        ]

    agree = sum(
        (sc.filters.ticker if sc.filters else None) == retrieval_golden[qid]["filters"]["ticker"]
        for qid, sc in scopes.items()
        if qid in retrieval_golden
    )
    cross = [qid for qid, a in answers.items() if a["category"] == "cross_company"]
    split_ok = sum(
        sorted(scopes[qid].companies) == sorted(answers[qid]["tickers"]) for qid in cross
    )
    split_other = sorted(
        qid for qid, sc in scopes.items() if sc.companies and qid not in set(cross)
    )
    out += [
        "## Filter inference",
        "",
        f"Inferred ticker matched the label's ticker on {agree}/{len(retrieval_golden)} "
        "answerable questions (cross-company questions should have none). "
        f"Cross-company questions searched once per company: {split_ok}/{len(cross)} searched "
        "exactly the companies the label names; other questions searched per company: "
        f"{', '.join(split_other) if split_other else 'none'}.",
        "",
        "## Cost",
        "",
        "Estimated from the prices configured in `.env`, using the token counts the API reports."
        + (
            " `CACHED_INPUT_COST_PER_MTOK` is not set, so cached input tokens are priced at the "
            "full input price: every cost figure in this report is an upper bound, most of all "
            "for the long-context baseline, whose filing is mostly read from the cache."
            if settings.cached_input_cost_per_mtok is None
            else " Cached input tokens are priced at `CACHED_INPUT_COST_PER_MTOK`."
        )
        + (
            " Calls made by this run only (answers, judge, query embeddings); reused results "
            "are not counted."
            if reused_from or lc_reused_from
            else ""
        ),
        "",
        "```",
        format_usage(total),
        "```",
        "",
    ]
    for section in history:
        out += [section.rstrip(), ""]
    path.write_text("\n".join(out), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--evals", type=Path, default=Path("evals"), help="golden sets folder")
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    parser.add_argument("--out", type=Path, default=Path("evals/results.md"))
    parser.add_argument("--details", type=Path, default=Path("evals/ablation_details.jsonl"))
    parser.add_argument("--k", type=int, default=None, help="chunks per query (default TOP_N)")
    parser.add_argument("--skip-answers", action="store_true", help="retrieval metrics only")
    parser.add_argument(
        "--reuse-retrieval",
        type=Path,
        help="read retrieval runs from this details file instead of running retrieval",
    )
    parser.add_argument(
        "--reuse-long-context",
        type=Path,
        help="read the long-context baseline's answers from this details file instead of "
        "calling the model (they are still scored and judged)",
    )
    parser.add_argument(
        "--skip-long-context", action="store_true", help="leave the baseline out entirely"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="log trace events")
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    # No result cache: every system must make its real calls, or cost and latency are wrong.
    settings = get_settings().model_copy(update={"result_cache_enabled": False})
    k = args.k or settings.top_n
    retrieval_golden = {g["id"]: g for g in load_jsonl(args.evals / "retrieval_golden.jsonl")}
    answers = {a["id"]: a for a in load_jsonl(args.evals / "answer_golden.jsonl")}
    questions = list(answers.values())
    c = build_container(settings)

    judge_usage = Usage()
    try:
        if args.reuse_retrieval:
            ret_runs, scopes = load_retrieval(c, questions, args.reuse_retrieval)
        else:
            ret_runs, scopes = run_retrieval(c, questions, k)
        score_retrieval(ret_runs, retrieval_golden, k)
        ans_runs: list[Run] = []
        lc_runs: list[Run] = []
        if not args.skip_answers:
            ans_runs = run_answers(c, questions)
            if args.reuse_long_context:
                lc_runs = load_long_context(args.reuse_long_context, LC_SUBSET)
            elif not args.skip_long_context:
                lc_runs = run_long_context(
                    c, [answers[q] for q in LC_SUBSET], args.corpus, settings_year(answers)
                )
            score_answers([*ans_runs, *lc_runs], answers)
            judge_usage = run_judge(c, [*ans_runs, *lc_runs], answers)
    except CopilotError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    all_runs = [*ret_runs, *ans_runs, *lc_runs]
    total = add_usage([*(r.usage for r in all_runs if not r.data.get("reused")), judge_usage])
    with args.details.open("w", encoding="utf-8") as f:
        for r in all_runs:
            row = {"system": r.system, "id": r.qid, "latency_ms": round(r.latency_ms, 1)}
            row["cost_usd"] = r.usage.cost
            f.write(json.dumps({**row, **r.data}) + "\n")
    write_report(
        args.out,
        k=k,
        settings=settings,
        retrieval_golden=retrieval_golden,
        answers=answers,
        ret_runs=ret_runs,
        ans_runs=ans_runs,
        lc_runs=lc_runs,
        scopes=scopes,
        total=total,
        reused_from=args.reuse_retrieval,
        lc_reused_from=args.reuse_long_context,
        history=[
            p.read_text(encoding="utf-8")
            for p in sorted((args.evals / "history").glob("*.md"), reverse=True)  # newest first
        ],
    )
    sys.stdout.write(f"Wrote {args.out} and {args.details}\nTotal: {format_usage(total)}\n")
    return 0


def settings_year(answers: dict[str, dict[str, Any]]) -> int:
    """The fiscal year of the golden set (all labels share one)."""
    [year] = {a["fiscal_year"] for a in answers.values()}
    return int(year)


if __name__ == "__main__":
    sys.exit(main())
