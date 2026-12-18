"""Ablation study: long-context baseline vs dense vs hybrid vs hybrid + rerank.

Reads the golden sets built by evals/build_golden.py and writes evals/results.md (tables) and
evals/ablation_details.jsonl (one record per question and system, for digging into misses).

Cost is kept low on purpose:

- Retrieval metrics (Recall@k, MRR, nDCG@k) for all three retrieval modes, on every answerable
  question. No LLM calls, only one query embedding per question and mode.
- Answer generation only for hybrid_rerank (the production path), on every question.
- The long-context baseline only on a small subset (LC_SUBSET), since each call sends a whole
  filing. Questions about the same filing run back to back so prompt caching can help.
- Answers are scored with rules against the expected facts (core.evaluation), not an LLM judge.

Every question goes through the same filter inference the app uses (`core.filters`).
Needs Qdrant running, the corpus ingested, and OPENAI_API_KEY set.

    python evals/run_ablation.py                  # everything above
    python evals/run_ablation.py --skip-answers   # retrieval only: embeddings, no LLM calls
    python evals/run_ablation.py --reuse-retrieval evals/history/ablation_details_v1_labels.jsonl
                                                  # answers only; retrieval read from that file

Sections in evals/history/*.md (results of earlier label versions) are appended to the report.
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

from core.config import get_settings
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
from core.filters import infer_filters
from core.ingest import load_filing
from core.log_config import configure_logging
from core.retrieval import RetrievalMode
from core.tracing import Usage, format_usage, start_trace

MODES: tuple[RetrievalMode, ...] = ("dense", "hybrid", "hybrid_rerank")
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


def run_retrieval(
    c: Container, questions: Sequence[dict[str, Any]], k: int
) -> tuple[list[Run], dict[str, Filters | None]]:
    catalog = c.keyword_index.catalog()
    filters = {q["id"]: infer_filters(q["question"], catalog) for q in questions}
    # Warm up: the reranker model loads on its first call, which should not count as latency.
    c.retriever.retrieve("warm-up query", None, mode="hybrid_rerank")
    runs = []
    for mode in MODES:
        for q in questions:
            with start_trace("eval_retrieve") as trace:
                result, ms = timed(
                    partial(
                        c.retriever.retrieve, q["question"], filters[q["id"]], mode=mode, top_n=k
                    )
                )
                usage = replace(trace.usage)  # a copy: this question's usage only
            runs.append(
                Run(
                    mode,
                    q["id"],
                    ms,
                    usage,
                    {
                        "ranked": [h.chunk.chunk_id for h in result.chunks],
                        "scores": [round(h.score, 6) for h in result.chunks],
                    },
                )
            )
        sys.stderr.write(f"retrieval: {mode} done\n")
    return runs, filters


def load_retrieval(
    c: Container, questions: Sequence[dict[str, Any]], path: Path
) -> tuple[list[Run], dict[str, Filters | None]]:
    """Retrieval runs saved in an earlier details file, instead of running retrieval again.

    Their latency and cost are the earlier run's; they are marked `reused` and left out of this
    run's total cost. Filters are inferred again (rules only, no cost) for the report.
    """
    catalog = c.keyword_index.catalog()
    filters = {q["id"]: infer_filters(q["question"], catalog) for q in questions}
    wanted = {q["id"] for q in questions}
    runs = []
    for row in load_jsonl(path):
        if row["system"] in MODES and row["id"] in wanted:
            cost = row.get("cost_usd")
            usage = Usage(cost_usd=cost or 0.0, unpriced=0 if cost is not None else 1)
            data = {"ranked": row["ranked"], "scores": row["scores"], "reused": True}
            runs.append(Run(row["system"], row["id"], row["latency_ms"], usage, data))
    found = {(r.system, r.qid) for r in runs}
    missing = [(m, q) for m in MODES for q in sorted(wanted) if (m, q) not in found]
    if missing:
        raise CopilotError(f"{path} has no retrieval run for {missing[:3]}...")
    return runs, filters


def answer_record(answer: Any, status: str, checks: Sequence[Any]) -> dict[str, Any]:
    return {
        "found": answer.found,
        "answer": answer.answer,
        "status": status,
        "citations": len(checks),
        "citations_verified": sum(ch.verified for ch in checks),
        "outcomes": [ch.outcome for ch in checks],
    }


def run_answers(c: Container, questions: Sequence[dict[str, Any]]) -> list[Run]:
    runs = []
    for i, q in enumerate(questions, 1):
        result, ms = timed(partial(c.answer_pipeline.run, q["question"]))
        data = answer_record(result.answer, result.status, result.checks)
        data["filters"] = result.filters.model_dump() if result.filters else None
        runs.append(Run("hybrid_rerank_answer", q["id"], ms, result.usage, data))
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
        data["context_tokens"] = result.context_tokens
        data["cached_tokens"] = result.usage.cached_tokens
        runs.append(Run("long_context", q["id"], ms, result.usage, data))
        sys.stderr.write(f"long-context: {q['id']} {result.status}\n")
    return runs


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


def retrieval_table(runs: Sequence[Run], k: int) -> list[str]:
    lines = [
        f"| Mode | Recall@{k} | MRR@{k} | nDCG@{k} | No relevant chunk in top {k} "
        "| p50 latency | p95 latency | Cost/query |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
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
    lines = [
        f"| Category (n) | {' | '.join(MODES)} |",
        "|---|" + "---|" * len(MODES),
    ]
    for cat in cats:
        ids = {qid for qid, g in golden.items() if g["category"] == cat}
        cells = []
        for mode in MODES:
            vals = [r.data["recall"] for r in runs if r.system == mode and r.qid in ids]
            cells.append(f"{mean(vals):.3f}")
        lines.append(f"| {cat} ({len(ids)}) | {' | '.join(cells)} |")
    return lines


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


def score_summary(values: Sequence[float]) -> str:
    return (
        f"{len(values)} | {min(values):.3f} | {percentile(values, 25):.3f} | "
        f"{percentile(values, 50):.3f} | {percentile(values, 75):.3f} | {max(values):.3f}"
    )


def write_report(
    path: Path,
    *,
    k: int,
    settings: Any,
    retrieval_golden: dict[str, dict[str, Any]],
    answers: dict[str, dict[str, Any]],
    ret_runs: Sequence[Run],
    ans_runs: Sequence[Run],
    lc_runs: Sequence[Run],
    filters: dict[str, Filters | None],
    total: Usage,
    reused_from: Path | None = None,
    history: Sequence[str] = (),
) -> None:
    label_version = {a.get("label_version", "v1") for a in answers.values()}
    n_traps = sum(not a["expected_found"] for a in answers.values())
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
        f"{settings.reranker_device}. Prompt `answer_{settings.prompt_version}`.",
        f"- Retrieval: top {k} chunks; dense top-{settings.dense_k} + BM25 top-{settings.bm25_k}, "
        f"RRF k={settings.rrf_k}; {settings.rerank_candidates} fused candidates reranked.",
        "- Filters: ticker and year inferred from each question by the app's rules, as in "
        "production.",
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
        f"Recall@{k} by question category:",
        "",
        *recall_by_category(ret_runs, retrieval_golden, k),
        "",
    ]
    if ans_runs or lc_runs:
        lc_ids = {r.qid for r in lc_runs}
        out += [
            f"## Answers ({', '.join(sorted(label_version))} labels)",
            "",
            "Scored with rules against each label's expected facts (`core.evaluation`), not an "
            "LLM judge. An answerable question is **correct** only if the answer says it was "
            "found and states every expected fact (all its numbers, or most of its words for a "
            'fact without numbers). A trap is correct if the answer is "not found". The rules '
            "can miss correct paraphrases, so read accuracy as a lower bound. **Citations "
            "verified** counts every citation that `core.verify` matched to its source "
            "(chunk for RAG, page for long-context); **fully verified** is the share of found "
            "answers whose citations all verified.",
            "",
            "| System | n | Accuracy | Answerable correct | Mean fact recall | Traps rejected | "
            'False "not found" | Citations verified | Fully verified answers | Cost/query | '
            "p50 latency | p95 latency |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        if ans_runs:
            out.append(answer_row("hybrid_rerank (all questions)", ans_runs, answers))
        if lc_runs:
            same = [r for r in ans_runs if r.qid in lc_ids]
            if same:
                out.append(answer_row("hybrid_rerank (long-context subset)", same, answers))
            out.append(answer_row("long-context baseline (subset)", lc_runs, answers))
            tokens = [r.data["context_tokens"] for r in lc_runs if "context_tokens" in r.data]
            cached = sum(r.data.get("cached_tokens", 0) for r in lc_runs)
            out += [
                "",
                f"Long-context subset: {', '.join(sorted(lc_ids))}. Each call sends one whole "
                f"filing ({min(tokens):,} to {max(tokens):,} tokens of context); "
                f"{cached:,} input tokens were served from the prompt cache across the subset.",
            ]
        wrong = [r for r in [*ans_runs, *lc_runs] if "correct" in r.data and not r.data["correct"]]
        if wrong:
            out += ["", "Incorrect answers:", ""]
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
                answer = r.data["answer"].replace("|", "\\|").replace("\n", " ")
                out.append(f"- `{r.system}` **{r.qid}** ({why}): {answer}")
        out.append("")

    rerank = {
        r.qid: r.data["scores"][0]
        for r in ret_runs
        if r.system == "hybrid_rerank" and r.data["scores"]
    }
    pos = [s for qid, s in rerank.items() if answers[qid]["expected_found"]]
    neg = [s for qid, s in rerank.items() if not answers[qid]["expected_found"]]
    if pos and neg:
        t = best_threshold(pos, neg)
        out += [
            "## Rerank scores: answerable vs traps",
            "",
            "Top-1 cross-encoder score per question (hybrid_rerank). A not-found threshold would "
            "skip the LLM call when the best chunk scores below it.",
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
        (f.ticker if f else None) == retrieval_golden[qid]["filters"]["ticker"]
        for qid, f in filters.items()
        if qid in retrieval_golden
    )
    out += [
        "## Filter inference",
        "",
        f"Inferred ticker matched the label's ticker on {agree}/{len(retrieval_golden)} "
        "answerable questions (cross-company questions should have none).",
        "",
        "## Cost",
        "",
        "Estimated from the prices configured in `.env`, using the token counts the API reports."
        + (
            " Calls made by this run only; reused retrieval results are not counted."
            if reused_from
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
    parser.add_argument("-v", "--verbose", action="store_true", help="log trace events")
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    settings = get_settings().model_copy(update={"retrieval_mode": "hybrid_rerank"})
    k = args.k or settings.top_n
    retrieval_golden = {g["id"]: g for g in load_jsonl(args.evals / "retrieval_golden.jsonl")}
    answers = {a["id"]: a for a in load_jsonl(args.evals / "answer_golden.jsonl")}
    questions = list(answers.values())
    c = build_container(settings)

    try:
        if args.reuse_retrieval:
            ret_runs, filters = load_retrieval(c, questions, args.reuse_retrieval)
        else:
            ret_runs, filters = run_retrieval(c, questions, k)
        score_retrieval(ret_runs, retrieval_golden, k)
        ans_runs: list[Run] = []
        lc_runs: list[Run] = []
        if not args.skip_answers:
            ans_runs = run_answers(c, questions)
            lc_runs = run_long_context(
                c, [answers[q] for q in LC_SUBSET], args.corpus, settings_year(answers)
            )
            score_answers([*ans_runs, *lc_runs], answers)
    except CopilotError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    all_runs = [*ret_runs, *ans_runs, *lc_runs]
    total = add_usage(r.usage for r in all_runs if not r.data.get("reused"))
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
        filters=filters,
        total=total,
        reused_from=args.reuse_retrieval,
        history=[
            p.read_text(encoding="utf-8") for p in sorted((args.evals / "history").glob("*.md"))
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
