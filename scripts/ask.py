"""Ask a question about the indexed filings and print the answer, its citations (each with its
verification result), the chunks the model saw, and the tokens and cost spent.

    python scripts/ask.py "What does Apple say about supply chain risk?"
    python scripts/ask.py "What were total net sales?" --ticker AAPL --year 2026
    python scripts/ask.py "..." --ticker NKE --item 1A --mode hybrid --show-chunks
    python scripts/ask.py "..." --json          # the full result as JSON
    python scripts/ask.py "..." -v              # also log per-stage trace events to stderr

Without --ticker or --year, both are inferred from the question when it names one company or
year. Needs Qdrant running, the corpus ingested, and OPENAI_API_KEY set.
"""

import argparse
import os
import sys
import textwrap

# Quiet the Hugging Face progress bars and advisory warnings when the reranker loads.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from core.config import get_settings
from core.container import build_container
from core.domain import Filters
from core.errors import CopilotError
from core.log_config import configure_logging
from core.pipelines.answer_pipeline import AnswerResult
from core.retrieval import RETRIEVAL_MODES
from core.tracing import format_usage

STATUS_LABEL = {
    "verified": "VERIFIED: every citation matches its source chunk",
    "partially_verified": "PARTIALLY VERIFIED: some citations do not match; treat those claims "
    "as unconfirmed",
    "unverified": "UNVERIFIED: no citation matches its source; do not rely on this answer",
    "not_found": "NOT FOUND in the filings",
}
WIDTH = 100


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("question")
    parser.add_argument("--ticker", help="only this company (e.g. AAPL)")
    parser.add_argument("--year", type=int, help="only this fiscal year (e.g. 2026)")
    parser.add_argument("--item", action="append", help="only this 10-K Item (repeatable: 1A)")
    parser.add_argument("--mode", choices=RETRIEVAL_MODES)
    parser.add_argument("--top-n", type=int, help="chunks given to the model (default 8)")
    parser.add_argument("--show-chunks", action="store_true", help="print each chunk's text")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("-v", "--verbose", action="store_true", help="log trace events")
    return parser.parse_args(argv)


def filters_from(args: argparse.Namespace) -> Filters | None:
    if args.ticker is None and args.year is None and not args.item:
        return None
    return Filters(
        ticker=args.ticker.upper() if args.ticker else None,
        fiscal_year=args.year,
        items=[i.upper() for i in args.item] if args.item else None,
    )


def wrap(text: str, indent: str = "  ") -> str:
    return textwrap.fill(
        " ".join(text.split()), WIDTH, initial_indent=indent, subsequent_indent=indent
    )


def describe_filters(result: AnswerResult) -> str:
    f = result.filters
    if f is None:
        return "none (searching every filing)"
    parts = [f"{k}={v}" for k, v in f.model_dump(exclude_none=True).items()]
    source = "from flags" if result.filter_source == "caller" else "inferred from the question"
    return f"{', '.join(parts)} ({source})"


def print_result(result: AnswerResult, show_chunks: bool) -> None:
    print(f"Question: {result.question}")
    print(f"Filters:  {describe_filters(result)}")
    print(
        f"Retrieval: {result.retrieval.mode}, {len(result.retrieval.chunks)} chunk(s) "
        f"to the model, prompt {result.prompt_id}"
    )
    if result.companies:
        print(f"Searched each company separately: {', '.join(result.companies)}")
    print()
    print(f"Answer [{STATUS_LABEL[result.status]}]")
    print(wrap(result.answer.answer))

    if result.checks:
        print()
        print("Citations")
        chunks = {h.chunk.chunk_id: h.chunk for h in result.retrieval.chunks}
        for n, check in enumerate(result.checks, start=1):
            c = check.citation
            mark = "✓" if check.verified else "✗"
            score = f" {check.score:.2f}" if check.outcome in ("fuzzy", "no_match") else ""
            chunk = chunks.get(c.chunk_id)
            where = (
                f"{chunk.ticker} {chunk.fiscal_year} {chunk.form}, Item {chunk.item}, p. {c.page}"
                if chunk
                else f"p. {c.page}"
            )
            print(f"  [{n}] {mark} {check.outcome}{score}  {where}  chunk {c.chunk_id[:12]}")
            print(wrap(f'"{c.quote}"', indent="      "))

    print()
    mode = result.retrieval.mode
    reranked = mode == "hybrid_rerank"
    score_name = {"dense": "cosine", "hybrid": "RRF score", "hybrid_rerank": "rerank score"}[mode]
    print(
        f"Chunks given to the model ({score_name}"
        + ("; rank before reranking)" if reranked else ")")
    )
    if not result.retrieval.chunks:
        print("  (none: nothing matched the question and filters)")
    # Rank in the fused list before reranking (within its company, for a per-company search).
    fused_rank: dict[str, int] = {}
    seen: dict[str, int] = {}
    for h in result.retrieval.fused:
        group = h.chunk.ticker if result.companies else ""
        seen[group] = seen.get(group, 0) + 1
        fused_rank[h.chunk.chunk_id] = seen[group]
    for n, hit in enumerate(result.retrieval.chunks, start=1):
        ch = hit.chunk
        if not ch.paginated:
            pages = f"Item {ch.item}"
        else:
            pages = f"p. {ch.page_start}" + (
                f"-{ch.page_end}" if ch.page_end != ch.page_start else ""
            )
        before = fused_rank.get(ch.chunk_id) if reranked else None
        rank = f"; was #{before}" if before else ""
        print(
            f"  {n}. {hit.score:8.4f}{rank:>9}  {ch.ticker} {ch.fiscal_year} Item {ch.item:<5} "
            f"{pages:<10} {ch.chunk_id[:12]}"
        )
        if show_chunks:
            print(wrap(ch.text, indent="       "))
            print()

    print()
    print("Stages: " + " · ".join(f"{e.stage} {e.latency_ms} ms" for e in result.stages))
    print("Usage:  " + format_usage(result.usage, indent="        "))
    print(f"Trace:  {result.trace_id}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    settings = get_settings()
    overrides = {"retrieval_mode": args.mode, "top_n": args.top_n}
    settings = settings.model_copy(update={k: v for k, v in overrides.items() if v is not None})
    container = build_container(settings)
    try:
        result = container.answer_pipeline.run(args.question, filters_from(args))
    except CopilotError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print_result(result, args.show_chunks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
