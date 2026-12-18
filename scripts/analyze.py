"""Run the agents on one filing: company snapshot, risk flags and the diligence memo, each with
its citations' verification results, then the tokens and cost spent.

    python scripts/analyze.py AAPL 2026
    python scripts/analyze.py NKE 2026 --only risks
    python scripts/analyze.py MSFT 2026 --memo-out memo.md
    python scripts/analyze.py AAPL 2026 -v      # also log per-stage trace events to stderr

Needs Qdrant running, the corpus ingested, and OPENAI_API_KEY set.
"""

import argparse
import os
import sys
import textwrap
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from core.agents import RisksResult, SnapshotResult
from core.container import build_container
from core.errors import CopilotError
from core.log_config import configure_logging
from core.tracing import format_usage, start_trace
from core.verify import CitationCheck

WIDTH = 100
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ticker")
    parser.add_argument("year", type=int)
    parser.add_argument("--only", choices=["snapshot", "risks"], help="run one agent only")
    parser.add_argument("--memo-out", type=Path, help="also write the memo Markdown here")
    parser.add_argument("-v", "--verbose", action="store_true", help="log trace events")
    return parser.parse_args(argv)


def wrap(text: str, indent: str = "  ") -> str:
    return textwrap.fill(
        " ".join(text.split()), WIDTH, initial_indent=indent, subsequent_indent=indent
    )


def print_checks(checks: list[CitationCheck], indent: str) -> None:
    for check in checks:
        c = check.citation
        mark = "✓" if check.verified else "✗"
        print(f"{indent}{mark} {check.outcome}  p. {c.page}  chunk {c.chunk_id[:12]}")
        print(wrap(f'"{c.quote}"', indent=indent + "    "))


def print_snapshot(result: SnapshotResult) -> None:
    s = result.snapshot
    passed = sum(c.verified for c in result.checks)
    print(f"== Company snapshot ({passed} of {len(result.checks)} citations verified)")
    print(f"  Name:        {s.name}")
    print(f"  Sector:      {s.sector}")
    print(f"  Revenue:     {s.revenue or '(not found in the filing)'}")
    print(f"  Customers:   {', '.join(s.key_customers) or '(none named)'}")
    print(f"  Competitors: {', '.join(s.competitors) or '(none named)'}")
    print("  Citations:")
    print_checks(result.checks, indent="    ")
    print()


def print_risks(result: RisksResult) -> None:
    passed = sum(r.flag.verified for r in result.risks)
    print(f"== Risk flags ({passed} of {len(result.risks)} verified)")
    ordered = sorted(result.risks, key=lambda r: SEVERITY_ORDER[r.flag.severity])
    for n, finding in enumerate(ordered, start=1):
        f = finding.flag
        status = "VERIFIED" if f.verified else "UNVERIFIED: treat as unconfirmed"
        print(f"  {n}. [{f.severity.upper()}] {f.category}  ({status})")
        print(wrap(f.summary, indent="     "))
        print_checks(finding.checks, indent="     ")
    print()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    agents = build_container().agents
    ticker = args.ticker.upper()
    try:
        with start_trace("analyze_cli") as trace:
            snapshot = risks = None
            if args.only in (None, "snapshot"):
                snapshot = agents.extract_snapshot(ticker, args.year)
                print_snapshot(snapshot)
            if args.only in (None, "risks"):
                risks = agents.find_risks(ticker, args.year)
                print_risks(risks)
            if snapshot is not None and risks is not None:
                memo = agents.write_memo(snapshot, risks)
                print("== Diligence memo")
                print(memo.markdown)
                if args.memo_out:
                    args.memo_out.write_text(memo.markdown, encoding="utf-8")
                    print(f"(memo written to {args.memo_out})")
    except CopilotError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    totals: dict[str, list[int]] = {}
    for e in trace.events:
        totals.setdefault(e.stage, []).append(e.latency_ms)
    print("Stages: " + " · ".join(f"{k} {sum(v)} ms ({len(v)}x)" for k, v in totals.items()))
    print("Usage:  " + format_usage(trace.usage, indent="        "))
    print(f"Trace:  {trace.trace_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
