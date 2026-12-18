"""Ingest every filing in the corpus folder into Qdrant and the BM25 index.

Ticker, fiscal year and form are read from each filing's cover page; a TICKER_YEAR_FORM.pdf name
(e.g. AAPL_2026_10K.pdf) fills in any the cover page omits. Safe to re-run: unchanged chunks are
not re-embedded.

    python scripts/ingest_corpus.py                 # ingest data/corpus/*.pdf
    python scripts/ingest_corpus.py --dry-run       # parse and chunk only: no OpenAI, no Qdrant
    python scripts/ingest_corpus.py path/to/AAPL_2026_10K.pdf   # specific files
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import structlog

from core.chunking import chunk_filing
from core.config import get_settings
from core.container import build_container
from core.errors import CopilotError
from core.ingest import load_filing
from core.pipelines.ingest_pipeline import IngestResult

log = structlog.get_logger("ingest_corpus")

DEFAULT_CORPUS = Path("data/corpus")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", type=Path, help="PDFs to ingest (default: corpus)")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="corpus folder")
    parser.add_argument(
        "--dry-run", action="store_true", help="parse and chunk only; print chunk counts per Item"
    )
    return parser.parse_args(argv)


def dry_run(paths: list[Path]) -> int:
    settings = get_settings()
    failures = 0
    for path in paths:
        try:
            filing = load_filing(path)
        except CopilotError as exc:
            log.error("ingest_failed", file=path.name, error=str(exc))
            failures += 1
            continue
        chunks = chunk_filing(
            filing,
            max_tokens=settings.chunk_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            tokenizer_model=settings.embedding_model,
        )
        per_item = Counter(c.item for c in chunks)
        log.info(
            "dry_run",
            file=path.name,
            company=filing.company,
            pages=len(filing.pages),
            chunks=len(chunks),
            per_item=dict(per_item),
        )
    return failures


def ingest(paths: list[Path]) -> int:
    container = build_container()
    pipeline = container.ingest_pipeline  # raises ConfigurationError without OPENAI_API_KEY
    results: list[IngestResult] = []
    failures = 0
    for n, path in enumerate(paths, start=1):
        log.info("filing", n=n, of=len(paths), file=path.name)
        try:
            results.append(pipeline.run(load_filing(path)))
        except CopilotError as exc:
            log.error("ingest_failed", file=path.name, error=str(exc))
            failures += 1

    costs = [r.est_cost_usd for r in results]
    log.info(
        "corpus_done",
        filings=len(results),
        failed=failures,
        chunks=sum(r.chunks for r in results),
        embedded=sum(r.embedded for r in results),
        unchanged=sum(r.unchanged for r in results),
        removed=sum(r.removed for r in results),
        embedding_tokens=sum(r.embedding_tokens for r in results),
        est_cost_usd=None if None in costs else round(sum(c or 0.0 for c in costs), 6),
    )
    return failures


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = args.files or sorted(args.corpus.glob("*.pdf"))
    if not paths:
        log.error("no_filings", corpus=str(args.corpus))
        return 1
    try:
        failures = dry_run(paths) if args.dry_run else ingest(paths)
    except CopilotError as exc:  # configuration or connection problems that stop the whole run
        log.error("ingest_aborted", error=str(exc))
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
