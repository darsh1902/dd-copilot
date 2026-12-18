"""Index the bundled corpus when a fresh deployment starts with an empty index.

Depends on `IngestPipeline` (and through it the `Embedder`, `VectorStore` and `KeywordIndex`
ports). Used on Render, whose free disk is wiped on every restart. With Qdrant embedded
on that disk, each start indexes the corpus from scratch. With a Qdrant server (QDRANT_URL) the
vectors survive, and ingesting again only rebuilds the BM25 index: the pipeline skips chunks
Qdrant already holds.
"""

from pathlib import Path

import structlog

from core.errors import IngestionError, RetrievalError
from core.ingest import load_filing
from core.pipelines.ingest_pipeline import IngestPipeline, IngestResult

log = structlog.get_logger(__name__)


def ingest_corpus_if_empty(pipeline: IngestPipeline, corpus_dir: Path) -> list[IngestResult]:
    """Ingest every PDF in `corpus_dir` if the keyword index lists no filings.

    Returns the filings ingested (none if the index already had some, or the folder has no
    PDFs). A file that cannot be read or indexed is logged and skipped. Errors that would fail
    every file (a missing API key, OpenAI failing) propagate.
    """
    if pipeline.keyword_index.catalog():
        log.info("auto_ingest_skipped", reason="index not empty")
        return []
    paths = sorted(corpus_dir.glob("*.pdf"))
    if not paths:
        log.warning("auto_ingest_skipped", reason="no PDFs", corpus=str(corpus_dir))
        return []
    log.info("auto_ingest_start", corpus=str(corpus_dir), files=len(paths))
    results: list[IngestResult] = []
    for path in paths:
        try:
            results.append(pipeline.run(load_filing(path)))
        except (IngestionError, RetrievalError) as exc:
            log.error("auto_ingest_file_failed", file=path.name, error=str(exc))
    log.info(
        "auto_ingest_done",
        filings=len(results),
        failed=len(paths) - len(results),
        embedded=sum(r.embedded for r in results),
    )
    return results
