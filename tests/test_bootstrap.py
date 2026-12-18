"""Startup indexing of the bundled corpus (AUTO_INGEST), over fakes. Filing text is invented."""

from pathlib import Path

from core.domain import Filters
from core.pipelines.bootstrap import ingest_corpus_if_empty
from tests.test_ingest import make_pdf
from tests.test_ingest_pipeline import Rig

FILING_TEXT = [
    "Item 1. Business\nZeta Widgets makes industrial widgets for factories.",
    "Item 1A. Risk Factors\nWe depend on a single supplier of widget parts.",
]


def write_corpus(folder: Path, *names: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(make_pdf(FILING_TEXT))
    return folder


def test_empty_index_ingests_every_pdf_in_the_corpus(tmp_path: Path) -> None:
    rig = Rig()
    corpus = write_corpus(tmp_path, "ZETA_2025_10K.pdf", "ZETA_2026_10K.pdf")
    results = ingest_corpus_if_empty(rig.pipeline, corpus)
    assert [(r.ticker, r.fiscal_year) for r in results] == [("ZETA", 2025), ("ZETA", 2026)]
    assert [f.fiscal_year for f in rig.keywords.catalog()] == [2025, 2026]


def test_index_with_filings_is_left_alone(tmp_path: Path) -> None:
    rig = Rig()
    corpus = write_corpus(tmp_path, "ZETA_2026_10K.pdf")
    ingest_corpus_if_empty(rig.pipeline, corpus)
    calls = len(rig.embedder.calls)
    assert ingest_corpus_if_empty(rig.pipeline, corpus) == []
    assert len(rig.embedder.calls) == calls


def test_restart_rebuilds_the_keyword_index_without_re_embedding(tmp_path: Path) -> None:
    """A restarted container on Spaces: the vectors are still in Qdrant, the BM25 file is gone."""
    rig = Rig()
    corpus = write_corpus(tmp_path, "ZETA_2026_10K.pdf")
    [first] = ingest_corpus_if_empty(rig.pipeline, corpus)
    rig.keywords.delete(rig.keywords.ids(Filters()))  # the BM25 file is lost
    calls = len(rig.embedder.calls)

    [again] = ingest_corpus_if_empty(rig.pipeline, corpus)
    assert again.embedded == 0 and again.unchanged == first.chunks
    assert len(rig.embedder.calls) == calls
    assert len(rig.keywords) == first.chunks


def test_unreadable_file_is_skipped(tmp_path: Path) -> None:
    rig = Rig()
    corpus = write_corpus(tmp_path, "ZETA_2026_10K.pdf")
    (corpus / "BAD_2026_10K.pdf").write_bytes(b"not a pdf")
    [result] = ingest_corpus_if_empty(rig.pipeline, corpus)
    assert result.ticker == "ZETA"


def test_no_pdfs_is_a_no_op(tmp_path: Path) -> None:
    assert ingest_corpus_if_empty(Rig().pipeline, tmp_path) == []
