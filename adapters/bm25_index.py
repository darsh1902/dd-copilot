"""BM25 adapter for the `KeywordIndex` port, using `rank_bm25`.

The index persists its chunks (same chunk_ids as the vector store) to a JSON file, written
atomically after every change. The BM25 model itself is rebuilt from them in memory on the first
search after a change: for a corpus of a few thousand chunks that takes well under a second, and
it avoids pickling, which is unsafe to load and breaks across library versions.

Scores are computed over the whole corpus (so IDF is corpus-wide) and then filtered.
"""

import json
import os
import re
from pathlib import Path

import structlog
from rank_bm25 import BM25Okapi

from core.domain import Chunk, FilingRef, Filters, ScoredChunk
from core.errors import IngestionError, RetrievalError

log = structlog.get_logger(__name__)

_FORMAT_VERSION = 1
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Implements `core.ports.KeywordIndex`. Built only by `core.container`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._chunks: dict[str, Chunk] = self._load()
        self._bm25: BM25Okapi | None = None
        self._order: list[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def _load(self) -> dict[str, Chunk]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("version") != _FORMAT_VERSION:
                raise ValueError(f"unsupported format version {data.get('version')!r}")
            chunks = [Chunk.model_validate(c) for c in data["chunks"]]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # ValueError covers JSONDecodeError and pydantic's ValidationError.
            raise RetrievalError(
                f"Could not load BM25 index {self.path}: {exc}. Delete it and re-run ingestion."
            ) from exc
        return {c.chunk_id: c for c in chunks}

    def _save(self) -> None:
        data = {
            "version": _FORMAT_VERSION,
            "chunks": [c.model_dump() for c in sorted(self._chunks.values(), key=_chunk_key)],
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, self.path)  # atomic: readers see the old or new file, never half
        except OSError as exc:
            raise IngestionError(f"Could not write BM25 index {self.path}: {exc}") from exc
        self._bm25 = None  # rebuilt on next search
        log.info("bm25_saved", path=str(self.path), chunks=len(self._chunks))

    def upsert(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self._chunks.update((c.chunk_id, c) for c in chunks)
        self._save()

    def delete(self, chunk_ids: set[str]) -> None:
        removed = [cid for cid in chunk_ids if self._chunks.pop(cid, None) is not None]
        if removed:
            self._save()

    def ids(self, filters: Filters) -> set[str]:
        return {cid for cid, c in self._chunks.items() if filters.matches(c)}

    def catalog(self) -> list[FilingRef]:
        refs = {
            FilingRef(ticker=c.ticker, company=c.company, form=c.form, fiscal_year=c.fiscal_year)
            for c in self._chunks.values()
        }
        return sorted(refs, key=lambda f: (f.ticker, f.fiscal_year, f.form))

    def search(self, query: str, k: int, filters: Filters | None) -> list[ScoredChunk]:
        terms = tokenize(query)
        if not terms or not self._chunks:
            return []
        if self._bm25 is None:
            self._order = sorted(self._chunks.values(), key=_chunk_key)
            self._bm25 = BM25Okapi([tokenize(c.text) for c in self._order])
        scores = self._bm25.get_scores(terms)
        hits = [
            ScoredChunk(chunk=chunk, score=float(score))
            for chunk, score in zip(self._order, scores, strict=True)
            if score > 0 and (filters is None or filters.matches(chunk))
        ]
        # Ties broken by chunk_id so results are deterministic.
        return sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))[:k]


def _chunk_key(chunk: Chunk) -> tuple[str, int, str, int, str]:
    return (chunk.ticker, chunk.fiscal_year, chunk.form, chunk.page_start or 0, chunk.chunk_id)
