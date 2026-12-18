"""SQLite adapter for the `ResultCache` port (stdlib `sqlite3`, one file on disk).

Each operation opens its own connection, so the cache is safe to use from the API's worker
threads. Storage errors are logged and treated as a miss (get) or skipped (put): a broken cache
costs a model call, never a failed request.
"""

import sqlite3
import time
from contextlib import closing
from pathlib import Path

import structlog

log = structlog.get_logger(__name__)

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS results "
    "(key TEXT PRIMARY KEY, value TEXT NOT NULL, created_at REAL NOT NULL)"
)


class SQLiteResultCache:
    """Implements `core.ports.ResultCache`. Built only by `core.container`."""

    def __init__(self, path: Path, *, timeout_s: float = 5.0) -> None:
        self.path = path
        self.timeout_s = timeout_s
        self._ready = False

    def _connect(self) -> sqlite3.Connection:
        if not self._ready:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=self.timeout_s)
        if not self._ready:
            with conn:
                conn.execute(_SCHEMA)
            self._ready = True
        return conn

    def get(self, key: str) -> str | None:
        try:
            with closing(self._connect()) as conn:
                row = conn.execute("SELECT value FROM results WHERE key = ?", (key,)).fetchone()
        except (sqlite3.Error, OSError) as exc:
            log.warning("result_cache_read_failed", path=str(self.path), error=str(exc))
            return None
        return None if row is None else str(row[0])

    def put(self, key: str, value: str) -> None:
        try:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    "INSERT OR REPLACE INTO results (key, value, created_at) VALUES (?, ?, ?)",
                    (key, value, time.time()),
                )
        except (sqlite3.Error, OSError) as exc:
            log.warning("result_cache_write_failed", path=str(self.path), error=str(exc))
