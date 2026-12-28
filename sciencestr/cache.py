"""Lightweight SQLite TTL cache for scholarly API responses and extracted full text."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any


class TTLCache:
    """Thread-safe SQLite key-value cache with per-entry expiration."""

    def __init__(self, db_path: str = "sciencestr_cache.db", default_ttl: int = 86400) -> None:
        self.db_path = db_path
        self.default_ttl = default_ttl
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, key: str) -> Any | None:
        now = time.time()
        row = self._conn.execute(
            "SELECT value, expires_at FROM cache WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        raw_val, expires_at = row
        if expires_at < now:
            self._conn.execute("DELETE FROM cache WHERE key = ?", (key,))
            self._conn.commit()
            return None
        try:
            return json.loads(raw_val)
        except json.JSONDecodeError:
            return None

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        ttl_sec = self.default_ttl if ttl is None else ttl
        expires_at = time.time() + max(1, ttl_sec)
        payload = json.dumps(value, ensure_ascii=False)
        self._conn.execute(
            """
            INSERT INTO cache (key, value, expires_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                expires_at = excluded.expires_at
            """,
            (key, payload, expires_at),
        )
        self._conn.commit()

    def stats(self) -> dict[str, int]:
        now = time.time()
        total = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        active = self._conn.execute(
            "SELECT COUNT(*) FROM cache WHERE expires_at >= ?", (now,)
        ).fetchone()[0]
        return {"total_entries": int(total), "active_entries": int(active)}

    def close(self) -> None:
        self._conn.close()
