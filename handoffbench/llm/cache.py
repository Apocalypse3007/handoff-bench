"""SQLite response cache (SPEC §12.2).

Keyed by everything that can change an answer, so a re-run of the same experiment costs nothing and a
crash loses at most one in-flight call. The key deliberately includes the prompt version: editing a
prompt must not silently reuse answers to the old one.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from hashlib import sha256
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    response TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS responses_model ON responses (provider, model);
"""


def cache_key(*, provider: str, model: str, messages: list[dict[str, str]], temperature: float,
              max_tokens: int, seed: int | None, prompt_version: str) -> str:
    """sha256 over the request. Messages are serialised with sorted keys so ordering cannot change it."""
    payload = json.dumps({
        "provider": provider,
        "model": model,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "prompt_version": prompt_version,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """A tiny thread-safe SQLite cache. Opened per process; safe for concurrent writers via WAL."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT response FROM responses WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, key: str, *, provider: str, model: str, response: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (key, provider, model, response, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (key, provider, model, json.dumps(response, ensure_ascii=False), time.time()))
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0])

    def stats(self) -> dict[str, int]:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses, "entries": len(self),
                "hit_rate_pct": round(100 * self.hits / total) if total else 0}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
