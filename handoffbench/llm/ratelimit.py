"""Per-provider rate limiting (SPEC §12.2).

Two separate things:

* a **token bucket** for requests per minute, which simply makes callers wait their turn, and
* a **daily cap**, which is a hard stop. The daily count is written to disk, because a free tier
  counts calls per day whether or not our process restarted, and a run that forgets its count would
  blow the cap and get the account throttled.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path


class DailyCapReached(Exception):
    """This provider has used its daily allowance; other providers keep running."""


@dataclass
class TokenBucket:
    """Classic token bucket: `rpm` requests a minute, bursting up to `capacity`."""

    rpm: float
    capacity: float | None = None
    tokens: float = 0.0
    updated: float = 0.0

    def __post_init__(self) -> None:
        if self.rpm <= 0:
            raise ValueError("rpm must be positive")
        self.capacity = float(self.capacity if self.capacity is not None else max(1.0, self.rpm / 10))
        self.tokens = self.capacity
        self.updated = time.monotonic()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.updated)
        self.tokens = min(float(self.capacity), self.tokens + elapsed * (self.rpm / 60.0))
        self.updated = now

    def delay(self, now: float | None = None) -> float:
        """Seconds to wait before the next request may go out (0 when one is available)."""
        now = time.monotonic() if now is None else now
        self._refill(now)
        if self.tokens >= 1.0:
            return 0.0
        return (1.0 - self.tokens) / (self.rpm / 60.0)

    def take(self, now: float | None = None) -> None:
        """Consume one token. Call only when `delay()` is 0."""
        now = time.monotonic() if now is None else now
        self._refill(now)
        self.tokens = max(0.0, self.tokens - 1.0)


class DailyCounter:
    """Requests used today per provider, persisted so a restart cannot lose the count."""

    def __init__(self, path: str | Path, today: str | None = None) -> None:
        self.path = Path(path)
        self.today = today or date.today().isoformat()
        self._lock = threading.Lock()
        self._counts = self._load()

    def _load(self) -> dict[str, int]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
        if data.get("date") != self.today:  # a new day resets the allowance
            return {}
        counts = data.get("counts", {})
        return {k: int(v) for k, v in counts.items()} if isinstance(counts, dict) else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"date": self.today, "counts": self._counts}, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def used(self, provider: str) -> int:
        with self._lock:
            return self._counts.get(provider, 0)

    def increment(self, provider: str, n: int = 1) -> int:
        with self._lock:
            self._counts[provider] = self._counts.get(provider, 0) + n
            self._save()
            return self._counts[provider]

    def remaining(self, provider: str, rpd: int | None) -> int | None:
        return None if rpd is None else max(0, rpd - self.used(provider))

    def as_dict(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)


class ProviderLimiter:
    """One provider's rate limit: wait for the bucket, stop at the daily cap."""

    def __init__(self, name: str, rpm: float, rpd: int | None, counter: DailyCounter,
                 concurrency: int = 1) -> None:
        self.name = name
        self.rpd = rpd
        self.counter = counter
        self.bucket = TokenBucket(rpm)
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.paused_reason: str | None = None

    @property
    def paused(self) -> bool:
        return self.paused_reason is not None

    def check_daily(self) -> None:
        if self.rpd is not None and self.counter.used(self.name) >= self.rpd:
            self.paused_reason = f"daily cap of {self.rpd} requests reached"
            raise DailyCapReached(f"{self.name}: {self.paused_reason}")

    async def acquire(self) -> None:
        """Wait until a request may be sent, or raise DailyCapReached."""
        self.check_daily()
        while True:
            delay = self.bucket.delay()
            if delay <= 0:
                self.bucket.take()
                return
            await asyncio.sleep(delay)

    def record(self) -> None:
        """Count a request that actually went to the provider (a cache hit must not count)."""
        self.counter.increment(self.name)

    def status(self) -> dict[str, object]:
        return {"provider": self.name, "rpm": self.bucket.rpm, "rpd": self.rpd,
                "used_today": self.counter.used(self.name),
                "remaining_today": self.counter.remaining(self.name, self.rpd),
                "paused": self.paused_reason}


def backoff_delay(attempt: int, *, base: float = 1.0, cap: float = 60.0, jitter: float = 0.25,
                  rand: float = 0.5) -> float:
    """Exponential backoff with jitter. `rand` is injected so tests are deterministic."""
    raw = min(cap, base * (2 ** max(0, attempt - 1)))
    spread = raw * jitter
    return max(0.0, raw - spread + 2 * spread * rand)


def retry_after_seconds(value: object) -> float | None:
    """Parse a Retry-After header. Seconds only; an HTTP date is ignored rather than guessed."""
    if value is None:
        return None
    try:
        seconds = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None
