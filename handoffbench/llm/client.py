"""The single place every LLM call goes through (SPEC §12.2).

Cache first, then the rate limiter, then the request. A cache hit never touches the network and never
counts against a daily cap, which is what makes a re-run free and a killed run cheap to resume.

Retries cover 429 and 5xx and timeouts, up to `max_tries`, with exponential backoff and jitter, and
honour `Retry-After` when the provider sends one. When a provider reports its daily cap, that provider
is paused and the others keep running.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from handoffbench.config import resolve
from handoffbench.llm.cache import ResponseCache, cache_key
from handoffbench.llm.providers import Provider, Registry, registry
from handoffbench.llm.ratelimit import (DailyCapReached, DailyCounter, ProviderLimiter, backoff_delay,
                                        retry_after_seconds)

log = logging.getLogger(__name__)

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
DAILY_CAP_HINTS = ("daily", "per day", "quota", "rpd", "resource_exhausted")


class LLMError(Exception):
    """The call failed after every retry."""


@dataclass
class Completion:
    """One answer, plus where it came from."""

    text: str
    model: str
    provider: str
    cached: bool = False
    latency_ms: float = 0.0
    tokens: dict[str, int] = field(default_factory=dict)
    attempts: int = 1
    raw: dict[str, Any] = field(default_factory=dict)


def _message_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def _tokens(data: dict[str, Any]) -> dict[str, int]:
    usage = data.get("usage") or {}
    return {k: int(v) for k, v in usage.items() if isinstance(v, (int, float))}


def _looks_like_daily_cap(status: int, body: str) -> bool:
    return status == 429 and any(hint in body.lower() for hint in DAILY_CAP_HINTS)


class LLMClient:
    """Async OpenAI-compatible client with a cache, rate limits and retries."""

    def __init__(self, *, reg: Registry | None = None, cache_path: str | Path | None = None,
                 counter_path: str | Path | None = None, prompt_version: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None, today: str | None = None,
                 sleep: Callable[[float], Awaitable[None]] | None = None,
                 rand: Callable[[], float] | None = None) -> None:
        self.registry = reg or registry()
        self.cache = ResponseCache(cache_path or resolve("runs/cache.sqlite"))
        self.counter = DailyCounter(counter_path or resolve("runs/daily_counts.json"), today=today)
        if prompt_version is None:
            # Imported here, not at module scope: the env module pulls in jinja2 and the chart
            # tools, and the client is also used by code that needs neither.
            from handoffbench.env.env import prompt_version as derive

            prompt_version = derive()
        self.prompt_version = prompt_version
        self._transport = transport
        self._sleep = sleep or asyncio.sleep
        self._rand = rand or random.random
        self._clients: dict[str, httpx.AsyncClient] = {}
        self.limiters: dict[str, ProviderLimiter] = {
            name: ProviderLimiter(name, p.rpm, p.rpd, self.counter, p.concurrency)
            for name, p in self.registry.providers.items()
        }

    # ---- plumbing ---------------------------------------------------

    def _http(self, provider: Provider) -> httpx.AsyncClient:
        if provider.name not in self._clients:
            timeout = float(self.registry.request.get("timeout_s", 120))
            self._clients[provider.name] = httpx.AsyncClient(
                base_url=provider.base_url.rstrip("/"), timeout=timeout, transport=self._transport,
                headers={"Authorization": f"Bearer {provider.api_key()}",
                         "Content-Type": "application/json"})
        return self._clients[provider.name]

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()
        self.cache.close()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def status(self) -> dict[str, Any]:
        return {"cache": self.cache.stats(),
                "providers": [limiter.status() for limiter in self.limiters.values()]}

    # ---- the call ---------------------------------------------------

    async def complete(self, *, model_id: str, messages: list[dict[str, str]],
                       temperature: float | None = None, max_tokens: int | None = None,
                       seed: int | None = None, use_cache: bool = True) -> Completion:
        spec = self.registry.model(model_id)
        provider = self.registry.provider_for(model_id)
        temperature = float(self.registry.request.get("temperature", 0.0)
                            if temperature is None else temperature)
        if max_tokens is None:
            max_tokens = spec.max_tokens or int(self.registry.request.get("max_tokens", 600))
        max_tokens = int(max_tokens)

        key = cache_key(provider=provider.name, model=spec.model, messages=messages,
                        temperature=temperature, max_tokens=max_tokens, seed=seed,
                        prompt_version=self.prompt_version)
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                return Completion(text=_message_text(hit), model=model_id, provider=provider.name,
                                  cached=True, tokens=_tokens(hit), attempts=0, raw=hit)

        limiter = self.limiters[provider.name]
        payload: dict[str, Any] = {"model": spec.model, "messages": messages,
                                   "temperature": temperature, "max_tokens": max_tokens}
        if seed is not None:
            payload["seed"] = seed

        max_tries = int(self.registry.request.get("max_tries", 6))
        started = time.monotonic()
        last_error = ""
        async with limiter.semaphore:
            for attempt in range(1, max_tries + 1):
                await limiter.acquire()  # raises DailyCapReached
                try:
                    response = await self._http(provider).post("/chat/completions", json=payload)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt == max_tries:
                        break
                    await self._sleep(backoff_delay(attempt, rand=self._rand()))
                    continue

                limiter.record()  # the request reached the provider, cap it whatever it returns
                if response.status_code < 400:
                    data = response.json()
                    if use_cache:
                        self.cache.put(key, provider=provider.name, model=spec.model, response=data)
                    return Completion(text=_message_text(data), model=model_id, provider=provider.name,
                                      latency_ms=(time.monotonic() - started) * 1000,
                                      tokens=_tokens(data), attempts=attempt, raw=data)

                body = response.text[:500]
                last_error = f"HTTP {response.status_code}: {body}"
                if _looks_like_daily_cap(response.status_code, body):
                    limiter.paused_reason = f"provider reported a daily cap: {body[:200]}"
                    raise DailyCapReached(f"{provider.name}: {limiter.paused_reason}")
                if response.status_code not in RETRY_STATUS or attempt == max_tries:
                    break
                wait = retry_after_seconds(response.headers.get("retry-after"))
                await self._sleep(wait if wait is not None else backoff_delay(attempt, rand=self._rand()))

        raise LLMError(f"{model_id} failed after {max_tries} tries: {last_error}")

    async def list_models(self, provider_name: str) -> list[str]:
        """Model ids the provider actually offers, for verifying configs/providers.yaml."""
        provider = self.registry.providers[provider_name]
        response = await self._http(provider).get("/models")
        response.raise_for_status()
        data = response.json()
        return sorted(str(m.get("id")) for m in data.get("data", []) if m.get("id"))
