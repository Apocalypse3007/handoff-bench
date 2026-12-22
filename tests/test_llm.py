"""The LLM client: cache keys, rate limits, daily caps, retries and provider resolution.

No network: every test drives the client through a fake transport.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from handoffbench.llm.cache import ResponseCache, cache_key
from handoffbench.llm.client import Completion, LLMClient, LLMError, _looks_like_daily_cap
from handoffbench.llm.providers import Provider, ProviderError, Registry, registry
from handoffbench.llm.ratelimit import (DailyCapReached, DailyCounter, ProviderLimiter, TokenBucket,
                                        backoff_delay, retry_after_seconds)

MESSAGES = [{"role": "system", "content": "you are a doctor"}, {"role": "user", "content": "k?"}]


def _answer(text: str = "<submit>{\"answer\": \"SAFE\"}</submit>") -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


# ---- cache --------------------------------------------------------------------------------------


def test_cache_key_is_stable() -> None:
    args = dict(provider="groq", model="m", messages=MESSAGES, temperature=0.0, max_tokens=600,
                seed=None, prompt_version="v1")
    assert cache_key(**args) == cache_key(**args)


@pytest.mark.parametrize("change", [
    {"model": "other"}, {"temperature": 0.7}, {"max_tokens": 100}, {"seed": 3},
    {"prompt_version": "v2"}, {"provider": "gemini"},
])
def test_every_request_field_changes_the_key(change: dict) -> None:
    base = dict(provider="groq", model="m", messages=MESSAGES, temperature=0.0, max_tokens=600,
                seed=None, prompt_version="v1")
    assert cache_key(**base) != cache_key(**{**base, **change})


def test_changing_a_message_changes_the_key() -> None:
    base = dict(provider="groq", model="m", messages=MESSAGES, temperature=0.0, max_tokens=600,
                seed=None, prompt_version="v1")
    other = [*MESSAGES[:-1], {"role": "user", "content": "different"}]
    assert cache_key(**base) != cache_key(**{**base, "messages": other})


def test_message_order_matters() -> None:
    base = dict(provider="groq", model="m", temperature=0.0, max_tokens=600, seed=None,
                prompt_version="v1")
    assert cache_key(**base, messages=MESSAGES) != cache_key(**base, messages=list(reversed(MESSAGES)))


def test_extra_message_keys_are_ignored() -> None:
    """A provider-specific field on a message must not invalidate the cache."""
    base = dict(provider="groq", model="m", temperature=0.0, max_tokens=600, seed=None,
                prompt_version="v1")
    decorated = [{**m, "name": "x"} for m in MESSAGES]
    assert cache_key(**base, messages=MESSAGES) == cache_key(**base, messages=decorated)


def test_cache_round_trip(tmp_path: Path) -> None:
    with ResponseCache(tmp_path / "c.sqlite") as cache:
        assert cache.get("k") is None
        cache.put("k", provider="groq", model="m", response=_answer())
        assert cache.get("k")["choices"][0]["message"]["content"].startswith("<submit>")
        assert len(cache) == 1


def test_cache_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    with ResponseCache(path) as cache:
        cache.put("k", provider="groq", model="m", response=_answer())
    with ResponseCache(path) as cache:
        assert cache.get("k") is not None


def test_cache_stats_count_hits_and_misses(tmp_path: Path) -> None:
    with ResponseCache(tmp_path / "c.sqlite") as cache:
        cache.get("missing")
        cache.put("k", provider="g", model="m", response=_answer())
        cache.get("k")
        assert cache.stats() == {"hits": 1, "misses": 1, "entries": 1, "hit_rate_pct": 50}


def test_cache_overwrites_the_same_key(tmp_path: Path) -> None:
    with ResponseCache(tmp_path / "c.sqlite") as cache:
        cache.put("k", provider="g", model="m", response=_answer("first"))
        cache.put("k", provider="g", model="m", response=_answer("second"))
        assert len(cache) == 1 and "second" in json.dumps(cache.get("k"))


# ---- token bucket -------------------------------------------------------------------------------


def test_bucket_allows_a_first_request_immediately() -> None:
    assert TokenBucket(rpm=60).delay(now=0.0) == 0.0


def test_bucket_makes_the_next_request_wait() -> None:
    bucket = TokenBucket(rpm=60, capacity=1)
    bucket.take(now=0.0)
    assert bucket.delay(now=0.0) == pytest.approx(1.0, abs=0.01)  # 60 rpm -> one per second


def test_bucket_refills_over_time() -> None:
    bucket = TokenBucket(rpm=60, capacity=1)
    bucket.take(now=0.0)
    assert bucket.delay(now=1.0) == 0.0


def test_bucket_does_not_overfill() -> None:
    bucket = TokenBucket(rpm=60, capacity=2)
    bucket.take(now=0.0)
    bucket._refill(now=1000.0)
    assert bucket.tokens == 2


def test_bucket_rejects_a_zero_rate() -> None:
    with pytest.raises(ValueError):
        TokenBucket(rpm=0)


# ---- daily counter ------------------------------------------------------------------------------


def test_daily_counter_persists_across_restarts(tmp_path: Path) -> None:
    path = tmp_path / "counts.json"
    DailyCounter(path, today="2026-12-20").increment("groq", 3)
    assert DailyCounter(path, today="2026-12-20").used("groq") == 3


def test_daily_counter_resets_on_a_new_day(tmp_path: Path) -> None:
    path = tmp_path / "counts.json"
    DailyCounter(path, today="2026-12-20").increment("groq", 5)
    assert DailyCounter(path, today="2026-12-21").used("groq") == 0


def test_daily_counter_ignores_a_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "counts.json"
    path.write_text("not json", encoding="utf-8")
    assert DailyCounter(path, today="2026-12-20").used("groq") == 0


def test_daily_counter_remaining(tmp_path: Path) -> None:
    counter = DailyCounter(tmp_path / "counts.json", today="2026-12-20")
    counter.increment("groq", 2)
    assert counter.remaining("groq", 10) == 8
    assert counter.remaining("ollama", None) is None


def test_limiter_stops_at_the_daily_cap(tmp_path: Path) -> None:
    counter = DailyCounter(tmp_path / "counts.json", today="2026-12-20")
    limiter = ProviderLimiter("groq", rpm=60, rpd=2, counter=counter)
    limiter.record()
    limiter.record()
    with pytest.raises(DailyCapReached):
        limiter.check_daily()
    assert limiter.paused and "daily cap" in limiter.status()["paused"]


def test_limiter_without_a_cap_never_stops(tmp_path: Path) -> None:
    counter = DailyCounter(tmp_path / "counts.json", today="2026-12-20")
    limiter = ProviderLimiter("ollama", rpm=1000, rpd=None, counter=counter)
    for _ in range(50):
        limiter.record()
    limiter.check_daily()
    assert not limiter.paused


# ---- backoff ------------------------------------------------------------------------------------


def test_backoff_grows_and_is_capped() -> None:
    delays = [backoff_delay(i, rand=0.5) for i in range(1, 10)]
    assert delays == sorted(delays)
    assert delays[-1] <= 60.0


def test_backoff_jitter_spreads_either_side() -> None:
    low = backoff_delay(3, rand=0.0)
    high = backoff_delay(3, rand=1.0)
    assert low < backoff_delay(3, rand=0.5) < high


@pytest.mark.parametrize("value,expected", [("12", 12.0), ("0", 0.0), (None, None), ("", None),
                                            ("Wed, 21 Oct 2026 07:28:00 GMT", None), ("-5", None)])
def test_retry_after_parsing(value, expected) -> None:
    assert retry_after_seconds(value) == expected


@pytest.mark.parametrize("status,body,expected", [
    (429, "rate limit exceeded: requests per day", True),
    (429, "RESOURCE_EXHAUSTED", True),
    (429, "too many requests per minute", False),
    (500, "daily", False),
])
def test_daily_cap_detection(status: int, body: str, expected: bool) -> None:
    assert _looks_like_daily_cap(status, body) is expected


# ---- registry -----------------------------------------------------------------------------------


def test_registry_loads_the_shipped_config() -> None:
    reg = registry()
    assert "ollama" in reg.providers and "local-qwen7b" in reg.models
    assert reg.request["temperature"] == 0.0 and reg.request["max_tokens"] == 600


def test_registry_resolves_a_model_to_its_provider() -> None:
    reg = registry()
    assert reg.provider_for("local-qwen7b").name == "ollama"


def test_registry_rejects_an_unknown_model() -> None:
    with pytest.raises(ProviderError, match="unknown model"):
        registry().model("gpt-9")


def test_local_provider_needs_no_key() -> None:
    assert registry().providers["ollama"].has_key()
    assert registry().providers["ollama"].api_key() == "not-needed"


def test_api_provider_without_a_key_explains_itself(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    provider = registry().providers["groq"]
    assert not provider.has_key()
    with pytest.raises(ProviderError, match="GROQ_API_KEY"):
        provider.api_key()


def test_unverified_models_are_listed() -> None:
    """The spec's local ids are not pulled on this machine, so they must be flagged."""
    assert "local-qwen7b" in registry().unverified()


def test_the_local_model_we_actually_run_is_verified() -> None:
    reg = registry()
    assert reg.models["local-qwen8b"].model == "qwen3:8b"
    assert "local-qwen8b" not in reg.unverified()


def test_the_reasoning_model_gets_more_room_than_the_default() -> None:
    reg = registry()
    assert reg.models["local-qwen8b"].max_tokens == 2048
    assert reg.models["groq-oss-20b"].max_tokens is None  # falls back to request.max_tokens


def test_every_configured_provider_has_a_limiter(tmp_path: Path) -> None:
    client = _client(httpx.MockTransport(lambda r: httpx.Response(200, json=_answer())), tmp_path)
    assert set(client.limiters) == set(registry().providers)
    client.cache.close()


# ---- the client end to end ----------------------------------------------------------------------


def _client(transport: httpx.MockTransport, tmp_path: Path, **over) -> LLMClient:
    kwargs = {"sleep": _no_sleep, "rand": lambda: 0.5, **over}
    return LLMClient(cache_path=tmp_path / "cache.sqlite", counter_path=tmp_path / "counts.json",
                     transport=transport, today="2026-12-20", **kwargs)


async def _no_sleep(_seconds: float) -> None:
    return None


def test_a_successful_call_returns_the_text(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=_answer("hello")))

    async def run() -> Completion:
        async with _client(transport, tmp_path) as client:
            return await client.complete(model_id="local-qwen7b", messages=MESSAGES)

    out = asyncio.run(run())
    assert out.text == "hello" and not out.cached and out.tokens["total_tokens"] == 15


def test_the_second_identical_call_is_a_cache_hit(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=_answer("once"))

    async def run() -> tuple[Completion, Completion, dict]:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            first = await client.complete(model_id="local-qwen7b", messages=MESSAGES)
            second = await client.complete(model_id="local-qwen7b", messages=MESSAGES)
            return first, second, client.status()

    first, second, status = asyncio.run(run())
    assert calls["n"] == 1
    assert not first.cached and second.cached and second.text == "once"
    assert status["cache"]["hits"] == 1


def test_a_cache_hit_does_not_count_against_the_daily_cap(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=_answer()))

    async def run() -> int:
        async with _client(transport, tmp_path) as client:
            await client.complete(model_id="local-qwen7b", messages=MESSAGES)
            await client.complete(model_id="local-qwen7b", messages=MESSAGES)
            return client.counter.used("ollama")

    assert asyncio.run(run()) == 1


def test_use_cache_false_bypasses_the_cache(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=_answer())

    async def run() -> None:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            await client.complete(model_id="local-qwen7b", messages=MESSAGES, use_cache=False)
            await client.complete(model_id="local-qwen7b", messages=MESSAGES, use_cache=False)

    asyncio.run(run())
    assert calls["n"] == 2


def test_a_500_is_retried_then_succeeds(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500, text="server error")
        return httpx.Response(200, json=_answer("after retries"))

    async def run() -> Completion:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            return await client.complete(model_id="local-qwen7b", messages=MESSAGES)

    out = asyncio.run(run())
    assert out.text == "after retries" and out.attempts == 3


def test_a_timeout_is_retried(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("too slow", request=request)
        return httpx.Response(200, json=_answer("recovered"))

    async def run() -> Completion:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            return await client.complete(model_id="local-qwen7b", messages=MESSAGES)

    assert asyncio.run(run()).text == "recovered"


def test_retries_are_given_up_and_reported(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(503, text="unavailable"))

    async def run() -> None:
        async with _client(transport, tmp_path) as client:
            await client.complete(model_id="local-qwen7b", messages=MESSAGES)

    with pytest.raises(LLMError, match="503"):
        asyncio.run(run())


def test_a_400_is_not_retried(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    async def run() -> None:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            await client.complete(model_id="local-qwen7b", messages=MESSAGES)

    with pytest.raises(LLMError):
        asyncio.run(run())
    assert calls["n"] == 1


def test_retry_after_is_honoured(tmp_path: Path) -> None:
    waits: list[float] = []
    calls = {"n": 0}

    async def record(seconds: float) -> None:
        waits.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="slow down", headers={"retry-after": "7"})
        return httpx.Response(200, json=_answer())

    async def run() -> None:
        async with _client(httpx.MockTransport(handler), tmp_path, sleep=record) as client:
            await client.complete(model_id="local-qwen7b", messages=MESSAGES)

    asyncio.run(run())
    assert 7.0 in waits


def test_a_reported_daily_cap_pauses_only_that_provider(tmp_path: Path) -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(429, text="rate limit exceeded: requests per day"))

    async def run() -> dict[str, bool]:
        client = _client(transport, tmp_path)
        with pytest.raises(DailyCapReached):
            await client.complete(model_id="local-qwen7b", messages=MESSAGES)
        paused = {name: limiter.paused for name, limiter in client.limiters.items()}
        await client.aclose()
        return paused

    paused = asyncio.run(run())
    assert paused["ollama"] and not paused["groq"]


def test_the_configured_daily_cap_stops_calls_before_sending(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=_answer())

    async def run() -> None:
        client = _client(httpx.MockTransport(handler), tmp_path)
        client.limiters["ollama"].rpd = 1
        await client.complete(model_id="local-qwen7b", messages=MESSAGES, use_cache=False)
        with pytest.raises(DailyCapReached):
            await client.complete(model_id="local-qwen7b", messages=[{"role": "user", "content": "x"}],
                                  use_cache=False)
        await client.aclose()

    asyncio.run(run())
    assert calls["n"] == 1


def test_request_payload_carries_the_configured_defaults(tmp_path: Path) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=_answer())

    async def run() -> None:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            await client.complete(model_id="local-qwen7b", messages=MESSAGES)

    asyncio.run(run())
    assert seen["temperature"] == 0.0 and seen["max_tokens"] == 600
    assert seen["model"] == "qwen2.5:7b-instruct" and "seed" not in seen


def test_a_models_own_max_tokens_wins_over_the_default(tmp_path: Path) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=_answer())

    async def run() -> None:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            await client.complete(model_id="local-qwen8b", messages=MESSAGES)

    asyncio.run(run())
    assert seen["max_tokens"] == 2048


def test_an_explicit_max_tokens_wins_over_both(tmp_path: Path) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=_answer())

    async def run() -> None:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            await client.complete(model_id="local-qwen8b", messages=MESSAGES, max_tokens=64)

    asyncio.run(run())
    assert seen["max_tokens"] == 64


def test_list_models_reads_the_provider(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        return httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]})

    async def run() -> list[str]:
        async with _client(httpx.MockTransport(handler), tmp_path) as client:
            return await client.list_models("ollama")

    assert asyncio.run(run()) == ["a", "b"]


def test_an_empty_response_yields_empty_text(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": []}))

    async def run() -> Completion:
        async with _client(transport, tmp_path) as client:
            return await client.complete(model_id="local-qwen7b", messages=MESSAGES)

    assert asyncio.run(run()).text == ""
