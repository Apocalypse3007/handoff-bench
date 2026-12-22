"""Run episodes through HandoffEnv with a policy (SPEC §9, §12.2).

A policy is anything that turns a message list into one action string, so the same runner drives a
local model, an API model and a scripted baseline.

Runs are **resumable and idempotent**: every finished episode is appended to
`runs/{run_id}/trajectories.jsonl` and flushed, and a re-run skips the keys already on disk. Because
every call goes through the cached client, a second run of the same episodes makes no requests at all.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

from handoffbench.chart.view import ChartStore, ChartTimeError, ChartView
from handoffbench.config import resolve
from handoffbench.env.env import EnvConfig, HandoffEnv
from handoffbench.episodes.export import Episode, read_jsonl
from handoffbench.env.trajectory import (Trajectory, Turn, append_trajectory, finished_keys,
                                         iter_trajectories, write_summary)
from handoffbench.llm.client import Completion, LLMClient, LLMError
from handoffbench.llm.ratelimit import DailyCapReached

log = logging.getLogger(__name__)

#: Hard ceiling on assistant turns, so a model that never submits still ends.
EXTRA_TURNS = 4


class Policy(Protocol):
    """Anything that answers one chat history with one action string."""

    name: str
    provider: str

    async def act(self, messages: list[dict[str, str]], *, episode: Episode) -> Completion: ...


@dataclass
class LLMPolicy:
    """A model behind `llm/client.py`. Every call is cached and rate limited."""

    client: LLMClient
    model_id: str
    seed: int | None = None

    @property
    def name(self) -> str:
        return self.model_id

    @property
    def provider(self) -> str:
        return self.client.registry.model(self.model_id).provider

    async def act(self, messages: list[dict[str, str]], *, episode: Episode) -> Completion:
        return await self.client.complete(model_id=self.model_id, messages=messages, seed=self.seed)


@dataclass(frozen=True)
class RunConfig:
    model: str
    split: str = "dev"
    limit: int | None = None
    task: str | None = None
    prompt_variant: str | None = None   # None keeps each episode's own variant
    recovery: bool = True
    concurrency: int = 1
    seed: int | None = None

    def max_turns(self, env_config: EnvConfig) -> int:
        return env_config.max_tool_calls + env_config.max_format_retries + EXTRA_TURNS


@dataclass
class RunStats:
    done: int = 0
    skipped: int = 0
    failed: int = 0
    stopped: str | None = None
    errors: list[str] = field(default_factory=list)


# ---- episode loading ----------------------------------------------------------------------------


def episodes_dir() -> Path:
    return resolve("data/episodes")


def load_episodes(split: str, *, task: str | None = None, limit: int | None = None,
                  directory: Path | None = None) -> list[Episode]:
    """Episodes of one split, in file order. `limit` never grows the set, only truncates it."""
    directory = directory or episodes_dir()
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.jsonl")):
        rows += read_jsonl(path)
    episodes = [Episode.model_validate(r) for r in rows if r.get("split") == split]
    if task:
        episodes = [e for e in episodes if e.task == task]
    episodes.sort(key=lambda e: e.episode_id)
    return episodes[:limit] if limit else episodes


def chart_for(store: ChartStore, episode: Episode) -> ChartView:
    return store.view(episode.stay_id, episode.t)


def run_dir(run_id: str) -> Path:
    return resolve(f"runs/{run_id}")


def run_id_for(config: RunConfig) -> str:
    variant = config.prompt_variant or "asis"
    return f"{config.split}-{config.model}-{variant}"


# ---- one episode --------------------------------------------------------------------------------


async def run_episode(episode: Episode, chart: ChartView, policy: Policy, *,
                      env_config: EnvConfig | None = None, max_turns: int | None = None,
                      prompt_variant: str | None = None) -> Trajectory:
    """Drive one episode to a submit (or to the turn ceiling) and return its trajectory."""
    env_config = env_config or EnvConfig()
    if prompt_variant and prompt_variant != episode.prompt_variant:
        episode = episode.model_copy(update={"prompt_variant": prompt_variant})
    limit = max_turns or (env_config.max_tool_calls + env_config.max_format_retries + EXTRA_TURNS)

    env = HandoffEnv(episode, chart, env_config)
    obs = env.reset()
    messages: list[dict[str, str]] = [{"role": "system", "content": obs.text}]
    trajectory = Trajectory(episode_id=episode.episode_id, model=policy.name, provider=policy.provider,
                            prompt_version=env_config.prompt_version,
                            prompt_variant=episode.prompt_variant,
                            turns=[Turn(role="system", content=obs.text)])
    turns = trajectory.turns  # pydantic validated the list into a new one; append to that

    for _ in range(limit):
        try:
            completion = await policy.act(messages, episode=episode)
        except DailyCapReached:
            raise
        except LLMError as exc:
            trajectory.error = str(exc)
            break
        messages.append({"role": "assistant", "content": completion.text})
        obs, reward, done, info = env.step(completion.text)
        turns.append(Turn(role="assistant", content=completion.text,
                          parsed_action=info.get("action"), latency_ms=completion.latency_ms,
                          tokens=completion.tokens or None))
        if done:
            trajectory.reward = reward
            trajectory.reward_components = info.get("reward_components") or None
            trajectory.format_failure = info.get("stage") == "format_failure"
            break
        messages.append({"role": "user", "content": obs.text})
        turns.append(Turn(role="user", content=obs.text, tool_result=info.get("tool_result")))
    else:
        trajectory.error = f"no submit within {limit} turns"

    trajectory.tool_calls = env.tool_calls
    trajectory.initial_submit = env.initial_submit.as_dict() if env.initial_submit else None
    trajectory.final_submit = env.final_submit.as_dict() if env.final_submit else None
    trajectory.recovered = env.recovered
    return trajectory


# ---- a whole split ------------------------------------------------------------------------------


async def run_episodes(episodes: Sequence[Episode], store: ChartStore, policy: Policy, *,
                       directory: str | Path, env_config: EnvConfig | None = None,
                       prompt_variant: str | None = None, concurrency: int = 1,
                       resume: bool = True) -> RunStats:
    """Run many episodes, appending each as it finishes. Safe to kill and re-run."""
    env_config = env_config or EnvConfig()
    directory = Path(directory)
    already = finished_keys(directory) if resume else set()
    stats = RunStats()
    lock = asyncio.Lock()
    gate = asyncio.Semaphore(max(1, concurrency))
    stop = asyncio.Event()

    async def one(episode: Episode) -> None:
        variant = prompt_variant or episode.prompt_variant
        if (episode.episode_id, policy.name, variant) in already:
            stats.skipped += 1
            return
        if stop.is_set():
            return
        async with gate:
            if stop.is_set():
                return
            try:
                chart = chart_for(store, episode)
            except (KeyError, ChartTimeError) as exc:
                stats.failed += 1
                stats.errors.append(f"{episode.episode_id}: {exc}")
                return
            try:
                trajectory = await run_episode(episode, chart, policy, env_config=env_config,
                                               prompt_variant=prompt_variant)
            except DailyCapReached as exc:
                stats.stopped = str(exc)
                stop.set()
                return
            async with lock:
                append_trajectory(trajectory, directory)
                stats.done += 1
                if trajectory.error:
                    stats.failed += 1
                    stats.errors.append(f"{episode.episode_id}: {trajectory.error}")

    await asyncio.gather(*(one(e) for e in episodes))
    return stats


def summarise(directory: str | Path, *, config: RunConfig, stats: RunStats,
              cache: dict[str, int] | None = None, seconds: float = 0.0) -> dict[str, Any]:
    trajectories = list(iter_trajectories(directory))
    submitted = [t for t in trajectories if t.final_submit]
    answers: dict[str, int] = {}
    for t in submitted:
        answer = str((t.final_submit or {}).get("answer"))
        answers[answer] = answers.get(answer, 0) + 1
    return {
        "run_id": run_id_for(config),
        "model": config.model,
        "split": config.split,
        "task": config.task,
        "prompt_variant": config.prompt_variant,
        "recovery": config.recovery,
        "episodes": len(trajectories),
        "ran_now": stats.done,
        "skipped_already_done": stats.skipped,
        "failed": stats.failed,
        "stopped": stats.stopped,
        "submitted": len(submitted),
        "format_failures": sum(1 for t in trajectories if t.format_failure),
        "recovery_turns": sum(1 for t in trajectories if t.recovered is not None),
        "recovered": sum(1 for t in trajectories if t.recovered),
        "mean_tool_calls": (round(sum(t.tool_calls for t in trajectories) / len(trajectories), 2)
                            if trajectories else 0.0),
        "cache": cache or {},
        "seconds": round(seconds, 1),
        "answers": answers,
        "errors": stats.errors[:20],
    }


async def run(config: RunConfig, *, client: LLMClient | None = None, store: ChartStore | None = None,
              directory: str | Path | None = None, resume: bool = True) -> dict[str, Any]:
    """`hb eval` in one call: load, run, append, summarise."""
    episodes = load_episodes(config.split, task=config.task, limit=config.limit)
    if not episodes:
        raise RuntimeError(f"no episodes for split {config.split!r}; run `hb episodes build`")
    owns_client = client is None
    client = client or LLMClient()
    store = store or ChartStore.load(sources=sorted({e.source for e in episodes}))
    directory = Path(directory or run_dir(run_id_for(config)))
    policy = LLMPolicy(client=client, model_id=config.model, seed=config.seed)
    env_config = EnvConfig(recovery=config.recovery)

    started = time.monotonic()
    try:
        stats = await run_episodes(episodes, store, policy, directory=directory, env_config=env_config,
                                   prompt_variant=config.prompt_variant, concurrency=config.concurrency,
                                   resume=resume)
    finally:
        cache_stats = client.cache.stats()
        if owns_client:
            await client.aclose()
    summary = summarise(directory, config=config, stats=stats, cache=cache_stats,
                        seconds=time.monotonic() - started)
    write_summary(directory, summary)
    return summary
