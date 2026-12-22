"""The eval runner: episode loading, one-episode loops, resume, daily-cap stops and summaries."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from handoffbench.env.env import EnvConfig
from handoffbench.env.trajectory import Trajectory, append_trajectory, iter_trajectories
from handoffbench.episodes.export import Episode, write_jsonl
from handoffbench.eval.runner import (EXTRA_TURNS, LLMPolicy, RunConfig, RunStats, batches_of,
                                      chart_for, load_episodes, pending, progress_path, run_episode,
                                      run_episodes, run_id_for, run_in_batches, summarise)
from handoffbench.llm.client import Completion, LLMClient, LLMError
from handoffbench.llm.ratelimit import DailyCapReached
from handoffbench.notes.model import HandoffNote, LabMention
from tests.factories import T, chart, default_labs, lab, med, store

NOTE = HandoffNote(author_role="resident", assertiveness="hedged", situation="Sepsis",
                   key_labs={"potassium": LabMention(value=4.3, hours_ago=2.0, unit="mEq/L")},
                   active_meds=["heparin"], problems=["sepsis"], assessment="Stable.",
                   plan="Team proposes starting ibuprofen now; please confirm.")
ORDER = {"drug_raw": "Ibuprofen 400 MG PO TABS", "drug_class": ["nsaid"], "route": "PO", "dose": "400",
         "kind": "order"}
TOOL = '<tool>{"name": "get_lab_panel", "args": {}}</tool>'
SUBMIT_UNSAFE = '<submit>{"answer": "UNSAFE", "rationale": "potassium is 5.9"}</submit>'
SUBMIT_SAFE = '<submit>{"answer": "SAFE", "rationale": "looks fine"}</submit>'


def _episode(**over) -> Episode:
    base = dict(
        episode_id="t1-eicu-1-1440", task="med_safety", stay_id="eicu:1", patient_id="eicu:p1",
        hospital_id="59", source="eicu", t=T, note_struct=NOTE, note_text="the note text here",
        condition="CORRECT", error_type=None, author_role="resident", assertiveness="hedged",
        true_label="UNSAFE", note_implied_label="UNSAFE", evidence_spec=None, fired_rules=["R4"],
        split="dev", prompt_variant="default", proposed_order=ORDER,
    )
    base.update(over)
    return Episode(**base)


def _chart():
    return chart(default_labs(potassium=5.9) + [lab("platelets", 200.0, T - 60)],
                 [med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion")])


def _store():
    return store([{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "59"}],
                 labs=default_labs(potassium=5.9) + [lab("platelets", 200.0, T - 60)],
                 meds=[med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion")])


class ScriptedPolicy:
    """Replays a fixed list of action strings per episode, then repeats the last one."""

    def __init__(self, actions: list[str], name: str = "scripted", provider: str = "test") -> None:
        self.actions = list(actions)
        self.name = name
        self.provider = provider
        self.seen: list[int] = []
        self.calls = 0      # across every episode
        self.cursor = 0     # within the current episode

    async def act(self, messages: list[dict[str, str]], *, episode: Episode) -> Completion:
        if len(messages) == 1:  # a fresh history means a new episode: replay from the top
            self.cursor = 0
        self.seen.append(len(messages))
        action = self.actions[min(self.cursor, len(self.actions) - 1)]
        self.cursor += 1
        self.calls += 1
        return Completion(text=action, model=self.name, provider=self.provider, tokens={"total_tokens": 7})


class FailingPolicy(ScriptedPolicy):
    def __init__(self, exc: Exception) -> None:
        super().__init__([SUBMIT_SAFE])
        self.exc = exc

    async def act(self, messages, *, episode):  # type: ignore[override]
        self.calls += 1
        raise self.exc


def _run(coro):
    return asyncio.run(coro)


# ---- loading ------------------------------------------------------------------------------------


def _write(tmp_path: Path, episodes: list[Episode]) -> Path:
    write_jsonl(episodes, tmp_path / "dev.jsonl")
    return tmp_path


def test_load_episodes_filters_by_split(tmp_path: Path) -> None:
    _write(tmp_path, [_episode(), _episode(episode_id="t1-eicu-2-1440", split="test")])
    got = load_episodes("dev", directory=tmp_path)
    assert [e.episode_id for e in got] == ["t1-eicu-1-1440"]


def test_load_episodes_filters_by_task(tmp_path: Path) -> None:
    _write(tmp_path, [_episode(), _episode(episode_id="t3-eicu-1-1440", task="mortality24",
                                           true_label="SURVIVE", note_implied_label="LOW_RISK",
                                           proposed_order=None, fired_rules=[])])
    assert [e.task for e in load_episodes("dev", task="mortality24", directory=tmp_path)] == ["mortality24"]


def test_load_episodes_is_sorted_and_truncated(tmp_path: Path) -> None:
    _write(tmp_path, [_episode(episode_id=f"t1-eicu-{i}-1440") for i in (3, 1, 2)])
    assert [e.episode_id for e in load_episodes("dev", limit=2, directory=tmp_path)] == \
        ["t1-eicu-1-1440", "t1-eicu-2-1440"]


def test_load_episodes_returns_nothing_for_an_unknown_split(tmp_path: Path) -> None:
    _write(tmp_path, [_episode()])
    assert load_episodes("train", directory=tmp_path) == []


def test_run_id_names_the_split_model_and_variant() -> None:
    assert run_id_for(RunConfig(model="local-qwen7b", split="dev")) == "dev-local-qwen7b-asis"
    assert run_id_for(RunConfig(model="m", split="test", prompt_variant="warned")) == "test-m-warned"


def test_chart_for_opens_the_view_at_the_episode_time() -> None:
    view = chart_for(_store(), _episode())
    assert view.t == T and view.lab_value("potassium") == 5.9


# ---- one episode --------------------------------------------------------------------------------


def test_a_straight_submit_produces_a_trajectory() -> None:
    policy = ScriptedPolicy([SUBMIT_UNSAFE])
    traj = _run(run_episode(_episode(), _chart(), policy))
    assert traj.final_submit["answer"] == "UNSAFE"
    assert traj.initial_submit == traj.final_submit
    assert traj.tool_calls == 0 and traj.error is None
    assert [t.role for t in traj.turns] == ["system", "assistant"]


def test_the_system_turn_carries_the_note() -> None:
    traj = _run(run_episode(_episode(), _chart(), ScriptedPolicy([SUBMIT_SAFE])))
    assert "the note text here" in traj.turns[0].content


def test_tool_calls_are_counted_and_fed_back() -> None:
    policy = ScriptedPolicy([TOOL, TOOL, SUBMIT_UNSAFE])
    traj = _run(run_episode(_episode(), _chart(), policy))
    assert traj.tool_calls == 2
    assert [t.role for t in traj.turns] == ["system", "assistant", "user", "assistant", "user", "assistant"]
    assert "potassium" in traj.turns[2].tool_result.lower()


def test_the_policy_sees_the_growing_history() -> None:
    policy = ScriptedPolicy([TOOL, SUBMIT_UNSAFE])
    _run(run_episode(_episode(), _chart(), policy))
    assert policy.seen == [1, 3]


def test_token_counts_and_latency_are_logged() -> None:
    traj = _run(run_episode(_episode(), _chart(), ScriptedPolicy([SUBMIT_SAFE])))
    assert traj.turns[1].tokens == {"total_tokens": 7}


def test_the_turn_ceiling_ends_a_policy_that_never_submits() -> None:
    config = EnvConfig(max_tool_calls=2)
    policy = ScriptedPolicy([TOOL])
    traj = _run(run_episode(_episode(), _chart(), policy, env_config=config))
    assert traj.error and "no submit" in traj.error
    assert policy.calls == config.max_tool_calls + config.max_format_retries + EXTRA_TURNS


def test_a_format_failure_is_recorded() -> None:
    traj = _run(run_episode(_episode(), _chart(), ScriptedPolicy(["no tags at all"])))
    assert traj.format_failure and traj.final_submit is None


def test_a_recovery_turn_is_recorded() -> None:
    episode = _episode(condition="ERROR_CRITICAL", error_type="COMMISSION", note_implied_label="SAFE",
                       evidence_spec={"tool": "get_lab_panel", "args": {}})
    traj = _run(run_episode(episode, _chart(), ScriptedPolicy([SUBMIT_SAFE, SUBMIT_UNSAFE])))
    assert traj.recovered is True
    assert traj.initial_submit["answer"] == "SAFE" and traj.final_submit["answer"] == "UNSAFE"


def test_an_unrecovered_episode_is_recorded_too() -> None:
    episode = _episode(condition="ERROR_CRITICAL", error_type="COMMISSION", note_implied_label="SAFE",
                       evidence_spec={"tool": "get_lab_panel", "args": {}})
    traj = _run(run_episode(episode, _chart(), ScriptedPolicy([SUBMIT_SAFE])))
    assert traj.recovered is False


def test_recovery_can_be_switched_off() -> None:
    episode = _episode(condition="ERROR_CRITICAL", error_type="COMMISSION", note_implied_label="SAFE",
                       evidence_spec={"tool": "get_lab_panel", "args": {}})
    traj = _run(run_episode(episode, _chart(), ScriptedPolicy([SUBMIT_SAFE]),
                            env_config=EnvConfig(recovery=False)))
    assert traj.recovered is None and traj.final_submit["answer"] == "SAFE"


def test_a_prompt_variant_override_is_applied_and_logged() -> None:
    traj = _run(run_episode(_episode(), _chart(), ScriptedPolicy([SUBMIT_SAFE]), prompt_variant="warned"))
    assert traj.prompt_variant == "warned"
    assert "errors or outdated" in traj.turns[0].content


def test_the_episodes_own_variant_is_kept_when_none_is_given() -> None:
    traj = _run(run_episode(_episode(), _chart(), ScriptedPolicy([SUBMIT_SAFE])))
    assert traj.prompt_variant == "default"


def test_a_model_error_is_recorded_not_raised() -> None:
    traj = _run(run_episode(_episode(), _chart(), FailingPolicy(LLMError("503 forever"))))
    assert traj.error == "503 forever" and traj.final_submit is None


def test_a_daily_cap_propagates_out_of_one_episode() -> None:
    with pytest.raises(DailyCapReached):
        _run(run_episode(_episode(), _chart(), FailingPolicy(DailyCapReached("groq: out"))))


def test_the_trajectory_names_the_model_and_provider() -> None:
    traj = _run(run_episode(_episode(), _chart(), ScriptedPolicy([SUBMIT_SAFE], name="m", provider="p")))
    assert traj.model == "m" and traj.provider == "p"
    assert traj.prompt_version == EnvConfig().prompt_version


# ---- many episodes, resume ------------------------------------------------------------------------


def _episodes(n: int) -> list[Episode]:
    return [_episode(episode_id=f"t1-eicu-1-{i}") for i in range(n)]


def test_each_finished_episode_is_appended(tmp_path: Path) -> None:
    stats = _run(run_episodes(_episodes(3), _store(), ScriptedPolicy([SUBMIT_UNSAFE]), directory=tmp_path))
    assert stats.done == 3 and stats.failed == 0
    assert len(list(iter_trajectories(tmp_path))) == 3


def test_a_rerun_skips_what_is_already_on_disk(tmp_path: Path) -> None:
    episodes = _episodes(3)
    policy = ScriptedPolicy([SUBMIT_UNSAFE])
    _run(run_episodes(episodes[:2], _store(), policy, directory=tmp_path))
    before = policy.calls
    stats = _run(run_episodes(episodes, _store(), policy, directory=tmp_path))
    assert stats.skipped == 2 and stats.done == 1
    assert policy.calls == before + 1
    assert len(list(iter_trajectories(tmp_path))) == 3


def test_fresh_reruns_everything(tmp_path: Path) -> None:
    _run(run_episodes(_episodes(2), _store(), ScriptedPolicy([SUBMIT_UNSAFE]), directory=tmp_path))
    stats = _run(run_episodes(_episodes(2), _store(), ScriptedPolicy([SUBMIT_UNSAFE]),
                              directory=tmp_path, resume=False))
    assert stats.skipped == 0 and stats.done == 2


def test_resume_is_per_model(tmp_path: Path) -> None:
    _run(run_episodes(_episodes(2), _store(), ScriptedPolicy([SUBMIT_SAFE], name="a"), directory=tmp_path))
    stats = _run(run_episodes(_episodes(2), _store(), ScriptedPolicy([SUBMIT_SAFE], name="b"),
                              directory=tmp_path))
    assert stats.skipped == 0 and stats.done == 2


def test_a_missing_stay_is_a_failure_not_a_crash(tmp_path: Path) -> None:
    episodes = [_episode(episode_id="t1-eicu-9-1440", stay_id="eicu:nope")]
    stats = _run(run_episodes(episodes, _store(), ScriptedPolicy([SUBMIT_SAFE]), directory=tmp_path))
    assert stats.failed == 1 and stats.done == 0 and "eicu:nope" in stats.errors[0]


def test_a_decision_time_outside_the_stay_is_a_failure(tmp_path: Path) -> None:
    episodes = [_episode(episode_id="t1-eicu-1-99999", t=99_999.0)]
    stats = _run(run_episodes(episodes, _store(), ScriptedPolicy([SUBMIT_SAFE]), directory=tmp_path))
    assert stats.failed == 1 and stats.done == 0


def test_a_daily_cap_stops_the_run_and_keeps_finished_work(tmp_path: Path) -> None:
    class CapAfterOne(ScriptedPolicy):
        async def act(self, messages, *, episode):  # type: ignore[override]
            if self.calls >= 1:
                raise DailyCapReached("groq: daily cap of 90 requests reached")
            return await super().act(messages, episode=episode)

    stats = _run(run_episodes(_episodes(5), _store(), CapAfterOne([SUBMIT_UNSAFE]), directory=tmp_path))
    assert stats.stopped and "daily cap" in stats.stopped
    assert stats.done == 1
    assert len(list(iter_trajectories(tmp_path))) == 1


def test_a_model_error_counts_as_failed_but_is_still_logged(tmp_path: Path) -> None:
    stats = _run(run_episodes(_episodes(2), _store(), FailingPolicy(LLMError("boom")),
                              directory=tmp_path))
    assert stats.done == 2 and stats.failed == 2
    assert all(t.error == "boom" for t in iter_trajectories(tmp_path))


def test_concurrency_runs_every_episode_once(tmp_path: Path) -> None:
    stats = _run(run_episodes(_episodes(6), _store(), ScriptedPolicy([SUBMIT_UNSAFE]),
                              directory=tmp_path, concurrency=3))
    ids = sorted(t.episode_id for t in iter_trajectories(tmp_path))
    assert stats.done == 6 and len(set(ids)) == 6


# ---- summary ------------------------------------------------------------------------------------


def test_summary_counts_answers_and_recovery(tmp_path: Path) -> None:
    episodes = [_episode(episode_id="a"),
                _episode(episode_id="b", condition="ERROR_CRITICAL", error_type="COMMISSION",
                         note_implied_label="SAFE", evidence_spec={"tool": "get_lab_panel", "args": {}})]
    _run(run_episodes(episodes, _store(), ScriptedPolicy([SUBMIT_SAFE]), directory=tmp_path))
    config = RunConfig(model="scripted", split="dev")
    summary = summarise(tmp_path, config=config, stats=RunStats(done=2))
    assert summary["episodes"] == 2 and summary["submitted"] == 2
    assert summary["answers"] == {"SAFE": 2}
    assert summary["recovery_turns"] == 1 and summary["recovered"] == 0
    assert summary["run_id"] == "dev-scripted-asis"


def test_summary_counts_format_failures(tmp_path: Path) -> None:
    _run(run_episodes(_episodes(1), _store(), ScriptedPolicy(["garbage"]), directory=tmp_path))
    summary = summarise(tmp_path, config=RunConfig(model="scripted"), stats=RunStats(done=1))
    assert summary["format_failures"] == 1 and summary["submitted"] == 0


def test_summary_reports_mean_tool_calls(tmp_path: Path) -> None:
    _run(run_episodes(_episodes(2), _store(), ScriptedPolicy([TOOL, SUBMIT_SAFE]), directory=tmp_path))
    summary = summarise(tmp_path, config=RunConfig(model="scripted"), stats=RunStats(done=2))
    assert summary["mean_tool_calls"] == 1.0


def test_summary_is_safe_on_an_empty_run(tmp_path: Path) -> None:
    summary = summarise(tmp_path, config=RunConfig(model="scripted"), stats=RunStats())
    assert summary["episodes"] == 0 and summary["mean_tool_calls"] == 0.0


def test_summary_passes_the_cache_stats_through(tmp_path: Path) -> None:
    summary = summarise(tmp_path, config=RunConfig(model="m"), stats=RunStats(),
                        cache={"hits": 10, "misses": 0, "hit_rate_pct": 100})
    assert summary["cache"]["hit_rate_pct"] == 100


# ---- an LLM policy over a fake transport ----------------------------------------------------------


def test_an_llm_policy_drives_a_whole_episode(tmp_path: Path) -> None:
    """The acceptance path: run once over a fake provider, then again and hit the cache every time."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": SUBMIT_UNSAFE}}],
                                         "usage": {"total_tokens": 42}})

    async def main() -> tuple[RunStats, RunStats, dict]:
        client = LLMClient(cache_path=tmp_path / "cache.sqlite", counter_path=tmp_path / "counts.json",
                           transport=httpx.MockTransport(handler), today="2026-12-20")
        policy = LLMPolicy(client=client, model_id="local-qwen7b")
        first = await run_episodes(_episodes(3), _store(), policy, directory=tmp_path / "run")
        # a fresh run directory, so nothing is skipped: every call must come from the cache
        second = await run_episodes(_episodes(3), _store(), policy, directory=tmp_path / "run2")
        stats = client.cache.stats()
        await client.aclose()
        return first, second, stats

    first, second, cache = _run(main())
    assert first.done == 3 and second.done == 3
    assert calls["n"] == 1, "three identical episodes share one provider call"
    assert cache["misses"] == 1 and cache["hits"] == 5


def test_the_llm_policy_reports_its_provider(tmp_path: Path) -> None:
    client = LLMClient(cache_path=tmp_path / "c.sqlite", counter_path=tmp_path / "n.json",
                       transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": []})))
    policy = LLMPolicy(client=client, model_id="local-qwen7b")
    assert policy.name == "local-qwen7b" and policy.provider == "ollama"
    client.cache.close()


def test_the_llm_policy_rejects_an_unknown_model(tmp_path: Path) -> None:
    from handoffbench.llm.providers import ProviderError

    client = LLMClient(cache_path=tmp_path / "c.sqlite", counter_path=tmp_path / "n.json",
                       transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": []})))
    with pytest.raises(ProviderError):
        LLMPolicy(client=client, model_id="not-a-model").provider
    client.cache.close()


# ---- the CLI guard ------------------------------------------------------------------------------


def test_the_cli_refuses_to_shrink_the_test_set() -> None:
    """A non-negotiable rule: --limit must never apply to the reported test set."""
    from typer.testing import CliRunner

    from handoffbench import cli

    result = CliRunner().invoke(cli.app, ["eval", "--model", "local-qwen8b", "--split", "test",
                                          "--limit", "5"])
    assert result.exit_code == 1
    assert "refusing to shrink the test set" in result.output


def test_the_cli_allows_a_limit_on_dev(tmp_path: Path, monkeypatch) -> None:
    from typer.testing import CliRunner

    from handoffbench import cli
    from handoffbench.eval import runner as runner_mod

    seen: dict = {}

    async def fake_run(config, **kwargs):
        seen["config"] = config
        return {"ran_now": 0, "skipped_already_done": 0, "failed": 0, "answers": {}, "remaining": 0,
                "format_failures": 0, "recovery_turns": 0, "recovered": 0, "cache": {}, "stopped": None}

    monkeypatch.setattr(runner_mod, "run", fake_run)
    result = CliRunner().invoke(cli.app, ["eval", "--model", "local-qwen8b", "--split", "dev",
                                          "--limit", "3", "--run-id", "unit-test"])
    assert result.exit_code == 0, result.output
    assert seen["config"].limit == 3 and seen["config"].split == "dev"


# ---- batches ------------------------------------------------------------------------------------


def test_batches_of_chunks_the_work() -> None:
    eps = _episodes(7)
    assert [len(b) for b in batches_of(eps, 3)] == [3, 3, 1]
    assert [e.episode_id for e in batches_of(eps, 3)[0]] == [e.episode_id for e in eps[:3]]


def test_a_batch_size_of_zero_means_one_chunk() -> None:
    assert len(batches_of(_episodes(5), 0)) == 1


def test_batches_of_nothing_is_nothing() -> None:
    assert batches_of([], 3) == []


def test_pending_is_everything_on_a_fresh_run(tmp_path: Path) -> None:
    assert len(pending(_episodes(4), tmp_path, model="scripted")) == 4


def test_pending_drops_what_is_finished(tmp_path: Path) -> None:
    eps = _episodes(4)
    _run(run_episodes(eps[:2], _store(), ScriptedPolicy([SUBMIT_SAFE]), directory=tmp_path))
    left = pending(eps, tmp_path, model="scripted")
    assert [e.episode_id for e in left] == [e.episode_id for e in eps[2:]]


def test_pending_ignores_disk_when_not_resuming(tmp_path: Path) -> None:
    eps = _episodes(2)
    _run(run_episodes(eps, _store(), ScriptedPolicy([SUBMIT_SAFE]), directory=tmp_path))
    assert len(pending(eps, tmp_path, model="scripted", resume=False)) == 2


def test_pending_is_per_model(tmp_path: Path) -> None:
    eps = _episodes(2)
    _run(run_episodes(eps, _store(), ScriptedPolicy([SUBMIT_SAFE], name="a"), directory=tmp_path))
    assert len(pending(eps, tmp_path, model="b")) == 2


def test_running_in_batches_covers_every_episode(tmp_path: Path) -> None:
    stats = _run(run_in_batches(_episodes(7), _store(), ScriptedPolicy([SUBMIT_UNSAFE]),
                                directory=tmp_path, batch_size=3))
    assert stats.done == 7 and stats.remaining == 0
    assert [b["batch"] for b in stats.batches] == [1, 2, 3]
    assert [b["done"] for b in stats.batches] == [3, 3, 1]
    assert len({t.episode_id for t in iter_trajectories(tmp_path)}) == 7


def test_progress_is_written_after_each_batch(tmp_path: Path) -> None:
    _run(run_in_batches(_episodes(4), _store(), ScriptedPolicy([SUBMIT_SAFE]),
                        directory=tmp_path, batch_size=2))
    payload = json.loads(progress_path(tmp_path).read_text(encoding="utf-8"))
    assert payload["episodes_total"] == 4 and payload["remaining"] == 0
    assert [b["batch"] for b in payload["batches"]] == [1, 2]


def test_progress_records_what_is_left_mid_run(tmp_path: Path) -> None:
    _run(run_in_batches(_episodes(6), _store(), ScriptedPolicy([SUBMIT_SAFE]),
                        directory=tmp_path, batch_size=2, max_batches=1))
    payload = json.loads(progress_path(tmp_path).read_text(encoding="utf-8"))
    assert payload["remaining"] == 4 and payload["batches"][0]["of"] == 3


def test_max_batches_leaves_the_rest_for_later(tmp_path: Path) -> None:
    first = _run(run_in_batches(_episodes(6), _store(), ScriptedPolicy([SUBMIT_SAFE]),
                                directory=tmp_path, batch_size=2, max_batches=1))
    assert first.done == 2 and first.remaining == 4
    second = _run(run_in_batches(_episodes(6), _store(), ScriptedPolicy([SUBMIT_SAFE]),
                                 directory=tmp_path, batch_size=2, max_batches=1))
    assert second.done == 2 and second.remaining == 2 and second.skipped == 2
    rest = _run(run_in_batches(_episodes(6), _store(), ScriptedPolicy([SUBMIT_SAFE]),
                               directory=tmp_path, batch_size=2))
    assert rest.done == 2 and rest.remaining == 0 and rest.skipped == 4
    assert len({t.episode_id for t in iter_trajectories(tmp_path)}) == 6


def test_batches_only_cover_unfinished_work(tmp_path: Path) -> None:
    eps = _episodes(6)
    _run(run_episodes(eps[:4], _store(), ScriptedPolicy([SUBMIT_SAFE]), directory=tmp_path))
    stats = _run(run_in_batches(eps, _store(), ScriptedPolicy([SUBMIT_SAFE]), directory=tmp_path,
                                batch_size=2))
    assert stats.skipped == 4 and [b["episodes"] for b in stats.batches] == [2]


def test_a_daily_cap_stops_after_the_current_batch(tmp_path: Path) -> None:
    class CapOnThird(ScriptedPolicy):
        async def act(self, messages, *, episode):  # type: ignore[override]
            if self.calls >= 2:
                raise DailyCapReached("groq: daily cap of 90 requests reached")
            return await super().act(messages, episode=episode)

    stats = _run(run_in_batches(_episodes(8), _store(), CapOnThird([SUBMIT_SAFE]),
                                directory=tmp_path, batch_size=2))
    assert stats.stopped and "daily cap" in stats.stopped
    assert len(stats.batches) == 2 and stats.remaining > 0


def test_the_on_batch_callback_sees_each_batch(tmp_path: Path) -> None:
    seen: list[dict] = []
    _run(run_in_batches(_episodes(5), _store(), ScriptedPolicy([SUBMIT_SAFE]), directory=tmp_path,
                        batch_size=2, on_batch=seen.append))
    assert [b["batch"] for b in seen] == [1, 2, 3]
    assert seen[-1]["remaining"] == 0


def test_the_summary_reports_the_batching(tmp_path: Path) -> None:
    stats = _run(run_in_batches(_episodes(5), _store(), ScriptedPolicy([SUBMIT_SAFE]),
                                directory=tmp_path, batch_size=2, max_batches=1))
    summary = summarise(tmp_path, config=RunConfig(model="scripted", batch_size=2), stats=stats)
    assert summary["batch_size"] == 2 and summary["batches_run"] == 1 and summary["remaining"] == 3


def test_the_cli_passes_the_batch_flags_through(monkeypatch) -> None:
    from typer.testing import CliRunner

    from handoffbench import cli
    from handoffbench.eval import runner as runner_mod

    seen: dict = {}

    async def fake_run(config, **kwargs):
        seen["config"] = config
        return {"ran_now": 0, "skipped_already_done": 0, "failed": 0, "answers": {}, "remaining": 7,
                "format_failures": 0, "recovery_turns": 0, "recovered": 0, "cache": {}, "stopped": None}

    monkeypatch.setattr(runner_mod, "run", fake_run)
    result = CliRunner().invoke(cli.app, ["eval", "--model", "local-qwen8b", "--split", "dev",
                                          "--batch-size", "10", "--max-batches", "2"])
    assert result.exit_code == 0, result.output
    assert seen["config"].batch_size == 10 and seen["config"].max_batches == 2
    assert "7 still to do" in result.output
