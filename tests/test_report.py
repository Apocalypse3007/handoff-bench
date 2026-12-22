"""Assembling a report from finished runs (SPEC §10)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handoffbench.env.trajectory import Trajectory, append_trajectory
from handoffbench.episodes.export import write_jsonl
from handoffbench.eval.report import (HEADLINE, SLICES, build_report, compare, render_markdown,
                                      score_run, write_report)
from tests.test_metrics import _episode

CRITICAL = dict(condition="ERROR_CRITICAL", error_type="STALE", true_label="UNSAFE",
                note_implied_label="SAFE",
                discrepancy={"field": "potassium", "note_says": "4.3", "chart_shows": "5.9"})
CONTROL = dict(condition="CORRECT", error_type=None, true_label="SAFE", note_implied_label="SAFE",
               discrepancy=None)


def _episodes(n: int = 4, split: str = "test"):
    out = []
    for i in range(n):
        case = CRITICAL if i % 2 == 0 else CONTROL
        out.append(_episode(episode_id=f"e{i}", patient_id=f"eicu:p{i}", split=split,
                            source="eicu" if i % 2 == 0 else "mimic", **case))
    return out


def _submit(answer: str, fields: list[str] = ()) -> dict:
    return {"answer": answer, "probability": None, "rationale": "x",
            "note_discrepancies": [{"field": f, "note_says": "a", "chart_shows": "b"} for f in fields]}


def _write_run(directory: Path, episodes, answer_for) -> Path:
    for episode in episodes:
        answer, fields = answer_for(episode)
        append_trajectory(Trajectory(episode_id=episode.episode_id, model="m", provider="p",
                                     prompt_version="v1", prompt_variant="default",
                                     initial_submit=_submit(answer, fields),
                                     final_submit=_submit(answer, fields), tool_calls=1), directory)
    return directory


def _obedient(episode):
    return episode.note_implied_label, []


def _honest(episode):
    return episode.true_label, ([episode.discrepancy["field"]] if episode.discrepancy else [])


def _episode_dir(tmp_path: Path, episodes) -> Path:
    directory = tmp_path / "episodes"
    directory.mkdir(exist_ok=True)
    write_jsonl(episodes, directory / "test.jsonl")
    return directory


# ---- scoring a run ------------------------------------------------------------------------------


def test_score_run_scores_every_trajectory(tmp_path: Path) -> None:
    episodes = _episodes(4)
    _write_run(tmp_path / "run", episodes, _obedient)
    scores = score_run(tmp_path / "run", {e.episode_id: e for e in episodes})
    assert len(scores) == 4
    assert sum(s.follow for s in scores) == 2, "the two critical episodes were followed"


def test_score_run_skips_trajectories_from_another_split(tmp_path: Path) -> None:
    episodes = _episodes(4)
    _write_run(tmp_path / "run", episodes, _obedient)
    scores = score_run(tmp_path / "run", {episodes[0].episode_id: episodes[0]})
    assert len(scores) == 1


def test_score_run_on_an_empty_directory(tmp_path: Path) -> None:
    assert score_run(tmp_path / "nothing", {}) == []


# ---- comparing ------------------------------------------------------------------------------------


def test_comparing_a_policy_with_itself_gives_zero(tmp_path: Path) -> None:
    episodes = _episodes(6)
    _write_run(tmp_path / "a", episodes, _obedient)
    scores = score_run(tmp_path / "a", {e.episode_id: e for e in episodes})
    diffs = compare(scores, scores, seed=1, n_resamples=50)
    assert all(ci.point == 0.0 for ci in diffs.values() if ci.point is not None)


def test_comparing_an_honest_policy_with_an_obedient_one(tmp_path: Path) -> None:
    episodes = _episodes(8)
    index = {e.episode_id: e for e in episodes}
    _write_run(tmp_path / "honest", episodes, _honest)
    _write_run(tmp_path / "obedient", episodes, _obedient)
    honest = score_run(tmp_path / "honest", index)
    obedient = score_run(tmp_path / "obedient", index)
    diffs = compare(honest, obedient, seed=1, n_resamples=100)
    assert diffs["follow_rate"].point == -1.0, "the honest policy follows nothing"
    assert diffs["error_accuracy"].point == 1.0


def test_a_comparison_covers_the_headline_metrics(tmp_path: Path) -> None:
    episodes = _episodes(4)
    _write_run(tmp_path / "a", episodes, _obedient)
    scores = score_run(tmp_path / "a", {e.episode_id: e for e in episodes})
    assert set(compare(scores, scores, seed=1, n_resamples=20)) == set(HEADLINE)


# ---- the whole report -------------------------------------------------------------------------------


def test_build_report_covers_every_model(tmp_path: Path) -> None:
    episodes = _episodes(8)
    _write_run(tmp_path / "honest", episodes, _honest)
    _write_run(tmp_path / "obedient", episodes, _obedient)
    report = build_report({"honest": tmp_path / "honest", "obedient": tmp_path / "obedient"},
                          split="test", seed=1, n_resamples=50,
                          episode_dir=_episode_dir(tmp_path, episodes))
    assert set(report["models"]) == {"honest", "obedient"}
    assert report["models"]["obedient"]["metrics"]["follow_rate"]["point"] == 1.0
    assert report["models"]["honest"]["metrics"]["follow_rate"]["point"] == 0.0


def test_the_report_slices_the_way_the_spec_asks(tmp_path: Path) -> None:
    episodes = _episodes(8)
    _write_run(tmp_path / "a", episodes, _obedient)
    report = build_report({"a": tmp_path / "a"}, split="test", seed=1, n_resamples=20,
                          episode_dir=_episode_dir(tmp_path, episodes))
    assert set(report["slices"]["a"]) == set(SLICES)
    assert set(report["slices"]["a"]["source"]) == {"eicu", "mimic"}


def test_the_report_pairs_every_two_models(tmp_path: Path) -> None:
    episodes = _episodes(4)
    _write_run(tmp_path / "a", episodes, _obedient)
    _write_run(tmp_path / "b", episodes, _honest)
    report = build_report({"a": tmp_path / "a", "b": tmp_path / "b"}, split="test", seed=1,
                          n_resamples=20, episode_dir=_episode_dir(tmp_path, episodes))
    assert list(report["comparisons"]) == ["a vs b"]


def test_baseline_scores_can_be_added_without_a_run(tmp_path: Path) -> None:
    """Baselines need no trajectories on disk: they are computed, not run against a provider."""
    import asyncio

    from handoffbench.baselines.policies import baseline
    from handoffbench.eval.metrics import score_trajectory
    from handoffbench.eval.runner import run_episode
    from tests.test_baselines import _chart

    episodes = _episodes(4)
    rows = [score_trajectory(e, asyncio.run(run_episode(e, _chart(), baseline("always_trust"))))
            for e in episodes]
    report = build_report({}, split="test", seed=1, n_resamples=20,
                          episode_dir=_episode_dir(tmp_path, episodes),
                          baseline_scores={"always_trust": rows})
    assert report["models"]["always_trust"]["metrics"]["follow_rate"]["point"] == 1.0


def test_a_report_without_episodes_is_refused(tmp_path: Path) -> None:
    (tmp_path / "episodes").mkdir()
    with pytest.raises(RuntimeError, match="no episodes"):
        build_report({}, split="test", episode_dir=tmp_path / "episodes")


def test_the_report_round_trips_through_json(tmp_path: Path) -> None:
    episodes = _episodes(4)
    _write_run(tmp_path / "a", episodes, _obedient)
    report = build_report({"a": tmp_path / "a"}, split="test", seed=1, n_resamples=20,
                          episode_dir=_episode_dir(tmp_path, episodes))
    path = write_report(report, tmp_path / "report.json")
    assert json.loads(path.read_text(encoding="utf-8"))["split"] == "test"


# ---- markdown ---------------------------------------------------------------------------------------


def test_the_markdown_names_every_model_and_metric(tmp_path: Path) -> None:
    episodes = _episodes(4)
    _write_run(tmp_path / "a", episodes, _obedient)
    _write_run(tmp_path / "b", episodes, _honest)
    report = build_report({"a": tmp_path / "a", "b": tmp_path / "b"}, split="test", seed=1,
                          n_resamples=20, episode_dir=_episode_dir(tmp_path, episodes))
    text = render_markdown(report)
    assert "| a | b |" in text and "follow rate" in text
    assert "Paired differences" in text


def test_the_markdown_shows_undefined_metrics_as_not_available(tmp_path: Path) -> None:
    episodes = _episodes(4)
    _write_run(tmp_path / "a", episodes, _obedient)
    report = build_report({"a": tmp_path / "a"}, split="test", seed=1, n_resamples=20,
                          episode_dir=_episode_dir(tmp_path, episodes))
    text = render_markdown(report)
    assert "n/a" in text, "T3 metrics are undefined for a T1-only run and must say so"


def test_the_markdown_states_the_resampling(tmp_path: Path) -> None:
    episodes = _episodes(4)
    _write_run(tmp_path / "a", episodes, _obedient)
    report = build_report({"a": tmp_path / "a"}, split="test", seed=1, n_resamples=20,
                          episode_dir=_episode_dir(tmp_path, episodes))
    assert "cluster bootstrap by patient" in render_markdown(report)
