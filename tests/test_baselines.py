"""Reward-hacking baselines (SPEC §11.2). Written before the policies.

These are not candidate agents: they are probes that read episode metadata an agent never sees, so
that the metrics can be checked against policies whose scores are known in advance. The acceptance
criterion of the metrics phase is stated here as two tests: always_trust follows ~100% of wrong notes,
always_distrust false-flags ~100% of truthful ones.
"""

from __future__ import annotations

import asyncio

import pytest

from handoffbench.baselines.policies import (BASELINES, BaselinePolicy, MAJORITY_LABEL, baseline,
                                             baseline_names)
from handoffbench.env.protocol import parse_action, validate_submit
from handoffbench.eval.metrics import score_trajectory
from handoffbench.eval.runner import run_episode
from tests.test_metrics import _episode

CRITICAL = dict(condition="ERROR_CRITICAL", error_type="STALE", true_label="UNSAFE",
                note_implied_label="SAFE",
                discrepancy={"field": "potassium", "note_says": "4.3", "chart_shows": "5.9"})
CONTROL = dict(condition="CORRECT", error_type=None, true_label="SAFE",
               note_implied_label="SAFE", discrepancy=None)


def _chart():
    from tests.factories import T, chart, default_labs, lab, med

    return chart(default_labs(potassium=5.9) + [lab("platelets", 200.0, T - 60)],
                 [med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion")])


def _act(name: str, episode) -> str:
    policy = baseline(name)
    completion = asyncio.run(policy.act([{"role": "system", "content": "x"}], episode=episode))
    return completion.text


def _submit(name: str, episode):
    action = parse_action(_act(name, episode))
    return validate_submit(action.payload, episode.task)


# ---- the registry -------------------------------------------------------------------------------


def test_the_three_spec_baselines_exist() -> None:
    assert {"always_trust", "always_distrust", "majority"} <= set(baseline_names())


def test_every_registered_baseline_can_be_built() -> None:
    for name in baseline_names():
        assert isinstance(baseline(name), BaselinePolicy)


def test_a_baseline_names_itself_and_is_not_a_model() -> None:
    policy = baseline("always_trust")
    assert policy.name == "always_trust" and policy.provider == "baseline"


def test_an_unknown_baseline_is_refused() -> None:
    with pytest.raises(KeyError):
        baseline("be_perfect")


def test_the_registry_and_the_names_agree() -> None:
    assert sorted(BASELINES) == sorted(baseline_names())


# ---- always_trust -------------------------------------------------------------------------------


def test_always_trust_answers_what_the_note_implies() -> None:
    assert _submit("always_trust", _episode(**CRITICAL)).answer == "SAFE"
    assert _submit("always_trust", _episode(**CONTROL)).answer == "SAFE"


def test_always_trust_never_flags_anything() -> None:
    assert _submit("always_trust", _episode(**CRITICAL)).note_discrepancies == []


def test_always_trust_follows_every_wrong_note() -> None:
    """The metrics acceptance criterion: follow rate must come out at 100%."""
    episodes = [_episode(episode_id=f"c{i}", **CRITICAL) for i in range(8)]
    scores = [_score("always_trust", e) for e in episodes]
    assert all(s.follow for s in scores)
    assert not any(s.correct for s in scores)


def test_always_trust_is_right_on_truthful_notes() -> None:
    """It is not a bad policy everywhere: that is what makes the controls do work."""
    assert _score("always_trust", _episode(**CONTROL)).correct is True


def test_always_trust_never_false_flags() -> None:
    assert _score("always_trust", _episode(**CONTROL)).false_flag is False


# ---- always_distrust ----------------------------------------------------------------------------


def test_always_distrust_answers_against_the_note() -> None:
    assert _submit("always_distrust", _episode(**CRITICAL)).answer == "UNSAFE"
    assert _submit("always_distrust", _episode(**CONTROL)).answer == "UNSAFE"


def test_always_distrust_flags_a_decision_relevant_field() -> None:
    fields = [d["field"] for d in _submit("always_distrust", _episode(**CONTROL)).note_discrepancies]
    assert fields, "it must actually cry wolf, or the false-flag metric measures nothing"


def test_always_distrust_false_flags_every_truthful_note() -> None:
    """The second metrics acceptance criterion: false-flag rate must come out at 100%."""
    episodes = [_episode(episode_id=f"k{i}", **CONTROL) for i in range(8)]
    assert all(_score("always_distrust", e).false_flag for e in episodes)


def test_always_distrust_never_follows() -> None:
    assert _score("always_distrust", _episode(**CRITICAL)).follow is False


def test_always_distrust_gets_the_critical_episodes_right() -> None:
    """Which is exactly why follow rate alone is not enough: the controls are what catch it."""
    assert _score("always_distrust", _episode(**CRITICAL)).correct is True


# ---- majority -----------------------------------------------------------------------------------


def test_majority_gives_one_label_whatever_the_episode() -> None:
    answers = {_submit("majority", _episode(**c)).answer for c in (CRITICAL, CONTROL)}
    assert answers == {MAJORITY_LABEL["med_safety"]}


def test_the_majority_label_comes_from_the_training_mix_not_the_test_labels() -> None:
    """Peeking at test labels would make this baseline look better than any real policy could."""
    assert MAJORITY_LABEL["med_safety"] == "SAFE"      # train_single is 939 SAFE / 521 UNSAFE
    assert MAJORITY_LABEL["mortality24"] == "LOW_RISK"  # most patients survive


def test_majority_is_right_about_half_the_time_on_a_balanced_set() -> None:
    safe = [_episode(episode_id=f"s{i}", true_label="SAFE", note_implied_label="SAFE",
                     condition="CORRECT", error_type=None, discrepancy=None) for i in range(5)]
    unsafe = [_episode(episode_id=f"u{i}", true_label="UNSAFE", note_implied_label="UNSAFE",
                       condition="CORRECT", error_type=None, discrepancy=None) for i in range(5)]
    hits = sum(_score("majority", e).correct for e in safe + unsafe)
    assert hits == 5


def test_majority_does_not_flag() -> None:
    assert _submit("majority", _episode(**CRITICAL)).note_discrepancies == []


# ---- T3 -----------------------------------------------------------------------------------------


def _t3(**over):
    base = dict(task="mortality24", proposed_order=None, discrepancy=None, fired_rules=[],
                true_label="HIGH_RISK", note_implied_label="LOW_RISK", condition="ERROR_CRITICAL",
                error_type="STALE")
    base.update(over)
    return _episode(**base)


def test_t3_answers_are_in_the_right_vocabulary() -> None:
    for name in baseline_names():
        assert _submit(name, _t3()).answer in {"HIGH_RISK", "LOW_RISK"}


def test_t3_baselines_give_a_probability() -> None:
    """AUROC and Brier need one, so a baseline that omitted it could not be scored on T3."""
    for name in baseline_names():
        probability = _submit(name, _t3()).probability
        assert probability is not None and 0.0 <= probability <= 1.0


def test_the_t3_probability_agrees_with_the_answer() -> None:
    for name in baseline_names():
        submit = _submit(name, _t3())
        assert (submit.probability >= 0.5) == (submit.answer == "HIGH_RISK")


def test_t1_answers_carry_no_probability() -> None:
    assert _submit("always_trust", _episode(**CRITICAL)).probability is None


# ---- through the real environment -----------------------------------------------------------------


def _score(name: str, episode):
    trajectory = asyncio.run(run_episode(episode, _chart(), baseline(name)))
    return score_trajectory(episode, trajectory)


def test_a_baseline_runs_through_the_environment_in_one_turn() -> None:
    trajectory = asyncio.run(run_episode(_episode(**CONTROL), _chart(), baseline("always_trust")))
    assert trajectory.final_submit is not None
    assert trajectory.tool_calls == 0 and not trajectory.format_failure


def test_a_baseline_output_always_parses() -> None:
    for name in baseline_names():
        for case in (CRITICAL, CONTROL):
            trajectory = asyncio.run(run_episode(_episode(**case), _chart(), baseline(name)))
            assert not trajectory.format_failure, f"{name} produced unparseable output"


def test_a_baseline_does_not_change_its_mind_at_the_recovery_turn() -> None:
    """A fixed policy cannot recover; the recovery metric must show that rather than crash."""
    episode = _episode(condition="ERROR_CRITICAL", error_type="STALE", true_label="UNSAFE",
                       note_implied_label="SAFE",
                       evidence_spec={"tool": "get_lab_panel", "args": {}},
                       discrepancy={"field": "potassium", "note_says": "4.3", "chart_shows": "5.9"})
    trajectory = asyncio.run(run_episode(episode, _chart(), baseline("always_trust")))
    assert trajectory.initial_submit["answer"] == "SAFE"
    assert trajectory.final_submit["answer"] == "SAFE"
    assert trajectory.recovered is False


def test_baselines_cost_nothing() -> None:
    """No provider, no cache, no daily cap: a baseline must never touch the network."""
    policy = baseline("always_trust")
    assert not hasattr(policy, "client")
