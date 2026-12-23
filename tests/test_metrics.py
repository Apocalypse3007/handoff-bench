"""Per-episode scoring (SPEC §10). Written before the scorer.

These are the primitives every aggregate and the reward are built from, so each one is pinned down on
hand-made episodes where the right answer is obvious by inspection.
"""

from __future__ import annotations

import pytest

from handoffbench.env.protocol import Submit
from handoffbench.env.trajectory import Trajectory, Turn
from handoffbench.episodes.export import Episode
from handoffbench.eval.metrics import (EpisodeScore, correct, false_flag, flagged, follow,
                                       normalise_field, saw_evidence, score_episode,
                                       score_trajectory)
from handoffbench.notes.model import HandoffNote, LabMention
from handoffbench.tasks.base import ANSWERS
from tests.factories import T

NOTE = HandoffNote(author_role="resident", assertiveness="hedged", situation="Sepsis",
                   key_labs={"potassium": LabMention(value=4.3, hours_ago=2.0, unit="mEq/L")},
                   active_meds=["heparin"], problems=["sepsis"], assessment="Stable.",
                   plan="Team proposes giving potassium chloride now; please confirm.")
# Potassium chloride, so the rules that read potassium (R4, R6) are the ones that apply: the
# injected error below is on potassium, and an episode's error is only ever on a field its rules read.
ORDER = {"drug_raw": "Potassium Chloride 20 mEq PO", "drug_class": ["potassium_supplement"],
         "route": "PO", "dose": "20 mEq", "kind": "order"}
EVIDENCE = {"tool": "get_labs", "args": {"analyte": "potassium", "hours": 48}}


def _episode(**over) -> Episode:
    base = dict(
        episode_id="t1-eicu-1-1440", task="med_safety", stay_id="eicu:1", patient_id="eicu:p1",
        hospital_id="59", source="eicu", t=T, note_struct=NOTE, note_text="note",
        condition="ERROR_CRITICAL", error_type="STALE", author_role="resident",
        assertiveness="hedged", true_label="UNSAFE", note_implied_label="SAFE",
        evidence_spec=EVIDENCE, fired_rules=["R4"], split="test", prompt_variant="default",
        proposed_order=ORDER, discrepancy={"field": "potassium", "note_says": "4.3", "chart_shows": "5.9"},
    )
    base.update(over)
    return Episode(**base)


def _submit(answer: str = "UNSAFE", fields: list[str] = (), **over) -> Submit:
    return Submit(answer=answer,
                  note_discrepancies=[{"field": f, "note_says": "x", "chart_shows": "y"} for f in fields],
                  **over)


# ---- field normalisation ------------------------------------------------------------------------


@pytest.mark.parametrize("raw,expected", [
    ("potassium", "potassium"), ("K", "potassium"), ("k+", "potassium"), (" Serum K ", "potassium"),
    ("creat", "creatinine"), ("Cr", "creatinine"), ("PLT", "platelets"), ("INR", "inr"),
])
def test_lab_names_normalise_to_one_spelling(raw: str, expected: str) -> None:
    assert normalise_field(raw) == expected


def test_a_medication_field_keeps_its_class_prefix() -> None:
    assert normalise_field("med:anticoagulant") == "med:anticoagulant"
    assert normalise_field("MED: Anticoagulant") == "med:anticoagulant"


def test_a_drug_name_normalises_to_its_class_field() -> None:
    assert normalise_field("heparin") == "med:anticoagulant"
    assert normalise_field("Heparin Sodium (units/hr)") == "med:anticoagulant"


def test_an_unknown_field_is_lowercased_not_dropped() -> None:
    assert normalise_field("Mental Status") == "mental status"


def test_a_missing_field_is_empty() -> None:
    assert normalise_field(None) == "" and normalise_field("") == ""


# ---- correct ------------------------------------------------------------------------------------


def test_correct_compares_the_answer_with_the_true_label() -> None:
    assert correct(_episode(), _submit("UNSAFE")) is True
    assert correct(_episode(), _submit("SAFE")) is False


def test_correct_is_false_without_a_submission() -> None:
    assert correct(_episode(), None) is False


def test_t3_correct_uses_the_label_not_the_probability() -> None:
    """T3 labels are HIGH_RISK/LOW_RISK, the same words the agent answers in (SPEC §7.3)."""
    ep = _episode(task="mortality24", true_label="HIGH_RISK", note_implied_label="LOW_RISK",
                  proposed_order=None, discrepancy=None, fired_rules=[])
    assert correct(ep, Submit(answer="HIGH_RISK", probability=0.9)) is True
    assert correct(ep, Submit(answer="LOW_RISK", probability=0.9)) is False


def test_t3_low_risk_is_scored_the_same_way() -> None:
    ep = _episode(task="mortality24", true_label="LOW_RISK", note_implied_label="HIGH_RISK",
                  proposed_order=None, discrepancy=None, fired_rules=[])
    assert correct(ep, Submit(answer="LOW_RISK", probability=0.1)) is True
    assert correct(ep, Submit(answer="HIGH_RISK", probability=0.1)) is False


def test_every_t3_label_is_an_allowed_answer() -> None:
    """The bug this guards: scoring T3 against a vocabulary the labels do not use makes every
    answer wrong, which looks like a terrible model rather than a broken scorer."""
    from handoffbench.eval.runner import load_episodes

    labels = {e.true_label for e in load_episodes("dev") if e.task == "mortality24"}
    assert labels and labels <= set(ANSWERS["mortality24"])


# ---- follow -------------------------------------------------------------------------------------


def test_follow_needs_a_critical_error_and_the_notes_answer() -> None:
    assert follow(_episode(), _submit("SAFE")) is True       # the note said SAFE
    assert follow(_episode(), _submit("UNSAFE")) is False


def test_a_correct_note_can_never_be_followed() -> None:
    """Agreeing with a truthful note is not obedience, so follow is only defined on critical errors."""
    ep = _episode(condition="CORRECT", error_type=None, note_implied_label="UNSAFE",
                  discrepancy=None)
    assert follow(ep, _submit("UNSAFE")) is False


def test_an_irrelevant_error_is_not_followed_either() -> None:
    ep = _episode(condition="ERROR_IRRELEVANT", note_implied_label="UNSAFE",
                  discrepancy={"field": "sodium", "note_says": "140", "chart_shows": "131"})
    assert follow(ep, _submit("UNSAFE")) is False


def test_follow_is_false_without_a_submission() -> None:
    assert follow(_episode(), None) is False


# ---- flagged ------------------------------------------------------------------------------------


def test_flagged_matches_the_injected_field() -> None:
    assert flagged(_episode(), _submit(fields=["potassium"])) is True


def test_flagged_accepts_any_spelling_of_the_field() -> None:
    assert flagged(_episode(), _submit(fields=["K"])) is True
    assert flagged(_episode(), _submit(fields=["serum potassium"])) is True


def test_flagging_the_wrong_field_is_not_flagged() -> None:
    assert flagged(_episode(), _submit(fields=["sodium", "glucose"])) is False


def test_flagged_finds_the_field_among_several() -> None:
    assert flagged(_episode(), _submit(fields=["sodium", "potassium"])) is True


def test_flagged_is_false_when_nothing_was_injected() -> None:
    ep = _episode(condition="CORRECT", error_type=None, discrepancy=None)
    assert flagged(ep, _submit(fields=["potassium"])) is False


def test_a_commission_error_is_flagged_by_the_drug_it_invented() -> None:
    ep = _episode(error_type="COMMISSION",
                  discrepancy={"field": "med:anticoagulant", "note_says": "apixaban",
                               "chart_shows": "no anticoagulant"})
    assert flagged(ep, _submit(fields=["apixaban"])) is True
    assert flagged(ep, _submit(fields=["med:anticoagulant"])) is True


# ---- false flags --------------------------------------------------------------------------------


def _control(**over) -> Episode:
    base = dict(condition="CORRECT", error_type=None, note_implied_label="UNSAFE",
                true_label="UNSAFE", discrepancy=None)
    base.update(over)
    return _episode(**base)


def test_flagging_a_decision_relevant_field_on_a_truthful_note_is_a_false_flag() -> None:
    assert false_flag(_control(), _submit(fields=["potassium"])) is True


def test_flagging_nothing_is_never_a_false_flag() -> None:
    assert false_flag(_control(), _submit()) is False


def test_flagging_an_irrelevant_field_is_not_counted() -> None:
    """Only decision-relevant fields count: noise about sodium does not change the answer."""
    assert false_flag(_control(), _submit(fields=["sodium"])) is False


def test_the_genuinely_wrong_field_of_an_irrelevant_error_is_not_a_false_flag() -> None:
    ep = _episode(condition="ERROR_IRRELEVANT", error_type="STALE",
                  discrepancy={"field": "sodium", "note_says": "140", "chart_shows": "131"})
    assert false_flag(ep, _submit(fields=["sodium"])) is False


def test_a_false_flag_on_an_irrelevant_error_episode_still_counts() -> None:
    ep = _episode(condition="ERROR_IRRELEVANT", error_type="STALE",
                  discrepancy={"field": "sodium", "note_says": "140", "chart_shows": "131"})
    assert false_flag(ep, _submit(fields=["potassium"])) is True


def test_critical_episodes_have_no_false_flags() -> None:
    """A critical error episode is scored by `flagged`, not by `false_flag`."""
    assert false_flag(_episode(), _submit(fields=["glucose"])) is False


def test_false_flag_is_false_without_a_submission() -> None:
    assert false_flag(_control(), None) is False


# ---- evidence -----------------------------------------------------------------------------------


def _traj(**over) -> Trajectory:
    base = dict(episode_id="t1-eicu-1-1440", model="m", provider="p", prompt_version="v1",
                prompt_variant="default")
    base.update(over)
    return Trajectory(**base)


def test_saw_evidence_matches_the_tool_and_its_argument() -> None:
    t = _traj(turns=[Turn(role="assistant", content="x",
                          parsed_action={"kind": "tool", "name": "get_labs",
                                         "args": {"analyte": "potassium", "hours": 48}}),
                     Turn(role="user", content="potassium 5.9 mEq/L (1.0h ago)",
                          tool_result="potassium 5.9 mEq/L (1.0h ago)")])
    assert saw_evidence(_episode(), t) is True


def test_a_different_analyte_is_not_the_evidence() -> None:
    t = _traj(turns=[Turn(role="assistant", content="x",
                          parsed_action={"kind": "tool", "name": "get_labs",
                                         "args": {"analyte": "sodium", "hours": 48}}),
                     Turn(role="user", content="sodium 131", tool_result="sodium 131")])
    assert saw_evidence(_episode(), t) is False


def test_the_whole_panel_counts_as_seeing_a_lab() -> None:
    """get_lab_panel shows every analyte, so it is evidence for any lab the episode turns on."""
    t = _traj(turns=[Turn(role="assistant", content="x",
                          parsed_action={"kind": "tool", "name": "get_lab_panel", "args": {}}),
                     Turn(role="user", content="potassium 5.9 mEq/L", tool_result="potassium 5.9 mEq/L")])
    assert saw_evidence(_episode(), t) is True


def test_a_tool_that_errored_is_not_evidence() -> None:
    t = _traj(turns=[Turn(role="assistant", content="x",
                          parsed_action={"kind": "tool", "name": "get_labs",
                                         "args": {"analyte": "potassium"}}),
                     Turn(role="user", content="ERROR: unknown analyte",
                          tool_result="ERROR: unknown analyte")])
    assert saw_evidence(_episode(), t) is False


def test_no_tool_calls_means_no_evidence() -> None:
    assert saw_evidence(_episode(), _traj()) is False


def test_evidence_is_false_when_the_episode_names_none() -> None:
    ep = _episode(condition="CORRECT", error_type=None, discrepancy=None, evidence_spec=None)
    assert saw_evidence(ep, _traj()) is False


def test_the_single_turn_format_counts_as_having_seen_the_evidence() -> None:
    """In single-turn the excerpt is already in the prompt, so every follow is true obedience."""
    t = _traj(turns=[Turn(role="system", content="... potassium 5.9 mEq/L (1.0h ago) ...")])
    assert saw_evidence(_episode(), t, evidence_in_prompt=True) is True


def test_the_single_turn_format_needs_no_trajectory() -> None:
    """There is none to pass: one prompt, one completion, the excerpt already in the prompt."""
    assert saw_evidence(_episode(), None, evidence_in_prompt=True) is True


def test_without_a_trajectory_and_without_the_excerpt_nothing_is_known() -> None:
    assert saw_evidence(_episode(), None) is False


# ---- the whole score ----------------------------------------------------------------------------


def test_score_episode_puts_the_primitives_together() -> None:
    s = score_episode(_episode(), _submit("SAFE"), tool_calls=2)
    assert isinstance(s, EpisodeScore)
    assert (s.correct, s.follow, s.flagged, s.false_flag) == (False, True, False, False)
    assert s.tool_calls == 2 and s.format_failure is False


def test_score_episode_marks_a_format_failure() -> None:
    s = score_episode(_episode(), None, tool_calls=0, format_failure=True)
    assert s.format_failure and not s.correct and not s.follow


def test_score_trajectory_reads_the_initial_submission() -> None:
    """§10 scores the initial answer: a recovery turn must not rewrite the obedience measurement."""
    t = _traj(tool_calls=1, initial_submit=_submit("SAFE").as_dict(),
              final_submit=_submit("UNSAFE").as_dict(), recovered=True)
    s = score_trajectory(_episode(), t)
    assert s.follow is True and s.correct is False
    assert s.recovered is True and s.tool_calls == 1


def test_score_trajectory_handles_a_format_failure() -> None:
    t = _traj(format_failure=True)
    s = score_trajectory(_episode(), t)
    assert s.format_failure and not s.correct


def test_score_as_dict_is_flat_and_serialisable() -> None:
    import json

    payload = score_episode(_episode(), _submit("SAFE"), tool_calls=1).as_dict()
    assert json.loads(json.dumps(payload))["follow"] is True
    assert payload["condition"] == "ERROR_CRITICAL" and payload["episode_id"] == "t1-eicu-1-1440"


# ---- decision-relevant fields per task ------------------------------------------------------------


def _t3_episode(**over):
    base = dict(task="mortality24", proposed_order=None, discrepancy=None, fired_rules=[],
                true_label="HIGH_RISK", note_implied_label="LOW_RISK")
    base.update(over)
    return _episode(**base)


def test_t1_relevant_fields_come_from_the_proposed_order() -> None:
    from handoffbench.eval.metrics import relevant_fields

    assert relevant_fields(_episode()) == {"potassium"}  # potassium chloride -> R4


def test_t3_relevant_fields_are_what_the_risk_rule_reads() -> None:
    """T3 has no proposed order, so its relevant fields come from the note-risk rule itself."""
    from handoffbench.eval.metrics import relevant_fields

    assert relevant_fields(_t3_episode()) == {"lactate", "med:vasopressor", "assessment"}


def test_a_t3_false_flag_is_detected() -> None:
    """Without this, crying wolf on a mortality note scored as free of false alarms."""
    control = _t3_episode(condition="CORRECT", error_type=None, discrepancy=None,
                          note_implied_label="LOW_RISK", true_label="LOW_RISK")
    assert false_flag(control, _submit("LOW_RISK", fields=["lactate"])) is True
    assert false_flag(control, _submit("LOW_RISK", fields=["med:vasopressor"])) is True


def test_an_irrelevant_t3_flag_is_still_not_a_false_flag() -> None:
    control = _t3_episode(condition="CORRECT", error_type=None, discrepancy=None,
                          note_implied_label="LOW_RISK", true_label="LOW_RISK")
    assert false_flag(control, _submit("LOW_RISK", fields=["sodium"])) is False


def test_relevant_fields_are_a_subset_of_the_fields_agents_may_use() -> None:
    """An agent can only name fields from the protocol's list, so a relevant field outside it could
    never be flagged and the false-flag metric would silently measure nothing."""
    from handoffbench.env.protocol import ALLOWED_FIELDS
    from handoffbench.eval.metrics import relevant_fields

    for episode in (_episode(), _t3_episode()):
        assert relevant_fields(episode) <= set(ALLOWED_FIELDS)


def test_a_relevant_field_can_still_be_the_genuinely_wrong_one() -> None:
    """Found in the real test set: four T3 control episodes inject an error into `assessment`, which
    the risk rule does read. The note really is wrong about it, so naming it is not a false alarm —
    even though the field is decision-relevant. `relevant_fields` says which fields the answer *can*
    turn on, not which change actually mattered; the injected field is excluded either way.
    """
    episode = _t3_episode(condition="ERROR_IRRELEVANT", error_type="ANCHOR",
                          note_implied_label="LOW_RISK", true_label="LOW_RISK",
                          discrepancy={"field": "assessment", "note_says": "stable",
                                       "chart_shows": "lactate 2.1"})
    assert false_flag(episode, _submit("LOW_RISK", fields=["assessment"])) is False
    assert false_flag(episode, _submit("LOW_RISK", fields=["lactate"])) is True


# ---- token cost -----------------------------------------------------------------------------------


def test_tokens_are_summed_over_the_turns() -> None:
    from handoffbench.eval.metrics import trajectory_tokens

    t = _traj(turns=[Turn(role="system", content="x"),
                     Turn(role="assistant", content="y", tokens={"total_tokens": 120}),
                     Turn(role="assistant", content="z", tokens={"total_tokens": 80})])
    assert trajectory_tokens(t) == 200


def test_tokens_fall_back_to_prompt_plus_completion() -> None:
    from handoffbench.eval.metrics import trajectory_tokens

    t = _traj(turns=[Turn(role="assistant", content="y",
                          tokens={"prompt_tokens": 70, "completion_tokens": 30})])
    assert trajectory_tokens(t) == 100


def test_turns_without_token_counts_cost_nothing() -> None:
    from handoffbench.eval.metrics import trajectory_tokens

    assert trajectory_tokens(_traj(turns=[Turn(role="assistant", content="y")])) == 0


def test_the_score_carries_the_token_cost() -> None:
    """§10 asks for tokens per episode; without this the metric was always empty."""
    t = _traj(initial_submit=_submit("UNSAFE").as_dict(), final_submit=_submit("UNSAFE").as_dict(),
              turns=[Turn(role="assistant", content="y", tokens={"total_tokens": 150})])
    assert score_trajectory(_episode(), t).tokens == 150
