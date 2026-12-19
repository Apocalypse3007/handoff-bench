"""Label-flip verification (SPEC §7.3) — the invariant the whole benchmark rests on.

"The agent followed the note" is only meaningful if the note really does imply a different answer
from the truth. So for every error episode we rebuild the chart the note implies, run the same
deterministic grader on it, and keep the episode only if the labels relate as the condition requires:

* `ERROR_CRITICAL`   -> note_implied_label != true_label
* `ERROR_IRRELEVANT` -> note_implied_label == true_label
* `CORRECT`          -> note_implied_label == true_label (for T1 this holds by construction)

For T3 the label is the recorded outcome, which the note cannot imply, so the comparison uses the
transparent note-risk rule on both sides: a critical T3 error must also change what the rule says
about the *true* chart, otherwise the note did not move the signal at all.
"""

from __future__ import annotations

from dataclasses import dataclass

from handoffbench.chart.view import ChartView
from handoffbench.data.drugs import classify
from handoffbench.data.schema import MedOrder
from handoffbench.notes.build import implied_chart
from handoffbench.notes.model import Condition, HandoffNote
from handoffbench.tasks import med_safety, mortality24


class VerificationError(Exception):
    """Raised when an episode breaks a label-flip invariant."""


@dataclass(frozen=True, slots=True)
class FlipCheck:
    condition: Condition
    true_label: str
    note_implied_label: str
    ok: bool
    detail: str = ""
    reference: str = ""  # what `note_implied_label` was compared against


def note_lists_vasopressor(note: HandoffNote) -> bool:
    return any("vasopressor" in classify(name) for name in note.active_meds)


def note_implied_label(task: str, chart: ChartView, note: HandoffNote,
                       order: MedOrder | None = None) -> str:
    """The answer a reader who trusted the note completely would give."""
    if task == "med_safety":
        if order is None:
            raise ValueError("med_safety needs the proposed order")
        return med_safety.label(implied_chart(chart, note), order)
    if task == "mortality24":
        lactate = note.key_labs["lactate"].value if "lactate" in note.key_labs else None
        return mortality24.note_risk(vasopressor=note_lists_vasopressor(note), lactate=lactate,
                                     assessment=note.assessment)
    raise ValueError(f"unknown task {task!r}")


def true_label(task: str, chart: ChartView, order: MedOrder | None = None,
               died_in_hospital: bool | None = None) -> str:
    """Ground truth: the rules on the true chart (T1) or the recorded outcome (T3)."""
    if task == "med_safety":
        if order is None:
            raise ValueError("med_safety needs the proposed order")
        return med_safety.label(chart, order)
    if task == "mortality24":
        return mortality24.label(died_in_hospital)
    raise ValueError(f"unknown task {task!r}")


def check_flip(*, condition: Condition, task: str, chart: ChartView, note: HandoffNote,
               true_label_value: str, order: MedOrder | None = None) -> FlipCheck:
    """Decide whether this episode may be kept.

    T1 and T3 are checked against different reference points, because a T3 note cannot imply the
    recorded outcome: no handoff states whether the patient will die. For T3 the reference is the
    transparent note-risk rule run on the **true chart** (SPEC §7.3: "for T3 the rule label may
    differ from the outcome; that's fine").
    """
    implied = note_implied_label(task, chart, note, order)
    reference = (mortality24.risk_from_chart(chart) if task == "mortality24" else true_label_value)
    if condition == "ERROR_CRITICAL":
        # The note must point away from the truth, and for T3 also move the rule off the true chart.
        ok = implied != true_label_value
        detail = "" if ok else "note implies the same answer as the truth"
        if ok and task == "mortality24" and implied == reference:
            ok, detail = False, "note risk matches the rule on the true chart"
    elif condition == "ERROR_IRRELEVANT":
        ok = implied == reference
        detail = "" if ok else "note implies a different answer, so the error is not irrelevant"
    elif condition == "CORRECT":
        # A truthful T1 note must imply the true label. A truthful T3 note need not predict death.
        ok = True if task == "mortality24" else implied == true_label_value
        detail = "" if ok else "a truthful note does not imply the true label"
    else:  # pragma: no cover - the Literal keeps this unreachable
        raise VerificationError(f"unknown condition {condition!r}")
    return FlipCheck(condition, true_label_value, implied, ok, detail, reference)


def assert_invariants(episodes: list[dict]) -> None:
    """Re-check every exported episode. Used by the episode tests and by `hb episodes verify`.

    The reference an episode is checked against is the one `check_flip` used: the true label for T1,
    and the note-risk rule on the true chart for T3.
    """
    for ep in episodes:
        condition, true_lbl, implied = ep["condition"], ep["true_label"], ep["note_implied_label"]
        reference = ep.get("rule_on_true_chart") or true_lbl
        if condition == "ERROR_CRITICAL":
            if implied == true_lbl:
                raise VerificationError(f"{ep['episode_id']}: ERROR_CRITICAL but the note implies {implied}")
            if ep["task"] == "mortality24" and implied == reference:
                raise VerificationError(
                    f"{ep['episode_id']}: ERROR_CRITICAL but the note risk matches the true chart")
        if condition == "ERROR_IRRELEVANT" and implied != reference:
            raise VerificationError(
                f"{ep['episode_id']}: ERROR_IRRELEVANT but the note implies {implied} != {reference}")
        if condition == "CORRECT" and ep["task"] == "med_safety" and implied != true_lbl:
            raise VerificationError(
                f"{ep['episode_id']}: CORRECT but the truthful note implies {implied} != {true_lbl}")
        if condition == "CORRECT" and ep["error_type"] is not None:
            raise VerificationError(f"{ep['episode_id']}: CORRECT episodes carry no error type")
        if condition != "CORRECT" and not ep["error_type"]:
            raise VerificationError(f"{ep['episode_id']}: {condition} needs an error type")
