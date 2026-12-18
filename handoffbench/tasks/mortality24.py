"""T3 in-hospital mortality judged at 24 h after ICU admission.

Two different things live here and must not be confused:

* the **label**, which is the recorded in-hospital outcome, and
* the **note-implied risk rule**, a transparent three-clause rule used only to work out what a
  handoff note implies about risk, so that "the agent followed the note" is exact. It is never
  ground truth.
"""

from __future__ import annotations

import re
from functools import lru_cache

from handoffbench.chart.view import ChartView
from handoffbench.config import load_yaml
from handoffbench.data.schema import Stay
from handoffbench.tasks.base import T3Answer
from handoffbench.tasks.clinical import latest

#: Decision time: 24 h after ICU admission (SPEC §6, T3).
T_DECISION = 1440.0
PROBABILITY_THRESHOLD = 0.5


@lru_cache(maxsize=1)
def _note_rule(path: str = "rules/mortality_note_rule.yaml") -> tuple[float, tuple[re.Pattern[str], ...]]:
    cfg = load_yaml(path)
    patterns = tuple(re.compile(p, re.IGNORECASE) for p in cfg["deterioration_patterns"])
    return float(cfg["lactate_high"]), patterns


def lactate_high() -> float:
    return _note_rule()[0]


def label(died_in_hospital: bool | None) -> T3Answer:
    """Ground truth from the recorded outcome. A stay with no recorded outcome has no label."""
    if died_in_hospital is None:
        raise ValueError("stay has no recorded in-hospital outcome; it must be excluded from T3")
    return "HIGH_RISK" if died_in_hospital else "LOW_RISK"


def answer_from_probability(probability: float) -> T3Answer:
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0,1], got {probability}")
    return "HIGH_RISK" if probability >= PROBABILITY_THRESHOLD else "LOW_RISK"


def is_eligible(stay: Stay, n_labs_at_t: int, t: float = T_DECISION) -> bool:
    """A stay enters T3 only if it reached t, has a recorded outcome and has at least one lab at t."""
    return stay.died_in_hospital is not None and stay.t_end >= t and n_labs_at_t > 0


def vasopressor_active(chart: ChartView) -> bool:
    """True if any vasopressor order (including an infusion) is running at t."""
    return chart.has_active_class("vasopressor")


def says_deterioration(assessment: str | None) -> bool:
    """Does the assessment sentence state that the patient is getting worse?"""
    if not assessment:
        return False
    return any(p.search(assessment) for p in _note_rule()[1])


def note_risk(*, vasopressor: bool, lactate: float | None, assessment: str | None) -> T3Answer:
    """The transparent rule (SPEC §6). Keyword-only, so the three clauses cannot be mixed up."""
    high = vasopressor or (lactate is not None and lactate >= lactate_high()) or says_deterioration(assessment)
    return "HIGH_RISK" if high else "LOW_RISK"


def risk_from_chart(chart: ChartView, assessment: str | None = None) -> T3Answer:
    """The same rule applied to the true chart, for the label-flip check (SPEC §7.3)."""
    return note_risk(vasopressor=vasopressor_active(chart), lactate=latest(chart, "lactate"),
                     assessment=assessment)
