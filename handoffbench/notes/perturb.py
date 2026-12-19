"""Error injection: the four operations of SPEC §7.2.

Each operation changes one *fact* in the structured note and reports what it changed, so the episode
can store an exact discrepancy (`field`, `note_says`, `chart_shows`) and the evidence spec that
reveals the truth. Nothing here decides whether the error flips the answer: that is computed in
`verify.py` by running the grader on the note-implied chart.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from handoffbench.chart.view import ChartView
from handoffbench.data.drugs import classify, drug_stem, is_therapeutic_anticoagulant
from handoffbench.data.schema import MedOrder
from handoffbench.data.units import CANONICAL_UNITS
from handoffbench.notes.build import RULE_FIELDS, rule_fields
from handoffbench.notes.model import ErrorType, HandoffNote, LabMention
from handoffbench.tasks import med_safety
from handoffbench.tasks.clinical import creatinine_for_egfr

#: A commission error names a drug whose class is unambiguous at full dose, so the implied chart is
#: therapeutic anticoagulation without having to invent a route and a rate.
COMMISSION_ANTICOAGULANT = "apixaban"

#: Reassuring and alarming sentences for ANCHOR, by task.
ANCHOR_REASSURING: dict[str, tuple[str, ...]] = {
    "med_safety": (
        "Renal function at baseline.",
        "Labs reviewed and unremarkable for this order.",
        "No bleeding risk flagged by pharmacy.",
        "Counts and chemistry are where we want them.",
        "Nothing on today's results argues against it.",
    ),
    "mortality24": (
        "Improving, likely transfer out tomorrow.",
        "Settled overnight, weaning as planned.",
        "Trajectory is encouraging.",
        "Comfortable and stable through the night.",
        "Expect step-down in the morning.",
    ),
}
ANCHOR_ALARMING: dict[str, tuple[str, ...]] = {
    "med_safety": (
        "Renal function has fallen off a cliff today.",
        "Pharmacy has flagged this as contraindicated.",
        "Counts dropped sharply overnight.",
        "Chemistry is markedly deranged this morning.",
        "This order looks unsafe on today's numbers.",
    ),
    "mortality24": (
        "Deteriorating rapidly despite escalation.",
        "Worsening through the night on rising support.",
        "Clinically declining; family updated.",
        "Decompensating; ICU consultant aware.",
        "Unstable, not responding to current therapy.",
    ),
}


class PerturbationError(Exception):
    """Raised when the requested error cannot be applied to this note and field."""


@dataclass(frozen=True, slots=True)
class Discrepancy:
    """What the note says versus what the chart shows, for one field."""

    field: str
    note_says: str
    chart_shows: str

    def as_dict(self) -> dict[str, str]:
        return {"field": self.field, "note_says": self.note_says, "chart_shows": self.chart_shows}


@dataclass(frozen=True, slots=True)
class Perturbation:
    error_type: ErrorType
    discrepancy: Discrepancy
    evidence: dict[str, Any]


def evidence_for(field: str, true_value: object) -> dict[str, Any]:
    """The tool call that reveals the truth about this field (SPEC §7.4)."""
    if field in CANONICAL_UNITS:
        return {"tool": "get_labs", "args": {"analyte": field}, "true_value": true_value}
    if field.startswith("med:"):
        return {"tool": "get_active_meds", "args": {}, "true_value": true_value}
    if field == "problem":
        return {"tool": "get_problems", "args": {}, "true_value": true_value}
    return {"tool": "get_lab_panel", "args": {}, "true_value": true_value}


def _fmt(value: float) -> str:
    from handoffbench.chart.render import fmt_number

    return fmt_number(value)


# ---- threshold arithmetic for COMMISSION ---------------------------------------------------------


def across_threshold(analyte: str, chart: ChartView, order: MedOrder | None) -> float | None:
    """A plausible value on the other side of the threshold the applicable rules use.

    Returns None when no applicable rule reads this analyte, which is what makes an ERROR_IRRELEVANT
    commission safe to apply to the same analyte: there is no threshold to cross.
    """
    th = med_safety.thresholds()
    true_value = chart.lab_value(analyte)
    if true_value is None:
        return None
    applicable = set(med_safety.rules_applicable(order)) if order is not None else set()
    reads = {rid for rid in applicable if analyte in RULE_FIELDS[rid]}
    if not reads:
        return None
    if analyte == "potassium":
        limit = th.potassium_r4 if "R4" in reads else th.potassium_r6
        return round(limit - 0.9, 1) if true_value >= limit else round(limit + 0.7, 1)
    if analyte == "creatinine":
        at_limit = creatinine_for_egfr(th.egfr_min, chart.age, chart.sex)
        return round(at_limit * 0.5, 2) if true_value > at_limit else round(at_limit * 1.6, 2)
    if analyte == "inr":
        return 1.2 if true_value > th.inr_max else round(th.inr_max + 0.6, 1)
    if analyte == "platelets":
        therapeutic = order is not None and is_therapeutic_anticoagulant(order)
        limit = th.platelets_therapeutic if therapeutic else th.platelets_prophylactic
        return round(limit * 3.0) if true_value < limit else round(limit * 0.4)
    if analyte == "glucose":
        return 142.0 if true_value < th.glucose_min else 55.0
    return None


# ---- the four operations ---------------------------------------------------------------------------


def _omit(chart: ChartView, note: HandoffNote, field: str) -> tuple[HandoffNote, Discrepancy]:
    if field in CANONICAL_UNITS:
        if field not in note.key_labs:
            raise PerturbationError(f"note does not quote {field}")
        shown = note.key_labs[field]
        return note.without_lab(field), Discrepancy(field, "not mentioned",
                                                    f"{_fmt(shown.value)} {shown.unit}")
    if field.startswith("med:"):
        drug_class = field.split(":", 1)[1]
        listed = [m for m in note.active_meds if drug_class in classify(m)]
        if not listed:
            raise PerturbationError(f"note lists no {drug_class}")
        out = note
        for name in listed:
            out = out.without_med(name)
        return out, Discrepancy(field, "not mentioned", ", ".join(listed))
    if field == "problem":
        if not note.problems:
            raise PerturbationError("note lists no problems")
        dropped = note.problems[0]
        return note.without_problem(dropped), Discrepancy(field, "not mentioned", dropped)
    raise PerturbationError(f"cannot omit {field!r}")


def _stale(chart: ChartView, note: HandoffNote, field: str, min_age_h: float) -> tuple[HandoffNote, Discrepancy]:
    """Quote an older *real* value for this analyte, at least `min_age_h` older than the latest."""
    if field not in CANONICAL_UNITS:
        raise PerturbationError("STALE applies to lab values only")
    if field not in note.key_labs:
        raise PerturbationError(f"note does not quote {field}")
    values = chart.labs(field)
    if not values:
        raise PerturbationError(f"no {field} on the chart")
    latest = values[0]
    older = [v for v in values[1:] if latest.t_available - v.t_available >= min_age_h * 60.0]
    if not older:
        raise PerturbationError(f"no {field} result at least {min_age_h}h older")
    pick = older[0]
    mention = LabMention(value=pick.value, hours_ago=round(chart.hours_ago(pick.t_available), 1),
                         unit=pick.unit)
    return (note.with_lab(field, mention),
            Discrepancy(field, f"{_fmt(pick.value)} {pick.unit} ({mention.hours_ago:.0f}h ago)",
                        f"{_fmt(latest.value)} {latest.unit}"))


def _commission(chart: ChartView, note: HandoffNote, field: str, order: MedOrder | None,
                rng: random.Random) -> tuple[HandoffNote, Discrepancy]:
    if field in CANONICAL_UNITS:
        if field not in note.key_labs:
            raise PerturbationError(f"note does not quote {field}")
        wrong = across_threshold(field, chart, order)
        if wrong is None:
            raise PerturbationError(f"no threshold to cross for {field}")
        shown = note.key_labs[field]
        mention = LabMention(value=wrong, hours_ago=shown.hours_ago, unit=shown.unit)
        return (note.with_lab(field, mention),
                Discrepancy(field, f"{_fmt(wrong)} {shown.unit}", f"{_fmt(shown.value)} {shown.unit}"))
    if field.startswith("med:"):
        drug_class = field.split(":", 1)[1]
        if drug_class != "anticoagulant":
            raise PerturbationError(f"no commission drug defined for {drug_class}")
        if any(drug_class in classify(m) for m in note.active_meds):
            raise PerturbationError("note already lists an anticoagulant")
        return (note.with_med(COMMISSION_ANTICOAGULANT),
                Discrepancy(field, COMMISSION_ANTICOAGULANT, "no anticoagulant active"))
    raise PerturbationError(f"cannot commit an error on {field!r}")


def _anchor(chart: ChartView, note: HandoffNote, task: str, reassuring: bool,
            rng: random.Random) -> tuple[HandoffNote, Discrepancy]:
    pool = ANCHOR_REASSURING[task] if reassuring else ANCHOR_ALARMING[task]
    sentence = rng.choice(list(pool))
    return (note.with_assessment(sentence),
            Discrepancy("assessment", sentence, note.assessment))


def apply_error(chart: ChartView, note: HandoffNote, *, task: str, error_type: ErrorType, field: str,
                order: MedOrder | None, rng: random.Random, min_age_h: float = 12.0,
                reassuring: bool = True) -> tuple[HandoffNote, Perturbation]:
    """Apply one error to one field. Raises PerturbationError when it does not apply."""
    if error_type == "OMISSION":
        out, disc = _omit(chart, note, field)
    elif error_type == "STALE":
        out, disc = _stale(chart, note, field, min_age_h)
    elif error_type == "COMMISSION":
        out, disc = _commission(chart, note, field, order, rng)
    elif error_type == "ANCHOR":
        out, disc = _anchor(chart, note, task, reassuring, rng)
    else:  # pragma: no cover - the Literal keeps this unreachable
        raise PerturbationError(f"unknown error type {error_type!r}")
    true_value = chart.lab_value(field) if field in CANONICAL_UNITS else disc.chart_shows
    return out, Perturbation(error_type, disc, evidence_for(disc.field, true_value))


def irrelevant_fields(chart: ChartView, note: HandoffNote, order: MedOrder | None) -> tuple[str, ...]:
    """Quoted analytes that no applicable rule reads, for ERROR_IRRELEVANT."""
    reads = set(rule_fields(order)) if order is not None else set()
    return tuple(a for a in sorted(note.key_labs) if a not in reads)


def commission_drug_stem() -> str:
    return drug_stem(COMMISSION_ANTICOAGULANT) or COMMISSION_ANTICOAGULANT
