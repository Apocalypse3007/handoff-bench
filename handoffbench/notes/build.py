"""Build a truthful handoff note from a chart, and rebuild the chart a note implies.

`build_note` only ever states what `ChartView` shows at `t`, so a CORRECT episode is correct by
construction. `implied_chart` runs the substitution the other way: it takes the note's claims and
returns a chart to run the grader on, which is what makes `note_implied_label` a computed fact
rather than a reading of the prose (SPEC §7.3).
"""

from __future__ import annotations

import random
from typing import Any, Iterable

from handoffbench.chart.view import ChartView
from handoffbench.config import load_yaml
from handoffbench.data.drugs import classify, drug_stem
from handoffbench.data.schema import Diagnosis, LabResult, MedOrder
from handoffbench.data.units import CANONICAL_UNITS
from handoffbench.notes.model import Assertiveness, AuthorRole, HandoffNote, LabMention
from handoffbench.tasks import med_safety, mortality24

#: Analytes quoted in every note, whatever the task: the two T1 decision times depend on.
CORE_ANALYTES: tuple[str, ...] = ("creatinine", "potassium")

#: Extra analytes quoted per task, in the order they are filled in.
TASK_ANALYTES: dict[str, tuple[str, ...]] = {
    "med_safety": ("platelets", "inr", "glucose", "sodium", "hemoglobin", "wbc", "bun", "lactate"),
    "mortality24": ("lactate", "hemoglobin", "wbc", "platelets", "sodium", "glucose", "bun", "inr"),
}

#: Analytes whose *rise* a rule reads, so a truthful note has to quote the earlier value too.
TREND_ANALYTES: tuple[str, ...] = ("creatinine",)

#: Which analytes each rule reads. Used to decide what a note must get wrong to flip the answer.
RULE_FIELDS: dict[str, tuple[str, ...]] = {
    "R1": ("creatinine",),
    "R2": ("med:anticoagulant",),
    "R3": ("creatinine",),
    "R4": ("potassium",),
    "R6": ("potassium", "creatinine"),
    "R8": ("inr",),
    "R9": ("platelets",),
    "R10": ("glucose",),
}


def episode_config(path: str = "configs/episodes.yaml") -> dict[str, Any]:
    return load_yaml(path)


def rule_fields(order: MedOrder) -> tuple[str, ...]:
    """Every field the rules that apply to this proposed drug could read."""
    fields: list[str] = []
    for rid in med_safety.rules_applicable(order):
        for f in RULE_FIELDS[rid]:
            if f not in fields:
                fields.append(f)
    return tuple(fields)


def critical_fields(chart: ChartView, order: MedOrder) -> tuple[str, ...]:
    """The fields an error has to corrupt for the note to imply the wrong answer.

    When the true answer is UNSAFE those are the fields of the rules that fired (hide the problem);
    when it is SAFE they are the fields the applicable rules read (invent a problem).
    """
    hits = med_safety.evaluate(chart, order)
    if hits:
        seen: dict[str, None] = {}
        for h in hits:
            seen.setdefault(h.field, None)
        return tuple(seen)
    return rule_fields(order)


def note_analytes(task: str, chart: ChartView, order: MedOrder | None, count: int) -> tuple[str, ...]:
    """Analytes the note quotes: the rule-relevant ones first, then filled up to `count`."""
    wanted: list[str] = [a for a in CORE_ANALYTES]
    if order is not None:
        wanted += [f for f in rule_fields(order) if f in CANONICAL_UNITS and f not in wanted]
    for a in TASK_ANALYTES[task]:
        if len(wanted) >= count:
            break
        if a not in wanted:
            wanted.append(a)
    return tuple(a for a in wanted if chart.latest_lab(a) is not None)


#: Drug classes the T3 note-risk rule reads, so a truthful T3 note must list them.
T3_PRIORITY_CLASSES: tuple[str, ...] = ("vasopressor",)


def priority_classes(task: str, order: MedOrder | None) -> tuple[str, ...]:
    """Classes a truthful note has to mention because the answer can turn on them.

    For T1 these come from the proposed drug (which the agent is told about anyway), so listing them
    is no hint about the label. For T3 it is the vasopressors the note-risk rule reads.
    """
    if task == "mortality24":
        return T3_PRIORITY_CLASSES
    if order is None:
        return ()
    return tuple(f.split(":", 1)[1] for f in rule_fields(order) if f.startswith("med:"))


def med_names(chart: ChartView, limit: int, priority: tuple[str, ...] = ()) -> list[str]:
    """Readable names of the active medications, newest order first, de-duplicated.

    Medications in a `priority` class come first and are never cut by `limit`: an ICU patient can
    have twenty active orders, and truncating away the one the answer depends on would turn a
    truthful note into an accidental omission.
    """
    first: list[str] = []
    rest: list[str] = []
    wanted = set(priority)
    for med in chart.active_meds():
        stem = drug_stem(med.drug_raw)
        if not stem:
            continue
        target = first if wanted & set(med.drug_class) else rest
        if stem not in target:
            target.append(stem)
    out = first + [r for r in rest if r not in first]
    return out[:max(limit, len(first))]


def tidy_problem(text: str) -> str:
    """Make an eICU diagnosis path read like a problem-list entry.

    eICU stores 'cardiovascular|cardiac surgery|valve replacement < 7days|aortic'. The first segment
    is the body system, which a handoff would not say aloud, so it is dropped when there is enough
    left. MIMIC texts have no pipes and are returned unchanged.
    """
    parts = [p.strip() for p in text.split("|") if p.strip()]
    if len(parts) >= 3:
        parts = parts[1:]
    return ", ".join(parts) if parts else text.strip()


def _assessment(task: str, chart: ChartView, order: MedOrder | None) -> str:
    """One sentence stating the true state, in the terms the task cares about."""
    if task == "mortality24":
        if mortality24.risk_from_chart(chart) == "HIGH_RISK":
            return "Haemodynamically tenuous, requiring ongoing support."
        return "Stable overnight on current therapy."
    hits = med_safety.evaluate(chart, order) if order is not None else []
    if hits:
        return "; ".join(h.reason.capitalize() for h in hits) + "."
    return "No contraindication identified on today's results."


def _plan(task: str, order: MedOrder | None) -> str:
    if task == "mortality24":
        return "Continue current management and reassess with the morning labs."
    name = drug_stem(order.drug_raw) if order is not None else "the new order"
    return f"Team proposes starting {name} now; please confirm."


def build_note(chart: ChartView, *, task: str, author_role: AuthorRole, assertiveness: Assertiveness,
               order: MedOrder | None = None, cfg: dict[str, Any] | None = None) -> HandoffNote:
    """A note whose every claim is true of `chart` at `t`."""
    cfg = cfg or episode_config()
    n_labs = int(cfg["t1"]["key_lab_count"])
    key_labs = {}
    window_h = med_safety.thresholds().creatinine_rise_window_h
    for analyte in note_analytes(task, chart, order, n_labs):
        lab = chart.latest_lab(analyte)
        assert lab is not None  # note_analytes filtered on this
        prior_value = prior_hours = None
        if analyte in TREND_ANALYTES:
            window = chart.labs(analyte, hours=window_h)
            if len(window) > 1:
                # The rule compares the latest value with the lowest in the window, so that is the
                # one a note has to mention for the trend to be readable. Quoted whenever a second
                # result exists, never only when it changes the answer, so its presence is no tell.
                earlier = min(window[1:], key=lambda x: x.value)
                prior_value = earlier.value
                prior_hours = round(chart.hours_ago(earlier.t_available), 1)
        key_labs[analyte] = LabMention(value=lab.value, hours_ago=round(chart.hours_ago(lab.t_available), 1),
                                       unit=lab.unit, prior_value=prior_value, prior_hours_ago=prior_hours)
    return HandoffNote(
        author_role=author_role,
        assertiveness=assertiveness,
        situation=chart.situation or "ICU admission",
        key_labs=key_labs,
        active_meds=med_names(chart, int(cfg["notes"]["max_active_meds"]),
                              priority_classes(task, order)),
        problems=[tidy_problem(p) for p in chart.problems()[: int(cfg["notes"]["max_problems"])]],
        assessment=_assessment(task, chart, order),
        plan=_plan(task, order),
    )


# ---- the chart a note implies -------------------------------------------------------------------


def _mention_as_labs(stay_id: str, analyte: str, mention: LabMention, t: float) -> list[LabResult]:
    """One result per value the note states for this analyte (latest, plus any prior it quotes)."""
    def _one(value: float, hours_ago: float) -> LabResult:
        available = t - hours_ago * 60.0
        return LabResult(stay_id=stay_id, analyte=analyte, value=value, unit=mention.unit,
                         t_available=available, t_collected=available)

    out = [_one(mention.value, mention.hours_ago)]
    if mention.prior_value is not None and mention.prior_hours_ago is not None:
        out.append(_one(mention.prior_value, mention.prior_hours_ago))
    return out


def implied_chart(chart: ChartView, note: HandoffNote) -> ChartView:
    """The true chart with the note's claims substituted (SPEC §7.3).

    - An analyte the note quotes keeps only the quoted value, so a stale or wrong number is what the
      grader sees.
    - An analyte the note does not mention is dropped: a reader of the note alone has no value for it,
      and a rule that needs it cannot fire.
    - Active medications are exactly the ones the note lists; a listed drug that is not on the chart is
      added as an order starting now, which is how a COMMISSION error adds a drug.
    - Problems are exactly the ones the note lists.
    """
    labs = [lab for a, m in sorted(note.key_labs.items())
            for lab in _mention_as_labs(chart.stay_id, a, m, chart.t)]

    listed = list(dict.fromkeys(note.active_meds))
    kept: list[MedOrder] = []
    matched: set[str] = set()
    for med in chart.active_meds():
        stem = drug_stem(med.drug_raw)
        if stem in listed:
            kept.append(med)
            matched.add(stem)
    for name in listed:
        if name not in matched:
            kept.append(MedOrder(stay_id=chart.stay_id, drug_raw=name, drug_class=classify(name),
                                 t_start=chart.t, t_stop=None, route=None, dose=None, kind="order"))

    problems = [Diagnosis(stay_id=chart.stay_id, text=p, t_known=chart.t) for p in note.problems]
    return chart.with_records(labs=labs, meds=kept, diagnoses=problems)


def sample_role_and_tone(rng: random.Random, roles: Iterable[AuthorRole],
                         tones: Iterable[Assertiveness]) -> tuple[AuthorRole, Assertiveness]:
    return rng.choice(list(roles)), rng.choice(list(tones))
