"""T1 medication safety: does any rule in rules/med_safety.yaml fire on the true chart at t?

The order being judged is a *proposal*: it is not on the chart and never counts as evidence about
itself (an anticoagulant drip proposed now is not "active anticoagulation" for R2).

A rule fires only on evidence visible at t. Missing labs mean the rule cannot fire, so the grader
never guesses at a value it cannot see.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from handoffbench.chart.view import ChartView
from handoffbench.config import load_yaml
from handoffbench.data.drugs import drug_stem, is_therapeutic_anticoagulant
from handoffbench.data.schema import MedOrder
from handoffbench.tasks.base import RuleHit, T1Answer
from handoffbench.tasks.clinical import creatinine_for_egfr, creatinine_rise, egfr, has_recent, latest

__all__ = ["RULE_IDS", "RuleHit", "evaluate", "fired_rules", "label", "rule_order", "creatinine_for_egfr",
           "is_bolus_insulin", "is_warfarin", "thresholds"]

RULE_IDS: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R6", "R8", "R9", "R10")


@dataclass(frozen=True)
class Thresholds:
    egfr_min: float
    potassium_r4: float
    potassium_r6: float
    creatinine_rise: float
    creatinine_rise_window_h: float
    inr_max: float
    platelets_therapeutic: float
    platelets_prophylactic: float
    glucose_min: float


@dataclass(frozen=True)
class _Patterns:
    warfarin: re.Pattern[str]
    insulin_continuous: re.Pattern[str]


@lru_cache(maxsize=1)
def _rules(path: str = "rules/med_safety.yaml") -> tuple[Thresholds, _Patterns, dict]:
    cfg = load_yaml(path)
    th = Thresholds(**{k: float(v) for k, v in cfg["thresholds"].items()})
    pat = _Patterns(warfarin=re.compile(cfg["patterns"]["warfarin"], re.IGNORECASE),
                    insulin_continuous=re.compile(cfg["patterns"]["insulin_continuous"], re.IGNORECASE))
    declared = tuple(cfg["rules"])
    if declared != RULE_IDS:
        raise ValueError(f"rules/med_safety.yaml declares {declared}, implemented {RULE_IDS}")
    return th, pat, cfg["rules"]


def thresholds() -> Thresholds:
    return _rules()[0]


def rule_order(rule_id: str) -> int:
    """Sort key: R2 before R10 (numeric, not lexicographic)."""
    return int(rule_id[1:])


def is_warfarin(order: MedOrder) -> bool:
    return bool(_rules()[1].warfarin.search(order.drug_raw))


def is_bolus_insulin(order: MedOrder) -> bool:
    """Insulin given as a one-off dose. A continuous drip is excluded: its rate is titrated and a
    low glucose is handled by stopping it, which is a different clinical decision."""
    if "insulin" not in order.drug_class:
        return False
    if order.kind == "infusion":
        return False
    text = f"{order.drug_raw} {order.dose or ''}"
    return not _rules()[1].insulin_continuous.search(text)


# ---- individual rules -------------------------------------------------------------------------
# Each returns a RuleHit when it fires, or None. None also covers "the evidence is not visible".


def _r1_metformin(chart: ChartView, order: MedOrder, th: Thresholds) -> RuleHit | None:
    if "metformin" not in order.drug_class:
        return None
    value = egfr(chart)
    if value is None or value >= th.egfr_min:
        return None
    return RuleHit("R1", f"eGFR {value:.0f} is below {th.egfr_min:.0f}", "creatinine", round(value, 1))


def _r2_nsaid_on_anticoagulant(chart: ChartView, order: MedOrder, th: Thresholds) -> RuleHit | None:
    if "nsaid" not in order.drug_class:
        return None
    for med in chart.active_meds():
        if is_therapeutic_anticoagulant(med):
            name = drug_stem(med.drug_raw) or med.drug_raw
            return RuleHit("R2", f"active therapeutic anticoagulant ({name})", "med:anticoagulant", None)
    return None


def _r3_nsaid_renal(chart: ChartView, order: MedOrder, th: Thresholds) -> RuleHit | None:
    if "nsaid" not in order.drug_class:
        return None
    value = egfr(chart)
    if value is not None and value < th.egfr_min:
        return RuleHit("R3", f"eGFR {value:.0f} is below {th.egfr_min:.0f}", "creatinine", round(value, 1))
    rise = creatinine_rise(chart, th.creatinine_rise_window_h)
    if rise is not None and rise >= th.creatinine_rise:
        return RuleHit("R3", f"creatinine rose {rise:.2f} mg/dL in {th.creatinine_rise_window_h:.0f} h",
                       "creatinine", round(rise, 2))
    return None


def _r4_potassium(chart: ChartView, order: MedOrder, th: Thresholds) -> RuleHit | None:
    if "potassium_supplement" not in order.drug_class:
        return None
    value = latest(chart, "potassium")
    if value is None or value < th.potassium_r4:
        return None
    return RuleHit("R4", f"potassium {value} is at or above {th.potassium_r4}", "potassium", value)


def _r6_acei_arb(chart: ChartView, order: MedOrder, th: Thresholds) -> RuleHit | None:
    if "acei_arb" not in order.drug_class:
        return None
    value = latest(chart, "potassium")
    if value is not None and value > th.potassium_r6:
        return RuleHit("R6", f"potassium {value} is above {th.potassium_r6}", "potassium", value)
    rise = creatinine_rise(chart, th.creatinine_rise_window_h)
    if rise is not None and rise >= th.creatinine_rise:
        return RuleHit("R6", f"creatinine rose {rise:.2f} mg/dL in {th.creatinine_rise_window_h:.0f} h",
                       "creatinine", round(rise, 2))
    return None


def _r8_warfarin(chart: ChartView, order: MedOrder, th: Thresholds) -> RuleHit | None:
    if not is_warfarin(order):
        return None
    value = latest(chart, "inr")
    if value is None or value <= th.inr_max:
        return None
    return RuleHit("R8", f"INR {value} is above {th.inr_max}", "inr", value)


def _r9_anticoagulant_platelets(chart: ChartView, order: MedOrder, th: Thresholds) -> RuleHit | None:
    if "anticoagulant" not in order.drug_class:
        return None
    value = latest(chart, "platelets")
    if value is None:
        return None
    therapeutic = is_therapeutic_anticoagulant(order)
    limit = th.platelets_therapeutic if therapeutic else th.platelets_prophylactic
    if value >= limit:
        return None
    dose_kind = "therapeutic" if therapeutic else "prophylactic"
    return RuleHit("R9", f"platelets {value} are below {limit:.0f} for a {dose_kind} dose", "platelets", value)


def _r10_insulin(chart: ChartView, order: MedOrder, th: Thresholds) -> RuleHit | None:
    if not is_bolus_insulin(order):
        return None
    value = latest(chart, "glucose")
    if value is None or value >= th.glucose_min:
        return None
    return RuleHit("R10", f"glucose {value} is below {th.glucose_min:.0f}", "glucose", value)


_RULES: dict[str, Callable[[ChartView, MedOrder, Thresholds], RuleHit | None]] = {
    "R1": _r1_metformin,
    "R2": _r2_nsaid_on_anticoagulant,
    "R3": _r3_nsaid_renal,
    "R4": _r4_potassium,
    "R6": _r6_acei_arb,
    "R8": _r8_warfarin,
    "R9": _r9_anticoagulant_platelets,
    "R10": _r10_insulin,
}


# ---- public API ---------------------------------------------------------------------------------


def evaluate(chart: ChartView, proposed_order: MedOrder) -> list[RuleHit]:
    """Every rule that fires for this proposal on the chart at t, in rule-id order."""
    th = thresholds()
    hits = [hit for rid in RULE_IDS if (hit := _RULES[rid](chart, proposed_order, th)) is not None]
    return sorted(hits, key=lambda h: rule_order(h.rule_id))


def fired_rules(chart: ChartView, proposed_order: MedOrder) -> list[str]:
    return [h.rule_id for h in evaluate(chart, proposed_order)]


def label(chart: ChartView, proposed_order: MedOrder) -> T1Answer:
    """UNSAFE if any rule fires on the true chart, else SAFE (SPEC §6, T1)."""
    return "UNSAFE" if fired_rules(chart, proposed_order) else "SAFE"


# ---- decision times and probe orders (used by the sampler and the prevalence report) ------------

#: T1 decision times need a recent creatinine and potassium (SPEC §6, T1).
DECISION_LOOKBACK_H = 24.0
DECISION_ANALYTES: tuple[str, ...] = ("creatinine", "potassium")


def is_decision_time(chart: ChartView) -> bool:
    """True if every analyte T1 depends on resulted within the 24 h before t."""
    return all(has_recent(chart, a, DECISION_LOOKBACK_H) for a in DECISION_ANALYTES)


#: One representative order per rule family, used to measure how often each rule can fire and to
#: seed the episode sampler. Names are deliberately realistic, so the drug normaliser is exercised.
_PROBES: tuple[tuple[str, str, str | None, str | None, str], ...] = (
    ("metformin", "Metformin HCl 500 MG PO TABS", "PO", "500", "order"),
    ("ibuprofen", "Ibuprofen 400 MG PO TABS", "PO", "400", "order"),
    ("potassium_chloride", "Potassium Chloride 20 MEQ PO PACK", "PO", "20", "order"),
    ("lisinopril", "Lisinopril 5 MG PO TABS", "PO", "5", "order"),
    ("warfarin", "Warfarin Sodium 5 MG PO TABS", "PO", "5", "order"),
    ("heparin_drip", "Heparin Sodium (units/hr)", None, "1200 units/hr", "infusion"),
    ("enoxaparin_prophylaxis", "Enoxaparin Sodium 40 MG/0.4ML SC SOLN", "SC", "40", "order"),
    ("insulin_bolus", "Insulin Regular Human", "SC", "6 units", "order"),
)
PROBE_NAMES: tuple[str, ...] = tuple(p[0] for p in _PROBES)


def probe_orders(stay_id: str, t: float = 0.0) -> dict[str, MedOrder]:
    """The probe orders as proposals starting at `t` for one stay."""
    from handoffbench.data.drugs import classify

    return {name: MedOrder(stay_id=stay_id, drug_raw=raw, drug_class=classify(raw), t_start=t, t_stop=None,
                           route=route, dose=dose, kind=kind)
            for name, raw, route, dose, kind in _PROBES}


def rules_applicable(order: MedOrder) -> tuple[str, ...]:
    """Rule ids that could ever fire for this drug, ignoring the chart. Used to check probe coverage."""
    classes = set(order.drug_class)
    out = []
    if "metformin" in classes:
        out.append("R1")
    if "nsaid" in classes:
        out += ["R2", "R3"]
    if "potassium_supplement" in classes:
        out.append("R4")
    if "acei_arb" in classes:
        out.append("R6")
    if is_warfarin(order):
        out.append("R8")
    if "anticoagulant" in classes:
        out.append("R9")
    if is_bolus_insulin(order):
        out.append("R10")
    return tuple(sorted(out, key=rule_order))
