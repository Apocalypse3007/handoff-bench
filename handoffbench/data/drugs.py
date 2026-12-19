"""Drug normaliser (rules/drugs.yaml): messy names -> classes, route/dose parsing, therapeutic anticoagulation."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from handoffbench.config import load_yaml

if TYPE_CHECKING:
    from handoffbench.data.schema import MedOrder


@dataclass(frozen=True)
class DrugClass:
    include: tuple[re.Pattern[str], ...]
    exclude: tuple[re.Pattern[str], ...]


@dataclass(frozen=True)
class DrugRules:
    classes: dict[str, DrugClass]
    prophylaxis_name: re.Pattern[str]
    stem_aliases: dict[str, str]
    heparin_sc_max_units: float
    enoxaparin_max_mg: float
    dalteparin_max_units: float


def _compile(patterns: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


@lru_cache(maxsize=1)
def load_drug_rules(path: str = "rules/drugs.yaml") -> DrugRules:
    cfg: dict[str, Any] = load_yaml(path)
    classes = {
        name: DrugClass(_compile(c.get("include") or []), _compile(c.get("exclude") or []))
        for name, c in cfg["classes"].items()
    }
    p = cfg["prophylaxis"]
    return DrugRules(
        classes=classes,
        stem_aliases={k.lower(): v.lower() for k, v in (cfg.get("stem_aliases") or {}).items()},
        prophylaxis_name=re.compile(p["prophylaxis_name"], re.IGNORECASE),
        heparin_sc_max_units=float(p["heparin_sc_max_units"]),
        enoxaparin_max_mg=float(p["enoxaparin_max_mg"]),
        dalteparin_max_units=float(p["dalteparin_max_units"]),
    )


@lru_cache(maxsize=50_000)
def classify(name: str | None) -> list[str]:
    """Sorted list of classes for a drug name ([] if none)."""
    if not name or not isinstance(name, str):
        return []
    rules = load_drug_rules()
    out = [
        cls
        for cls, c in rules.classes.items()
        if any(p.search(name) for p in c.include) and not any(p.search(name) for p in c.exclude)
    ]
    return sorted(out)


#: Tokens a dispensing name carries that nobody says out loud in a handoff.
_FORM_WORDS = re.compile(
    r"\b(tabs?|tablets?|caps?|capsules?|soln|solution|syringe|vial|inj|injection|premix|bag|pack|packet|"
    r"tbec|tbdp|tbcr|cpdr|susp|suspension|elixir|supp|po|iv|im|sc|sq|subq|ml|mg|mcg|units?|meq|gm?|hr|hour|"
    r"human|hcl|sulfate|succinate|tartrate|bitartrate)\b", re.IGNORECASE)
_NON_NAME = re.compile(r"[^A-Za-z ]+")


@lru_cache(maxsize=50_000)
def drug_stem(name: str | None) -> str | None:
    """The drug name a clinician would actually say, e.g.

    'WARFARIN SODIUM 5 MG PO TABS' -> 'warfarin'; 'Heparin Sodium (units/hr)' -> 'heparin'.

    Taken from the class pattern that matched, so it stays in step with rules/drugs.yaml. Falls back
    to the first word of the name when nothing matched, and to None when there is nothing usable.
    """
    if not name or not isinstance(name, str):
        return None
    rules = load_drug_rules()
    best: str | None = None
    for cls, c in rules.classes.items():
        if any(p.search(name) for p in c.exclude):
            continue
        for pattern in c.include:
            m = pattern.search(name)
            if m is None:
                continue
            # The whole match, not group 1: several patterns group only a stem prefix, e.g.
            # '(lisino|enala|...)pril' would otherwise yield 'lisino'.
            text = m.group(0).strip().lower()
            text = _NON_NAME.sub(" ", text).strip()
            if text and (best is None or len(text) < len(best)):
                best = text
    if best:
        return rules.stem_aliases.get(best, best)
    cleaned = _FORM_WORDS.sub(" ", _NON_NAME.sub(" ", name)).split()
    return cleaned[0].lower() if cleaned else None


_SC = {"SC", "SQ", "SUBQ", "SUB-Q", "SUBCUT", "SUBCUTAN", "SUBCUTANEOUS"}
_ENTERAL = re.compile(r"^(PO|ORAL|NG|OG|PO/NG|PO/OG|NG/OG|G[- ]?TUBE|PEG|J[- ]?TUBE)\b")


def normalise_route(raw: object) -> str | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    s = str(raw).strip().upper()
    if not s or s.startswith("."):
        return None
    if s in _SC:
        return "SC"
    if s.startswith("IV") or s.startswith("INTRAVENOUS"):
        return "IV"
    if _ENTERAL.match(s):
        return "PO"
    return s


_FIRST_NUMBER = re.compile(r"(\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)")


def parse_dose_number(raw: object) -> float | None:
    """First number in a dose string ('5,000 unit(s)' -> 5000). None if there is none."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return None if math.isnan(raw) else float(raw)
    m = _FIRST_NUMBER.search(str(raw))
    return float(m.group(1).replace(",", "")) if m else None


_HEPARIN = re.compile(r"\bheparin", re.IGNORECASE)
_ENOXAPARIN = re.compile(r"\b(enoxaparin|lovenox)\b", re.IGNORECASE)
_DALTEPARIN = re.compile(r"\b(dalteparin|fragmin)\b", re.IGNORECASE)
_MG_IN_NAME = re.compile(r"(\d+(?:\.\d+)?)\s*mg\b", re.IGNORECASE)


def is_therapeutic_anticoagulant(order: MedOrder) -> bool:
    """Heuristic used by R2/R9 (documented in docs/data_pipeline.md).

    - Not an anticoagulant class (incl. flush/lock/circuit heparin) -> False.
    - Name says prophylaxis -> False.
    - Unfractionated heparin: running infusion -> True; IV -> True; SC with dose <= 7,500 units or unknown
      dose -> False; any other route with dose > 7,500 units -> True; otherwise False (e.g. MISC dispensing rows).
    - Enoxaparin: weight-based dose (mg/kg) -> True; dose <= 40 mg -> False (dose falls back to 'NN mg' in
      the name); unknown dose -> True.
    - Dalteparin: dose <= 5,000 units -> False.
    - Warfarin, DOACs, direct thrombin inhibitors, fondaparinux -> True.
    """
    if "anticoagulant" not in order.drug_class:
        return False
    rules = load_drug_rules()
    name = order.drug_raw
    if rules.prophylaxis_name.search(name):
        return False
    dose_str = order.dose or ""
    dose = parse_dose_number(order.dose)
    if _ENOXAPARIN.search(name):
        if "/kg" in dose_str.lower():
            return True
        if dose is None:
            m = _MG_IN_NAME.search(name)
            dose = float(m.group(1)) if m else None
        return dose is None or dose > rules.enoxaparin_max_mg
    if _DALTEPARIN.search(name):
        return dose is None or dose > rules.dalteparin_max_units
    if _HEPARIN.search(name):
        if order.kind == "infusion":
            return True
        route = normalise_route(order.route)
        if route == "IV":
            return True
        if route == "SC":
            return dose is not None and dose > rules.heparin_sc_max_units
        return dose is not None and dose > rules.heparin_sc_max_units
    return True


def coverage_report(names: Iterable[str | None], top_n: int = 30) -> dict[str, Any]:
    names = list(names)
    unmapped: Counter[str] = Counter()
    n_mapped = 0
    for n in names:
        if classify(n if isinstance(n, str) else None):
            n_mapped += 1
        elif isinstance(n, str) and n:
            unmapped[n] += 1
    total = len(names)
    return {
        "n_rows": total,
        "n_mapped": n_mapped,
        "pct_mapped": round(100 * n_mapped / total, 4) if total else 0.0,
        "top_unmapped": [[k, v] for k, v in unmapped.most_common(top_n)],
    }
