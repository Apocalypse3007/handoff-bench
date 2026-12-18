"""Cleaning rules: numeric parsing, plausibility ranges, de-duplication, age/sex parsing, and the report."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from handoffbench.data.units import CANONICAL_UNITS, UnitError, normalise_unit, to_canonical

# Inclusive plausibility ranges in canonical units. BUN and WBC are not in the spec's list (added, documented).
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "creatinine": (0.1, 25.0),
    "potassium": (1.0, 10.0),
    "sodium": (100.0, 190.0),
    "glucose": (10.0, 2000.0),
    "bun": (1.0, 300.0),
    "hemoglobin": (2.0, 25.0),
    "platelets": (1.0, 2000.0),
    "wbc": (0.1, 500.0),
    "inr": (0.5, 20.0),
    "lactate": (0.1, 30.0),
}

LAB_COLUMNS = ["stay_id", "analyte", "t_available", "t_collected", "value", "unit"]

_NUM = re.compile(r"^\s*(<=|>=|<|>)?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?)\s*$")


@dataclass(frozen=True)
class Parsed:
    value: float | None
    comparator: str | None


_NONE = Parsed(None, None)


def parse_numeric(raw: object) -> Parsed:
    """Parse a lab value. Strips a leading comparator (<, >, <=, >=); rejects anything else non-numeric."""
    if raw is None:
        return _NONE
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        v = float(raw)
        return Parsed(v, None) if math.isfinite(v) else _NONE
    m = _NUM.match(str(raw))
    if not m or not m.group(2) or m.group(2) in {"+", "-"}:
        return _NONE
    try:
        v = float(m.group(2).replace(",", ""))
    except ValueError:
        return _NONE
    if not math.isfinite(v):
        return _NONE
    return Parsed(v, m.group(1))


def is_plausible(analyte: str, value: float) -> bool:
    lo, hi = PLAUSIBLE_RANGES[analyte]
    return lo <= value <= hi


def parse_eicu_age(raw: object) -> int | None:
    """eICU age is a string; '> 89' means 90 or older and maps to 90."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    s = str(raw).strip()
    if re.fullmatch(r">\s*89", s):
        return 90
    try:
        age = int(float(s))
    except ValueError:
        return None
    return age if 0 <= age <= 120 else None


def mimic_age(anchor_age: int, anchor_year: int, admit_year: int) -> int:
    return int(anchor_age) + int(admit_year) - int(anchor_year)


def parse_sex(raw: object) -> str | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    s = str(raw).strip().lower()
    return {"m": "M", "male": "M", "f": "F", "female": "F"}.get(s)


class CleaningReport:
    """Nested counters: counts[source][table][key] -> int, or -> {subkey: int} for keyed counters."""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))

    def add(self, source: str, table: str, key: str, n: int = 1) -> None:
        d = self.counts[source][table]
        d[key] = d.get(key, 0) + int(n)

    def set(self, source: str, table: str, key: str, value: Any) -> None:
        self.counts[source][table][key] = value

    def add_keyed(self, source: str, table: str, key: str, sub: str, n: int = 1) -> None:
        d = self.counts[source][table].setdefault(key, {})
        d[sub] = d.get(sub, 0) + int(n)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.counts, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def clean_labs(raw: pd.DataFrame, report: CleaningReport, source: str) -> pd.DataFrame:
    """Columns in: stay_id, analyte, t_collected, t_available, raw_value, unit. Out: LAB_COLUMNS.

    Order: parse numeric (strip comparators) -> convert units -> plausibility -> exact de-duplication.
    """
    report.add(source, "labs", "rows_in", len(raw))
    if raw.empty:
        report.add(source, "labs", "rows_out", 0)
        return pd.DataFrame(columns=LAB_COLUMNS)
    if (raw["t_available"] < raw["t_collected"]).any():
        raise ValueError("t_available before t_collected in raw labs")

    parsed = raw["raw_value"].map(parse_numeric)
    values = parsed.map(lambda p: p.value)
    comparators = parsed.map(lambda p: p.comparator)
    report.add(source, "labs", "comparators_stripped", int(comparators.notna().sum()))
    numeric = values.notna()
    report.add(source, "labs", "dropped_non_numeric", int((~numeric).sum()))

    df = raw.loc[numeric, ["stay_id", "analyte", "t_available", "t_collected", "unit"]].copy()
    df["value"] = values[numeric].astype(float)

    out_vals: list[float | None] = []
    for analyte, v, u in zip(df["analyte"], df["value"], df["unit"]):
        try:
            out_vals.append(to_canonical(analyte, v, u))
        except UnitError:
            report.add_keyed(source, "labs", "dropped_unknown_unit", f"{analyte}:{normalise_unit(u)}")
            out_vals.append(None)
    df["value"] = out_vals
    df = df[df["value"].notna()].copy()
    df["value"] = df["value"].astype(float).round(6)

    ok = [is_plausible(a, v) for a, v in zip(df["analyte"], df["value"])]
    for a in df.loc[[not x for x in ok], "analyte"]:
        report.add_keyed(source, "labs", "dropped_implausible", a)
    df = df[ok]

    df["unit"] = df["analyte"].map(CANONICAL_UNITS)
    before = len(df)
    df = df.drop_duplicates(subset=LAB_COLUMNS)
    report.add(source, "labs", "duplicates_removed", before - len(df))

    # Different results for the same stay/analyte/collection time -> one row with the mean value.
    # It becomes available only when the LAST of them is available (no leakage).
    key = ["stay_id", "analyte", "t_collected"]
    n_groups = int((df.groupby(key).size() > 1).sum()) if len(df) else 0
    report.add(source, "labs", "same_time_conflicts_averaged", n_groups)
    if n_groups:
        df = df.groupby(key, as_index=False, sort=False).agg(
            t_available=("t_available", "max"), value=("value", "mean"), unit=("unit", "first"))
        df["value"] = df["value"].round(6)
    report.add(source, "labs", "rows_out", len(df))
    return df[LAB_COLUMNS].sort_values(["stay_id", "analyte", "t_available"]).reset_index(drop=True)
