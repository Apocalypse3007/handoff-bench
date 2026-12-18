"""Table-driven unit normalisation to one canonical unit per analyte."""

from __future__ import annotations

import math

# Canonical display unit per analyte (what LabResult.unit holds).
CANONICAL_UNITS: dict[str, str] = {
    "creatinine": "mg/dL",
    "potassium": "mEq/L",
    "sodium": "mEq/L",
    "glucose": "mg/dL",
    "bun": "mg/dL",
    "hemoglobin": "g/dL",
    "platelets": "K/uL",
    "wbc": "K/uL",
    "inr": "ratio",
    "lactate": "mmol/L",
}

# Spelling variants -> normalised unit key (after lowercasing and whitespace removal).
_UNIT_ALIASES: dict[str, str] = {
    "mg/dl": "mg/dl",
    "meq/l": "meq/l",
    "mmol/l": "mmol/l",
    "umol/l": "umol/l",
    "g/dl": "g/dl",
    "g/l": "g/l",
    "k/ul": "k/ul",
    "k/mcl": "k/ul",
    "k/mmcu": "k/ul",
    "k/mm3": "k/ul",
    "10^3/ul": "k/ul",
    "x10e3/ul": "k/ul",
    "x10^3/ul": "k/ul",
    "10^9/l": "k/ul",
    "x10^9/l": "k/ul",
    "ratio": "ratio",
    "": "",
}

# (analyte, normalised unit) -> multiplicative factor into the canonical unit.
_FACTORS: dict[tuple[str, str], float] = {
    ("creatinine", "mg/dl"): 1.0,
    ("creatinine", "umol/l"): 1 / 88.4,
    ("potassium", "meq/l"): 1.0,
    ("potassium", "mmol/l"): 1.0,  # monovalent ion: 1 mmol = 1 mEq
    ("sodium", "meq/l"): 1.0,
    ("sodium", "mmol/l"): 1.0,
    ("glucose", "mg/dl"): 1.0,
    ("glucose", "mmol/l"): 18.016,
    ("bun", "mg/dl"): 1.0,
    ("bun", "mmol/l"): 2.801,  # urea nitrogen: 28.01 g/mol N2
    ("hemoglobin", "g/dl"): 1.0,
    ("hemoglobin", "g/l"): 0.1,
    ("platelets", "k/ul"): 1.0,
    ("wbc", "k/ul"): 1.0,
    ("inr", "ratio"): 1.0,
    ("inr", ""): 1.0,  # unitless; MIMIC INR(PT) has null valueuom
    ("lactate", "mmol/l"): 1.0,
    ("lactate", "mg/dl"): 1 / 9.008,  # lactate 90.08 g/mol
}


class UnitError(ValueError):
    pass


def normalise_unit(unit: str | None) -> str:
    if unit is None or (isinstance(unit, float) and math.isnan(unit)):
        return ""
    key = str(unit).strip().lower().replace(" ", "").replace("µ", "u").replace("μ", "u")
    return _UNIT_ALIASES.get(key, key)


def to_canonical(analyte: str, value: float, unit: str | None) -> float:
    """Convert value in `unit` to the analyte's canonical unit. Raises UnitError for unknown pairs."""
    if analyte not in CANONICAL_UNITS:
        raise UnitError(f"unknown analyte {analyte!r}")
    v = float(value)
    if math.isnan(v):
        raise ValueError("value is NaN")
    u = normalise_unit(unit)
    factor = _FACTORS.get((analyte, u))
    if factor is None:
        raise UnitError(f"no conversion for {analyte} in {unit!r} (normalised {u!r})")
    return v * factor
