"""Clinical calculations that read a ChartView.

eGFR is CKD-EPI 2021 (race-free). It is unreliable while kidney function is changing quickly, which
is common in the ICU; that limitation is stated in the README and is why the rules that use it are
conservative.
"""

from __future__ import annotations

from handoffbench.chart.view import ChartView

# CKD-EPI 2021 constants, by sex.
_KAPPA = {"F": 0.7, "M": 0.9}
_ALPHA = {"F": -0.241, "M": -0.302}
_FEMALE_FACTOR = 1.012
_AGE_BASE = 0.9938
_INTERCEPT = 142.0
_BETA = -1.200

CREATININE_RISE_WINDOW_H = 48.0
#: Decimal places a difference between two lab values is rounded to before any threshold test.
LAB_DECIMALS = 3


def egfr_ckdepi(creatinine: float, age: int | float, sex: str) -> float:
    """eGFR in mL/min/1.73 m^2 from serum creatinine in mg/dL (CKD-EPI 2021)."""
    if creatinine <= 0:
        raise ValueError(f"creatinine must be positive, got {creatinine}")
    if not 0 <= age <= 130:
        raise ValueError(f"implausible age {age}")
    if sex not in _KAPPA:
        raise ValueError(f"sex must be 'M' or 'F', got {sex!r}")
    ratio = creatinine / _KAPPA[sex]
    value = (_INTERCEPT
             * min(ratio, 1.0) ** _ALPHA[sex]
             * max(ratio, 1.0) ** _BETA
             * _AGE_BASE ** age)
    return value * _FEMALE_FACTOR if sex == "F" else value


def creatinine_for_egfr(target_egfr: float, age: int | float, sex: str) -> float:
    """Inverse of `egfr_ckdepi` on the impaired-kidney branch (Scr > kappa). Used by tests and by
    the episode sampler to reason about where a threshold sits."""
    if target_egfr <= 0:
        raise ValueError("target eGFR must be positive")
    if sex not in _KAPPA:
        raise ValueError(f"sex must be 'M' or 'F', got {sex!r}")
    factor = _INTERCEPT * _AGE_BASE ** age * (_FEMALE_FACTOR if sex == "F" else 1.0)
    return _KAPPA[sex] * (target_egfr / factor) ** (1.0 / _BETA)


def latest(chart: ChartView, analyte: str) -> float | None:
    """Latest visible value for an analyte, or None if nothing has resulted."""
    return chart.lab_value(analyte)


def has_recent(chart: ChartView, analyte: str, hours: float) -> bool:
    """True if at least one result for this analyte became available within `hours` before t."""
    return bool(chart.labs(analyte, hours=hours, limit=1))


def egfr(chart: ChartView) -> float | None:
    """eGFR from the latest visible creatinine and the patient's age at this stay."""
    creatinine = latest(chart, "creatinine")
    if creatinine is None or creatinine <= 0:
        return None
    return egfr_ckdepi(creatinine, chart.age, chart.sex)


def creatinine_rise(chart: ChartView, hours: float = CREATININE_RISE_WINDOW_H) -> float | None:
    """Rise from the lowest creatinine in the window to the latest one, in mg/dL.

    Returns None when fewer than two results are visible inside the window, so "we cannot tell" is
    never silently reported as "no rise". A spike that has already resolved gives 0.0, not the peak.

    The difference is rounded to `LAB_DECIMALS` before it is returned. Creatinine is reported to two
    decimals, but in binary floating point 1.2 - 0.9 is 0.29999999999999993, which would sit just
    under a 0.3 threshold and silently fail to fire a rule on a rise a clinician would call 0.3.
    """
    values = chart.labs("creatinine", hours=hours)
    if len(values) < 2:
        return None
    current = values[0].value  # newest first
    return round(max(0.0, current - min(v.value for v in values)), LAB_DECIMALS)
