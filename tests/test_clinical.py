"""Clinical helpers: CKD-EPI 2021 eGFR and the creatinine-rise test.

The three eGFR cases are hand-computed from the published formula
    142 x min(Scr/k,1)^a x max(Scr/k,1)^-1.200 x 0.9938^age x (1.012 if female)
with k = 0.7 (F) / 0.9 (M) and a = -0.241 (F) / -0.302 (M).
"""

from __future__ import annotations

import pytest

from handoffbench.chart.view import ChartView
from handoffbench.data.schema import LabResult, Patient, Stay
from handoffbench.data.units import CANONICAL_UNITS
from handoffbench.tasks import clinical

T = 1440.0
STAY = "eicu:1"


def _view(labs=(), t: float = T, age: int = 60, sex: str = "M") -> ChartView:
    patient = Patient(patient_id="eicu:p1", source="eicu", hospital_id="1", sex=sex, age=age)
    stay = Stay(stay_id=STAY, patient_id="eicu:p1", hospital_id="1", age=age, t_icu_admit=0.0, t_end=20_000.0,
                died_in_hospital=False)
    return ChartView.from_records(patient=patient, stay=stay, labs=list(labs), meds=[], diagnoses=[], t=t)


def _lab(analyte: str, value: float, t_available: float) -> LabResult:
    return LabResult(stay_id=STAY, analyte=analyte, value=value, unit=CANONICAL_UNITS[analyte],
                     t_available=t_available, t_collected=t_available - 30)


# ---- eGFR: the three hand-computed cases --------------------------------------------------------

HAND_COMPUTED = [
    # (creatinine mg/dL, age, sex, expected eGFR mL/min/1.73m^2)
    (1.0, 60, "M", 86.1626),   # Scr/k = 1.1111 -> 142 * 1.1111^-1.2 * 0.9938^60
    (2.0, 70, "F", 26.3803),   # Scr/k = 2.8571 -> ... * 1.012 for female
    (0.6, 40, "M", 125.1491),  # Scr below k, so the min() branch carries the exponent a
]


@pytest.mark.parametrize("scr,age,sex,expected", HAND_COMPUTED)
def test_egfr_hand_computed(scr: float, age: int, sex: str, expected: float) -> None:
    assert clinical.egfr_ckdepi(scr, age, sex) == pytest.approx(expected, rel=1e-4)


def test_egfr_female_multiplier_is_1_012() -> None:
    """At Scr == kappa both exponent branches vanish, so the sexes differ only by the 1.012 factor."""
    male = clinical.egfr_ckdepi(0.9, 50, "M")
    female = clinical.egfr_ckdepi(0.7, 50, "F")
    assert female / male == pytest.approx(1.012, rel=1e-9)


def test_egfr_is_lower_for_a_woman_at_the_same_creatinine() -> None:
    """kappa is 0.7 for women, so the same creatinine implies worse kidney function than in a man
    (women make less creatinine). The 1.012 factor does not offset that. Published values for
    Scr 1.0 at age 50: male ~92, female ~69."""
    assert clinical.egfr_ckdepi(1.0, 50, "M") == pytest.approx(91.69, rel=1e-3)
    assert clinical.egfr_ckdepi(1.0, 50, "F") == pytest.approx(68.63, rel=1e-3)


def test_egfr_falls_with_age_and_with_creatinine() -> None:
    assert clinical.egfr_ckdepi(1.0, 80, "M") < clinical.egfr_ckdepi(1.0, 30, "M")
    assert clinical.egfr_ckdepi(4.0, 60, "M") < clinical.egfr_ckdepi(1.0, 60, "M")


def test_egfr_is_continuous_at_the_kappa_knot() -> None:
    """min()/max() branches must agree where Scr == kappa."""
    below = clinical.egfr_ckdepi(0.9 - 1e-9, 60, "M")
    above = clinical.egfr_ckdepi(0.9 + 1e-9, 60, "M")
    assert below == pytest.approx(above, rel=1e-6)


@pytest.mark.parametrize("scr", [0.0, -1.0])
def test_egfr_rejects_impossible_creatinine(scr: float) -> None:
    with pytest.raises(ValueError):
        clinical.egfr_ckdepi(scr, 60, "M")


@pytest.mark.parametrize("age", [-1, 200])
def test_egfr_rejects_impossible_age(age: int) -> None:
    with pytest.raises(ValueError):
        clinical.egfr_ckdepi(1.0, age, "M")


def test_egfr_rejects_unknown_sex() -> None:
    with pytest.raises(ValueError):
        clinical.egfr_ckdepi(1.0, 60, "X")


# ---- eGFR from a chart -----------------------------------------------------------------------------


def test_egfr_from_chart_uses_latest_visible_creatinine() -> None:
    v = _view([_lab("creatinine", 1.0, T - 600), _lab("creatinine", 2.0, T - 60)], age=70, sex="F")
    assert clinical.egfr(v) == pytest.approx(26.3803, rel=1e-4)


def test_egfr_from_chart_ignores_results_not_yet_available() -> None:
    v = _view([_lab("creatinine", 1.0, T - 60), _lab("creatinine", 5.0, T + 60)], age=60, sex="M")
    assert clinical.egfr(v) == pytest.approx(86.1626, rel=1e-4)


def test_egfr_is_none_without_creatinine() -> None:
    assert clinical.egfr(_view()) is None


def test_egfr_uses_the_stay_age_not_the_patient_age() -> None:
    """Stay.age is the age at this stay; eGFR must track it (ChartView carries the stay age)."""
    v = _view([_lab("creatinine", 1.0, T - 60)], age=40)
    assert clinical.egfr(v) == pytest.approx(clinical.egfr_ckdepi(1.0, 40, "M"), rel=1e-9)


# ---- creatinine rise -------------------------------------------------------------------------------


def test_creatinine_rise_from_lowest_value_in_the_window() -> None:
    # all three are inside 48 h (2000 min = 33 h), so the baseline is the lowest of them, 0.8
    v = _view([_lab("creatinine", 0.8, T - 2000), _lab("creatinine", 0.9, T - 1000),
               _lab("creatinine", 1.4, T - 60)])
    assert clinical.creatinine_rise(v, hours=48) == pytest.approx(0.6)


def test_creatinine_rise_survives_binary_floating_point() -> None:
    """0.9 -> 1.2 is a 0.3 rise to anyone reading the chart; in raw floats it is 0.2999999999999999."""
    v = _view([_lab("creatinine", 0.9, T - 1000), _lab("creatinine", 1.2, T - 60)])
    assert clinical.creatinine_rise(v, hours=48) == 0.3
    assert clinical.creatinine_rise(v, hours=48) >= 0.3


def test_creatinine_rise_ignores_values_outside_the_window() -> None:
    v = _view([_lab("creatinine", 0.5, T - 5000), _lab("creatinine", 1.0, T - 60)])
    assert clinical.creatinine_rise(v, hours=48) is None  # only one value inside 48h


def test_creatinine_rise_is_zero_when_improving() -> None:
    v = _view([_lab("creatinine", 2.0, T - 1000), _lab("creatinine", 1.0, T - 60)])
    assert clinical.creatinine_rise(v, hours=48) == pytest.approx(0.0)


def test_creatinine_rise_needs_two_values() -> None:
    assert clinical.creatinine_rise(_view([_lab("creatinine", 1.0, T - 60)])) is None
    assert clinical.creatinine_rise(_view()) is None


def test_creatinine_rise_compares_against_the_latest_not_the_maximum() -> None:
    """A spike that has already come back down is not a current rise."""
    v = _view([_lab("creatinine", 1.0, T - 1000), _lab("creatinine", 3.0, T - 500),
               _lab("creatinine", 1.0, T - 60)])
    assert clinical.creatinine_rise(v, hours=48) == pytest.approx(0.0)


# ---- small lab helpers -----------------------------------------------------------------------------


def test_latest_value_helper() -> None:
    v = _view([_lab("potassium", 5.9, T - 60)])
    assert clinical.latest(v, "potassium") == 5.9
    assert clinical.latest(v, "lactate") is None


def test_has_recent_helper() -> None:
    v = _view([_lab("potassium", 4.0, T - 100), _lab("creatinine", 1.0, T - 5000)])
    assert clinical.has_recent(v, "potassium", hours=24)
    assert not clinical.has_recent(v, "creatinine", hours=24)
    assert not clinical.has_recent(v, "lactate", hours=24)
