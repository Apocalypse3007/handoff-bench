import math

import pytest

from handoffbench.data import units


@pytest.mark.parametrize(
    "analyte, value, unit, expected",
    [
        # identity in canonical units (including spelling variants seen in the data)
        ("creatinine", 1.2, "mg/dL", 1.2),
        ("creatinine", 1.2, "MG/DL", 1.2),
        ("potassium", 4.1, "mEq/L", 4.1),
        ("potassium", 4.1, "mmol/L", 4.1),        # eICU reports K in mmol/L (monovalent: 1:1)
        ("sodium", 140, "mmol/L", 140.0),
        ("sodium", 140, "meq/l", 140.0),
        ("glucose", 100, "mg/dL", 100.0),
        ("bun", 20, "mg/dL", 20.0),
        ("hemoglobin", 10.3, "g/dL", 10.3),
        ("platelets", 201, "K/uL", 201.0),
        ("platelets", 201, "K/mcL", 201.0),       # eICU spelling
        ("platelets", 201, "10^9/L", 201.0),
        ("wbc", 9.7, "K/uL", 9.7),
        ("wbc", 9.7, "x10E3/uL", 9.7),
        ("inr", 1.3, "ratio", 1.3),
        ("inr", 1.3, None, 1.3),                  # MIMIC INR(PT) has null valueuom
        ("inr", 1.3, "", 1.3),
        ("lactate", 2.0, "mmol/L", 2.0),
        # real conversions
        ("creatinine", 88.4, "umol/L", 1.0),
        ("creatinine", 176.8, "µmol/L", 2.0),
        ("creatinine", 176.8, "μmol/L", 2.0),     # Greek mu vs micro sign
        ("glucose", 5.0, "mmol/L", 90.08),
        ("hemoglobin", 103, "g/L", 10.3),
        ("lactate", 18.016, "mg/dL", 2.0),
        ("bun", 7.14, "mmol/L", 20.0),
    ],
)
def test_to_canonical(analyte: str, value: float, unit: str | None, expected: float) -> None:
    assert units.to_canonical(analyte, value, unit) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize(
    "analyte, unit",
    [("creatinine", "mmol/L"), ("potassium", "mg/dL"), ("glucose", "g/dL"), ("inr", "sec"), ("wbc", "%")],
)
def test_unknown_unit_raises(analyte: str, unit: str) -> None:
    with pytest.raises(units.UnitError):
        units.to_canonical(analyte, 1.0, unit)


def test_unknown_analyte_raises() -> None:
    with pytest.raises(units.UnitError):
        units.to_canonical("troponin", 1.0, "ng/mL")


def test_missing_unit_only_allowed_for_unitless_analytes() -> None:
    with pytest.raises(units.UnitError):
        units.to_canonical("creatinine", 1.0, None)


def test_canonical_units_table_covers_all_ten_analytes() -> None:
    assert set(units.CANONICAL_UNITS) == {
        "creatinine", "potassium", "sodium", "glucose", "bun",
        "hemoglobin", "platelets", "wbc", "inr", "lactate",
    }


def test_every_analyte_converts_from_its_own_canonical_unit() -> None:
    for analyte, unit in units.CANONICAL_UNITS.items():
        assert units.to_canonical(analyte, 3.0, unit) == 3.0


@pytest.mark.parametrize(
    "raw, expected",
    [("mg/dL", "mg/dl"), (" MG/DL ", "mg/dl"), ("K/mcL", "k/ul"), ("k/mm cu", "k/ul"), ("10^3/uL", "k/ul"),
     ("mEq/L", "meq/l"), ("µmol/L", "umol/l"), ("μmol/L", "umol/l"), (None, ""), ("", "")],
)
def test_normalise_unit(raw: str | None, expected: str) -> None:
    assert units.normalise_unit(raw) == expected


def test_nan_value_raises() -> None:
    with pytest.raises(ValueError):
        units.to_canonical("creatinine", math.nan, "mg/dL")
