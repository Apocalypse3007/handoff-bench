import math

import pandas as pd
import pytest

from handoffbench.data import clean


# ---- numeric parsing with comparators -------------------------------------------------------
@pytest.mark.parametrize(
    "raw, value, comparator",
    [
        (5.2, 5.2, None),
        (5, 5.0, None),
        ("5.2", 5.2, None),
        ("  5.2 ", 5.2, None),
        ("<0.3", 0.3, "<"),
        ("< 0.3", 0.3, "<"),
        (">10.0", 10.0, ">"),
        ("<=2", 2.0, "<="),
        (">= 7", 7.0, ">="),
        ("1,200", 1200.0, None),
        (".5", 0.5, None),
        ("-1", -1.0, None),
        ("+3", 3.0, None),
    ],
)
def test_parse_numeric_ok(raw: object, value: float, comparator: str | None) -> None:
    got = clean.parse_numeric(raw)
    assert got.value == pytest.approx(value)
    assert got.comparator == comparator


@pytest.mark.parametrize(
    "raw",
    [None, math.nan, "", "  ", "ERROR", "hemolyzed", "see note", "5.2.1", "inf", "nan", "1e400", "<", "5 mg", "pos"],
)
def test_parse_numeric_rejects(raw: object) -> None:
    got = clean.parse_numeric(raw)
    assert got.value is None and got.comparator is None


# ---- plausibility ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "analyte, value, ok",
    [
        ("creatinine", 0.1, True), ("creatinine", 25, True), ("creatinine", 0.09, False), ("creatinine", 26, False),
        ("potassium", 1, True), ("potassium", 10, True), ("potassium", 0.9, False), ("potassium", 10.1, False),
        ("sodium", 100, True), ("sodium", 190, True), ("sodium", 99, False), ("sodium", 191, False),
        ("glucose", 10, True), ("glucose", 2000, True), ("glucose", 9, False), ("glucose", 2001, False),
        ("hemoglobin", 2, True), ("hemoglobin", 25, True), ("hemoglobin", 1.9, False), ("hemoglobin", 26, False),
        ("platelets", 1, True), ("platelets", 2000, True), ("platelets", 0.5, False), ("platelets", 2001, False),
        ("inr", 0.5, True), ("inr", 20, True), ("inr", 0.4, False), ("inr", 21, False),
        ("lactate", 0.1, True), ("lactate", 30, True), ("lactate", 0.05, False), ("lactate", 31, False),
        ("bun", 1, True), ("bun", 300, True), ("bun", 0.5, False), ("bun", 301, False),
        ("wbc", 0.1, True), ("wbc", 500, True), ("wbc", 0.05, False), ("wbc", 501, False),
    ],
)
def test_is_plausible(analyte: str, value: float, ok: bool) -> None:
    assert clean.is_plausible(analyte, value) is ok


def test_plausibility_table_covers_all_analytes() -> None:
    from handoffbench.data.units import CANONICAL_UNITS

    assert set(clean.PLAUSIBLE_RANGES) == set(CANONICAL_UNITS)


# ---- age / sex ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [("> 89", 90), (">89", 90), ("45", 45), (" 45 ", 45), ("0", 0), (45, 45), (45.0, 45),
     ("", None), (None, None), (math.nan, None), ("unknown", None), ("-3", None), ("200", None)],
)
def test_parse_eicu_age(raw: object, expected: int | None) -> None:
    assert clean.parse_eicu_age(raw) == expected


@pytest.mark.parametrize(
    "anchor_age, anchor_year, admit_year, expected",
    [(60, 2150, 2150, 60), (60, 2150, 2153, 63), (91, 2150, 2150, 91), (18, 2150, 2149, 17)],
)
def test_mimic_age(anchor_age: int, anchor_year: int, admit_year: int, expected: int) -> None:
    assert clean.mimic_age(anchor_age, anchor_year, admit_year) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [("Male", "M"), ("Female", "F"), ("M", "M"), ("F", "F"), ("male", "M"), (" F ", "F"),
     ("Unknown", None), ("Other", None), ("", None), (None, None), (math.nan, None)],
)
def test_parse_sex(raw: object, expected: str | None) -> None:
    assert clean.parse_sex(raw) == expected


# ---- clean_labs pipeline --------------------------------------------------------------------
def _labs(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["stay_id", "analyte", "t_collected", "t_available", "raw_value", "unit"])


def test_clean_labs_end_to_end() -> None:
    raw = _labs(
        [
            ("s1", "creatinine", 0.0, 60.0, 1.1, "mg/dL"),        # kept
            ("s1", "creatinine", 0.0, 60.0, 1.1, "mg/dL"),        # exact duplicate -> removed
            ("s1", "creatinine", 10.0, 70.0, "88.4", "umol/L"),   # converted to 1.0
            ("s1", "potassium", 0.0, 60.0, ">10.0", "mmol/L"),    # comparator stripped -> 10.0 kept
            ("s1", "lactate", 0.0, 60.0, "<0.3", "mmol/L"),       # comparator stripped -> 0.3 kept
            ("s1", "potassium", 5.0, 65.0, "ERROR", "mmol/L"),    # non-numeric -> dropped
            ("s1", "sodium", 0.0, 60.0, 50, "mmol/L"),            # implausible -> dropped
            ("s1", "glucose", 0.0, 60.0, 5.0, "g/dL"),            # unknown unit -> dropped
        ]
    )
    report = clean.CleaningReport()
    out = clean.clean_labs(raw, report, source="eicu")
    assert len(out) == 4
    assert list(out.columns) == ["stay_id", "analyte", "t_available", "t_collected", "value", "unit"]
    cre = out[out.analyte == "creatinine"].sort_values("t_collected")
    assert cre.value.tolist() == pytest.approx([1.1, 1.0])
    assert set(out.unit[out.analyte == "creatinine"]) == {"mg/dL"}
    c = report.counts["eicu"]["labs"]
    assert c["rows_in"] == 8
    assert c["duplicates_removed"] == 1
    assert c["comparators_stripped"] == 2
    assert c["dropped_non_numeric"] == 1
    assert c["dropped_implausible"] == {"sodium": 1}
    assert c["dropped_unknown_unit"] == {"glucose:g/dl": 1}
    assert c["rows_out"] == 4


def test_clean_labs_dedup_happens_after_unit_conversion() -> None:
    # same physical value reported in two units at the same time is a duplicate
    raw = _labs([("s1", "creatinine", 0.0, 60.0, 1.0, "mg/dL"), ("s1", "creatinine", 0.0, 60.0, 88.4, "umol/L")])
    out = clean.clean_labs(raw, clean.CleaningReport(), source="x")
    assert len(out) == 1


def test_clean_labs_same_value_different_time_is_not_duplicate() -> None:
    raw = _labs([("s1", "potassium", 0.0, 60.0, 4.0, "mEq/L"), ("s1", "potassium", 30.0, 90.0, 4.0, "mEq/L")])
    assert len(clean.clean_labs(raw, clean.CleaningReport(), source="x")) == 2


def test_same_time_conflict_averaged() -> None:
    """Two different results for the same stay/analyte/collection time -> one row with the mean."""
    raw = _labs([("s1", "glucose", 100.0, 160.0, 123.0, "mg/dL"), ("s1", "glucose", 100.0, 160.0, 116.0, "mg/dL")])
    r = clean.CleaningReport()
    out = clean.clean_labs(raw, r, source="x")
    assert len(out) == 1 and out.value.iloc[0] == pytest.approx(119.5)
    assert r.counts["x"]["labs"]["same_time_conflicts_averaged"] == 1


def test_same_time_conflict_uses_latest_availability() -> None:
    """The average can only be known once BOTH results are available (no leakage)."""
    raw = _labs([("s1", "potassium", 0.0, 30.0, 4.0, "mEq/L"), ("s1", "potassium", 0.0, 90.0, 5.0, "mEq/L")])
    out = clean.clean_labs(raw, clean.CleaningReport(), source="x")
    assert len(out) == 1 and out.t_available.iloc[0] == 90.0 and out.value.iloc[0] == 4.5


def test_same_time_three_values_and_other_groups_untouched() -> None:
    raw = _labs([
        ("s1", "sodium", 0.0, 60.0, 138.0, "mEq/L"),
        ("s1", "sodium", 0.0, 60.0, 139.0, "mEq/L"),
        ("s1", "sodium", 0.0, 60.0, 143.0, "mEq/L"),
        ("s1", "sodium", 30.0, 90.0, 140.0, "mEq/L"),   # different time
        ("s2", "sodium", 0.0, 60.0, 150.0, "mEq/L"),    # different stay
        ("s1", "potassium", 0.0, 60.0, 4.0, "mEq/L"),   # different analyte
    ])
    r = clean.CleaningReport()
    out = clean.clean_labs(raw, r, source="x").sort_values(["stay_id", "analyte", "t_collected"])
    assert out.value.tolist() == pytest.approx([4.0, 140.0, 140.0, 150.0])
    assert r.counts["x"]["labs"]["same_time_conflicts_averaged"] == 1


def test_no_conflict_counter_zero() -> None:
    raw = _labs([("s1", "potassium", 0.0, 60.0, 4.0, "mEq/L")])
    r = clean.CleaningReport()
    clean.clean_labs(raw, r, source="x")
    assert r.counts["x"]["labs"]["same_time_conflicts_averaged"] == 0


def test_clean_labs_empty() -> None:
    out = clean.clean_labs(_labs([]), clean.CleaningReport(), source="x")
    assert out.empty and list(out.columns) == ["stay_id", "analyte", "t_available", "t_collected", "value", "unit"]


def test_clean_labs_rejects_available_before_collected() -> None:
    raw = _labs([("s1", "potassium", 60.0, 0.0, 4.0, "mEq/L")])
    with pytest.raises(ValueError):
        clean.clean_labs(raw, clean.CleaningReport(), source="x")


# ---- cleaning report ------------------------------------------------------------------------
def test_report_add_and_nested_counts() -> None:
    r = clean.CleaningReport()
    r.add("eicu", "meds", "cancelled_dropped", 3)
    r.add("eicu", "meds", "cancelled_dropped", 2)
    r.add_keyed("eicu", "labs", "dropped_implausible", "sodium")
    r.add_keyed("eicu", "labs", "dropped_implausible", "sodium", 2)
    r.set("eicu", "meds", "rows_in", 10)
    assert r.counts["eicu"]["meds"]["cancelled_dropped"] == 5
    assert r.counts["eicu"]["labs"]["dropped_implausible"] == {"sodium": 3}
    assert r.counts["eicu"]["meds"]["rows_in"] == 10


def test_report_json_roundtrip(tmp_path) -> None:
    import json

    r = clean.CleaningReport()
    r.add("mimic", "labs", "rows_in", 7)
    p = tmp_path / "cleaning_report.json"
    r.write(p)
    assert json.loads(p.read_text())["mimic"]["labs"]["rows_in"] == 7
