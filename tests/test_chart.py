"""Unit tests for ChartView, the chart tools and the renderers.

The leakage property test over real stays lives in tests/test_leakage.py.
"""

from __future__ import annotations

import dataclasses

import pytest
from typer.testing import CliRunner

from handoffbench.chart import render, tools
from handoffbench.chart.view import ANALYTES, FORBIDDEN_FIELDS, ChartTimeError, ChartView, censor_future_stop
from handoffbench.cli import app
from handoffbench.data.schema import Diagnosis, LabResult, MedOrder, Patient, Stay
from handoffbench.data.units import CANONICAL_UNITS

T = 1440.0
STAY = "eicu:1"


def _patient(**kw) -> Patient:
    return Patient(**{"patient_id": "eicu:p1", "source": "eicu", "hospital_id": "59", "sex": "M", "age": 70, **kw})


def _stay(**kw) -> Stay:
    return Stay(**{"stay_id": STAY, "patient_id": "eicu:p1", "hospital_id": "59", "age": 70,
                   "t_icu_admit": 0.0, "t_end": 5000.0, "died_in_hospital": True, "situation": "Sepsis", **kw})


def _lab(analyte: str, value: float, t_available: float, t_collected: float | None = None,
         stay_id: str = STAY) -> LabResult:
    return LabResult(stay_id=stay_id, analyte=analyte, value=value, unit=CANONICAL_UNITS[analyte],
                     t_available=t_available,
                     t_collected=t_available - 60 if t_collected is None else t_collected)


def _med(name: str, t_start: float, t_stop: float | None = None, classes: list[str] | None = None,
         route: str | None = None, dose: str | None = None, stay_id: str = STAY, kind: str = "order") -> MedOrder:
    return MedOrder(stay_id=stay_id, drug_raw=name, drug_class=classes or [], t_start=t_start, t_stop=t_stop,
                    route=route, dose=dose, kind=kind)


def _view(labs=(), meds=(), diagnoses=(), t: float = T, patient=None, stay=None) -> ChartView:
    return ChartView.from_records(patient=patient or _patient(), stay=stay or _stay(),
                                  labs=labs, meds=meds, diagnoses=diagnoses, t=t)


# ---- construction and leakage by construction -------------------------------------------------


def test_view_carries_no_outcome_field() -> None:
    names = {f.name for f in dataclasses.fields(_view())}
    assert not names & FORBIDDEN_FIELDS
    v = _view()
    for banned in FORBIDDEN_FIELDS:
        assert not hasattr(v, banned), banned


def test_view_is_frozen_and_slotted() -> None:
    v = _view()
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.t = 0.0  # type: ignore[misc]
    # frozen + slots: a brand new attribute cannot be attached at all
    with pytest.raises((AttributeError, TypeError, dataclasses.FrozenInstanceError)):
        v.died_in_hospital = True  # type: ignore[attr-defined]


def test_view_does_not_store_the_stay_object() -> None:
    """Nothing reachable from the view is a Stay (which would carry t_end and the outcome)."""
    v = _view(labs=[_lab("potassium", 4.0, T - 60)], meds=[_med("Heparin", T - 60)])
    for f in dataclasses.fields(v):
        value = getattr(v, f.name)
        items = value if isinstance(value, tuple) else [value]
        assert not any(isinstance(x, Stay) for x in items)


def test_t_before_admission_rejected() -> None:
    with pytest.raises(ChartTimeError):
        _view(t=-1.0)


def test_t_after_stay_end_rejected() -> None:
    with pytest.raises(ChartTimeError):
        _view(stay=_stay(t_end=1000.0), t=1000.1)


def test_t_at_both_stay_boundaries_allowed() -> None:
    assert _view(stay=_stay(t_end=1000.0), t=0.0).t == 0.0
    assert _view(stay=_stay(t_end=1000.0), t=1000.0).t == 1000.0


def test_stay_must_belong_to_patient() -> None:
    with pytest.raises(ValueError, match="does not belong"):
        _view(stay=_stay(patient_id="eicu:other"))


@pytest.mark.parametrize("kind,rec", [
    ("lab", _lab("potassium", 4.0, 100.0, stay_id="eicu:999")),
    ("med", _med("Heparin", 100.0, stay_id="eicu:999")),
])
def test_records_from_another_stay_rejected(kind: str, rec) -> None:
    kwargs = {"labs": [rec]} if kind == "lab" else {"meds": [rec]}
    with pytest.raises(ValueError, match="eicu:999"):
        _view(**kwargs)


def test_diagnosis_from_another_stay_rejected() -> None:
    with pytest.raises(ValueError, match="eicu:999"):
        _view(diagnoses=[Diagnosis(stay_id="eicu:999", text="sepsis", t_known=10.0)])


def test_view_accepts_generators() -> None:
    v = _view(labs=(x for x in [_lab("potassium", 4.0, T - 60)]))
    assert len(v.labs()) == 1


# ---- visibility filtering ----------------------------------------------------------------------


def test_lab_visible_at_exactly_t_but_not_after() -> None:
    v = _view(labs=[_lab("potassium", 5.9, T), _lab("potassium", 7.0, T + 0.1)])
    assert [x.value for x in v.labs("potassium")] == [5.9]


def test_lab_filtered_by_availability_not_collection() -> None:
    """Collected before t, resulted after t: still invisible."""
    v = _view(labs=[_lab("creatinine", 3.0, t_available=T + 30, t_collected=T - 300)])
    assert v.labs() == ()


def test_med_visible_at_exactly_t_but_not_after() -> None:
    v = _view(meds=[_med("A", T), _med("B", T + 0.1)])
    assert [m.drug_raw for m in v.meds()] == ["A"]


def test_diagnosis_visibility() -> None:
    v = _view(diagnoses=[
        Diagnosis(stay_id=STAY, text="discharge coded", t_known=None),
        Diagnosis(stay_id=STAY, text="now", t_known=T),
        Diagnosis(stay_id=STAY, text="later", t_known=T + 1),
    ])
    assert v.problems() == ("now",)


def test_discharge_coded_diagnosis_never_visible_even_at_stay_end() -> None:
    v = _view(stay=_stay(t_end=1000.0), diagnoses=[Diagnosis(stay_id=STAY, text="dx", t_known=None)], t=1000.0)
    assert v.problems() == ()


# ---- future stop censoring ----------------------------------------------------------------------


def test_future_stop_is_censored() -> None:
    v = _view(meds=[_med("Heparin", T - 100, t_stop=T + 500)])
    assert v.meds()[0].t_stop is None
    assert v.meds()[0].is_active(T)


def test_past_stop_is_kept() -> None:
    v = _view(meds=[_med("Heparin", T - 100, t_stop=T - 10)])
    assert v.meds()[0].t_stop == T - 10


def test_stop_exactly_at_t_is_kept_and_not_active() -> None:
    v = _view(meds=[_med("Heparin", T - 100, t_stop=T)])
    assert v.meds()[0].t_stop == T
    assert v.active_meds() == ()


def test_censor_future_stop_is_a_noop_for_open_orders() -> None:
    m = _med("A", 0.0, None)
    assert censor_future_stop(m, T) is m


def test_censor_future_stop_keeps_every_other_field() -> None:
    m = _med("Heparin", 0.0, t_stop=T + 1, classes=["anticoagulant"], route="IV", dose="1200 units/hr",
             kind="infusion")
    c = censor_future_stop(m, T)
    assert c.model_dump(exclude={"t_stop"}) == m.model_dump(exclude={"t_stop"})


# ---- lab accessors --------------------------------------------------------------------------------


def test_labs_newest_first() -> None:
    v = _view(labs=[_lab("potassium", 4.0, T - 600), _lab("potassium", 5.0, T - 60), _lab("potassium", 4.5, T - 300)])
    assert [x.value for x in v.labs("potassium")] == [5.0, 4.5, 4.0]


def test_labs_hours_window_is_inclusive_at_the_edge() -> None:
    v = _view(labs=[_lab("potassium", 4.0, T - 120), _lab("potassium", 5.0, T - 121)])
    assert [x.value for x in v.labs("potassium", hours=2)] == [4.0]


def test_labs_limit() -> None:
    v = _view(labs=[_lab("glucose", float(i), T - i) for i in range(1, 20)])
    assert len(v.labs("glucose", limit=10)) == 10


def test_labs_unknown_analyte_raises() -> None:
    with pytest.raises(KeyError):
        _view().labs("troponin")


def test_labs_all_analytes_when_none() -> None:
    v = _view(labs=[_lab("potassium", 4.0, T - 10), _lab("sodium", 140.0, T - 20)])
    assert {x.analyte for x in v.labs()} == {"potassium", "sodium"}


def test_latest_lab_and_lab_value() -> None:
    v = _view(labs=[_lab("creatinine", 1.0, T - 600), _lab("creatinine", 2.0, T - 10)])
    assert v.latest_lab("creatinine").value == 2.0
    assert v.lab_value("creatinine") == 2.0
    assert v.latest_lab("lactate") is None
    assert v.lab_value("lactate") is None


def test_lab_panel_covers_every_analyte() -> None:
    panel = _view(labs=[_lab("potassium", 4.0, T - 10)]).lab_panel()
    assert list(panel) == list(ANALYTES) == sorted(CANONICAL_UNITS)
    assert panel["potassium"].value == 4.0
    assert all(panel[a] is None for a in ANALYTES if a != "potassium")


# ---- med accessors ----------------------------------------------------------------------------------


def test_active_meds_excludes_stopped_and_includes_open() -> None:
    v = _view(meds=[_med("stopped", T - 500, t_stop=T - 100), _med("open", T - 50), _med("running", T - 50, T + 50)])
    assert [m.drug_raw for m in v.active_meds()] == ["open", "running"]


def test_med_history_window() -> None:
    v = _view(meds=[
        _med("started_in_window", T - 60),
        _med("stopped_in_window", T - 9000, t_stop=T - 30),
        _med("old_and_untouched", T - 9000, t_stop=T - 8000),  # started 150h ago, stopped 133h ago
    ])
    names = {m.drug_raw for m in v.med_history(72)}
    assert names == {"started_in_window", "stopped_in_window"}


def test_med_history_none_means_everything_visible() -> None:
    v = _view(meds=[_med("old", 1.0, t_stop=2.0)])
    assert len(v.med_history(None)) == 1
    assert v.med_history(1) == ()


def test_med_history_ignores_a_censored_future_stop() -> None:
    """A long-running drip started outside the window is not pulled in by its future stop."""
    v = _view(meds=[_med("drip", T - 5000, t_stop=T + 10)])
    assert v.med_history(72) == ()


def test_active_classes() -> None:
    v = _view(meds=[_med("Heparin", T - 10, classes=["anticoagulant"]),
                    _med("Norepinephrine", T - 10, classes=["vasopressor"]),
                    _med("Old", T - 500, t_stop=T - 100, classes=["nsaid"])])
    assert v.active_classes() == frozenset({"anticoagulant", "vasopressor"})
    assert v.has_active_class("vasopressor")
    assert not v.has_active_class("nsaid")


def test_problems_deduplicates_keeping_newest_first() -> None:
    v = _view(diagnoses=[Diagnosis(stay_id=STAY, text="sepsis", t_known=10.0),
                         Diagnosis(stay_id=STAY, text="sepsis", t_known=20.0),
                         Diagnosis(stay_id=STAY, text="aki", t_known=30.0)])
    assert v.problems() == ("aki", "sepsis")


def test_demographics_and_hours_ago() -> None:
    v = _view()
    assert v.demographics() == {"age": 70, "sex": "M"}
    assert v.hours_ago(T - 90) == 1.5
    assert v.hours_ago(T) == 0.0


# ---- renderers ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("value,expected", [
    (5.9, "5.9"), (200.0, "200"), (1.004, "1"), (1.25, "1.25"), (0.0, "0"), (-0.001, "0"), (1234567.0, "1234567"),
])
def test_fmt_number(value: float, expected: str) -> None:
    assert render.fmt_number(value) == expected


def test_fmt_number_never_uses_exponent() -> None:
    assert "e" not in render.fmt_number(1e-7)


@pytest.mark.parametrize("hours,expected", [(0.0, "just now"), (0.05, "just now"), (3.21, "3.2h ago"), (0.1, "0.1h ago")])
def test_fmt_hours_ago(hours: float, expected: str) -> None:
    assert render.fmt_hours_ago(hours) == expected


def test_fmt_hours_ago_rejects_future() -> None:
    with pytest.raises(ValueError, match="after t"):
        render.fmt_hours_ago(-0.5)


def test_render_lab_line() -> None:
    v = _view(labs=[_lab("potassium", 5.92, T - 120)])
    assert render.render_lab(v, v.labs()[0]) == "potassium 5.92 mEq/L (2.0h ago)"


def test_render_med_line_with_everything() -> None:
    v = _view(meds=[_med("Heparin Sodium", T - 300, t_stop=T - 60, classes=["anticoagulant"], route="IV",
                         dose="1200 units/hr")])
    assert render.render_med(v, v.meds()[0]) == (
        "Heparin Sodium [anticoagulant] IV 1200 units/hr, started 5.0h ago, stopped 1.0h ago")


def test_render_med_line_hides_future_stop() -> None:
    v = _view(meds=[_med("Heparin", T - 300, t_stop=T + 300)])
    assert "stopped" not in render.render_med(v, v.meds()[0])


def test_render_med_classes_are_sorted() -> None:
    v = _view(meds=[_med("X", T - 60, classes=["nsaid", "anticoagulant"])])
    assert "[anticoagulant,nsaid]" in render.render_med(v, v.meds()[0])


def test_render_panel_marks_missing_analytes() -> None:
    out = render.render_panel(_view(labs=[_lab("potassium", 4.0, T - 60)]))
    lines = out.splitlines()
    assert len(lines) == len(ANALYTES)
    assert lines[0].startswith(ANALYTES[0])
    assert "potassium: 4 mEq/L (1.0h ago)" in lines
    assert out.count(render.NOT_RESULTED) == len(ANALYTES) - 1


def test_render_labs_and_meds_empty_text() -> None:
    assert render.render_labs(_view(), ()) == "no results"
    assert render.render_meds(_view(), (), empty="none at all") == "none at all"
    assert render.render_problems(_view()) == "none recorded"


def test_render_chart_sections_and_no_absolute_dates() -> None:
    v = _view(labs=[_lab("potassium", 4.0, T - 60)], meds=[_med("Heparin", T - 60, classes=["anticoagulant"])],
              diagnoses=[Diagnosis(stay_id=STAY, text="sepsis", t_known=10.0)])
    out = render.render_chart(v)
    for section in ("LAB PANEL", "ACTIVE MEDS", "MED HISTORY", "PROBLEMS"):
        assert section in out
    assert "70y M" in out and "Sepsis" in out and "sepsis" in out
    assert "20" not in out.split("PROBLEMS")[0].replace("1440", "")  # no stray year-like numbers


# ---- tools --------------------------------------------------------------------------------------------


def _tool_view() -> ChartView:
    return _view(
        labs=[_lab("potassium", 5.9, T - 60), _lab("potassium", 4.1, T - 5000), _lab("creatinine", 2.2, T - 30)],
        meds=[_med("Heparin", T - 300, classes=["anticoagulant"], route="IV", dose="1200 units/hr"),
              _med("Ibuprofen", T - 9000, t_stop=T - 8000, classes=["nsaid"], route="PO", dose="400")],
        diagnoses=[Diagnosis(stay_id=STAY, text="sepsis", t_known=10.0)],
    )


def test_get_labs_default_window_hides_older_values() -> None:
    out = tools.call_tool(_tool_view(), "get_labs", {"analyte": "potassium"})
    assert out == "potassium 5.9 mEq/L (1.0h ago)"


def test_get_labs_wider_window() -> None:
    out = tools.call_tool(_tool_view(), "get_labs", {"analyte": "potassium", "hours": 100})
    assert out.splitlines() == ["potassium 5.9 mEq/L (1.0h ago)", "potassium 4.1 mEq/L (83.3h ago)"]


def test_get_labs_caps_at_ten_values() -> None:
    v = _view(labs=[_lab("glucose", float(i), T - i) for i in range(1, 30)])
    assert len(tools.call_tool(v, "get_labs", {"analyte": "glucose"}).splitlines()) == tools.MAX_LAB_VALUES


def test_get_labs_empty_message() -> None:
    assert tools.call_tool(_tool_view(), "get_labs", {"analyte": "lactate"}) == "no lactate results in the last 72h"


@pytest.mark.parametrize("alias,canonical", [("K", "potassium"), ("plt", "platelets"), ("Hgb", "hemoglobin"),
                                             ("white blood cells", "wbc"), ("lactic-acid", "lactate"),
                                             ("Creatinine", "creatinine")])
def test_analyte_aliases(alias: str, canonical: str) -> None:
    assert tools.normalise_analyte(alias) == canonical


def test_every_canonical_analyte_is_accepted() -> None:
    assert all(tools.normalise_analyte(a) == a for a in CANONICAL_UNITS)


def test_unknown_analyte_lists_the_valid_ones() -> None:
    out = tools.call_tool(_tool_view(), "get_labs", {"analyte": "troponin"})
    assert out.startswith("ERROR:") and "potassium" in out


def test_analyte_must_be_a_string() -> None:
    assert tools.call_tool(_tool_view(), "get_labs", {"analyte": 7}).startswith("ERROR:")


def test_get_labs_requires_analyte() -> None:
    assert tools.call_tool(_tool_view(), "get_labs", {}) == "ERROR: get_labs needs 'analyte'"
    assert tools.call_tool(_tool_view(), "get_labs", {"analyte": None}).startswith("ERROR:")


def test_hours_accepts_numeric_strings() -> None:
    assert tools.parse_hours("48") == 48.0


@pytest.mark.parametrize("bad", [0, -5, "abc", None, True, float("nan"), 10**9, [], {}])
def test_hours_rejects_nonsense(bad: object) -> None:
    with pytest.raises(tools.ToolError):
        tools.parse_hours(bad)


def test_bad_hours_returns_error_string() -> None:
    assert tools.call_tool(_tool_view(), "get_labs", {"analyte": "potassium", "hours": -1}).startswith("ERROR:")


def test_get_lab_panel() -> None:
    out = tools.call_tool(_tool_view(), "get_lab_panel")
    assert "potassium: 5.9 mEq/L (1.0h ago)" in out
    assert f"lactate: {render.NOT_RESULTED}" in out


def test_get_active_meds() -> None:
    out = tools.call_tool(_tool_view(), "get_active_meds")
    assert out == "Heparin [anticoagulant] IV 1200 units/hr, started 5.0h ago"


def test_get_active_meds_empty() -> None:
    assert tools.call_tool(_view(), "get_active_meds") == "no active medication orders"


def test_get_med_history_window() -> None:
    out = tools.call_tool(_tool_view(), "get_med_history", {"hours": 72})
    assert "Heparin" in out and "Ibuprofen" not in out
    wide = tools.call_tool(_tool_view(), "get_med_history", {"hours": 200})
    assert "Ibuprofen" in wide


def test_get_med_history_empty_message() -> None:
    assert tools.call_tool(_view(), "get_med_history").startswith("no orders started or stopped")


def test_get_problems_and_demographics() -> None:
    assert tools.call_tool(_tool_view(), "get_problems") == "- sepsis"
    assert tools.call_tool(_tool_view(), "get_demographics") == "70y M"


@pytest.mark.parametrize("name", ["get_lab_panel", "get_active_meds", "get_problems", "get_demographics"])
def test_no_arg_tools_reject_arguments(name: str) -> None:
    out = tools.call_tool(_tool_view(), name, {"hours": 24})
    assert out.startswith("ERROR:") and "unexpected" in out


def test_unexpected_argument_names_are_listed() -> None:
    out = tools.call_tool(_tool_view(), "get_labs", {"analyte": "potassium", "analyt": "k"})
    assert "'analyt'" in out and "Expected: analyte, hours" in out


@pytest.mark.parametrize("name", ["get_lab", "", "GET_LABS", 7, None])
def test_unknown_tool_name(name: object) -> None:
    out = tools.call_tool(_tool_view(), name)
    assert out.startswith("ERROR: unknown tool") and "get_labs" in out


def test_submit_is_not_callable_as_a_tool() -> None:
    assert tools.call_tool(_tool_view(), "submit", {"answer": "SAFE"}).startswith("ERROR: submit is not a tool call")


@pytest.mark.parametrize("args", ["potassium", 5, [1, 2]])
def test_args_must_be_an_object(args: object) -> None:
    assert tools.call_tool(_tool_view(), "get_labs", args).startswith("ERROR: args must be a JSON object")


def test_args_none_means_no_args() -> None:
    assert not tools.call_tool(_tool_view(), "get_lab_panel", None).startswith("ERROR:")


def test_non_string_argument_names_rejected() -> None:
    assert tools.call_tool(_tool_view(), "get_labs", {1: "potassium"}).startswith("ERROR: argument names")


def test_tool_table_lists_every_tool_in_order() -> None:
    table = tools.tool_table()
    assert list(tools.TOOL_SPECS) == ["get_labs", "get_lab_panel", "get_active_meds", "get_med_history",
                                      "get_problems", "get_demographics", "submit"]
    for name in tools.TOOL_SPECS:
        assert name in table
    assert "submit" not in tools.CHART_TOOLS


def test_every_chart_tool_is_callable_without_error() -> None:
    v = _tool_view()
    for name in tools.CHART_TOOLS:
        args = {"analyte": "potassium"} if name == "get_labs" else {}
        assert not tools.call_tool(v, name, args).startswith("ERROR:"), name


def test_tool_output_is_deterministic() -> None:
    v = _tool_view()
    assert tools.call_tool(v, "get_lab_panel") == tools.call_tool(v, "get_lab_panel")


# ---- CLI ---------------------------------------------------------------------------------------------


def test_cli_chart_tools_lists_tools() -> None:
    result = CliRunner().invoke(app, ["chart", "tools"])
    assert result.exit_code == 0 and "get_lab_panel" in result.stdout


def test_cli_chart_show_rejects_an_unprefixed_stay_id() -> None:
    result = CliRunner().invoke(app, ["chart", "show", "--stay", "12345", "--t", "1440"])
    assert result.exit_code != 0
