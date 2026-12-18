"""T1 decision-time eligibility and the prevalence report (SPEC §6 acceptance criteria)."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from handoffbench.chart.view import ChartStore
from handoffbench.cli import app
from handoffbench.data.units import CANONICAL_UNITS
from handoffbench.tasks import med_safety, mortality24, prevalence


def _store(*, t_end: float = 5000.0, died: bool | None = False, labs: list[tuple[str, float, float]] | None = None,
           meds: list[tuple[str, float, float | None]] | None = None) -> ChartStore:
    """A one-stay store. `labs` rows are (analyte, value, t_available); `meds` are (name, start, stop)."""
    labs = labs if labs is not None else [("creatinine", 1.0, 100.0), ("potassium", 4.0, 100.0)]
    tables = {
        "patients": pd.DataFrame([{"patient_id": "eicu:p1", "source": "eicu", "hospital_id": "59",
                                   "sex": "M", "age": 60}]),
        "stays": pd.DataFrame([{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "59", "age": 60,
                                "t_icu_admit": 0.0, "t_end": t_end, "died_in_hospital": died,
                                "situation": "Sepsis"}]),
        "labs": pd.DataFrame([{"stay_id": "eicu:1", "analyte": a, "value": v, "unit": CANONICAL_UNITS[a],
                               "t_available": ta, "t_collected": ta - 30} for a, v, ta in labs]),
        "meds": pd.DataFrame([{"stay_id": "eicu:1", "drug_raw": n, "drug_class": [], "t_start": s, "t_stop": e,
                               "route": None, "dose": None, "kind": "order", "name_source": "raw"}
                              for n, s, e in (meds or [])]),
        "diagnoses": pd.DataFrame({"stay_id": pd.Series(dtype=str), "text": pd.Series(dtype=str),
                                   "t_known": pd.Series(dtype=float)}),
    }
    if not (meds or []):
        tables["meds"] = pd.DataFrame({"stay_id": pd.Series(dtype=str), "drug_raw": pd.Series(dtype=str),
                                       "drug_class": pd.Series(dtype=object), "t_start": pd.Series(dtype=float),
                                       "t_stop": pd.Series(dtype=float), "route": pd.Series(dtype=object),
                                       "dose": pd.Series(dtype=object), "kind": pd.Series(dtype=str),
                                       "name_source": pd.Series(dtype=str)})
    return ChartStore(tables)


# ---- T1 decision times ---------------------------------------------------------------------------


def test_decision_time_needs_creatinine_and_potassium_within_24h() -> None:
    store = _store(labs=[("creatinine", 1.0, 100.0), ("potassium", 4.0, 100.0)])
    assert med_safety.is_decision_time(store.view("eicu:1", 200.0)) is True


def test_decision_time_rejects_a_missing_analyte() -> None:
    store = _store(labs=[("creatinine", 1.0, 100.0)])
    assert med_safety.is_decision_time(store.view("eicu:1", 200.0)) is False


def test_decision_time_rejects_stale_labs() -> None:
    store = _store(labs=[("creatinine", 1.0, 100.0), ("potassium", 4.0, 100.0)])
    # 100 min + 24 h = 1540; just past that both results are too old
    assert med_safety.is_decision_time(store.view("eicu:1", 1540.0)) is True
    assert med_safety.is_decision_time(store.view("eicu:1", 1541.0)) is False


def test_decision_time_rejects_results_not_yet_available() -> None:
    store = _store(labs=[("creatinine", 1.0, 100.0), ("potassium", 4.0, 300.0)])
    assert med_safety.is_decision_time(store.view("eicu:1", 200.0)) is False


def test_probe_orders_cover_every_rule() -> None:
    probes = med_safety.probe_orders("eicu:1")
    assert set(probes) == set(med_safety.PROBE_NAMES)
    assert all(o.stay_id == "eicu:1" for o in probes.values())
    # between them the probes can trigger all eight rules
    covered = set()
    for name, order in probes.items():
        covered |= set(med_safety.rules_applicable(order))
    assert covered == set(med_safety.RULE_IDS)


# ---- report ---------------------------------------------------------------------------------------


def test_t3_report_counts_an_eligible_stay() -> None:
    rep = prevalence.t3_report(_store(t_end=5000.0, died=True))
    assert rep["stays"] == 1 and rep["eligible"] == 1 and rep["deaths"] == 1
    assert rep["prevalence"] == pytest.approx(1.0)
    assert rep["excluded"] == {"ended_before_t": 0, "no_labs_at_t": 0, "no_recorded_outcome": 0}


def test_t3_report_excludes_a_short_stay() -> None:
    rep = prevalence.t3_report(_store(t_end=1000.0))
    assert rep["eligible"] == 0 and rep["excluded"]["ended_before_t"] == 1


def test_t3_report_excludes_a_stay_without_labs_at_t() -> None:
    rep = prevalence.t3_report(_store(labs=[("creatinine", 1.0, 2000.0)]))
    assert rep["eligible"] == 0 and rep["excluded"]["no_labs_at_t"] == 1


def test_t3_report_excludes_an_unknown_outcome() -> None:
    rep = prevalence.t3_report(_store(died=None))
    assert rep["eligible"] == 0 and rep["excluded"]["no_recorded_outcome"] == 1


def test_t3_report_prevalence_is_none_without_eligible_stays() -> None:
    assert prevalence.t3_report(_store(t_end=10.0))["prevalence"] is None


def test_t1_report_counts_decision_times_and_rule_hits() -> None:
    store = _store(labs=[("creatinine", 1.0, 100.0), ("potassium", 6.0, 100.0)])
    rep = prevalence.t1_report(store, step_min=600.0)
    assert rep["decision_times"] > 0
    assert rep["rule_hits"]["R4"] == rep["decision_times"]  # K 6.0 holds potassium at every t
    assert rep["rule_hits"]["R8"] == 0
    assert 0.0 <= rep["unsafe_share"]["potassium_chloride"] <= 1.0


def test_t1_report_is_empty_when_no_time_qualifies() -> None:
    rep = prevalence.t1_report(_store(labs=[("creatinine", 1.0, 100.0)]), step_min=600.0)
    assert rep["decision_times"] == 0 and rep["unsafe_share"] == {}


def test_build_report_has_both_tasks_per_source() -> None:
    rep = prevalence.build_report(_store(), sources=["eicu"], step_min=600.0)
    assert set(rep["eicu"]) == {"t1", "t3"}
    assert rep["eicu"]["t3"]["stays"] == 1


def test_write_report_writes_json(tmp_path) -> None:
    out = tmp_path / "prevalence.json"
    prevalence.write_report({"eicu": {"t3": {"stays": 1}}}, out)
    assert json.loads(out.read_text(encoding="utf-8"))["eicu"]["t3"]["stays"] == 1


def test_cli_tasks_prevalence_help() -> None:
    result = CliRunner().invoke(app, ["tasks", "prevalence", "--help"])
    assert result.exit_code == 0


# ---- T3 eligibility against the store ----------------------------------------------------------------


def test_eligible_uses_labs_available_at_t_only() -> None:
    store = _store(labs=[("creatinine", 1.0, 2000.0)])
    stay = store.stay("eicu:1")
    at_t = len(store.view("eicu:1", mortality24.T_DECISION).labs())
    assert at_t == 0
    assert mortality24.is_eligible(stay, n_labs_at_t=at_t) is False
