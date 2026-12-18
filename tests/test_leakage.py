"""The leakage test (SPEC §5.6): 500 random (stay, t) pairs over the real processed data.

For every pair, every item every tool returns must have been known at t, and the view must expose
no outcome field. Synthetic property tests (hypothesis) cover the same invariants without the data,
so a fresh clone still checks the rules.
"""

from __future__ import annotations

import dataclasses
import random
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from handoffbench.chart import render, tools
from handoffbench.chart.view import FORBIDDEN_FIELDS, ChartStore, ChartTimeError, ChartView
from handoffbench.config import data_config, resolve
from handoffbench.data.schema import Diagnosis, LabResult, MedOrder, Patient, Stay
from handoffbench.data.units import CANONICAL_UNITS

N_PAIRS = 500
SEED = 20261218
STAY = "eicu:1"


# ---- synthetic property tests (always run) ------------------------------------------------------

times = st.floats(min_value=-5000, max_value=5000, allow_nan=False, allow_infinity=False)
analytes = st.sampled_from(sorted(CANONICAL_UNITS))


@st.composite
def _chart(draw: st.DrawFn) -> ChartView:
    t_end = draw(st.floats(min_value=1.0, max_value=20_000.0, allow_nan=False, allow_infinity=False))
    t = draw(st.floats(min_value=0.0, max_value=t_end, allow_nan=False, allow_infinity=False))
    patient = Patient(patient_id="eicu:p", source="eicu", hospital_id="1", sex="M", age=draw(st.integers(18, 95)))
    stay = Stay(stay_id=STAY, patient_id="eicu:p", hospital_id="1", age=patient.age, t_icu_admit=0.0, t_end=t_end,
                died_in_hospital=draw(st.booleans()))
    n = draw(st.integers(0, 6))
    labs = []
    for _ in range(n):
        collected = draw(times)
        analyte = draw(analytes)
        labs.append(LabResult(stay_id=STAY, analyte=analyte, t_collected=collected,
                              t_available=collected + draw(st.floats(0, 600, allow_nan=False)),
                              value=draw(st.floats(0.1, 500, allow_nan=False, allow_infinity=False)),
                              unit=CANONICAL_UNITS[analyte]))
    meds = []
    for i in range(draw(st.integers(0, 6))):
        start = draw(times)
        stop = draw(st.one_of(st.none(), st.floats(min_value=0.0, max_value=5000.0, allow_nan=False)))
        meds.append(MedOrder(stay_id=STAY, drug_raw=f"drug{i}", drug_class=[], t_start=start,
                             t_stop=None if stop is None else start + stop))
    dx = [Diagnosis(stay_id=STAY, text=f"dx{i}", t_known=draw(st.one_of(st.none(), times)))
          for i in range(draw(st.integers(0, 4)))]
    return ChartView.from_records(patient=patient, stay=stay, labs=labs, meds=meds, diagnoses=dx, t=t)


@settings(max_examples=300, deadline=None)
@given(_chart())
def test_property_nothing_visible_is_from_the_future(chart: ChartView) -> None:
    assert all(x.t_available <= chart.t for x in chart.labs())
    assert all(m.t_start <= chart.t for m in chart.meds())
    assert all(m.t_stop is None or m.t_stop <= chart.t for m in chart.meds())
    assert all(d.t_known is not None and d.t_known <= chart.t for d in chart.diagnoses())


@settings(max_examples=300, deadline=None)
@given(_chart())
def test_property_rendering_never_shows_a_future_time(chart: ChartView) -> None:
    text = render.render_chart(chart)  # fmt_hours_ago raises if an item is newer than t
    assert all(float(h) >= 0 for h in re.findall(r"([-\d.]+)h ago", text))


@settings(max_examples=200, deadline=None)
@given(_chart(), st.sampled_from(tools.CHART_TOOLS))
def test_property_every_tool_runs_and_never_errors_on_valid_args(chart: ChartView, name: str) -> None:
    args = {"analyte": "potassium"} if name == "get_labs" else {}
    out = tools.call_tool(chart, name, args)
    assert not out.startswith("ERROR:")


# ---- real data ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def store() -> ChartStore:
    base = resolve(data_config()["processed_dir"])
    sources = [s for s in ("eicu", "mimic") if (base / s / "stays.parquet").exists()]
    if not sources:
        pytest.skip("no processed data (run `hb data build`)")
    return ChartStore.load(sources=sources, processed_dir=base)


def _pairs(store: ChartStore, n: int = N_PAIRS) -> list[tuple[str, float]]:
    rng = random.Random(SEED)
    stays = sorted(store.stay_ids())
    out: list[tuple[str, float]] = []
    while len(out) < n:
        stay_id = rng.choice(stays)
        lo, hi = store.stay_window(stay_id)
        out.append((stay_id, lo if hi <= lo else rng.uniform(lo, hi)))
    return out


@pytest.mark.data
def test_leakage_over_500_random_stay_time_pairs(store: ChartStore) -> None:
    """The headline invariant: nothing a tool returns was recorded after t."""
    pairs = _pairs(store)
    assert len(pairs) == N_PAIRS
    for stay_id, t in pairs:
        chart = store.view(stay_id, t)
        assert chart.stay_id == stay_id and chart.t == t
        for lab in chart.labs():
            assert lab.t_available <= t, (stay_id, t, lab)
            assert lab.t_collected <= lab.t_available
        for med in chart.meds():
            assert med.t_start <= t, (stay_id, t, med)
            assert med.t_stop is None or med.t_stop <= t, (stay_id, t, med)
        for dx in chart.diagnoses():
            assert dx.t_known is not None and dx.t_known <= t, (stay_id, t, dx)
        for name in tools.CHART_TOOLS:
            args = {"analyte": "creatinine"} if name == "get_labs" else {}
            assert not tools.call_tool(chart, name, args).startswith("ERROR:"), (stay_id, name)
        render.render_chart(chart)  # raises if any rendered time is in the future


@pytest.mark.data
def test_view_exposes_no_outcome_field_on_real_stays(store: ChartStore) -> None:
    names = set()
    for stay_id, t in _pairs(store, 50):
        chart = store.view(stay_id, t)
        names |= {f.name for f in dataclasses.fields(chart)}
        assert all(not hasattr(chart, b) for b in FORBIDDEN_FIELDS)
    assert not names & FORBIDDEN_FIELDS


@pytest.mark.data
def test_outcome_is_reachable_only_through_the_store(store: ChartStore) -> None:
    stay_id = sorted(store.stay_ids())[0]
    assert store.outcome(stay_id) in (True, False, None)
    assert not hasattr(store.view(stay_id, 0.0), "outcome")


@pytest.mark.data
def test_decision_time_outside_the_stay_is_refused(store: ChartStore) -> None:
    stay_id = sorted(store.stay_ids())[0]
    _, hi = store.stay_window(stay_id)
    with pytest.raises(ChartTimeError):
        store.view(stay_id, hi + 1)
    with pytest.raises(ChartTimeError):
        store.view(stay_id, -1)


@pytest.mark.data
def test_data_charted_after_the_stay_can_never_be_seen(store: ChartStore) -> None:
    """Both sources hold labs charted after unit discharge; no in-stay t can reach them."""
    checked = 0
    for stay_id in sorted(store.stay_ids()):
        _, hi = store.stay_window(stay_id)
        chart = store.view(stay_id, hi)
        if any(x.t_available > hi for x in store._rows("labs", stay_id)):  # noqa: SLF001 - test of the boundary
            assert all(x.t_available <= hi for x in chart.labs())
            checked += 1
        if checked >= 20:
            break
    assert checked > 0, "expected some stays with post-discharge labs in the demo data"


@pytest.mark.data
def test_unknown_stay_id_raises(store: ChartStore) -> None:
    with pytest.raises(KeyError):
        store.view("eicu:does-not-exist", 0.0)
