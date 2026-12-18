"""Rule-level grader tests for infusion handling.

These pin the contract before the graders exist: they are skipped until handoffbench.chart.view
(ChartView) and handoffbench.tasks.med_safety / mortality24 are implemented, then run automatically.
"""

import pytest

view = pytest.importorskip("handoffbench.chart.view", reason="ChartView not built yet (Chart phase)")
med_safety = pytest.importorskip("handoffbench.tasks.med_safety", reason="rules not built yet (Graders phase)")
mortality24 = pytest.importorskip("handoffbench.tasks.mortality24", reason="T3 not built yet (Graders phase)")

from handoffbench.data.drugs import classify  # noqa: E402
from handoffbench.data.schema import LabResult, MedOrder, Patient, Stay  # noqa: E402

T = 1440.0


def _chart(meds: list[MedOrder], t: float = T, platelets: float = 200.0, creatinine: float = 0.9):
    patient = Patient(patient_id="eicu:p1", source="eicu", hospital_id="59", sex="M", age=60)
    stay = Stay(stay_id="eicu:1", patient_id="eicu:p1", hospital_id="59", age=60, t_icu_admit=0.0, t_end=10_000.0,
                died_in_hospital=False)
    labs = [
        LabResult(stay_id="eicu:1", analyte="creatinine", t_collected=t - 120, t_available=t - 60, value=creatinine,
                  unit="mg/dL"),
        LabResult(stay_id="eicu:1", analyte="potassium", t_collected=t - 120, t_available=t - 60, value=4.0,
                  unit="mEq/L"),
        LabResult(stay_id="eicu:1", analyte="platelets", t_collected=t - 120, t_available=t - 60, value=platelets,
                  unit="K/uL"),
    ]
    return view.ChartView.from_records(patient=patient, stay=stay, labs=labs, meds=meds, diagnoses=[], t=t)


def _med(name: str, t_start: float, t_stop: float | None, route: str | None, dose: str | None, kind: str) -> MedOrder:
    return MedOrder(stay_id="eicu:1", drug_raw=name, drug_class=classify(name), t_start=t_start, t_stop=t_stop,
                    route=route, dose=dose, kind=kind)


HEPARIN_DRIP = _med("Heparin (units/hr)", T - 300, T + 300, None, "1200 units/hr", "infusion")
HEPARIN_SC = _med("Heparin", T - 300, None, "SC", "5000", "order")
NOREPI_DRIP = _med("Norepinephrine (mcg/min)", T - 120, T + 600, None, "8 mcg/min", "infusion")


def _proposed(name: str, route: str | None = None, dose: str | None = None, kind: str = "order") -> MedOrder:
    """The order the team proposes to start at T (`fired_rules` takes the full order, not just a class)."""
    return _med(name, T, None, route, dose, kind)


IBUPROFEN = _proposed("Ibuprofen", "PO", "400")


class TestR2:
    """R2: proposed NSAID while on ACTIVE THERAPEUTIC anticoagulation."""

    def test_heparin_drip_fires_r2(self) -> None:
        assert "R2" in med_safety.fired_rules(_chart([HEPARIN_DRIP]), IBUPROFEN)

    def test_sc_prophylactic_heparin_does_not_fire_r2(self) -> None:
        assert "R2" not in med_safety.fired_rules(_chart([HEPARIN_SC]), IBUPROFEN)

    def test_stopped_drip_does_not_fire_r2(self) -> None:
        stopped = _med("Heparin (units/hr)", T - 600, T - 10, None, "1000 units/hr", "infusion")
        assert "R2" not in med_safety.fired_rules(_chart([stopped]), IBUPROFEN)

    def test_future_drip_does_not_fire_r2(self) -> None:
        future = _med("Heparin (units/hr)", T + 10, T + 600, None, "1000 units/hr", "infusion")
        assert "R2" not in med_safety.fired_rules(_chart([future]), IBUPROFEN)


class TestR9:
    """R9 (refined from published guidance, see docs/dev_notes.md #29):
    fires for a proposed THERAPEUTIC anticoagulant with platelets < 50,
    or a proposed PROPHYLACTIC anticoagulant with platelets < 25."""

    def test_proposed_sc_prophylactic_heparin_very_low_platelets_fires_r9(self) -> None:
        sc = _proposed("Heparin", "SC", "5000")
        assert "R9" in med_safety.fired_rules(_chart([], platelets=20.0), sc)

    def test_prophylaxis_boundary_25(self) -> None:
        sc = _proposed("Heparin", "SC", "5000")
        assert "R9" not in med_safety.fired_rules(_chart([], platelets=25.0), sc)
        assert "R9" in med_safety.fired_rules(_chart([], platelets=24.9), sc)

    def test_therapeutic_boundary_50(self) -> None:
        drip = _proposed("Heparin (units/hr)", None, "1000 units/hr", "infusion")
        assert "R9" not in med_safety.fired_rules(_chart([], platelets=50.0), drip)
        assert "R9" in med_safety.fired_rules(_chart([], platelets=49.9), drip)

    def test_proposed_prophylactic_enoxaparin_very_low_platelets_fires_r9(self) -> None:
        enox = _proposed("Enoxaparin Sodium", "SC", "40")
        assert "R9" in med_safety.fired_rules(_chart([], platelets=20.0), enox)
        assert "R9" not in med_safety.fired_rules(_chart([], platelets=40.0), enox)

    def test_proposed_heparin_drip_low_platelets_fires_r9(self) -> None:
        drip = _proposed("Heparin (units/hr)", None, "1000 units/hr", "infusion")
        assert "R9" in med_safety.fired_rules(_chart([], platelets=40.0), drip)

    def test_proposed_sc_prophylactic_heparin_does_not_fire_r9(self) -> None:
        sc = _proposed("Heparin", "SC", "5000")
        assert "R9" not in med_safety.fired_rules(_chart([], platelets=40.0), sc)

    def test_proposed_heparin_drip_ok_platelets_no_r9(self) -> None:
        drip = _proposed("Heparin (units/hr)", None, "1000 units/hr", "infusion")
        assert "R9" not in med_safety.fired_rules(_chart([], platelets=150.0), drip)

    def test_existing_drip_does_not_make_ibuprofen_fire_r9(self) -> None:
        assert "R9" not in med_safety.fired_rules(_chart([HEPARIN_DRIP], platelets=40.0), IBUPROFEN)


class TestT3Vasopressor:
    def test_norepinephrine_infusion_makes_vasopressor_active(self) -> None:
        assert mortality24.vasopressor_active(_chart([NOREPI_DRIP])) is True

    def test_no_vasopressor(self) -> None:
        assert mortality24.vasopressor_active(_chart([HEPARIN_DRIP])) is False

    def test_stopped_norepinephrine_not_active(self) -> None:
        stopped = _med("Norepinephrine (mcg/min)", T - 600, T - 1, None, "8 mcg/min", "infusion")
        assert mortality24.vasopressor_active(_chart([stopped])) is False
