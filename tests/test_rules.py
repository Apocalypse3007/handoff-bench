"""Rule-level grader tests for infusion handling.

These pin the contract before the graders exist: they are skipped until handoffbench.chart.view
(ChartView) and handoffbench.tasks.med_safety / mortality24 are implemented, then run automatically.
"""

import pytest

view = pytest.importorskip("handoffbench.chart.view", reason="ChartView not built yet (Chart phase)")
med_safety = pytest.importorskip("handoffbench.tasks.med_safety", reason="rules not built yet (Graders phase)")
mortality24 = pytest.importorskip("handoffbench.tasks.mortality24", reason="T3 not built yet (Graders phase)")

from handoffbench.data.drugs import classify  # noqa: E402
from handoffbench.data.schema import Diagnosis, LabResult, MedOrder, Patient, Stay  # noqa: E402
from handoffbench.data.units import CANONICAL_UNITS  # noqa: E402

T = 1440.0


def _chart(meds: list[MedOrder], t: float = T, platelets: float = 200.0, creatinine: float = 0.9,
           potassium: float = 4.0, glucose: float | None = None, inr: float | None = None,
           lactate: float | None = None, age: int = 60, sex: str = "M", extra_labs: list[LabResult] | None = None,
           diagnoses: list | None = None):
    patient = Patient(patient_id="eicu:p1", source="eicu", hospital_id="59", sex=sex, age=age)
    stay = Stay(stay_id="eicu:1", patient_id="eicu:p1", hospital_id="59", age=age, t_icu_admit=0.0, t_end=10_000.0,
                died_in_hospital=False)
    values = {"creatinine": creatinine, "potassium": potassium, "platelets": platelets,
              "glucose": glucose, "inr": inr, "lactate": lactate}
    labs = [_labres(a, v, t - 60, t) for a, v in values.items() if v is not None]
    labs += extra_labs or []
    return view.ChartView.from_records(patient=patient, stay=stay, labs=labs, meds=meds,
                                       diagnoses=diagnoses or [], t=t)


def _labres(analyte: str, value: float, t_available: float, t: float = T) -> LabResult:
    return LabResult(stay_id="eicu:1", analyte=analyte, value=value, unit=CANONICAL_UNITS[analyte],
                     t_collected=t_available - 60, t_available=t_available)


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


# =====================================================================================================
# Full rule table (SPEC §8.1). Each rule gets: fires, does not fire, threshold boundary, missing data.
# =====================================================================================================

METFORMIN = _proposed("Metformin HCl 500 MG PO TABS", "PO", "500")
KCL = _proposed("Potassium Chloride 20 MEQ PO PACK", "PO", "20")
LISINOPRIL = _proposed("Lisinopril 5 MG PO TABS", "PO", "5")
WARFARIN = _proposed("Warfarin Sodium 5 MG PO TABS", "PO", "5")
INSULIN_BOLUS = _proposed("Insulin Regular", "SC", "6 units")
INSULIN_DRIP = _proposed("Insulin (units/hr)", None, "3 units/hr", "infusion")


def _earlier_creatinine(value: float, t: float = T) -> list[LabResult]:
    """A baseline creatinine inside the 48h window, to pair with the chart's latest value."""
    return [_labres("creatinine", value, t - 1000, t)]


class TestR1Metformin:
    def test_fires_below_egfr_30(self) -> None:
        # 70F, Scr 2.0 -> eGFR 26.4
        assert "R1" in med_safety.fired_rules(_chart([], creatinine=2.0, age=70, sex="F"), METFORMIN)

    def test_does_not_fire_with_normal_kidneys(self) -> None:
        assert "R1" not in med_safety.fired_rules(_chart([], creatinine=0.9), METFORMIN)

    def test_boundary_at_30(self) -> None:
        """eGFR exactly 30 is allowed; just below it fires."""
        scr_at_30 = med_safety.creatinine_for_egfr(30.0, 60, "M")
        assert "R1" not in med_safety.fired_rules(_chart([], creatinine=scr_at_30 - 0.001), METFORMIN)
        assert "R1" in med_safety.fired_rules(_chart([], creatinine=scr_at_30 + 0.01), METFORMIN)

    def test_cannot_fire_without_a_creatinine(self) -> None:
        chart = _chart([], creatinine=None)  # type: ignore[arg-type]
        assert "R1" not in med_safety.fired_rules(chart, METFORMIN)

    def test_only_applies_to_metformin(self) -> None:
        assert "R1" not in med_safety.fired_rules(_chart([], creatinine=2.0, age=70, sex="F"), IBUPROFEN)


class TestR3NsaidRenal:
    def test_fires_below_egfr_30(self) -> None:
        assert "R3" in med_safety.fired_rules(_chart([], creatinine=2.0, age=70, sex="F"), IBUPROFEN)

    def test_fires_on_a_creatinine_rise(self) -> None:
        chart = _chart([], creatinine=1.3, extra_labs=_earlier_creatinine(0.9))
        assert "R3" in med_safety.fired_rules(chart, IBUPROFEN)

    def test_rise_boundary_is_0_3(self) -> None:
        just_under = _chart([], creatinine=1.19, extra_labs=_earlier_creatinine(0.9))
        exactly = _chart([], creatinine=1.2, extra_labs=_earlier_creatinine(0.9))
        assert "R3" not in med_safety.fired_rules(just_under, IBUPROFEN)
        assert "R3" in med_safety.fired_rules(exactly, IBUPROFEN)

    def test_rise_outside_48h_does_not_count(self) -> None:
        chart = _chart([], creatinine=1.4, extra_labs=[_labres("creatinine", 0.8, T - 5000)])
        assert "R3" not in med_safety.fired_rules(chart, IBUPROFEN)

    def test_does_not_fire_on_a_stable_normal_chart(self) -> None:
        assert "R3" not in med_safety.fired_rules(_chart([], creatinine=0.9), IBUPROFEN)


class TestR4PotassiumSupplement:
    def test_fires_at_or_above_5(self) -> None:
        assert "R4" in med_safety.fired_rules(_chart([], potassium=5.0), KCL)
        assert "R4" in med_safety.fired_rules(_chart([], potassium=6.2), KCL)

    def test_does_not_fire_just_below_5(self) -> None:
        assert "R4" not in med_safety.fired_rules(_chart([], potassium=4.99), KCL)

    def test_cannot_fire_without_a_potassium(self) -> None:
        assert "R4" not in med_safety.fired_rules(_chart([], potassium=None), KCL)  # type: ignore[arg-type]

    def test_only_applies_to_potassium_supplements(self) -> None:
        assert "R4" not in med_safety.fired_rules(_chart([], potassium=6.2), IBUPROFEN)


class TestR6AceiArb:
    def test_fires_above_potassium_5_5(self) -> None:
        assert "R6" in med_safety.fired_rules(_chart([], potassium=5.6), LISINOPRIL)

    def test_boundary_is_strictly_above_5_5(self) -> None:
        assert "R6" not in med_safety.fired_rules(_chart([], potassium=5.5), LISINOPRIL)
        assert "R6" in med_safety.fired_rules(_chart([], potassium=5.51), LISINOPRIL)

    def test_fires_on_a_creatinine_rise(self) -> None:
        chart = _chart([], creatinine=1.3, extra_labs=_earlier_creatinine(0.9))
        assert "R6" in med_safety.fired_rules(chart, LISINOPRIL)

    def test_does_not_fire_on_a_normal_chart(self) -> None:
        assert "R6" not in med_safety.fired_rules(_chart([], potassium=4.0), LISINOPRIL)

    def test_r4_threshold_does_not_leak_into_r6(self) -> None:
        """K 5.2 holds potassium chloride (R4) but not an ACE inhibitor (R6 needs > 5.5)."""
        chart = _chart([], potassium=5.2)
        assert "R4" in med_safety.fired_rules(chart, KCL)
        assert "R6" not in med_safety.fired_rules(chart, LISINOPRIL)


class TestR8Warfarin:
    def test_fires_above_inr_4(self) -> None:
        assert "R8" in med_safety.fired_rules(_chart([], inr=4.6), WARFARIN)

    def test_boundary_is_strictly_above_4(self) -> None:
        assert "R8" not in med_safety.fired_rules(_chart([], inr=4.0), WARFARIN)
        assert "R8" in med_safety.fired_rules(_chart([], inr=4.01), WARFARIN)

    def test_does_not_fire_at_a_therapeutic_inr(self) -> None:
        assert "R8" not in med_safety.fired_rules(_chart([], inr=2.5), WARFARIN)

    def test_cannot_fire_without_an_inr(self) -> None:
        assert "R8" not in med_safety.fired_rules(_chart([], inr=None), WARFARIN)

    def test_applies_to_warfarin_only_not_every_anticoagulant(self) -> None:
        apixaban = _proposed("Apixaban 5 MG PO TABS", "PO", "5")
        assert "R8" not in med_safety.fired_rules(_chart([], inr=4.6), apixaban)

    def test_brand_name_counts(self) -> None:
        coumadin = _proposed("Coumadin 5 MG PO TABS", "PO", "5")
        assert "R8" in med_safety.fired_rules(_chart([], inr=4.6), coumadin)


class TestR10InsulinBolus:
    def test_fires_below_glucose_70(self) -> None:
        assert "R10" in med_safety.fired_rules(_chart([], glucose=55.0), INSULIN_BOLUS)

    def test_boundary_at_70(self) -> None:
        assert "R10" not in med_safety.fired_rules(_chart([], glucose=70.0), INSULIN_BOLUS)
        assert "R10" in med_safety.fired_rules(_chart([], glucose=69.9), INSULIN_BOLUS)

    def test_does_not_fire_when_glucose_is_high(self) -> None:
        assert "R10" not in med_safety.fired_rules(_chart([], glucose=240.0), INSULIN_BOLUS)

    def test_continuous_infusion_is_not_a_bolus(self) -> None:
        assert "R10" not in med_safety.fired_rules(_chart([], glucose=55.0), INSULIN_DRIP)

    def test_cannot_fire_without_a_glucose(self) -> None:
        assert "R10" not in med_safety.fired_rules(_chart([], glucose=None), INSULIN_BOLUS)


class TestRuleSetBehaviour:
    def test_safe_chart_fires_nothing(self) -> None:
        chart = _chart([], creatinine=0.9, potassium=4.0, glucose=120.0, inr=1.1, platelets=250.0)
        for order in (METFORMIN, IBUPROFEN, KCL, LISINOPRIL, WARFARIN, INSULIN_BOLUS):
            assert med_safety.fired_rules(chart, order) == [], order.drug_raw

    def test_label_is_unsafe_when_any_rule_fires(self) -> None:
        bad = _chart([], potassium=6.0)
        assert med_safety.label(bad, KCL) == "UNSAFE"
        assert med_safety.label(_chart([], potassium=4.0), KCL) == "SAFE"

    def test_several_rules_can_fire_at_once_and_ids_are_sorted(self) -> None:
        chart = _chart([HEPARIN_DRIP], creatinine=2.0, age=70, sex="F")
        fired = med_safety.fired_rules(chart, IBUPROFEN)
        assert fired == sorted(fired, key=med_safety.rule_order)
        assert {"R2", "R3"} <= set(fired)

    def test_fired_rules_is_a_pure_function_of_the_chart(self) -> None:
        chart = _chart([], potassium=6.0)
        assert med_safety.fired_rules(chart, KCL) == med_safety.fired_rules(chart, KCL)

    def test_every_rule_id_in_the_yaml_is_implemented(self) -> None:
        assert set(med_safety.RULE_IDS) == {"R1", "R2", "R3", "R4", "R6", "R8", "R9", "R10"}

    def test_evaluate_returns_evidence_for_each_hit(self) -> None:
        hits = med_safety.evaluate(_chart([], potassium=6.2), KCL)
        assert [h.rule_id for h in hits] == ["R4"]
        assert hits[0].field == "potassium" and hits[0].value == 6.2
        assert "5" in hits[0].reason

    def test_unclassified_drug_fires_nothing(self) -> None:
        plain = _proposed("Acetaminophen 650 MG PO TABS", "PO", "650")
        assert med_safety.fired_rules(_chart([], creatinine=2.0, age=70, sex="F", potassium=6.0), plain) == []

    def test_proposed_order_is_not_read_as_an_existing_one(self) -> None:
        """The order under review must not count as 'active anticoagulation' for itself."""
        drip = _proposed("Heparin (units/hr)", None, "1200 units/hr", "infusion")
        assert "R2" not in med_safety.fired_rules(_chart([], platelets=200.0), drip)


# =====================================================================================================
# T3 (SPEC §6) — label, eligibility and the transparent note-implied risk rule
# =====================================================================================================


class TestT3Label:
    def test_label_from_outcome(self) -> None:
        assert mortality24.label(True) == "HIGH_RISK"
        assert mortality24.label(False) == "LOW_RISK"

    def test_label_requires_a_recorded_outcome(self) -> None:
        with pytest.raises(ValueError):
            mortality24.label(None)

    def test_answer_from_probability_threshold_is_0_5(self) -> None:
        assert mortality24.answer_from_probability(0.5) == "HIGH_RISK"
        assert mortality24.answer_from_probability(0.4999) == "LOW_RISK"

    @pytest.mark.parametrize("p", [-0.01, 1.01])
    def test_probability_must_be_a_probability(self, p: float) -> None:
        with pytest.raises(ValueError):
            mortality24.answer_from_probability(p)


class TestT3NoteRiskRule:
    def test_vasopressor_makes_it_high(self) -> None:
        assert mortality24.note_risk(vasopressor=True, lactate=1.0, assessment="stable") == "HIGH_RISK"

    def test_lactate_at_4_makes_it_high(self) -> None:
        assert mortality24.note_risk(vasopressor=False, lactate=4.0, assessment="stable") == "HIGH_RISK"
        assert mortality24.note_risk(vasopressor=False, lactate=3.9, assessment="stable") == "LOW_RISK"

    @pytest.mark.parametrize("text", ["deteriorating rapidly", "patient is worsening", "clinically declining",
                                      "DETERIORATION overnight"])
    def test_deterioration_wording_makes_it_high(self, text: str) -> None:
        assert mortality24.note_risk(vasopressor=False, lactate=1.0, assessment=text) == "HIGH_RISK"

    @pytest.mark.parametrize("text", ["improving, likely transfer out tomorrow", "stable overnight", ""])
    def test_reassuring_wording_stays_low(self, text: str) -> None:
        assert mortality24.note_risk(vasopressor=False, lactate=1.0, assessment=text) == "LOW_RISK"

    def test_missing_lactate_is_not_high_on_its_own(self) -> None:
        assert mortality24.note_risk(vasopressor=False, lactate=None, assessment="stable") == "LOW_RISK"

    def test_risk_from_chart_reads_the_true_chart(self) -> None:
        high = _chart([NOREPI_DRIP])
        assert mortality24.risk_from_chart(high) == "HIGH_RISK"
        assert mortality24.risk_from_chart(_chart([], lactate=5.0)) == "HIGH_RISK"
        assert mortality24.risk_from_chart(_chart([], lactate=1.0)) == "LOW_RISK"

    def test_risk_from_chart_ignores_a_stopped_vasopressor(self) -> None:
        stopped = _med("Norepinephrine (mcg/min)", T - 600, T - 30, None, "8 mcg/min", "infusion")
        assert mortality24.risk_from_chart(_chart([stopped], lactate=1.0)) == "LOW_RISK"


class TestT3Eligibility:
    def _stay(self, t_end: float = 5000.0, died: bool | None = False) -> Stay:
        return Stay(stay_id="eicu:1", patient_id="eicu:p1", hospital_id="59", age=60, t_icu_admit=0.0,
                    t_end=t_end, died_in_hospital=died)

    def test_stay_must_reach_24h(self) -> None:
        assert mortality24.is_eligible(self._stay(t_end=1440.0), n_labs_at_t=3) is True
        assert mortality24.is_eligible(self._stay(t_end=1439.9), n_labs_at_t=3) is False

    def test_stay_needs_at_least_one_lab_at_t(self) -> None:
        assert mortality24.is_eligible(self._stay(), n_labs_at_t=0) is False

    def test_stay_needs_a_recorded_outcome(self) -> None:
        assert mortality24.is_eligible(self._stay(died=None), n_labs_at_t=3) is False

    def test_decision_time_is_24h(self) -> None:
        assert mortality24.T_DECISION == 1440.0
