import pandas as pd
import pytest

from handoffbench.data import mimic
from handoffbench.data.clean import CleaningReport
from handoffbench.data.drugs import is_therapeutic_anticoagulant
from handoffbench.data.schema import Diagnosis, MedOrder

PATIENTS = pd.DataFrame({"subject_id": [1, 2], "gender": ["F", "M"], "anchor_age": [60, 91],
                         "anchor_year": [2150, 2140]})
ADMISSIONS = pd.DataFrame(
    {
        "subject_id": [1, 1, 2],
        "hadm_id": [10, 11, 20],
        "admittime": ["2150-01-01 00:00:00", "2152-06-01 00:00:00", "2141-03-01 08:00:00"],
        "dischtime": ["2150-01-10 00:00:00", "2152-06-20 00:00:00", "2141-03-05 08:00:00"],
        "deathtime": [None, "2152-06-20 00:00:00", None],
        "hospital_expire_flag": [0, 1, 0],
        "admission_type": ["URGENT", "EW EMER.", "ELECTIVE"],
    }
)
ICUSTAYS = pd.DataFrame(
    {
        "subject_id": [1, 2],
        "hadm_id": [11, 20],
        "stay_id": [100, 200],
        "first_careunit": ["Medical Intensive Care Unit (MICU)", "Cardiac Vascular Intensive Care Unit (CVICU)"],
        "intime": ["2152-06-02 00:00:00", "2141-03-01 10:00:00"],
        "outtime": ["2152-06-05 00:00:00", "2141-03-02 10:00:00"],
    }
)
LAB_ITEMS = {"creatinine": 50912, "potassium": 50971, "inr": 51237}


@pytest.fixture()
def anchors() -> pd.DataFrame:
    return mimic.stay_anchors(ICUSTAYS, ADMISSIONS)


class TestPatients:
    def test_stays_and_patients(self) -> None:
        r = CleaningReport()
        patients, stays = mimic.normalise_patients(PATIENTS, ADMISSIONS, ICUSTAYS, r)
        s = stays.set_index("stay_id")
        assert s.loc["mimic:100", "patient_id"] == "mimic:1"
        assert s.loc["mimic:100", "t_end"] == 3 * 24 * 60
        assert s.loc["mimic:100", "age"] == 62           # 60 + (2152 - 2150)
        assert bool(s.loc["mimic:100", "died_in_hospital"]) is True
        assert bool(s.loc["mimic:200", "died_in_hospital"]) is False
        assert s.loc["mimic:200", "hospital_id"] == "bidmc"
        assert s.loc["mimic:100", "situation"] == "Medical Intensive Care Unit (MICU)"
        p = patients.set_index("patient_id")
        assert p.loc["mimic:2", "age"] == 92 and p.loc["mimic:2", "sex"] == "M" and p.loc["mimic:1", "source"] == "mimic"

    def test_patients_without_icu_stay_excluded(self) -> None:
        pts = pd.concat([PATIENTS, pd.DataFrame({"subject_id": [3], "gender": ["F"], "anchor_age": [40],
                                                 "anchor_year": [2150]})])
        patients, _ = mimic.normalise_patients(pts, ADMISSIONS, ICUSTAYS, CleaningReport())
        assert "mimic:3" not in set(patients.patient_id)

    def test_null_outtime_dropped(self) -> None:
        icu = ICUSTAYS.copy()
        icu.loc[1, "outtime"] = None
        r = CleaningReport()
        _, stays = mimic.normalise_patients(PATIENTS, ADMISSIONS, icu, r)
        assert list(stays.stay_id) == ["mimic:100"]
        assert r.counts["mimic"]["patients"]["stays_dropped_no_outtime"] == 1


class TestLabs:
    def _lab(self, rows: list[dict]) -> pd.DataFrame:
        base = dict(subject_id=1, hadm_id=11, itemid=50971, charttime="2152-06-02 01:00:00",
                    storetime="2152-06-02 02:00:00", value="4.1", valuenum=4.1, valueuom="mEq/L")
        return pd.DataFrame([{**base, **r} for r in rows])

    def test_times_relative_to_intime_and_storetime_availability(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        out = mimic.normalise_labs(self._lab([{}]), anchors, ADMISSIONS, LAB_ITEMS, 60, 24, r)
        row = out.iloc[0]
        assert row.stay_id == "mimic:100" and row.t_collected == 60 and row.t_available == 120

    def test_null_storetime_imputed(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        out = mimic.normalise_labs(self._lab([{"storetime": None}]), anchors, ADMISSIONS, LAB_ITEMS, 60, 24, r)
        assert out.iloc[0].t_available == 120  # charttime + 60
        assert r.counts["mimic"]["labs"]["null_storetime_imputed"] == 1

    def test_pre_icu_labs_same_hadm_negative_time(self, anchors: pd.DataFrame) -> None:
        out = mimic.normalise_labs(self._lab([{"charttime": "2152-06-01 12:00:00", "storetime": "2152-06-01 13:00:00"}]),
                                   anchors, ADMISSIONS, LAB_ITEMS, 60, 24, CleaningReport())
        assert out.iloc[0].t_collected == -12 * 60

    def test_other_admission_excluded(self, anchors: pd.DataFrame) -> None:
        out = mimic.normalise_labs(self._lab([{"hadm_id": 10, "charttime": "2150-01-02 00:00:00",
                                               "storetime": "2150-01-02 01:00:00"}]),
                                   anchors, ADMISSIONS, LAB_ITEMS, 60, 24, CleaningReport())
        assert out.empty

    def test_unlinked_lab_attached_within_lookback(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        raw = self._lab([
            {"hadm_id": None, "charttime": "2152-05-31 06:00:00", "storetime": "2152-05-31 07:00:00"},  # 18h pre-admit
            {"hadm_id": None, "charttime": "2152-05-29 00:00:00", "storetime": "2152-05-29 01:00:00"},  # 72h: too early
        ])
        out = mimic.normalise_labs(raw, anchors, ADMISSIONS, LAB_ITEMS, 60, 24, r)
        assert len(out) == 1 and out.iloc[0].t_collected == -42 * 60
        assert r.counts["mimic"]["labs"]["unlinked_attached"] == 1
        assert r.counts["mimic"]["labs"]["unlinked_dropped"] == 1

    def test_only_mapped_itemids(self, anchors: pd.DataFrame) -> None:
        out = mimic.normalise_labs(self._lab([{"itemid": 99999}]), anchors, ADMISSIONS, LAB_ITEMS, 60, 24,
                                   CleaningReport())
        assert out.empty

    def test_inr_null_unit_and_text_value(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        raw = self._lab([{"itemid": 51237, "valuenum": None, "value": ">10.0", "valueuom": None}])
        out = mimic.normalise_labs(raw, anchors, ADMISSIONS, LAB_ITEMS, 60, 24, r)
        assert out.iloc[0].value == 10.0 and out.iloc[0].unit == "ratio"

    def test_storetime_before_charttime_clamped(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        raw = self._lab([{"storetime": "2152-06-02 00:30:00"}])
        out = mimic.normalise_labs(raw, anchors, ADMISSIONS, LAB_ITEMS, 60, 24, r)
        assert out.iloc[0].t_available == out.iloc[0].t_collected == 60
        assert r.counts["mimic"]["labs"]["storetime_before_charttime_clamped"] == 1


class TestPrescriptions:
    def _rx(self, rows: list[dict]) -> pd.DataFrame:
        base = dict(subject_id=1, hadm_id=11, starttime="2152-06-02 02:00:00", stoptime="2152-06-03 02:00:00",
                    drug="Heparin", route="SC", dose_val_rx="5000", dose_unit_rx="UNIT")
        return pd.DataFrame([{**base, **r} for r in rows])

    def test_basic(self, anchors: pd.DataFrame) -> None:
        out = mimic.normalise_prescriptions(self._rx([{}]), anchors, CleaningReport())
        m = MedOrder(**out.iloc[0].to_dict())
        assert m.t_start == 120 and m.t_stop == 120 + 1440 and m.route == "SC" and m.dose == "5000 UNIT"
        assert not is_therapeutic_anticoagulant(m)

    def test_null_stop_and_bad_stop(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        out = mimic.normalise_prescriptions(
            self._rx([{"stoptime": None}, {"stoptime": "2152-06-01 00:00:00"}]), anchors, r)
        orders = [MedOrder(**r) for r in out.to_dict("records")]
        assert orders[0].t_stop is None
        assert orders[1].t_stop == orders[1].t_start
        assert r.counts["mimic"]["meds"]["stop_before_start"] == 1

    def test_null_drug_or_start_dropped(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        out = mimic.normalise_prescriptions(self._rx([{"drug": None}, {"starttime": None}, {}]), anchors, r)
        assert len(out) == 1
        assert r.counts["mimic"]["meds"]["dropped_no_drug_or_start"] == 2

    def test_dose_without_unit(self, anchors: pd.DataFrame) -> None:
        out = mimic.normalise_prescriptions(self._rx([{"dose_unit_rx": None}]), anchors, CleaningReport())
        assert out.dose.iloc[0] == "5000"


D_ITEMS = pd.DataFrame({"itemid": [225152, 225975, 221906, 220949],
                        "label": ["Heparin Sodium", "Heparin Sodium (Prophylaxis)", "Norepinephrine",
                                  "Dextrose 5%"]})


class TestInputevents:
    def _ie(self, rows: list[dict]) -> pd.DataFrame:
        base = dict(subject_id=1, hadm_id=11, stay_id=100, itemid=225152, starttime="2152-06-02 02:00:00",
                    endtime="2152-06-02 04:00:00", amount=2000.0, amountuom="units", rate=1000.0,
                    rateuom="units/hour", statusdescription="ChangeDose/Rate")
        return pd.DataFrame([{**base, **r} for r in rows])

    def test_heparin_drip_segments_and_therapeutic(self, anchors: pd.DataFrame) -> None:
        raw = self._ie([{}, {"starttime": "2152-06-02 04:00:00", "endtime": "2152-06-02 06:00:00", "rate": 1200.0}])
        out = mimic.normalise_inputevents(raw, D_ITEMS, anchors, CleaningReport())
        orders = [MedOrder(**r) for r in out.to_dict("records")]
        assert [(o.t_start, o.t_stop, o.dose) for o in orders] == [
            (120.0, 240.0, "1000 units/hour"), (240.0, 360.0, "1200 units/hour")]
        assert all(o.kind == "infusion" and is_therapeutic_anticoagulant(o) for o in orders)

    def test_contiguous_same_rate_merged(self, anchors: pd.DataFrame) -> None:
        raw = self._ie([{}, {"starttime": "2152-06-02 04:00:00", "endtime": "2152-06-02 06:00:00"}])
        out = mimic.normalise_inputevents(raw, D_ITEMS, anchors, CleaningReport())
        assert list(zip(out.t_start, out.t_stop)) == [(120.0, 360.0)]

    def test_gap_not_merged(self, anchors: pd.DataFrame) -> None:
        raw = self._ie([{}, {"starttime": "2152-06-02 05:00:00", "endtime": "2152-06-02 06:00:00"}])
        out = mimic.normalise_inputevents(raw, D_ITEMS, anchors, CleaningReport())
        assert len(out) == 2

    def test_prophylaxis_item_not_therapeutic(self, anchors: pd.DataFrame) -> None:
        raw = self._ie([{"itemid": 225975, "rate": None, "rateuom": None, "amount": 1.0, "amountuom": "dose",
                         "endtime": "2152-06-02 02:01:00"}])
        out = mimic.normalise_inputevents(raw, D_ITEMS, anchors, CleaningReport())
        o = MedOrder(**out.iloc[0].to_dict())
        assert o.kind == "administration" and o.dose == "1 dose" and not is_therapeutic_anticoagulant(o)

    def test_norepinephrine_makes_vasopressor_active(self, anchors: pd.DataFrame) -> None:
        raw = self._ie([{"itemid": 221906, "rate": 0.08, "rateuom": "mcg/kg/min"}])
        out = mimic.normalise_inputevents(raw, D_ITEMS, anchors, CleaningReport())
        o = MedOrder(**out.iloc[0].to_dict())
        assert o.drug_class == ["vasopressor"] and o.is_active(180) and not o.is_active(240)

    def test_unclassified_items_dropped(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        out = mimic.normalise_inputevents(self._ie([{"itemid": 220949}]), D_ITEMS, anchors, r)
        assert out.empty and r.counts["mimic"]["inputevents"]["rows_unclassified"] == 1

    def test_unknown_stay_dropped(self, anchors: pd.DataFrame) -> None:
        r = CleaningReport()
        out = mimic.normalise_inputevents(self._ie([{"stay_id": 999}]), D_ITEMS, anchors, r)
        assert out.empty and r.counts["mimic"]["inputevents"]["rows_unknown_stay"] == 1


class TestDiagnoses:
    DX = pd.DataFrame({"subject_id": [1, 1], "hadm_id": [10, 11], "icd_code": ["I10 ", "A419"],
                       "icd_version": [10, 10]})
    D_ICD = pd.DataFrame({"icd_code": ["I10", "A419"], "icd_version": [10, 10],
                          "long_title": ["Essential hypertension", "Sepsis, unspecified organism"]})

    def test_prior_admission_visible_current_never(self, anchors: pd.DataFrame) -> None:
        out = mimic.normalise_diagnoses(self.DX, self.D_ICD, ADMISSIONS, anchors, CleaningReport())
        rows = {r.text: Diagnosis(**r._asdict()) for r in out.itertuples(index=False)}
        prior = rows["Essential hypertension"]
        assert prior.t_known is not None and prior.t_known < 0 and prior.visible_at(0)
        current = rows["Sepsis, unspecified organism"]
        assert current.t_known is None and not current.visible_at(10**9)

    def test_later_admission_not_attached(self, anchors: pd.DataFrame) -> None:
        dx = pd.DataFrame({"subject_id": [2], "hadm_id": [99], "icd_code": ["I10"], "icd_version": [10]})
        adm = pd.concat([ADMISSIONS, pd.DataFrame({"subject_id": [2], "hadm_id": [99],
                                                   "admittime": ["2145-01-01"], "dischtime": ["2145-01-05"],
                                                   "deathtime": [None], "hospital_expire_flag": [0],
                                                   "admission_type": ["URGENT"]})])
        out = mimic.normalise_diagnoses(dx, self.D_ICD, adm, mimic.stay_anchors(ICUSTAYS, adm), CleaningReport())
        assert out.empty  # admission 99 ended after stay 200's admission: future info, not attached
