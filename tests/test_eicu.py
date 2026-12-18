import pandas as pd
import pytest

from handoffbench.data import eicu
from handoffbench.data.clean import CleaningReport
from handoffbench.data.drugs import is_therapeutic_anticoagulant
from handoffbench.data.schema import MedOrder

LAB_NAMES = {
    "creatinine": "creatinine", "potassium": "potassium", "sodium": "sodium", "glucose": "glucose", "bun": "BUN",
    "hemoglobin": "Hgb", "platelets": "platelets x 1000", "wbc": "WBC x 1000", "inr": "PT - INR", "lactate": "lactate",
}


def _patient(**kw) -> dict:
    row = dict(
        patientunitstayid=1, uniquepid="002-1", hospitalid=59, gender="Female", age="> 89",
        unitdischargeoffset=3000, hospitaldischargestatus="Expired", hospitaldischargeoffset=3500,
        apacheadmissiondx="Sepsis, pulmonary", unittype="Med-Surg ICU", patienthealthsystemstayid=10,
    )
    row.update(kw)
    return row


class TestPatients:
    def test_basic(self) -> None:
        raw = pd.DataFrame([_patient(), _patient(patientunitstayid=2, uniquepid="002-2", gender="Male", age="45",
                                             hospitaldischargestatus="Alive")])
        r = CleaningReport()
        patients, stays = eicu.normalise_patients(raw, r)
        p = patients.set_index("patient_id")
        assert p.loc["eicu:002-1", "age"] == 90 and p.loc["eicu:002-1", "sex"] == "F"
        assert p.loc["eicu:002-2", "sex"] == "M" and p.loc["eicu:002-1", "hospital_id"] == "59"
        s = stays.set_index("stay_id")
        assert s.loc["eicu:1", "t_icu_admit"] == 0.0
        assert s.loc["eicu:1", "t_end"] == 3000.0
        assert bool(s.loc["eicu:1", "died_in_hospital"]) is True
        assert bool(s.loc["eicu:2", "died_in_hospital"]) is False
        assert s.loc["eicu:1", "situation"] == "Sepsis, pulmonary"

    def test_unknown_outcome_kept_as_none(self) -> None:
        raw = pd.DataFrame([_patient(hospitaldischargestatus=None)])
        _, stays = eicu.normalise_patients(raw, CleaningReport())
        assert stays.died_in_hospital.iloc[0] is None or pd.isna(stays.died_in_hospital.iloc[0])

    def test_drops_unknown_sex_or_age_and_counts(self) -> None:
        raw = pd.DataFrame([_patient(), _patient(patientunitstayid=2, uniquepid="x", gender=None),
                            _patient(patientunitstayid=3, uniquepid="y", age=None)])
        r = CleaningReport()
        patients, stays = eicu.normalise_patients(raw, r)
        assert len(stays) == 1 and len(patients) == 1
        assert r.counts["eicu"]["patients"]["stays_dropped_missing_sex_or_age"] == 2

    def test_multiple_stays_one_patient(self) -> None:
        raw = pd.DataFrame([_patient(), _patient(patientunitstayid=2, age="88")])
        patients, stays = eicu.normalise_patients(raw, CleaningReport())
        assert len(patients) == 1 and len(stays) == 2
        assert patients.age.iloc[0] == 88  # age at first (youngest) stay
        assert set(stays.patient_id) == {"eicu:002-1"}

    def test_outcome_columns_absent_from_patient_table(self) -> None:
        patients, _ = eicu.normalise_patients(pd.DataFrame([_patient()]), CleaningReport())
        assert not {"died_in_hospital", "hospitaldischargestatus"} & set(patients.columns)


class TestLabs:
    def test_maps_names_times_and_units(self) -> None:
        raw = pd.DataFrame(
            {
                "patientunitstayid": [1, 1, 1, 1],
                "labresultoffset": [-30, 100, 100, 200],
                "labname": ["potassium", "PT - INR", "urinary creatinine", "creatinine"],
                "labresult": [5.8, 1.3, 90.0, None],
                "labresulttext": ["5.8", "1.3", "90", "<0.50"],
                "labmeasurenamesystem": ["mmol/L", "ratio", "mg/dL", "mg/dL"],
            }
        )
        r = CleaningReport()
        out = eicu.normalise_labs(raw, LAB_NAMES, delay_min=60, report=r)
        assert set(out.analyte) == {"potassium", "inr", "creatinine"}
        k = out[out.analyte == "potassium"].iloc[0]
        assert k.stay_id == "eicu:1" and k.t_collected == -30 and k.t_available == 30 and k.unit == "mEq/L"
        cr = out[out.analyte == "creatinine"].iloc[0]
        assert cr.value == 0.5  # text fallback with comparator stripped
        assert r.counts["eicu"]["labs"]["comparators_stripped"] == 1


class TestMeds:
    def _raw(self, rows: list[dict]) -> pd.DataFrame:
        base = dict(patientunitstayid=1, drugstartoffset=0, drugstopoffset=600, drugname="Heparin",
                    dosage="5,000 unit(s)", routeadmin="SubQ", drugordercancelled="No", drughiclseqno=None,
                    frequency="Q8H")
        return pd.DataFrame([{**base, **r} for r in rows])

    def test_cancelled_and_empty_dropped(self) -> None:
        raw = self._raw([{}, {"drugordercancelled": "Yes"}, {"drugname": None}])
        r = CleaningReport()
        out = eicu.normalise_meds(raw, r)
        assert len(out) == 1
        c = r.counts["eicu"]["meds"]
        assert c["cancelled_dropped"] == 1 and c["empty_name_dropped"] == 1

    def test_hicl_backfill(self) -> None:
        raw = self._raw([
            {"drugname": "WARFARIN SODIUM 5 MG PO TABS", "drughiclseqno": 2812.0},
            {"drugname": "WARFARIN SOD", "drughiclseqno": 2812.0},
            {"drugname": "WARFARIN SOD", "drughiclseqno": 2812.0},
            {"drugname": None, "drughiclseqno": 2812.0, "routeadmin": "PO"},
            {"drugname": None, "drughiclseqno": 9999.0},
        ])
        r = CleaningReport()
        out = eicu.normalise_meds(raw, r)
        back = out[out.name_source == "hicl"]
        assert len(back) == 1
        assert back.drug_raw.iloc[0] == "WARFARIN SOD"          # most common name for that HICL code
        assert back.drug_class.iloc[0] == ["anticoagulant"]
        assert r.counts["eicu"]["meds"]["hicl_backfilled"] == 1
        assert r.counts["eicu"]["meds"]["empty_name_dropped"] == 1

    def test_hicl_backfill_skipped_for_mixed_codes(self) -> None:
        """A 'grab-bag' code (insulin, lorazepam, famotidine...) must not stamp unknown rows as insulin."""
        raw = self._raw([
            {"drugname": "HumaLOG", "drughiclseqno": 18084.0},
            {"drugname": "HumaLOG", "drughiclseqno": 18084.0},
            {"drugname": "LORazepam", "drughiclseqno": 18084.0},
            {"drugname": "PEPCID", "drughiclseqno": 18084.0},
            {"drugname": None, "drughiclseqno": 18084.0},
        ])
        r = CleaningReport()
        out = eicu.normalise_meds(raw, r)
        assert (out.name_source == "hicl").sum() == 0
        assert r.counts["eicu"]["meds"]["hicl_ambiguous_dropped"] == 1

    def test_hicl_backfill_allowed_when_classes_agree(self) -> None:
        # different names, same class set -> consistent code
        rows = [{"drugname": "potassium chloride", "drughiclseqno": 549.0}] * 9 + [
            {"drugname": "POTASSIUM CHLORIDE CRYS ER 20 MEQ PO TBCR", "drughiclseqno": 549.0},
            {"drugname": None, "drughiclseqno": 549.0},
        ]
        out = eicu.normalise_meds(self._raw(rows), CleaningReport())
        back = out[out.name_source == "hicl"]
        assert len(back) == 1 and back.drug_class.iloc[0] == ["potassium_supplement"]

    def test_hicl_threshold_boundary(self) -> None:
        # 9 of 10 named rows share the class set (90%) -> allowed; 8 of 10 -> refused
        def run(n_same: int) -> int:
            rows = [{"drugname": "Heparin", "drughiclseqno": 1.0}] * n_same + [
                {"drugname": "ACETAMINOPHEN", "drughiclseqno": 1.0}] * (10 - n_same) + [
                {"drugname": None, "drughiclseqno": 1.0}]
            return int((eicu.normalise_meds(self._raw(rows), CleaningReport()).name_source == "hicl").sum())

        assert run(9) == 1 and run(8) == 0

    def test_stop_zero_sentinel_means_unknown_stop(self) -> None:
        """drugstopoffset == 0 with a later start is eICU's missing value: the order stays open."""
        r = CleaningReport()
        out = eicu.normalise_meds(self._raw([{"drugstartoffset": 275, "drugstopoffset": 0}]), r)
        m = MedOrder(**out.iloc[0].to_dict())
        assert m.t_stop is None and m.is_active(5000)
        assert r.counts["eicu"]["meds"]["stop_zero_sentinel_open"] == 1
        assert r.counts["eicu"]["meds"].get("stop_before_start", 0) == 0

    def test_stop_zero_with_start_before_admit_is_real_stop(self) -> None:
        out = eicu.normalise_meds(self._raw([{"drugstartoffset": -300, "drugstopoffset": 0}]), CleaningReport())
        m = MedOrder(**out.iloc[0].to_dict())
        assert m.t_stop == 0 and m.is_active(-1) and not m.is_active(0)

    def test_dose_unit_codes_decoded(self) -> None:
        out = eicu.normalise_meds(self._raw([{"dosage": "5 3"}, {"dosage": "20 7"}, {"dosage": "5,000 5"},
                                             {"dosage": "1 5002"}]), CleaningReport())
        assert out.dose.tolist() == ["5 mg", "20 mEq", "5,000 units", "1"]

    def test_stop_before_start_never_active(self) -> None:
        raw = self._raw([{"drugstartoffset": 1562, "drugstopoffset": 95}])
        r = CleaningReport()
        out = eicu.normalise_meds(raw, r)
        m = MedOrder(**out.iloc[0].to_dict())
        assert m.t_stop == m.t_start == 1562
        assert m.visible_at(1562) and not m.is_active(1562)
        assert r.counts["eicu"]["meds"]["stop_before_start"] == 1

    def test_fields(self) -> None:
        out = eicu.normalise_meds(self._raw([{}]), CleaningReport())
        row = out.iloc[0]
        assert row.stay_id == "eicu:1" and row.route == "SC" and row.dose == "5,000 unit(s)" and row.kind == "order"


@pytest.mark.parametrize(
    "raw, expected",
    [("5 3", "5 mg"), ("20 7", "20 mEq"), ("2 4", "2 g"), ("3 1", "3 mL"), ("5,000 5", "5,000 units"),
     ("50 8", "50 mcg"), ("1 5002", "1"), ("40 mg", "40 mg"), ("5,000 unit(s)", "5,000 unit(s)"), ("PYXIS", "PYXIS"),
     ("  ", None), (None, None), (float("nan"), None)],
)
def test_normalise_dosage(raw: object, expected: str | None) -> None:
    assert eicu.normalise_dosage(raw) == expected


class TestInfusions:
    def _raw(self, rows: list[tuple]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=["patientunitstayid", "infusionoffset", "drugname", "drugrate"])

    def test_norepinephrine_infusion_makes_vasopressor_active(self) -> None:
        raw = self._raw([(1, 100, "Norepinephrine (mcg/min)", "5"), (1, 160, "Norepinephrine (mcg/min)", "8"),
                         (1, 400, "Norepinephrine (mcg/min)", "0")])
        out = eicu.normalise_infusions(raw, max_gap_min=240, stay_end={"eicu:1": 5000.0}, report=CleaningReport())
        orders = [MedOrder(**r) for r in out.to_dict("records")]
        assert all(o.kind == "infusion" for o in orders)

        def vaso_active(t: float) -> bool:
            return any(o.is_active(t) and "vasopressor" in o.drug_class for o in orders)

        assert not vaso_active(99) and vaso_active(100) and vaso_active(399) and not vaso_active(400)

    def _active(self, out, t: float) -> list[MedOrder]:
        return [o for o in (MedOrder(**r) for r in out.to_dict("records")) if o.is_active(t)]

    def test_heparin_drip_is_therapeutic(self) -> None:
        raw = self._raw([(1, 0, "Heparin (units/hr)", "1000"), (1, 60, "Heparin (units/hr)", "1200")])
        out = eicu.normalise_infusions(raw, max_gap_min=240, stay_end={"eicu:1": 5000.0}, report=CleaningReport())
        o = self._active(out, 30)[0]
        assert o.drug_class == ["anticoagulant"] and is_therapeutic_anticoagulant(o)

    def test_dose_shown_is_rate_charted_at_or_before_t(self) -> None:
        """No leakage: at t=30 the 1200 rate (charted at 60) must not be visible."""
        raw = self._raw([(1, 0, "Heparin (units/hr)", "1000"), (1, 60, "Heparin (units/hr)", "1200")])
        out = eicu.normalise_infusions(raw, max_gap_min=240, stay_end={"eicu:1": 5000.0}, report=CleaningReport())
        assert [o.dose for o in self._active(out, 30)] == ["1000 units/hr"]
        assert [o.dose for o in self._active(out, 90)] == ["1200 units/hr"]
        assert [o.dose for o in self._active(out, 299)] == ["1200 units/hr"]
        assert self._active(out, 300) == []

    def test_one_order_per_constant_rate_segment(self) -> None:
        raw = self._raw([(1, 0, "Heparin (units/hr)", "1000"), (1, 60, "Heparin (units/hr)", "1000"),
                         (1, 120, "Heparin (units/hr)", "1200")])
        out = eicu.normalise_infusions(raw, max_gap_min=240, stay_end={}, report=CleaningReport())
        assert sorted(zip(out.t_start, out.t_stop)) == [(0.0, 120.0), (120.0, 360.0)]

    def test_unknown_rate_has_no_dose(self) -> None:
        raw = self._raw([(1, 0, "Heparin ()", None)])
        out = eicu.normalise_infusions(raw, max_gap_min=240, stay_end={}, report=CleaningReport())
        assert out.dose.iloc[0] is None and out.t_stop.iloc[0] == 240.0

    def test_capped_at_unit_discharge(self) -> None:
        raw = self._raw([(1, 0, "Norepinephrine (mcg/min)", "5")])
        out = eicu.normalise_infusions(raw, max_gap_min=240, stay_end={"eicu:1": 100.0}, report=CleaningReport())
        assert out.t_stop.iloc[0] == 100.0

    def test_unclassified_infusions_dropped(self) -> None:
        raw = self._raw([(1, 0, "Volume (mL) Magnesium  (ml/hr)", "25")])
        r = CleaningReport()
        out = eicu.normalise_infusions(raw, max_gap_min=240, stay_end={}, report=r)
        assert out.empty and r.counts["eicu"]["infusions"]["rows_unclassified"] == 1

    def test_error_rate_rows_dropped(self) -> None:
        raw = self._raw([(1, 0, "Norepinephrine (mcg/min)", "ERROR")])
        r = CleaningReport()
        assert eicu.normalise_infusions(raw, max_gap_min=240, stay_end={}, report=r).empty
        assert r.counts["eicu"]["infusions"]["rows_invalid_rate"] == 1

    def test_unit_variants_of_same_drug_kept_separate(self) -> None:
        # "(ml/hr)" and "(mcg/min)" rows are separate charting series; each yields its own interval.
        raw = self._raw([(1, 0, "Norepinephrine (mcg/min)", "5"), (1, 0, "Norepinephrine (ml/hr)", "10")])
        out = eicu.normalise_infusions(raw, max_gap_min=240, stay_end={}, report=CleaningReport())
        assert len(out) == 2

    def test_segments_from_rows(self) -> None:
        from handoffbench.data.infusions import UNKNOWN_RATE

        rows = [(0.0, 5.0), (60.0, 5.0), (120.0, 8.0), (200.0, 0.0), (300.0, UNKNOWN_RATE)]
        segs = eicu.rate_segments(rows, max_gap=240)
        assert segs == [(0.0, 120.0, 5.0), (120.0, 200.0, 8.0), (300.0, 540.0, UNKNOWN_RATE)]


class TestDiagnoses:
    def test_offset_is_t_known(self) -> None:
        raw = pd.DataFrame({"patientunitstayid": [1], "diagnosisoffset": [685],
                            "diagnosisstring": ["neurologic|altered mental status / pain|change in mental status"]})
        out = eicu.normalise_diagnoses(raw, CleaningReport())
        assert out.iloc[0].t_known == 685.0 and out.iloc[0].stay_id == "eicu:1"

    def test_duplicates_removed(self) -> None:
        raw = pd.DataFrame({"patientunitstayid": [1, 1], "diagnosisoffset": [5, 5], "diagnosisstring": ["a", "a"]})
        assert len(eicu.normalise_diagnoses(raw, CleaningReport())) == 1


@pytest.mark.data
def test_real_eicu_lab_names_verified() -> None:
    """Runs against the downloaded demo (skipped if absent): every expected labname exists verbatim."""
    from handoffbench.config import data_config, resolve
    from handoffbench.data.labmap import verify_eicu_labnames

    path = resolve(data_config()["raw_dir"]) / "eicu_demo" / "lab.csv.gz"
    if not path.exists():
        pytest.skip("eICU demo not downloaded")
    names = pd.read_csv(path, usecols=["labname"]).labname
    assert verify_eicu_labnames(data_config()["eicu_lab_names"], names)
