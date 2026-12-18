import pytest
from pydantic import ValidationError

from handoffbench.data.schema import Diagnosis, LabResult, MedOrder, Patient, Stay


def test_patient_ok() -> None:
    p = Patient(patient_id="eicu:002-1039", source="eicu", hospital_id="59", sex="F", age=87)
    assert p.source == "eicu"


@pytest.mark.parametrize(
    "kw",
    [
        {"sex": "X"},
        {"source": "hirid"},
        {"age": -1},
        {"age": 131},
        {"patient_id": "002-1039"},          # missing source prefix
        {"patient_id": "mimic:1"},           # prefix must match source
    ],
)
def test_patient_rejects(kw: dict) -> None:
    base = dict(patient_id="eicu:1", source="eicu", hospital_id="59", sex="F", age=50)
    with pytest.raises(ValidationError):
        Patient(**{**base, **kw})


def test_stay_ok_and_unknown_outcome_allowed() -> None:
    s = Stay(stay_id="eicu:141765", patient_id="eicu:1", hospital_id="59", age=87,
             t_icu_admit=0.0, t_end=2616.0, died_in_hospital=None)
    assert s.died_in_hospital is None


def test_stay_rejects_end_before_admit() -> None:
    with pytest.raises(ValidationError):
        Stay(stay_id="eicu:1", patient_id="eicu:1", hospital_id="1", age=50, t_icu_admit=0.0, t_end=-5.0,
             died_in_hospital=False)


def test_lab_rejects_available_before_collected() -> None:
    with pytest.raises(ValidationError):
        LabResult(stay_id="eicu:1", analyte="potassium", t_available=0.0, t_collected=10.0, value=4.0, unit="mEq/L")


def test_lab_rejects_unknown_analyte_and_wrong_unit() -> None:
    with pytest.raises(ValidationError):
        LabResult(stay_id="eicu:1", analyte="troponin", t_available=1.0, t_collected=0.0, value=4.0, unit="ng/mL")
    with pytest.raises(ValidationError):
        LabResult(stay_id="eicu:1", analyte="potassium", t_available=1.0, t_collected=0.0, value=4.0, unit="mg/dL")


def _med(**kw) -> MedOrder:
    base = dict(stay_id="eicu:1", drug_raw="Heparin", drug_class=["anticoagulant"], t_start=0.0, t_stop=100.0)
    return MedOrder(**{**base, **kw})


def test_med_visibility_and_activity() -> None:
    m = _med()
    assert not m.visible_at(-1) and m.visible_at(0) and m.visible_at(500)
    assert not m.is_active(-1)
    assert m.is_active(0) and m.is_active(99.9)
    assert not m.is_active(100)  # stop is exclusive


def test_med_open_ended_active_forever() -> None:
    m = _med(t_stop=None)
    assert m.is_active(10_000)


def test_med_stop_before_start_rejected() -> None:
    with pytest.raises(ValidationError):
        _med(t_start=10.0, t_stop=5.0)


def test_med_zero_length_never_active_but_visible() -> None:
    m = _med(t_start=10.0, t_stop=10.0)
    assert m.visible_at(10) and not m.is_active(10)


def test_med_unknown_class_rejected() -> None:
    with pytest.raises(ValidationError):
        _med(drug_class=["antibiotic"])


def test_med_defaults() -> None:
    m = _med()
    assert m.kind == "order" and m.name_source == "raw"


def test_nan_optional_times_become_none() -> None:
    """DataFrames/Parquet turn None into NaN; the schema must map it back, never keep NaN."""
    nan = float("nan")
    assert _med(t_stop=nan).t_stop is None
    assert Diagnosis(stay_id="mimic:1", text="x", t_known=nan).t_known is None
    assert Stay(stay_id="eicu:1", patient_id="eicu:1", hospital_id="1", age=50, t_end=10.0,
                died_in_hospital=nan).died_in_hospital is None


@pytest.mark.parametrize("field", ["t_start"])
def test_nan_required_med_time_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        _med(**{field: float("nan")})


@pytest.mark.parametrize("field", ["value", "t_available", "t_collected"])
def test_nan_or_inf_lab_rejected(field: str) -> None:
    base = dict(stay_id="eicu:1", analyte="potassium", t_available=1.0, t_collected=0.0, value=4.0, unit="mEq/L")
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            LabResult(**{**base, field: bad})


def test_nan_stay_end_rejected() -> None:
    with pytest.raises(ValidationError):
        Stay(stay_id="eicu:1", patient_id="eicu:1", hospital_id="1", age=50, t_end=float("nan"),
             died_in_hospital=False)


def test_nan_optional_strings_become_none() -> None:
    m = _med(route=float("nan"), dose=float("nan"))
    assert m.route is None and m.dose is None


def test_drug_class_from_numpy_array() -> None:
    """Parquet returns list columns as numpy arrays."""
    import numpy as np

    assert _med(drug_class=np.array(["anticoagulant"])).drug_class == ["anticoagulant"]


def test_diagnosis_discharge_coded() -> None:
    d = Diagnosis(stay_id="mimic:1", text="Sepsis", t_known=None)
    assert not d.visible_at(10_000)
    assert Diagnosis(stay_id="eicu:1", text="x", t_known=5.0).visible_at(5.0)
