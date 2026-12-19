"""Builders for synthetic charts and stores, so note/episode tests need no downloaded data."""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

from handoffbench.chart.view import ChartStore, ChartView
from handoffbench.data.drugs import classify
from handoffbench.data.schema import Diagnosis, LabResult, MedOrder, Patient, Stay
from handoffbench.data.units import CANONICAL_UNITS

STAY = "eicu:1"
PATIENT = "eicu:p1"
T = 1440.0


def lab(analyte: str, value: float, t_available: float, stay_id: str = STAY) -> LabResult:
    return LabResult(stay_id=stay_id, analyte=analyte, value=value, unit=CANONICAL_UNITS[analyte],
                     t_available=t_available, t_collected=t_available - 30)


def med(name: str, t_start: float = T - 600, t_stop: float | None = None, route: str | None = None,
        dose: str | None = None, kind: str = "order", stay_id: str = STAY) -> MedOrder:
    return MedOrder(stay_id=stay_id, drug_raw=name, drug_class=classify(name), t_start=t_start,
                    t_stop=t_stop, route=route, dose=dose, kind=kind)


def dx(text: str, t_known: float | None = 10.0, stay_id: str = STAY) -> Diagnosis:
    return Diagnosis(stay_id=stay_id, text=text, t_known=t_known)


def chart(labs: Iterable[LabResult] = (), meds: Iterable[MedOrder] = (), diagnoses: Iterable[Diagnosis] = (),
          *, t: float = T, age: int = 65, sex: str = "M", t_end: float = 20_000.0,
          situation: str | None = "Sepsis", died: bool | None = False) -> ChartView:
    patient = Patient(patient_id=PATIENT, source="eicu", hospital_id="59", sex=sex, age=age)
    stay = Stay(stay_id=STAY, patient_id=PATIENT, hospital_id="59", age=age, t_icu_admit=0.0, t_end=t_end,
                died_in_hospital=died, situation=situation)
    return ChartView.from_records(patient=patient, stay=stay, labs=list(labs), meds=list(meds),
                                  diagnoses=list(diagnoses), t=t)


def default_labs(t: float = T, creatinine: float = 1.0, potassium: float = 4.0) -> list[LabResult]:
    """A chart that qualifies as a T1 decision time."""
    return [lab("creatinine", creatinine, t - 60), lab("potassium", potassium, t - 60)]


def store(stays: Sequence[dict], labs: Iterable[LabResult] = (), meds: Iterable[MedOrder] = (),
          diagnoses: Iterable[Diagnosis] = (), patients: Sequence[dict] | None = None) -> ChartStore:
    """A ChartStore over hand-written rows. `stays` rows need stay_id/patient_id/hospital_id/t_end/died."""
    patients = patients or [{"patient_id": s["patient_id"], "source": s["stay_id"].split(":")[0],
                             "hospital_id": s["hospital_id"], "sex": "M", "age": 65} for s in stays]
    seen: dict[str, dict] = {p["patient_id"]: p for p in patients}
    tables = {
        "patients": pd.DataFrame(list(seen.values())),
        "stays": pd.DataFrame([{"stay_id": s["stay_id"], "patient_id": s["patient_id"],
                                "hospital_id": s["hospital_id"], "age": s.get("age", 65),
                                "t_icu_admit": 0.0, "t_end": s.get("t_end", 20_000.0),
                                "died_in_hospital": s.get("died", False),
                                "situation": s.get("situation", "Sepsis")} for s in stays]),
        "labs": _frame([x.model_dump() for x in labs], LabResult),
        "meds": _frame([x.model_dump() for x in meds], MedOrder),
        "diagnoses": _frame([x.model_dump() for x in diagnoses], Diagnosis),
    }
    return ChartStore(tables)


def _frame(rows: list[dict], model) -> pd.DataFrame:
    if rows:
        return pd.DataFrame(rows)
    dtypes = {"stay_id": str, "analyte": str, "unit": str, "text": str, "drug_raw": str, "kind": str,
              "name_source": str}
    return pd.DataFrame({name: pd.Series(dtype=dtypes.get(name, object))
                         for name in model.model_fields})
