"""Unified data model for both sources. All times are minutes relative to ICU (unit) admission."""

from __future__ import annotations

import math
import types
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, model_validator

from handoffbench.data.units import CANONICAL_UNITS

Source = Literal["mimic", "eicu"]
DRUG_CLASSES = frozenset(
    {"anticoagulant", "nsaid", "potassium_supplement", "acei_arb", "insulin", "vasopressor", "metformin",
     "loop_diuretic", "nephrotoxin"}
)


def _optional(annotation: Any) -> bool:
    """True for `X | None` / Optional[X] annotations."""
    origin = get_origin(annotation)
    return origin in (Union, types.UnionType) and type(None) in get_args(annotation)


def _is_nan(v: object) -> bool:
    return isinstance(v, float) and math.isnan(v)


class _Frozen(BaseModel):
    # allow_inf_nan=False: a NaN/inf time or value is always a bug, never data.
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _nan_to_none(cls, data: Any) -> Any:
        """DataFrames and Parquet store missing optionals as NaN; map those back to None.

        Only optional fields are touched, so NaN in a required field still fails validation.
        Array-likes (Parquet list columns) become plain lists.
        """
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for name, field in cls.model_fields.items():
            if name not in out:
                continue
            v = out[name]
            if hasattr(v, "tolist") and not isinstance(v, (str, bytes)):
                v = v.tolist()
                out[name] = v
            if _is_nan(v) and _optional(field.annotation):
                out[name] = None
        return out


class Patient(_Frozen):
    patient_id: str  # "mimic:{subject_id}" | "eicu:{uniquepid}"
    source: Source
    hospital_id: str  # "bidmc" | str(hospitalid) of the first stay
    sex: Literal["M", "F"]
    age: int = Field(ge=0, le=130)  # age at first stay

    @model_validator(mode="after")
    def _prefix(self) -> Patient:
        if not self.patient_id.startswith(f"{self.source}:"):
            raise ValueError(f"patient_id {self.patient_id!r} must start with '{self.source}:'")
        return self


class Stay(_Frozen):
    stay_id: str  # "mimic:{stay_id}" | "eicu:{patientunitstayid}"
    patient_id: str
    hospital_id: str  # a few eICU patients have stays at more than one hospital
    age: int = Field(ge=0, le=130)  # age at this stay (needed for eGFR)
    t_icu_admit: float = 0.0
    t_end: float  # ICU/unit discharge or death, minutes
    died_in_hospital: bool | None  # None = outcome not recorded (excluded from T3)
    situation: str | None = None  # unit type / admission dx, used by notes

    @model_validator(mode="after")
    def _times(self) -> Stay:
        if self.t_end < self.t_icu_admit:
            raise ValueError("t_end before t_icu_admit")
        return self


class LabResult(_Frozen):
    stay_id: str
    analyte: str
    t_available: float  # when the RESULT was known (leakage rule 1)
    t_collected: float
    value: float
    unit: str

    @model_validator(mode="after")
    def _check(self) -> LabResult:
        if self.analyte not in CANONICAL_UNITS:
            raise ValueError(f"unknown analyte {self.analyte!r}")
        if self.unit != CANONICAL_UNITS[self.analyte]:
            raise ValueError(f"{self.analyte} must be in {CANONICAL_UNITS[self.analyte]}, got {self.unit!r}")
        if self.t_available < self.t_collected:
            raise ValueError("t_available before t_collected")
        return self

    def visible_at(self, t: float) -> bool:
        return self.t_available <= t


class MedOrder(_Frozen):
    stay_id: str
    drug_raw: str
    drug_class: list[str]
    t_start: float
    t_stop: float | None  # exclusive; None = no recorded stop
    route: str | None = None
    dose: str | None = None
    kind: Literal["order", "infusion", "administration"] = "order"
    name_source: Literal["raw", "hicl"] = "raw"  # eICU names recovered from drughiclseqno

    @model_validator(mode="after")
    def _check(self) -> MedOrder:
        bad = set(self.drug_class) - DRUG_CLASSES
        if bad:
            raise ValueError(f"unknown drug classes {sorted(bad)}")
        if self.t_stop is not None and self.t_stop < self.t_start:
            raise ValueError("t_stop before t_start")
        return self

    def visible_at(self, t: float) -> bool:
        return self.t_start <= t

    def is_active(self, t: float) -> bool:
        return self.t_start <= t and (self.t_stop is None or t < self.t_stop)


class Diagnosis(_Frozen):
    stay_id: str
    text: str
    t_known: float | None  # None => discharge-coded => never shown during the stay

    def visible_at(self, t: float) -> bool:
        return self.t_known is not None and self.t_known <= t
