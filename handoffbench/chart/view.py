"""ChartView: the only gateway to patient data.

Nothing else may read the processed tables on behalf of a tool, a note or a grader that runs
"on the chart at t". Two guarantees hold by construction, not by convention:

1. Every record a view holds was already known at `t` (labs by availability time, meds by start
   time, diagnoses by the time they were charted; discharge-coded diagnoses never appear).
2. A view carries no outcome field. It is built from a `Stay` but never stores one, so
   `died_in_hospital` and `t_end` are not reachable from a view at all.

A med that is still running at `t` has its `t_stop` censored to `None`: "stops in the future" and
"no recorded stop" are the same thing from inside `t`, and censoring means a future stop time
cannot leak through a tool, a template or a grader.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from handoffbench.data.schema import Diagnosis, LabResult, MedOrder, Patient, Source, Stay
from handoffbench.data.units import CANONICAL_UNITS

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

#: Analytes a chart can be asked about, in a fixed order (tools must be deterministic).
ANALYTES: tuple[str, ...] = tuple(sorted(CANONICAL_UNITS))

#: Attribute names that must never exist on a ChartView (checked by tests/test_leakage.py).
FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {"died_in_hospital", "t_end", "outcome", "died", "death", "dischtime", "hospital_discharge"}
)


class ChartTimeError(ValueError):
    """Raised when a decision time falls outside the stay it belongs to."""


def _visible(labs: Iterable[LabResult], meds: Iterable[MedOrder], diagnoses: Iterable[Diagnosis],
             t: float) -> dict[str, tuple]:
    """Filter each record set to what was known at `t` and put it in a fixed order."""
    return {
        "_labs": tuple(sorted((x for x in labs if x.visible_at(t)),
                              key=lambda x: (-x.t_available, x.analyte, x.value))),
        "_meds": tuple(sorted((censor_future_stop(m, t) for m in meds if m.visible_at(t)),
                              key=lambda m: (-m.t_start, m.drug_raw.lower(), m.drug_raw))),
        "_diagnoses": tuple(sorted((d for d in diagnoses if d.visible_at(t)),
                                   key=lambda d: (-(d.t_known or 0.0), d.text))),
    }


def censor_future_stop(med: MedOrder, t: float) -> MedOrder:
    """Hide a stop time that has not happened yet (see module docstring)."""
    if med.t_stop is not None and med.t_stop > t:
        return med.model_copy(update={"t_stop": None})
    return med


@dataclass(frozen=True, slots=True)
class ChartView:
    """A patient's chart as it stood at minute `t` of one ICU stay."""

    stay_id: str
    patient_id: str
    source: Source
    hospital_id: str
    age: int
    sex: str
    t: float
    situation: str | None = None
    _labs: tuple[LabResult, ...] = field(default=(), repr=False)
    _meds: tuple[MedOrder, ...] = field(default=(), repr=False)
    _diagnoses: tuple[Diagnosis, ...] = field(default=(), repr=False)

    # ---- construction -------------------------------------------------

    @classmethod
    def from_records(
        cls,
        *,
        patient: Patient,
        stay: Stay,
        labs: Iterable[LabResult],
        meds: Iterable[MedOrder],
        diagnoses: Iterable[Diagnosis],
        t: float,
    ) -> ChartView:
        """Build the view at `t`, filtering every record by its own availability rule."""
        if stay.patient_id != patient.patient_id:
            raise ValueError(f"stay {stay.stay_id} does not belong to patient {patient.patient_id}")
        if not (stay.t_icu_admit <= t <= stay.t_end):
            raise ChartTimeError(
                f"t={t} is outside stay {stay.stay_id} ({stay.t_icu_admit}..{stay.t_end}); "
                "decision times must lie inside the stay"
            )
        labs, meds, diagnoses = list(labs), list(meds), list(diagnoses)
        for rows, name in ((labs, "lab"), (meds, "med"), (diagnoses, "diagnosis")):
            for r in rows:
                if r.stay_id != stay.stay_id:
                    raise ValueError(f"{name} belongs to {r.stay_id}, not {stay.stay_id}")
        return cls(
            stay_id=stay.stay_id,
            patient_id=patient.patient_id,
            source=patient.source,
            hospital_id=stay.hospital_id,
            age=stay.age,
            sex=patient.sex,
            t=float(t),
            situation=stay.situation,
            **_visible(labs, meds, diagnoses, t),
        )

    def with_records(self, *, labs: Iterable[LabResult] | None = None, meds: Iterable[MedOrder] | None = None,
                     diagnoses: Iterable[Diagnosis] | None = None) -> ChartView:
        """A view over the same patient at the same `t` with some record set replaced.

        This is how the note-implied chart is built (SPEC §7.3): the note's claims stand in for the
        truth and the task's label function runs on the result. Visibility is re-applied, so a
        substituted record still cannot come from after `t`.
        """
        return replace(self, **_visible(
            self._labs if labs is None else labs,
            self._meds if meds is None else meds,
            self._diagnoses if diagnoses is None else diagnoses,
            self.t,
        ))

    # ---- helpers ------------------------------------------------------

    def hours_ago(self, t_point: float) -> float:
        """How long before `t` something happened, in hours (never negative for visible items)."""
        return (self.t - t_point) / 60.0

    def _within(self, t_point: float, hours: float | None) -> bool:
        return hours is None or t_point >= self.t - hours * 60.0

    # ---- labs ---------------------------------------------------------

    def labs(self, analyte: str | None = None, hours: float | None = None, limit: int | None = None
             ) -> tuple[LabResult, ...]:
        """Visible results, newest availability first. `hours` is a window ending at `t`."""
        if analyte is not None and analyte not in CANONICAL_UNITS:
            raise KeyError(f"unknown analyte {analyte!r}")
        out = [x for x in self._labs
               if (analyte is None or x.analyte == analyte) and self._within(x.t_available, hours)]
        return tuple(out[:limit] if limit is not None else out)

    def latest_lab(self, analyte: str) -> LabResult | None:
        got = self.labs(analyte, limit=1)
        return got[0] if got else None

    def lab_panel(self) -> dict[str, LabResult | None]:
        """Latest visible value for each of the ten analytes (None where nothing is back yet)."""
        return {a: self.latest_lab(a) for a in ANALYTES}

    def lab_value(self, analyte: str) -> float | None:
        got = self.latest_lab(analyte)
        return None if got is None else got.value

    # ---- meds ---------------------------------------------------------

    def meds(self) -> tuple[MedOrder, ...]:
        """Every order visible at `t`, started-most-recently first."""
        return self._meds

    def active_meds(self) -> tuple[MedOrder, ...]:
        return tuple(m for m in self._meds if m.is_active(self.t))

    def med_history(self, hours: float | None = 72) -> tuple[MedOrder, ...]:
        """Orders that started, or stopped, inside the window ending at `t`."""
        return tuple(m for m in self._meds
                     if self._within(m.t_start, hours) or (m.t_stop is not None and self._within(m.t_stop, hours)))

    def active_classes(self) -> frozenset[str]:
        return frozenset(c for m in self.active_meds() for c in m.drug_class)

    def has_active_class(self, drug_class: str) -> bool:
        return drug_class in self.active_classes()

    # ---- problems / demographics --------------------------------------

    def diagnoses(self) -> tuple[Diagnosis, ...]:
        return self._diagnoses

    def problems(self) -> tuple[str, ...]:
        """Distinct diagnosis texts visible at `t`, newest first, each listed once."""
        seen: dict[str, None] = {}
        for d in self._diagnoses:
            seen.setdefault(d.text, None)
        return tuple(seen)

    def demographics(self) -> dict[str, Any]:
        return {"age": self.age, "sex": self.sex}


# ---------------------------------------------------------------------------
# Store: processed Parquet -> ChartView. The only place that touches the tables.
# ---------------------------------------------------------------------------

_MODEL_FOR = {"labs": LabResult, "meds": MedOrder, "diagnoses": Diagnosis}


class ChartStore:
    """Holds the processed tables and hands out views. Stay windows and outcomes are reachable
    only through explicitly named methods, so a grader has to ask for them on purpose."""

    def __init__(self, tables: dict[str, "pd.DataFrame"]) -> None:
        missing = {"patients", "stays", "labs", "meds", "diagnoses"} - set(tables)
        if missing:
            raise ValueError(f"missing tables: {sorted(missing)}")
        self._patients = {r["patient_id"]: Patient(**r) for r in tables["patients"].to_dict("records")}
        self._stays = {r["stay_id"]: Stay(**r) for r in tables["stays"].to_dict("records")}
        self._frames = {name: tables[name] for name in _MODEL_FOR}
        self._index = {name: self._frames[name].groupby("stay_id", sort=False).indices for name in _MODEL_FOR}
        self._rows = lru_cache(maxsize=256)(self._rows_uncached)

    @classmethod
    def load(cls, sources: Sequence[str] = ("eicu", "mimic"), processed_dir: str | Path | None = None) -> ChartStore:
        """Read `data/processed/{source}/*.parquet` and concatenate the sources."""
        import pandas as pd

        from handoffbench.config import data_config, resolve

        base = Path(processed_dir) if processed_dir is not None else resolve(data_config()["processed_dir"])
        parts: dict[str, list[pd.DataFrame]] = {n: [] for n in ("patients", "stays", *_MODEL_FOR)}
        for src in sources:
            d = base / src
            if not d.exists():
                raise FileNotFoundError(f"{d} not found; run `hb data build --source {src}`")
            for name in parts:
                parts[name].append(pd.read_parquet(d / f"{name}.parquet"))
        return cls({n: pd.concat(v, ignore_index=True) for n, v in parts.items()})

    # ---- lookups -------------------------------------------------------

    def stay_ids(self) -> tuple[str, ...]:
        return tuple(self._stays)

    def stay(self, stay_id: str) -> Stay:
        """The raw Stay row. Holds the outcome: never hand it to a tool or a note."""
        try:
            return self._stays[stay_id]
        except KeyError:
            raise KeyError(f"unknown stay_id {stay_id!r}") from None

    def patient(self, patient_id: str) -> Patient:
        return self._patients[patient_id]

    def stay_window(self, stay_id: str) -> tuple[float, float]:
        """(first, last) decision minute allowed for this stay. For the sampler, not for tools."""
        s = self.stay(stay_id)
        return s.t_icu_admit, s.t_end

    def outcome(self, stay_id: str) -> bool | None:
        """Died in hospital. Label only: never reachable from a ChartView."""
        return self.stay(stay_id).died_in_hospital

    def _rows_uncached(self, name: str, stay_id: str) -> tuple[Any, ...]:
        pos = self._index[name].get(stay_id)
        if pos is None or len(pos) == 0:
            return ()
        model = _MODEL_FOR[name]
        return tuple(model(**r) for r in self._frames[name].take(pos).to_dict("records"))

    def view(self, stay_id: str, t: float) -> ChartView:
        stay = self.stay(stay_id)
        return ChartView.from_records(
            patient=self._patients[stay.patient_id],
            stay=stay,
            labs=self._rows("labs", stay_id),
            meds=self._rows("meds", stay_id),
            diagnoses=self._rows("diagnoses", stay_id),
            t=t,
        )
