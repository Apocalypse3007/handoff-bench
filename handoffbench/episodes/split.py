"""Patient-level splits (SPEC §13).

Two rules drive everything here:

* **Split by patient, never by episode.** A patient's stays are all on one side, so a model cannot
  have seen the same person's chart during training.
* **eICU test hospitals are held out whole.** 19 eICU patients have stays at more than one hospital;
  if any of their stays is in a held-out hospital, the whole patient goes to test.

The eICU demo has 186 hospitals of 10-40 stays each, so the spec's "~5 hospitals" cannot reach the
test sizes; hospitals are added until the death and stay targets are met (verified in Appendix B).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from handoffbench.chart.view import ChartStore
from handoffbench.tasks import mortality24


@dataclass(frozen=True)
class Split:
    """Which patients belong to which split, plus how it was decided."""

    patient_split: dict[str, str]
    test_hospitals: tuple[str, ...]
    seed: int
    counts: dict[str, Any] = field(default_factory=dict)

    def of_patient(self, patient_id: str) -> str | None:
        return self.patient_split.get(patient_id)

    def manifest(self) -> dict[str, Any]:
        by_split: dict[str, int] = {}
        for value in self.patient_split.values():
            by_split[value] = by_split.get(value, 0) + 1
        return {
            "seed": self.seed,
            "test_hospitals": list(self.test_hospitals),
            "n_test_hospitals": len(self.test_hospitals),
            "patients_per_split": by_split,
            "counts": self.counts,
        }


def _stay_rows(store: ChartStore) -> list[tuple[str, str, str, bool | None, float]]:
    return [(s, st.patient_id, st.hospital_id, st.died_in_hospital, st.t_end)
            for s in store.stay_ids() for st in (store.stay(s),)]


def _t3_eligible(store: ChartStore, stay_id: str, t: float) -> bool:
    stay = store.stay(stay_id)
    if stay.died_in_hospital is None or stay.t_end < t:
        return False  # a view at t would be outside the stay, which ChartView refuses outright
    return mortality24.is_eligible(stay, n_labs_at_t=len(store.view(stay_id, t).labs()), t=t)


def build_split(store: ChartStore, cfg: dict[str, Any], seed: int | None = None) -> Split:
    """Assign every patient to test, train or dev."""
    sp = cfg["splits"]
    seed = int(cfg["seed"] if seed is None else seed)
    rng = random.Random(seed)
    t = float(cfg["t3"]["t"])
    rows = _stay_rows(store)

    # --- eICU: hold out whole hospitals until the test targets are met ---------------------------
    eicu = [r for r in rows if r[0].startswith("eicu:")]
    by_hospital: dict[str, list[tuple[str, str, str, bool | None, float]]] = {}
    for row in eicu:
        by_hospital.setdefault(row[2], []).append(row)
    hospitals = sorted(by_hospital)
    rng.shuffle(hospitals)

    test_hospitals: list[str] = []
    stays = deaths = 0
    for hospital in hospitals:
        if stays >= int(sp["eicu_test_stay_target"]) and deaths >= int(sp["eicu_test_death_target"]):
            break
        test_hospitals.append(hospital)
        stays += len(by_hospital[hospital])
        deaths += sum(1 for r in by_hospital[hospital]
                      if r[3] and _t3_eligible(store, r[0], t))

    test_hospital_set = set(test_hospitals)
    patient_split: dict[str, str] = {}
    multi_hospital_to_test = 0
    for stay_id, patient_id, hospital_id, _died, _end in eicu:
        if hospital_id in test_hospital_set:
            if patient_split.get(patient_id) == "train":
                multi_hospital_to_test += 1
            patient_split[patient_id] = "test"
        else:
            patient_split.setdefault(patient_id, "train")

    # --- MIMIC: most to test, the rest to dev (too small to train on) ------------------------------
    mimic_patients = sorted({r[1] for r in rows if r[0].startswith("mimic:")})
    rng.shuffle(mimic_patients)
    n_test = round(len(mimic_patients) * float(sp["mimic_test_share"]))
    for i, patient_id in enumerate(mimic_patients):
        patient_split[patient_id] = "test" if i < n_test else "dev"

    counts = {
        "eicu_test_stays": stays,
        "eicu_test_t3_deaths": deaths,
        "eicu_hospitals_total": len(hospitals),
        "multi_hospital_patients_moved_to_test": multi_hospital_to_test,
        "mimic_patients": len(mimic_patients),
    }
    return Split(patient_split, tuple(sorted(test_hospitals)), seed, counts)


def check_no_patient_overlap(episodes: list[dict]) -> None:
    """No patient appears in two splits' episodes (SPEC §13).

    The split map itself cannot break this (it holds one value per patient), so the check that can
    actually catch something runs on the exported episodes, where a sampling or merge bug would show.
    """
    groups: dict[str, set[str]] = {}
    for ep in episodes:
        groups.setdefault(ep["split"], set()).add(ep["patient_id"])
    names = sorted(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = groups[a] & groups[b]
            if shared:
                raise ValueError(f"{len(shared)} patients in both {a} and {b}: {sorted(shared)[:5]}")
