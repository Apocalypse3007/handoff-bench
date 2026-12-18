"""Deep audit of the raw downloads: integrity, completeness, structure, keys and times.

Writes data/raw/audit_report.json and returns a list of FAIL lines (empty = clean).
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from handoffbench.data.download import fetch_text, file_sha256, parse_sha256sums, sums_url

# Columns the pipeline reads from each table. Missing any of these is a FAIL.
REQUIRED_COLUMNS: dict[str, dict[str, list[str]]] = {
    "mimic_demo": {
        "hosp/patients.csv.gz": ["subject_id", "gender", "anchor_age", "anchor_year"],
        "hosp/admissions.csv.gz": ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
                                   "hospital_expire_flag", "admission_type"],
        "hosp/labevents.csv.gz": ["subject_id", "hadm_id", "itemid", "charttime", "storetime", "value", "valuenum",
                                  "valueuom"],
        "hosp/d_labitems.csv.gz": ["itemid", "label", "fluid"],
        "hosp/prescriptions.csv.gz": ["subject_id", "hadm_id", "starttime", "stoptime", "drug", "route",
                                      "dose_val_rx", "dose_unit_rx"],
        "hosp/diagnoses_icd.csv.gz": ["subject_id", "hadm_id", "icd_code", "icd_version"],
        "hosp/d_icd_diagnoses.csv.gz": ["icd_code", "icd_version", "long_title"],
        "icu/icustays.csv.gz": ["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime"],
        "icu/inputevents.csv.gz": ["subject_id", "hadm_id", "stay_id", "starttime", "endtime", "itemid", "amount",
                                   "amountuom", "rate", "rateuom", "statusdescription"],
        "icu/d_items.csv.gz": ["itemid", "label", "category"],
    },
    "eicu_demo": {
        "patient.csv.gz": ["patientunitstayid", "uniquepid", "hospitalid", "gender", "age", "unitdischargeoffset",
                           "hospitaldischargestatus", "hospitaldischargeoffset", "apacheadmissiondx", "unittype"],
        "lab.csv.gz": ["patientunitstayid", "labresultoffset", "labname", "labresult", "labresulttext",
                       "labmeasurenamesystem"],
        "medication.csv.gz": ["patientunitstayid", "drugstartoffset", "drugstopoffset", "drugname", "dosage",
                              "routeadmin", "drugordercancelled", "drughiclseqno"],
        "diagnosis.csv.gz": ["patientunitstayid", "diagnosisoffset", "diagnosisstring"],
        "hospital.csv.gz": ["hospitalid"],
        "infusiondrug.csv.gz": ["patientunitstayid", "infusionoffset", "drugname", "drugrate"],
    },
}

# Primary keys that must be unique and non-null.
PRIMARY_KEYS: dict[tuple[str, str], list[str]] = {
    ("mimic_demo", "hosp/patients.csv.gz"): ["subject_id"],
    ("mimic_demo", "hosp/admissions.csv.gz"): ["hadm_id"],
    ("mimic_demo", "icu/icustays.csv.gz"): ["stay_id"],
    ("mimic_demo", "hosp/d_labitems.csv.gz"): ["itemid"],
    ("mimic_demo", "icu/d_items.csv.gz"): ["itemid"],
    ("mimic_demo", "hosp/d_icd_diagnoses.csv.gz"): ["icd_code", "icd_version"],
    ("eicu_demo", "patient.csv.gz"): ["patientunitstayid"],
    ("eicu_demo", "hospital.csv.gz"): ["hospitalid"],
}

# Published sizes of the demos (PhysioNet project pages).
EXPECTED = {"mimic_subjects": 100, "eicu_unit_stays": 2520}

TIME_COLUMNS: dict[str, list[str]] = {
    "hosp/admissions.csv.gz": ["admittime", "dischtime"],
    "hosp/labevents.csv.gz": ["charttime", "storetime"],
    "hosp/prescriptions.csv.gz": ["starttime", "stoptime"],
    "icu/icustays.csv.gz": ["intime", "outtime"],
    "icu/inputevents.csv.gz": ["starttime", "endtime"],
}


class Audit:
    def __init__(self) -> None:
        self.fails: list[str] = []
        self.warns: list[str] = []
        self.info: dict[str, Any] = {}

    def fail(self, msg: str) -> None:
        self.fails.append(msg)

    def warn(self, msg: str) -> None:
        self.warns.append(msg)

    def check(self, cond: bool, msg: str, warn_only: bool = False) -> None:
        if not cond:
            (self.warn if warn_only else self.fail)(msg)


def _read(path: Path) -> pd.DataFrame:
    """Full gzip decompress (catches truncation) then strict CSV parse."""
    with gzip.open(path, "rb") as fh:
        raw = fh.read()
    return pd.read_csv(io.BytesIO(raw), low_memory=False)


def audit_integrity(a: Audit, raw_dir: Path, datasets: dict[str, Any], refetch_sums: bool) -> None:
    for name, spec in datasets.items():
        d = raw_dir / name
        sums_path = d / "SHA256SUMS.txt"
        if not sums_path.exists():
            a.fail(f"{name}: SHA256SUMS.txt missing")
            continue
        local = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
        if refetch_sums:
            official = parse_sha256sums(fetch_text(sums_url(spec)))
            a.check(local == official, f"{name}: local SHA256SUMS.txt differs from physionet.org copy")
            a.info.setdefault("sums_refetched", []).append(name)
        files_info = {}
        for p in sorted(x for x in d.rglob("*") if x.is_file()):
            rel = p.relative_to(d).as_posix()
            if rel == "SHA256SUMS.txt":
                continue
            if rel.endswith(".part"):
                a.fail(f"{name}/{rel}: leftover partial download")
                continue
            required = rel in spec["files"]
            if rel in local:
                ok = file_sha256(p) == local[rel]
                files_info[rel] = {"required": required, "sha_ok": ok, "size": p.stat().st_size}
                a.check(ok, f"{name}/{rel}: checksum mismatch" + ("" if required else " (unused file)"),
                        warn_only=not required)
            else:
                files_info[rel] = {"required": required, "sha_ok": None, "size": p.stat().st_size}
                a.warn(f"{name}/{rel}: not part of the official release (stray file)")
        for rel in spec["files"]:
            a.check(rel in files_info, f"{name}/{rel}: required file missing")
        a.info.setdefault("files", {})[name] = files_info


def audit_tables(a: Audit, raw_dir: Path, datasets: dict[str, Any]) -> dict[tuple[str, str], pd.DataFrame]:
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for name, spec in datasets.items():
        for rel in spec["files"]:
            p = raw_dir / name / rel
            if not rel.endswith(".csv.gz") or not p.exists():
                continue
            try:
                df = _read(p)
            except Exception as e:  # noqa: BLE001
                a.fail(f"{name}/{rel}: unreadable ({e})")
                continue
            frames[(name, rel)] = df
            a.info.setdefault("tables", {})[f"{name}/{rel}"] = {
                "rows": len(df), "cols": len(df.columns),
                "null_pct": {c: round(100 * float(df[c].isna().mean()), 2) for c in df.columns if df[c].isna().any()},
            }
            a.check(len(df) > 0, f"{name}/{rel}: empty table")
            need = REQUIRED_COLUMNS.get(name, {}).get(rel, [])
            missing = [c for c in need if c not in df.columns]
            a.check(not missing, f"{name}/{rel}: missing columns {missing}")
            pk = PRIMARY_KEYS.get((name, rel))
            if pk and not missing:
                a.check(not df[pk].isna().any().any(), f"{name}/{rel}: null primary key {pk}")
                a.check(not df.duplicated(pk).any(), f"{name}/{rel}: duplicate primary key {pk} "
                                                     f"({int(df.duplicated(pk).sum())} rows)")
            full_dupes = int(df.duplicated().sum())
            if full_dupes:
                a.warn(f"{name}/{rel}: {full_dupes} fully duplicated rows (handled by cleaning)")
            for col in TIME_COLUMNS.get(rel, []) if name == "mimic_demo" else []:
                s = df[col].dropna()
                bad = int(pd.to_datetime(s, errors="coerce").isna().sum())
                a.check(bad == 0, f"{name}/{rel}: {bad} unparseable timestamps in {col}")
    return frames


def audit_relations(a: Audit, f: dict[tuple[str, str], pd.DataFrame], raw_dir: Path) -> None:
    def g(name: str, rel: str) -> pd.DataFrame | None:
        return f.get((name, rel))

    # ---- MIMIC ----
    pts, adm, icu = g("mimic_demo", "hosp/patients.csv.gz"), g("mimic_demo", "hosp/admissions.csv.gz"), g(
        "mimic_demo", "icu/icustays.csv.gz")
    if pts is not None:
        a.check(pts.subject_id.nunique() == EXPECTED["mimic_subjects"],
                f"mimic: {pts.subject_id.nunique()} subjects, expected {EXPECTED['mimic_subjects']}")
        demo_ids = raw_dir / "mimic_demo" / "demo_subject_id.csv"
        if demo_ids.exists():
            ids = set(pd.read_csv(demo_ids).iloc[:, 0])
            a.check(set(pts.subject_id) == ids, "mimic: patients != demo_subject_id.csv")
        a.check(set(pts.gender.dropna()) <= {"M", "F"}, f"mimic: unexpected gender values {set(pts.gender)}")
        a.check(pts.anchor_age.between(18, 91).all(), "mimic: anchor_age outside 18..91")
    if pts is not None and adm is not None:
        a.check(set(adm.subject_id) <= set(pts.subject_id), "mimic: admissions with unknown subject_id")
        a.check(set(adm.hospital_expire_flag.dropna()) <= {0, 1}, "mimic: hospital_expire_flag not 0/1")
        at, dt = pd.to_datetime(adm.admittime), pd.to_datetime(adm.dischtime)
        a.check(int((dt < at).sum()) == 0, f"mimic: {int((dt < at).sum())} admissions discharged before admit",
                warn_only=True)
        died = adm.deathtime.notna()
        a.check(bool((adm.hospital_expire_flag[died] == 1).all()), "mimic: deathtime set but expire_flag 0",
                warn_only=True)
    if icu is not None and adm is not None:
        a.check(set(icu.hadm_id) <= set(adm.hadm_id), "mimic: icustays with unknown hadm_id")
        it, ot = pd.to_datetime(icu.intime), pd.to_datetime(icu.outtime)
        a.check(int((ot < it).sum()) == 0, "mimic: icustays outtime before intime")
        a.check(int(icu.outtime.isna().sum()) == 0, "mimic: icustays with null outtime", warn_only=True)
        a.info["mimic_counts"] = {"subjects": int(pts.subject_id.nunique()) if pts is not None else None,
                                  "admissions": len(adm), "icustays": len(icu)}
    for rel, key in [("hosp/labevents.csv.gz", "hadm_id"), ("hosp/prescriptions.csv.gz", "hadm_id"),
                     ("icu/inputevents.csv.gz", "stay_id"), ("hosp/diagnoses_icd.csv.gz", "hadm_id")]:
        df = g("mimic_demo", rel)
        ref = adm if key == "hadm_id" else icu
        if df is None or ref is None:
            continue
        vals = df[key].dropna()
        unknown = int((~vals.isin(ref[key])).sum())
        a.check(unknown == 0, f"mimic/{rel}: {unknown} rows with {key} not in parent table")
        nulls = int(df[key].isna().sum())
        if nulls:
            a.warn(f"mimic/{rel}: {nulls} rows with null {key} (outpatient/unlinked; excluded by ingestion)")
    lab, dli = g("mimic_demo", "hosp/labevents.csv.gz"), g("mimic_demo", "hosp/d_labitems.csv.gz")
    if lab is not None and dli is not None:
        a.check(set(lab.itemid) <= set(dli.itemid), "mimic: labevents itemids missing from d_labitems")
        st, ct = pd.to_datetime(lab.storetime), pd.to_datetime(lab.charttime)
        early = int((st < ct).sum())
        a.check(early == 0, f"mimic: {early} labs stored before charted", warn_only=True)
        a.info["mimic_lab_null_storetime"] = int(lab.storetime.isna().sum())
    ie, dit = g("mimic_demo", "icu/inputevents.csv.gz"), g("mimic_demo", "icu/d_items.csv.gz")
    if ie is not None and dit is not None:
        a.check(set(ie.itemid) <= set(dit.itemid), "mimic: inputevents itemids missing from d_items")
        s, e = pd.to_datetime(ie.starttime), pd.to_datetime(ie.endtime)
        a.check(int((e < s).sum()) == 0, f"mimic: {int((e < s).sum())} inputevents end before start", warn_only=True)
    dx, dd = g("mimic_demo", "hosp/diagnoses_icd.csv.gz"), g("mimic_demo", "hosp/d_icd_diagnoses.csv.gz")
    if dx is not None and dd is not None:
        keys = set(zip(dd.icd_code.astype(str).str.strip(), dd.icd_version))
        miss = sum((str(c).strip(), v) not in keys for c, v in zip(dx.icd_code, dx.icd_version))
        a.check(miss == 0, f"mimic: {miss} diagnoses_icd codes missing from d_icd_diagnoses", warn_only=True)

    # ---- eICU ----
    pat = g("eicu_demo", "patient.csv.gz")
    if pat is not None:
        a.check(len(pat) == EXPECTED["eicu_unit_stays"], f"eicu: {len(pat)} unit stays, expected "
                                                          f"{EXPECTED['eicu_unit_stays']}")
        a.check(set(pat.hospitaldischargestatus.dropna()) <= {"Alive", "Expired"},
                f"eicu: unexpected discharge status {set(pat.hospitaldischargestatus.dropna())}")
        a.check(set(pat.gender.dropna()) <= {"Male", "Female"}, f"eicu: unexpected gender {set(pat.gender.dropna())}",
                warn_only=True)
        a.check(int((pat.unitdischargeoffset < 0).sum()) == 0, "eicu: negative unitdischargeoffset")
        hosp = g("eicu_demo", "hospital.csv.gz")
        if hosp is not None:
            a.check(set(pat.hospitalid) <= set(hosp.hospitalid), "eicu: patient.hospitalid not in hospital table")
        a.info["eicu_counts"] = {
            "unit_stays": len(pat), "patients": int(pat.uniquepid.nunique()),
            "hospitals": int(pat.hospitalid.nunique()),
            "deaths": int((pat.hospitaldischargestatus == "Expired").sum()),
            "unknown_outcome": int(pat.hospitaldischargestatus.isna().sum()),
            "patients_in_multiple_hospitals": int((pat.groupby("uniquepid").hospitalid.nunique() > 1).sum()),
        }
        for rel in ["lab.csv.gz", "medication.csv.gz", "diagnosis.csv.gz", "infusiondrug.csv.gz"]:
            df = g("eicu_demo", rel)
            if df is None:
                continue
            unknown = int((~df.patientunitstayid.isin(pat.patientunitstayid)).sum())
            a.check(unknown == 0, f"eicu/{rel}: {unknown} rows with unknown patientunitstayid")
            covered = df.patientunitstayid.nunique()
            a.info.setdefault("eicu_stay_coverage", {})[rel] = f"{covered}/{len(pat)} stays have rows"


def run_audit(raw_dir: Path, datasets: dict[str, Any], refetch_sums: bool = True) -> Audit:
    a = Audit()
    audit_integrity(a, raw_dir, datasets, refetch_sums)
    frames = audit_tables(a, raw_dir, datasets)
    audit_relations(a, frames, raw_dir)
    report = {"fails": a.fails, "warnings": a.warns, **a.info}
    (raw_dir / "audit_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str),
                                               encoding="utf-8")
    return a
