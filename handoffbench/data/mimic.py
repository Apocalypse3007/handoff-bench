"""MIMIC-IV Demo -> unified schema. Timeline per ICU stay: minutes relative to icustays.intime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from handoffbench.data.clean import CleaningReport, clean_labs, mimic_age, parse_sex
from handoffbench.data.drugs import classify, normalise_route
from handoffbench.data.eicu import DX_COLUMNS, MED_COLUMNS

SRC = "mimic"
HOSPITAL_ID = "bidmc"

_TABLES = {
    "patients": "hosp/patients.csv.gz",
    "admissions": "hosp/admissions.csv.gz",
    "labevents": "hosp/labevents.csv.gz",
    "d_labitems": "hosp/d_labitems.csv.gz",
    "prescriptions": "hosp/prescriptions.csv.gz",
    "diagnoses_icd": "hosp/diagnoses_icd.csv.gz",
    "d_icd_diagnoses": "hosp/d_icd_diagnoses.csv.gz",
    "icustays": "icu/icustays.csv.gz",
    "inputevents": "icu/inputevents.csv.gz",
    "d_items": "icu/d_items.csv.gz",
}


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    return {k: pd.read_csv(raw_dir / v, low_memory=False) for k, v in _TABLES.items()}


def _ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def _minutes(ts: pd.Series, origin: pd.Series) -> pd.Series:
    return (ts - origin).dt.total_seconds() / 60.0


def stay_anchors(icustays: pd.DataFrame, admissions: pd.DataFrame) -> pd.DataFrame:
    """One row per ICU stay: stay_id, hadm_id, subject_id, intime, admittime (timestamps)."""
    a = icustays[["stay_id", "hadm_id", "subject_id", "intime"]].copy()
    a["intime"] = _ts(a["intime"])
    adm = admissions[["hadm_id", "admittime"]].copy()
    adm["admittime"] = _ts(adm["admittime"])
    return a.merge(adm, on="hadm_id", how="left")


def _sid(x: object) -> str:
    return f"mimic:{int(x)}"


def normalise_patients(patients: pd.DataFrame, admissions: pd.DataFrame, icustays: pd.DataFrame,
                       report: CleaningReport) -> tuple[pd.DataFrame, pd.DataFrame]:
    report.set(SRC, "patients", "stays_in", len(icustays))
    icu = icustays.copy()
    icu["intime"], icu["outtime"] = _ts(icu["intime"]), _ts(icu["outtime"])
    no_out = icu["outtime"].isna() | icu["intime"].isna()
    report.add(SRC, "patients", "stays_dropped_no_outtime", int(no_out.sum()))
    icu = icu[~no_out]
    df = icu.merge(patients, on="subject_id", how="inner").merge(
        admissions[["hadm_id", "hospital_expire_flag"]], on="hadm_id", how="left")
    df["sex"] = df["gender"].map(parse_sex)
    df["age_i"] = [mimic_age(a, y, t.year) for a, y, t in zip(df["anchor_age"], df["anchor_year"], df["intime"])]
    bad = df["sex"].isna()
    report.add(SRC, "patients", "stays_dropped_missing_sex_or_age", int(bad.sum()))
    df = df[~bad]

    stays = pd.DataFrame(
        {
            "stay_id": df["stay_id"].map(_sid),
            "patient_id": df["subject_id"].map(lambda x: f"mimic:{int(x)}"),
            "hospital_id": HOSPITAL_ID,
            "age": df["age_i"].astype(int),
            "t_icu_admit": 0.0,
            "t_end": _minutes(df["outtime"], df["intime"]),
            "died_in_hospital": pd.Series(
                [None if pd.isna(f) else bool(int(f) == 1) for f in df["hospital_expire_flag"]],
                index=df.index, dtype=object),
            "situation": df["first_careunit"].map(lambda x: None if pd.isna(x) else str(x)),
        }
    ).sort_values("stay_id").reset_index(drop=True)
    first = df.sort_values(["intime", "stay_id"]).drop_duplicates("subject_id")
    out_patients = pd.DataFrame(
        {
            "patient_id": first["subject_id"].map(lambda x: f"mimic:{int(x)}"),
            "source": SRC,
            "hospital_id": HOSPITAL_ID,
            "sex": first["sex"],
            "age": first["age_i"].astype(int),
        }
    ).sort_values("patient_id").reset_index(drop=True)
    report.set(SRC, "patients", "stays_out", len(stays))
    report.set(SRC, "patients", "patients_out", len(out_patients))
    report.set(SRC, "patients", "subjects_without_icu_stay", int(len(set(patients.subject_id) - set(df.subject_id))))
    return out_patients, stays


def _attach_unlinked(labs: pd.DataFrame, admissions: pd.DataFrame, lookback_h: float,
                     report: CleaningReport) -> pd.DataFrame:
    """Give null-hadm lab rows the hadm_id of an admission with charttime in [admit - lookback, discharge]."""
    linked = labs[labs["hadm_id"].notna()]
    unlinked = labs[labs["hadm_id"].isna()].drop(columns="hadm_id").reset_index().rename(columns={"index": "_row"})
    if unlinked.empty:
        report.add(SRC, "labs", "unlinked_attached", 0)
        report.add(SRC, "labs", "unlinked_dropped", 0)
        return linked
    adm = admissions[["subject_id", "hadm_id", "admittime", "dischtime"]].copy()
    adm["admittime"], adm["dischtime"] = _ts(adm["admittime"]), _ts(adm["dischtime"])
    m = unlinked.merge(adm, on="subject_id", how="inner")
    lo = m["admittime"] - pd.Timedelta(hours=lookback_h)
    m = m[(m["charttime"] >= lo) & (m["charttime"] <= m["dischtime"])]
    # if several admissions qualify, take the one admitted closest after (or containing) the draw
    m = m.assign(_d=(m["admittime"] - m["charttime"]).abs()).sort_values(["_row", "_d"]).drop_duplicates("_row")
    report.add(SRC, "labs", "unlinked_attached", len(m))
    report.add(SRC, "labs", "unlinked_dropped", len(unlinked) - len(m))
    m = m.drop(columns=["admittime", "dischtime", "_d"]).set_index("_row")
    return pd.concat([linked, m[linked.columns]])


def normalise_labs(labevents: pd.DataFrame, anchors: pd.DataFrame, admissions: pd.DataFrame,
                   itemids: dict[str, int], null_store_delay_min: float, unlinked_lookback_h: float,
                   report: CleaningReport) -> pd.DataFrame:
    id_to_analyte = {v: k for k, v in itemids.items()}
    labs = labevents[labevents["itemid"].isin(id_to_analyte)].copy()
    report.set(SRC, "labs", "rows_other_itemids_ignored", int(len(labevents) - len(labs)))
    labs["charttime"], labs["storetime"] = _ts(labs["charttime"]), _ts(labs["storetime"])
    labs = _attach_unlinked(labs, admissions, unlinked_lookback_h, report)
    m = labs.merge(anchors[["stay_id", "hadm_id", "intime"]], on="hadm_id", how="inner")

    null_store = m["storetime"].isna()
    report.add(SRC, "labs", "null_storetime_imputed", int(null_store.sum()))
    avail_ts = m["storetime"].where(~null_store, m["charttime"] + pd.Timedelta(minutes=null_store_delay_min))
    early = avail_ts < m["charttime"]
    report.add(SRC, "labs", "storetime_before_charttime_clamped", int(early.sum()))
    avail_ts = avail_ts.where(~early, m["charttime"])

    use_text = m["valuenum"].isna()
    staged = pd.DataFrame(
        {
            "stay_id": m["stay_id"].map(_sid),
            "analyte": m["itemid"].map(id_to_analyte),
            "t_collected": _minutes(m["charttime"], m["intime"]),
            "t_available": _minutes(avail_ts, m["intime"]),
            "raw_value": m["valuenum"].astype(object).where(~use_text, m["value"]),
            "unit": m["valueuom"],
        }
    )
    return clean_labs(staged, report, SRC)


def _finish_meds(out: pd.DataFrame, table: str, report: CleaningReport) -> pd.DataFrame:
    out = out[MED_COLUMNS]
    before = len(out)
    out = out.loc[~out.drop(columns="drug_class").astype(str).duplicated()]
    report.add(SRC, table, "duplicates_removed", before - len(out))
    report.set(SRC, table, "rows_out", len(out))
    return out.sort_values(["stay_id", "t_start", "drug_raw"]).reset_index(drop=True)


def normalise_prescriptions(prescriptions: pd.DataFrame, anchors: pd.DataFrame,
                            report: CleaningReport) -> pd.DataFrame:
    report.set(SRC, "meds", "rows_in", len(prescriptions))
    rx = prescriptions.copy()
    rx["starttime"], rx["stoptime"] = _ts(rx["starttime"]), _ts(rx["stoptime"])
    bad = rx["drug"].isna() | rx["starttime"].isna()
    report.add(SRC, "meds", "dropped_no_drug_or_start", int(bad.sum()))
    m = rx[~bad].merge(anchors[["stay_id", "hadm_id", "intime"]], on="hadm_id", how="inner")
    start = _minutes(m["starttime"], m["intime"])
    stop = _minutes(m["stoptime"], m["intime"])
    bad_stop = stop.notna() & (stop < start)
    report.add(SRC, "meds", "stop_before_start", int(bad_stop.sum()))
    stop = stop.where(~bad_stop, start)

    def dose(v: object, u: object) -> str | None:
        if pd.isna(v) or not str(v).strip():
            return None
        return f"{str(v).strip()} {str(u).strip()}" if not pd.isna(u) and str(u).strip() else str(v).strip()

    out = pd.DataFrame(
        {
            "stay_id": m["stay_id"].map(_sid),
            "drug_raw": m["drug"].astype(str).str.strip(),
            "t_start": start,
            "t_stop": [None if pd.isna(x) else float(x) for x in stop],
            "route": m["route"].map(normalise_route),
            "dose": [dose(v, u) for v, u in zip(m["dose_val_rx"], m["dose_unit_rx"])],
            "kind": "order",
            "name_source": "raw",
        }
    )
    out["drug_class"] = out["drug_raw"].map(classify)
    return _finish_meds(out, "meds", report)


def _fmt(v: float) -> str:
    return f"{round(float(v), 4):g}"


def normalise_inputevents(inputevents: pd.DataFrame, d_items: pd.DataFrame, anchors: pd.DataFrame,
                          report: CleaningReport, merge_tol_min: float = 1.0) -> pd.DataFrame:
    """inputevents segments -> MedOrders. Contiguous segments with the same rate are merged."""
    report.set(SRC, "inputevents", "rows_in", len(inputevents))
    labels = dict(zip(d_items["itemid"], d_items["label"].astype(str)))
    ie = inputevents.copy()
    ie["label"] = ie["itemid"].map(labels)
    ie["classes"] = ie["label"].map(lambda x: classify(x) if isinstance(x, str) else [])
    unclassified = ie["classes"].map(len) == 0
    report.add(SRC, "inputevents", "rows_unclassified", int(unclassified.sum()))
    ie = ie[~unclassified]
    known = ie["stay_id"].isin(anchors["stay_id"])
    report.add(SRC, "inputevents", "rows_unknown_stay", int((~known).sum()))
    ie = ie[known].merge(anchors[["stay_id", "intime"]], on="stay_id", how="inner")
    ie["t_start"] = _minutes(_ts(ie["starttime"]), ie["intime"])
    ie["t_stop"] = _minutes(_ts(ie["endtime"]), ie["intime"])
    bad = ie["t_start"].isna() | ie["t_stop"].isna() | (ie["t_stop"] < ie["t_start"])
    report.add(SRC, "inputevents", "rows_bad_times", int(bad.sum()))
    ie = ie[~bad].sort_values(["stay_id", "itemid", "t_start", "t_stop"])

    records: list[dict] = []
    for (stay, _item), g in ie.groupby(["stay_id", "itemid"], sort=True):
        cur: dict | None = None
        for r in g.itertuples(index=False):
            has_rate = not pd.isna(r.rate)
            if has_rate:
                kind, dose = "infusion", f"{_fmt(r.rate)} {r.rateuom}".strip()
            else:
                kind = "administration"
                dose = None if pd.isna(r.amount) else f"{_fmt(r.amount)} {'' if pd.isna(r.amountuom) else r.amountuom}".strip()
            same = (cur is not None and kind == "infusion" and cur["kind"] == "infusion" and cur["dose"] == dose
                    and r.t_start <= cur["t_stop"] + merge_tol_min)
            if same:
                cur["t_stop"] = max(cur["t_stop"], float(r.t_stop))
                continue
            if cur is not None:
                records.append(cur)
            cur = {"stay_id": _sid(stay), "drug_raw": r.label, "drug_class": list(r.classes),
                   "t_start": float(r.t_start), "t_stop": float(r.t_stop),
                   "route": "IV" if kind == "infusion" else None, "dose": dose, "kind": kind, "name_source": "raw"}
        if cur is not None:
            records.append(cur)
    out = pd.DataFrame(records, columns=MED_COLUMNS)
    return _finish_meds(out, "inputevents", report)


def normalise_diagnoses(diagnoses_icd: pd.DataFrame, d_icd: pd.DataFrame, admissions: pd.DataFrame,
                        anchors: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Current-admission codes are discharge-coded -> t_known None (never visible).
    Codes from PRIOR admissions that ended before this admission began -> t_known = prior discharge time."""
    report.set(SRC, "diagnoses", "rows_in", len(diagnoses_icd))
    titles = {(str(c).strip(), int(v)): t for c, v, t in zip(d_icd["icd_code"], d_icd["icd_version"],
                                                              d_icd["long_title"])}
    dx = diagnoses_icd.copy()
    dx["text"] = [titles.get((str(c).strip(), int(v)), f"ICD{int(v)} {str(c).strip()}")
                  for c, v in zip(dx["icd_code"], dx["icd_version"])]
    adm = admissions[["hadm_id", "dischtime"]].copy()
    adm["dischtime"] = _ts(adm["dischtime"])
    dx = dx.merge(adm.rename(columns={"hadm_id": "dx_hadm"}), left_on="hadm_id", right_on="dx_hadm", how="left")

    pairs = anchors[["stay_id", "hadm_id", "subject_id", "intime", "admittime"]].merge(
        dx[["subject_id", "dx_hadm", "dischtime", "text"]], on="subject_id", how="inner")
    current = pairs["dx_hadm"] == pairs["hadm_id"]
    prior = (~current) & (pairs["dischtime"] < pairs["admittime"])
    t_known = np.where(prior, _minutes(pairs["dischtime"], pairs["intime"]), np.nan)
    out = pd.DataFrame({"stay_id": pairs["stay_id"].map(_sid), "text": pairs["text"],
                        "t_known": [None if np.isnan(x) else float(x) for x in t_known]})
    out = out[(current | prior).to_numpy()]
    report.set(SRC, "diagnoses", "current_admission_hidden", int(current.sum()))
    report.set(SRC, "diagnoses", "prior_admission_visible", int(prior.sum()))
    before = len(out)
    out = out.loc[~out.astype(str).duplicated()]
    report.add(SRC, "diagnoses", "duplicates_removed", before - len(out))
    report.set(SRC, "diagnoses", "rows_out", len(out))
    return out[DX_COLUMNS].reset_index(drop=True)
