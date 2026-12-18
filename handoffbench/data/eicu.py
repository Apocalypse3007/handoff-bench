"""eICU-CRD Demo -> unified schema. All eICU times are minutes from unit admission (stay origin = 0)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from handoffbench.data.clean import LAB_COLUMNS, CleaningReport, clean_labs, parse_eicu_age, parse_sex
from handoffbench.data.drugs import classify, normalise_route
from handoffbench.data.infusions import UNKNOWN_RATE, parse_rate, rate_segments

__all__ = ["load_raw", "normalise_patients", "normalise_labs", "normalise_meds", "normalise_infusions",
           "normalise_diagnoses", "rate_segments"]

SRC = "eicu"
MED_COLUMNS = ["stay_id", "drug_raw", "drug_class", "t_start", "t_stop", "route", "dose", "kind", "name_source"]
DX_COLUMNS = ["stay_id", "text", "t_known"]

_TABLES = {
    "patient": "patient.csv.gz",
    "lab": "lab.csv.gz",
    "medication": "medication.csv.gz",
    "diagnosis": "diagnosis.csv.gz",
    "infusiondrug": "infusiondrug.csv.gz",
    "hospital": "hospital.csv.gz",
}


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    return {k: pd.read_csv(raw_dir / v, low_memory=False) for k, v in _TABLES.items()}


def _sid(x: object) -> str:
    return f"eicu:{int(x)}"


def _none_if_nan(x: object) -> object:
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else x


def normalise_patients(raw: pd.DataFrame, report: CleaningReport) -> tuple[pd.DataFrame, pd.DataFrame]:
    report.set(SRC, "patients", "stays_in", len(raw))
    df = raw.copy()
    df["sex"] = df["gender"].map(parse_sex)
    df["age_i"] = df["age"].map(parse_eicu_age)
    df["age_was_gt89"] = df["age"].astype(str).str.strip().str.match(r">\s*89")
    report.set(SRC, "patients", "age_gt89_mapped_to_90", int(df["age_was_gt89"].sum()))
    bad = df["sex"].isna() | df["age_i"].isna()
    report.add(SRC, "patients", "stays_dropped_missing_sex_or_age", int(bad.sum()))
    df = df[~bad].copy()

    status = df["hospitaldischargestatus"]
    died = [None if pd.isna(s) else (s == "Expired") for s in status]
    report.set(SRC, "patients", "stays_unknown_outcome", int(sum(d is None for d in died)))
    situation = df["apacheadmissiondx"].where(df["apacheadmissiondx"].notna(), df["unittype"])

    stays = pd.DataFrame(
        {
            "stay_id": df["patientunitstayid"].map(_sid),
            "patient_id": "eicu:" + df["uniquepid"].astype(str),
            "hospital_id": df["hospitalid"].astype(int).astype(str),
            "age": df["age_i"].astype(int),
            "t_icu_admit": 0.0,
            "t_end": df["unitdischargeoffset"].astype(float),
            "died_in_hospital": pd.Series(died, index=df.index, dtype=object),
            "situation": situation.map(_none_if_nan),
        }
    ).reset_index(drop=True)

    # Patient row = first (youngest, then lowest stay id) stay.
    first = df.sort_values(["age_i", "patientunitstayid"]).drop_duplicates("uniquepid")
    patients = pd.DataFrame(
        {
            "patient_id": "eicu:" + first["uniquepid"].astype(str),
            "source": SRC,
            "hospital_id": first["hospitalid"].astype(int).astype(str),
            "sex": first["sex"],
            "age": first["age_i"].astype(int),
        }
    ).sort_values("patient_id").reset_index(drop=True)
    multi = df.groupby("uniquepid")["hospitalid"].nunique()
    report.set(SRC, "patients", "patients_in_multiple_hospitals", int((multi > 1).sum()))
    report.set(SRC, "patients", "stays_out", len(stays))
    report.set(SRC, "patients", "patients_out", len(patients))
    return patients, stays


def normalise_labs(raw: pd.DataFrame, lab_names: dict[str, str], delay_min: float,
                   report: CleaningReport) -> pd.DataFrame:
    name_to_analyte = {v: k for k, v in lab_names.items()}
    df = raw[raw["labname"].isin(name_to_analyte)]
    report.set(SRC, "labs", "rows_other_labnames_ignored", int(len(raw) - len(df)))
    use_text = df["labresult"].isna()
    report.set(SRC, "labs", "value_from_text", int(use_text.sum()))
    staged = pd.DataFrame(
        {
            "stay_id": df["patientunitstayid"].map(_sid),
            "analyte": df["labname"].map(name_to_analyte),
            "t_collected": df["labresultoffset"].astype(float),
            "t_available": df["labresultoffset"].astype(float) + float(delay_min),
            "raw_value": df["labresult"].astype(object).where(~use_text, df["labresulttext"]),
            "unit": df["labmeasurenamesystem"],
        }
    )
    return clean_labs(staged, report, SRC)


HICL_AGREEMENT = 0.9

# eICU `dosage` is sometimes "<number> <unit code>". Codes inferred from the drugs that carry them:
# 3 = mg (warfarin 5, aspirin 81), 7 = mEq (KCl 20), 4 = g (Mg sulfate 2), 1 = mL (3 mL nebs),
# 5 = units (heparin 5,000, insulin), 8 = mcg (levothyroxine 50, fentanyl). Unknown codes are dropped.
DOSAGE_UNIT_CODES = {"1": "mL", "3": "mg", "4": "g", "5": "units", "7": "mEq", "8": "mcg"}
_DOSAGE_CODED = re.compile(r"^([\d,]*\.?\d+)\s+(\d+)$")


def normalise_dosage(raw: object) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip()
    if not s:
        return None
    m = _DOSAGE_CODED.match(s)
    if not m:
        return s
    unit = DOSAGE_UNIT_CODES.get(m.group(2))
    return f"{m.group(1)} {unit}" if unit else m.group(1)


def hicl_backfill_map(raw: pd.DataFrame) -> tuple[dict[float, str], set[float]]:
    """{hicl: most common name} for codes where >= 90% of named rows share that name's class set.

    Returns (map, ambiguous codes). Ties on the most common name break alphabetically.
    """
    named = raw[raw["drugname"].notna() & raw["drughiclseqno"].notna()]
    out: dict[float, str] = {}
    ambiguous: set[float] = set()
    for code, names in named.groupby("drughiclseqno")["drugname"]:
        counts = sorted(names.value_counts().items(), key=lambda kv: (-kv[1], kv[0]))
        best = counts[0][0]
        target = tuple(classify(best))
        agree = sum(n for name, n in counts if tuple(classify(name)) == target)
        if agree / len(names) >= HICL_AGREEMENT:
            out[code] = best
        else:
            ambiguous.add(code)
    return out, ambiguous


def normalise_meds(raw: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    report.set(SRC, "meds", "rows_in", len(raw))
    df = raw.copy()
    cancelled = df["drugordercancelled"].astype(str).str.strip().str.lower() == "yes"
    report.add(SRC, "meds", "cancelled_dropped", int(cancelled.sum()))
    df = df[~cancelled].copy()

    # Backfill empty names from drughiclseqno (ingredient code) using the most common name for that code,
    # but only for codes whose named rows agree on drug classes (some codes are grab-bags).
    hicl_name, ambiguous = hicl_backfill_map(raw)
    empty = df["drugname"].isna() | (df["drugname"].astype(str).str.strip() == "")
    codes = df.loc[empty, "drughiclseqno"]
    recovered = codes.map(hicl_name)
    report.add(SRC, "meds", "hicl_ambiguous_dropped", int(codes.isin(ambiguous).sum()))
    df["name_source"] = "raw"
    df.loc[recovered.dropna().index, "drugname"] = recovered.dropna()
    df.loc[recovered.dropna().index, "name_source"] = "hicl"
    report.add(SRC, "meds", "hicl_backfilled", int(recovered.notna().sum()))
    still_empty = df["drugname"].isna()
    report.add(SRC, "meds", "empty_name_dropped", int(still_empty.sum()))
    df = df[~still_empty]

    start = df["drugstartoffset"].astype(float)
    stop = df["drugstopoffset"].astype(float)
    # drugstopoffset == 0 is eICU's missing value (2,003 rows sit exactly at 0 vs 86 at -1). With a start after
    # admission it cannot be a real stop: treat the stop as unknown (order stays open, like a null stop).
    sentinel = (stop == 0) & (start > 0)
    report.add(SRC, "meds", "stop_zero_sentinel_open", int(sentinel.sum()))
    stop = stop.where(~sentinel, float("nan"))
    bad_stop = stop.notna() & (stop < start)
    report.add(SRC, "meds", "stop_before_start", int(bad_stop.sum()))
    stop = stop.where(~bad_stop, start)  # order stopped before it started: visible, never active

    out = pd.DataFrame(
        {
            "stay_id": df["patientunitstayid"].map(_sid),
            "drug_raw": df["drugname"].astype(str).str.strip(),
            "t_start": start,
            "t_stop": [None if pd.isna(x) else float(x) for x in stop],
            "route": df["routeadmin"].map(normalise_route),
            "dose": df["dosage"].map(normalise_dosage),
            "kind": "order",
            "name_source": df["name_source"],
        }
    )
    out["drug_class"] = out["drug_raw"].map(classify)
    out = out[MED_COLUMNS]
    before = len(out)
    out = out.loc[~out.drop(columns="drug_class").astype(str).duplicated()]
    report.add(SRC, "meds", "duplicates_removed", before - len(out))
    report.set(SRC, "meds", "rows_out", len(out))
    return out.reset_index(drop=True)


_UNIT_IN_NAME = re.compile(r"\(([^()]*)\)\s*$")


def _rate_unit(name: str) -> str:
    m = _UNIT_IN_NAME.search(name)
    return m.group(1).strip() if m else ""


def normalise_infusions(raw: pd.DataFrame, max_gap_min: float, stay_end: dict[str, float],
                        report: CleaningReport) -> pd.DataFrame:
    """Charted rate rows -> one MedOrder per constant-rate running segment (kind='infusion')."""
    report.set(SRC, "infusions", "rows_in", len(raw))
    df = raw[["patientunitstayid", "infusionoffset", "drugname", "drugrate"]].copy()
    df["classes"] = df["drugname"].map(lambda n: classify(n) if isinstance(n, str) else [])
    unclassified = df["classes"].map(len) == 0
    report.add(SRC, "infusions", "rows_unclassified", int(unclassified.sum()))
    df = df[~unclassified].copy()
    df["rate"] = df["drugrate"].map(parse_rate)
    invalid = df["rate"].isna()
    report.add(SRC, "infusions", "rows_invalid_rate", int(invalid.sum()))
    df = df[~invalid]

    records = []
    for (stay, name), g in df.groupby(["patientunitstayid", "drugname"], sort=True):
        sid = _sid(stay)
        rows = list(zip(g["infusionoffset"].astype(float), g["rate"].astype(float)))
        unit = _rate_unit(name)
        classes = classify(name)
        for a, b, rate in rate_segments(rows, max_gap_min, stay_end.get(sid)):
            dose = None if rate == UNKNOWN_RATE else f"{rate:g} {unit}".strip()
            records.append({"stay_id": sid, "drug_raw": name, "drug_class": classes, "t_start": a, "t_stop": b,
                            "route": "IV", "dose": dose, "kind": "infusion", "name_source": "raw"})
    out = pd.DataFrame(records, columns=MED_COLUMNS)
    report.set(SRC, "infusions", "segments_out", len(out))
    return out


def normalise_diagnoses(raw: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    report.set(SRC, "diagnoses", "rows_in", len(raw))
    out = pd.DataFrame(
        {
            "stay_id": raw["patientunitstayid"].map(_sid),
            "text": raw["diagnosisstring"].astype(str).str.strip(),
            "t_known": raw["diagnosisoffset"].astype(float),
        }
    )
    out = out[raw["diagnosisstring"].notna()]
    before = len(out)
    out = out.drop_duplicates()
    report.add(SRC, "diagnoses", "duplicates_removed", before - len(out))
    report.set(SRC, "diagnoses", "rows_out", len(out))
    return out[DX_COLUMNS].reset_index(drop=True)


__all__ += ["LAB_COLUMNS", "MED_COLUMNS", "DX_COLUMNS"]
