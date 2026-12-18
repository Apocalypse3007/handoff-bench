"""`hb data build`: raw demo tables -> data/processed/{source}/*.parquet + reports."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, TypeAdapter

from handoffbench.config import resolve
from handoffbench.data import eicu, mimic
from handoffbench.data.clean import CleaningReport
from handoffbench.data.drugs import coverage_report
from handoffbench.data.labmap import verify_eicu_labnames, verify_mimic_itemids
from handoffbench.data.schema import Diagnosis, LabResult, MedOrder, Patient, Stay

log = logging.getLogger(__name__)

TABLE_MODELS: dict[str, type[BaseModel]] = {
    "patients": Patient, "stays": Stay, "labs": LabResult, "meds": MedOrder, "diagnoses": Diagnosis,
}


def validate_frame(df: pd.DataFrame, model: type[BaseModel]) -> None:
    """Validate every row against the pydantic model (raises on the first bad row)."""
    TypeAdapter(list[model]).validate_python(df.to_dict("records"))


def restrict_to_stays(tables: dict[str, pd.DataFrame], report: CleaningReport, source: str) -> None:
    keep = set(tables["stays"]["stay_id"])
    for name in ("labs", "meds", "diagnoses"):
        df = tables[name]
        mask = df["stay_id"].isin(keep)
        report.set(source, name, "rows_dropped_stay_excluded", int((~mask).sum()))
        tables[name] = df[mask].reset_index(drop=True)
    pids = set(tables["stays"]["patient_id"])
    tables["patients"] = tables["patients"][tables["patients"]["patient_id"].isin(pids)].reset_index(drop=True)


def _coerce_for_parquet(tables: dict[str, pd.DataFrame]) -> None:
    meds = tables["meds"]
    meds["t_stop"] = pd.to_numeric(meds["t_stop"], errors="raise").astype("float64")
    tables["diagnoses"]["t_known"] = pd.to_numeric(tables["diagnoses"]["t_known"]).astype("float64")
    tables["stays"]["died_in_hospital"] = tables["stays"]["died_in_hospital"].astype("boolean")


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)


def build_eicu(cfg: dict[str, Any], raw_dir: Path, proc: Path, report: CleaningReport) -> dict[str, Any]:
    raw = eicu.load_raw(raw_dir / "eicu_demo")
    lab_names = verify_eicu_labnames(cfg["eicu_lab_names"], raw["lab"]["labname"])
    (proc / "eicu_lab_map.json").write_text(json.dumps(lab_names, indent=2), encoding="utf-8")

    patients, stays = eicu.normalise_patients(raw["patient"], report)
    stay_end = dict(zip(stays["stay_id"], stays["t_end"]))
    labs = eicu.normalise_labs(raw["lab"], lab_names, cfg["eicu_lab_delay_min"], report)
    orders = eicu.normalise_meds(raw["medication"], report)
    infusions = eicu.normalise_infusions(raw["infusiondrug"], cfg["infusion_max_gap_min"], stay_end, report)
    meds = pd.concat([orders, infusions], ignore_index=True)
    dx = eicu.normalise_diagnoses(raw["diagnosis"], report)
    tables = {"patients": patients, "stays": stays, "labs": labs, "meds": meds, "diagnoses": dx}
    restrict_to_stays(tables, report, "eicu")
    coverage = {
        "medication_orders": coverage_report(raw["medication"]["drugname"].where(
            raw["medication"]["drugordercancelled"] != "Yes")),
        "after_hicl_backfill": coverage_report(orders["drug_raw"]),
        "infusiondrug_rows": coverage_report(raw["infusiondrug"]["drugname"]),
    }
    return {"tables": tables, "coverage": coverage}


def build_mimic(cfg: dict[str, Any], raw_dir: Path, proc: Path, report: CleaningReport) -> dict[str, Any]:
    raw = mimic.load_raw(raw_dir / "mimic_demo")
    itemids = verify_mimic_itemids(cfg["mimic_lab_itemids"], raw["d_labitems"])
    (proc / "lab_map.json").write_text(json.dumps(itemids, indent=2), encoding="utf-8")
    anchors_ok = verify_mimic_itemids(cfg["mimic_inputevent_items"], raw["d_items"])
    used = raw["d_items"][raw["d_items"]["itemid"].isin(raw["inputevents"]["itemid"].unique())]
    from handoffbench.data.drugs import classify

    ie_map = {str(i): {"label": lab, "classes": classify(lab)} for i, lab in zip(used["itemid"], used["label"])
              if classify(lab)}
    (proc / "mimic_inputevents_map.json").write_text(
        json.dumps({"verified_anchors": anchors_ok, "ingested_items": ie_map}, indent=2, sort_keys=True),
        encoding="utf-8")

    patients, stays = mimic.normalise_patients(raw["patients"], raw["admissions"], raw["icustays"], report)
    anchors = mimic.stay_anchors(raw["icustays"], raw["admissions"])
    anchors = anchors[anchors["stay_id"].map(lambda x: f"mimic:{int(x)}").isin(stays["stay_id"])]
    labs = mimic.normalise_labs(raw["labevents"], anchors, raw["admissions"], itemids,
                                cfg["mimic_null_storetime_delay_min"], cfg["mimic_unlinked_lab_lookback_h"], report)
    rx = mimic.normalise_prescriptions(raw["prescriptions"], anchors, report)
    ie = mimic.normalise_inputevents(raw["inputevents"], raw["d_items"], anchors, report)
    meds = pd.concat([rx, ie], ignore_index=True)
    dx = mimic.normalise_diagnoses(raw["diagnoses_icd"], raw["d_icd_diagnoses"], raw["admissions"], anchors, report)
    tables = {"patients": patients, "stays": stays, "labs": labs, "meds": meds, "diagnoses": dx}
    restrict_to_stays(tables, report, "mimic")
    coverage = {
        "prescriptions": coverage_report(raw["prescriptions"]["drug"]),
        "inputevents_rows": coverage_report(raw["inputevents"]["itemid"].map(
            dict(zip(raw["d_items"]["itemid"], raw["d_items"]["label"])))),
    }
    return {"tables": tables, "coverage": coverage}


def _merge_json(path: Path, updates: dict[str, Any]) -> None:
    """Update only the sources just built, so building one source keeps the other's report."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.update(updates)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def build(sources: list[str], cfg: dict[str, Any]) -> dict[str, dict[str, int]]:
    raw_dir, proc = resolve(cfg["raw_dir"]), resolve(cfg["processed_dir"])
    proc.mkdir(parents=True, exist_ok=True)
    report = CleaningReport()
    builders = {"eicu": build_eicu, "mimic": build_mimic}
    summary: dict[str, dict[str, int]] = {}
    coverage_all: dict[str, Any] = {}
    for src in sources:
        log.info("building %s", src)
        res = builders[src](cfg, raw_dir, proc, report)
        tables = res["tables"]
        for name, model in TABLE_MODELS.items():
            validate_frame(tables[name], model)
        _coerce_for_parquet(tables)
        write_tables(tables, proc / src)
        summary[src] = {name: len(df) for name, df in tables.items()}
        coverage_all[src] = res["coverage"]
        log.info("%s: %s", src, summary[src])
    rep = report.to_dict()
    for src in sources:
        rep.setdefault(src, {})["table_rows"] = summary[src]
    _merge_json(proc / "cleaning_report.json", {s: rep[s] for s in sources})
    _merge_json(proc / "drug_coverage.json", coverage_all)
    return summary
