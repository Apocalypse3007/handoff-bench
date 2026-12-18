import json
import math
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from handoffbench.data import build
from handoffbench.data.clean import CleaningReport
from handoffbench.data.schema import LabResult


# ---- unit ------------------------------------------------------------------------------------
def _tables() -> dict[str, pd.DataFrame]:
    return {
        "patients": pd.DataFrame({"patient_id": ["eicu:a", "eicu:b"]}),
        "stays": pd.DataFrame({"stay_id": ["eicu:1"], "patient_id": ["eicu:a"]}),
        "labs": pd.DataFrame({"stay_id": ["eicu:1", "eicu:2"]}),
        "meds": pd.DataFrame({"stay_id": ["eicu:2"]}),
        "diagnoses": pd.DataFrame({"stay_id": ["eicu:1"]}),
    }


def test_restrict_to_stays() -> None:
    t, r = _tables(), CleaningReport()
    build.restrict_to_stays(t, r, "eicu")
    assert list(t["labs"].stay_id) == ["eicu:1"]
    assert t["meds"].empty
    assert list(t["patients"].patient_id) == ["eicu:a"]
    assert r.counts["eicu"]["labs"]["rows_dropped_stay_excluded"] == 1
    assert r.counts["eicu"]["meds"]["rows_dropped_stay_excluded"] == 1


def test_validate_frame_raises_on_bad_row() -> None:
    df = pd.DataFrame([{"stay_id": "eicu:1", "analyte": "potassium", "t_available": 0.0, "t_collected": 10.0,
                        "value": 4.0, "unit": "mEq/L"}])
    with pytest.raises(ValidationError):
        build.validate_frame(df, LabResult)


def test_merge_json_keeps_other_sources(tmp_path: Path) -> None:
    p = tmp_path / "r.json"
    build._merge_json(p, {"mimic": {"x": 1}})
    build._merge_json(p, {"eicu": {"y": 2}})
    build._merge_json(p, {"eicu": {"y": 3}})
    assert json.loads(p.read_text()) == {"mimic": {"x": 1}, "eicu": {"y": 3}}


def test_cli_build_refuses_unverified_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from handoffbench import cli, config

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "data.yaml").write_text(
        "raw_dir: data/raw\nprocessed_dir: data/processed\ndatasets:\n"
        "  eicu_demo: {official: 'https://physionet.org/x/', files: [patient.csv.gz]}\n"
        "  mimic_demo: {official: 'https://physionet.org/y/', files: [a.csv.gz]}\n"
    )
    monkeypatch.setenv("HB_ROOT", str(tmp_path))
    config.repo_root.cache_clear()
    try:
        res = CliRunner().invoke(cli.app, ["data", "build", "--source", "eicu"])
    finally:
        config.repo_root.cache_clear()
    assert res.exit_code == 1
    assert "UNVERIFIED" in res.output and "Refusing to build" in res.output
    assert not (tmp_path / "data" / "processed").exists()


# ---- integration on the real processed data (skipped when not built) -------------------------
def _proc() -> Path:
    from handoffbench.config import data_config, resolve

    return resolve(data_config()["processed_dir"])


def _load(source: str, name: str) -> pd.DataFrame:
    p = _proc() / source / f"{name}.parquet"
    if not p.exists():
        pytest.skip(f"{p} not built (run `hb data build`)")
    return pd.read_parquet(p)


@pytest.mark.data
@pytest.mark.parametrize("source", ["eicu", "mimic"])
@pytest.mark.parametrize("name", list(build.TABLE_MODELS))
def test_processed_tables_roundtrip_validate(source: str, name: str) -> None:
    """Every Parquet row re-validates after the NaN/array round trip."""
    build.validate_frame(_load(source, name), build.TABLE_MODELS[name])


@pytest.mark.data
@pytest.mark.parametrize("source", ["eicu", "mimic"])
def test_processed_referential_integrity(source: str) -> None:
    patients, stays = _load(source, "patients"), _load(source, "stays")
    assert stays.stay_id.is_unique and patients.patient_id.is_unique
    assert set(stays.patient_id) == set(patients.patient_id)
    for name in ("labs", "meds", "diagnoses"):
        assert set(_load(source, name).stay_id) <= set(stays.stay_id), name
    assert all(s.startswith(f"{source}:") for s in stays.stay_id)


@pytest.mark.data
@pytest.mark.parametrize("source", ["eicu", "mimic"])
def test_processed_labs_sane(source: str) -> None:
    from handoffbench.data.clean import PLAUSIBLE_RANGES
    from handoffbench.data.units import CANONICAL_UNITS

    labs = _load(source, "labs")
    assert (labs.t_available >= labs.t_collected).all()
    assert not labs[["t_available", "t_collected", "value"]].isna().any().any()
    assert set(labs.analyte) == set(CANONICAL_UNITS)  # all ten analytes present in both sources
    for a, (lo, hi) in PLAUSIBLE_RANGES.items():
        v = labs.value[labs.analyte == a]
        assert v.between(lo, hi).all(), a
        assert (labs.unit[labs.analyte == a] == CANONICAL_UNITS[a]).all()
    # one value per stay/analyte/collection time (same-time conflicts are averaged)
    assert not labs.duplicated(["stay_id", "analyte", "t_collected"]).any()


@pytest.mark.data
@pytest.mark.parametrize("source", ["eicu", "mimic"])
def test_processed_meds_sane(source: str) -> None:
    meds = _load(source, "meds")
    assert not meds.t_start.isna().any()
    stop = meds.t_stop.dropna()
    assert (stop >= meds.t_start[stop.index]).all()
    assert {"order", "infusion"} <= set(meds.kind)
    classes = {c for cl in meds.drug_class for c in cl}
    assert {"anticoagulant", "vasopressor", "insulin", "potassium_supplement"} <= classes
    inf = meds[meds.kind == "infusion"]
    assert not inf.t_stop.isna().any()  # infusions always have an end


@pytest.mark.data
def test_mimic_counts_match_published() -> None:
    assert len(_load("mimic", "patients")) == 100
    assert len(_load("mimic", "stays")) == 140


@pytest.mark.data
def test_mimic_current_admission_diagnoses_never_visible() -> None:
    from handoffbench.data.schema import Diagnosis

    dx = _load("mimic", "diagnoses")
    hidden = dx.t_known.isna().sum()
    assert hidden > 0
    for r in dx[dx.t_known.isna()].head(50).to_dict("records"):
        assert not Diagnosis(**r).visible_at(math.inf)
    assert (dx.t_known.dropna() < 0).all()  # prior admissions all ended before ICU admit


@pytest.mark.data
def test_stays_have_no_outcome_leak_in_patients() -> None:
    for source in ("eicu", "mimic"):
        cols = set(_load(source, "patients").columns)
        assert cols == {"patient_id", "source", "hospital_id", "sex", "age"}
