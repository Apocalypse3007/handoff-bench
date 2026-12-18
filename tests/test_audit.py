import gzip
import hashlib
from pathlib import Path

import pytest

from handoffbench.data import audit


def _gz(path: Path, text: str) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = gzip.compress(text.encode(), mtime=0)
    path.write_bytes(data)
    return data


def _setup(tmp_path: Path, files: dict[str, str], extra_sums: dict[str, bytes] | None = None) -> dict:
    d = tmp_path / "eicu_demo"
    sums = []
    for rel, text in files.items():
        data = _gz(d / rel, text)
        sums.append(f"{hashlib.sha256(data).hexdigest()} {rel}")
    for rel, data in (extra_sums or {}).items():
        sums.append(f"{hashlib.sha256(data).hexdigest()} {rel}")
    (d / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    return {"eicu_demo": {"official": "https://physionet.org/x/", "files": list(files)}}


HOSP = "hospitalid,numbedscategory\n1,<100\n2,<100\n"


def test_clean_dataset_passes(tmp_path: Path) -> None:
    spec = _setup(tmp_path, {"hospital.csv.gz": HOSP})
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert a.fails == []
    assert (tmp_path / "audit_report.json").exists()


def test_missing_required_file(tmp_path: Path) -> None:
    spec = _setup(tmp_path, {"hospital.csv.gz": HOSP})
    spec["eicu_demo"]["files"].append("lab.csv.gz")
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert any("lab.csv.gz: required file missing" in f for f in a.fails)


def test_checksum_mismatch(tmp_path: Path) -> None:
    spec = _setup(tmp_path, {"hospital.csv.gz": HOSP})
    _gz(tmp_path / "eicu_demo" / "hospital.csv.gz", HOSP + "3,<100\n")
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert any("checksum mismatch" in f for f in a.fails)


def test_leftover_part_file(tmp_path: Path) -> None:
    spec = _setup(tmp_path, {"hospital.csv.gz": HOSP})
    (tmp_path / "eicu_demo" / "lab.csv.gz.part").write_bytes(b"x")
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert any("leftover partial" in f for f in a.fails)


def test_stray_file_is_warning(tmp_path: Path) -> None:
    spec = _setup(tmp_path, {"hospital.csv.gz": HOSP})
    (tmp_path / "eicu_demo" / "robots.txt").write_text("x")
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert a.fails == [] and any("stray file" in w for w in a.warns)


def test_duplicate_primary_key(tmp_path: Path) -> None:
    spec = _setup(tmp_path, {"hospital.csv.gz": "hospitalid,numbedscategory\n1,a\n1,b\n"})
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert any("duplicate primary key" in f for f in a.fails)


def test_missing_required_column(tmp_path: Path) -> None:
    spec = _setup(tmp_path, {"diagnosis.csv.gz": "patientunitstayid,diagnosisstring\n1,x\n"})
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert any("missing columns ['diagnosisoffset']" in f for f in a.fails)


def test_truncated_gzip_is_fail(tmp_path: Path) -> None:
    d = tmp_path / "eicu_demo"
    data = gzip.compress(HOSP.encode() * 1000, mtime=0)[:-20]  # truncated stream
    d.mkdir(parents=True)
    (d / "hospital.csv.gz").write_bytes(data)
    (d / "SHA256SUMS.txt").write_text(f"{hashlib.sha256(data).hexdigest()} hospital.csv.gz\n")
    spec = {"eicu_demo": {"official": "https://physionet.org/x/", "files": ["hospital.csv.gz"]}}
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert any("unreadable" in f for f in a.fails)


def test_missing_sums_file(tmp_path: Path) -> None:
    (tmp_path / "eicu_demo").mkdir()
    a = audit.run_audit(tmp_path, {"eicu_demo": {"official": "https://physionet.org/x/", "files": []}},
                        refetch_sums=False)
    assert any("SHA256SUMS.txt missing" in f for f in a.fails)


def test_eicu_unknown_stay_in_child_table(tmp_path: Path) -> None:
    pat = ("patientunitstayid,uniquepid,hospitalid,gender,age,unitdischargeoffset,hospitaldischargestatus,"
           "hospitaldischargeoffset,apacheadmissiondx,unittype\n1,p,1,Male,50,100,Alive,200,x,MICU\n")
    dx = "patientunitstayid,diagnosisoffset,diagnosisstring\n1,5,a\n99,5,b\n"
    spec = _setup(tmp_path, {"patient.csv.gz": pat, "diagnosis.csv.gz": dx, "hospital.csv.gz": HOSP})
    a = audit.run_audit(tmp_path, spec, refetch_sums=False)
    assert any("diagnosis.csv.gz: 1 rows with unknown patientunitstayid" in f for f in a.fails)
    assert any("unit stays, expected 2520" in f for f in a.fails)


@pytest.mark.data
def test_real_raw_data_audit_clean() -> None:
    from handoffbench.config import data_config, resolve

    cfg = data_config()
    raw = resolve(cfg["raw_dir"])
    if not (raw / "eicu_demo" / "SHA256SUMS.txt").exists():
        pytest.skip("raw data not downloaded")
    a = audit.run_audit(raw, cfg["datasets"], refetch_sums=False)
    assert a.fails == []
