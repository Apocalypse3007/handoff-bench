import hashlib
from pathlib import Path

import pytest

from handoffbench.data import download as dl

SUMS = """\
bcdfcd4f31c790e30fb645dc36414907172405897adff329ad379eed85d12017 LICENSE.txt
910b9f160ffdf1e08ea673585393f347c773ccc87d66875c627584a903ae8493 hosp/admissions.csv.gz

e05e81aa52a3022e522b6832a898101a69b84e64c17bb344d819e458d5bc21b3  icu/icustays.csv.gz
"""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class TestParseSums:
    def test_parses_single_and_double_space(self) -> None:
        sums = dl.parse_sha256sums(SUMS)
        assert sums["hosp/admissions.csv.gz"].startswith("910b9f")
        assert sums["icu/icustays.csv.gz"].startswith("e05e81")
        assert len(sums) == 3

    def test_ignores_blank_lines(self) -> None:
        assert dl.parse_sha256sums("\n\n") == {}

    def test_binary_mode_star_prefix(self) -> None:
        h = "a" * 64
        assert dl.parse_sha256sums(f"{h} *x.csv.gz") == {"x.csv.gz": h}

    def test_lowercases_hash(self) -> None:
        h = "A" * 64
        assert dl.parse_sha256sums(f"{h} f")["f"] == "a" * 64

    @pytest.mark.parametrize("bad", ["nothash file", "abc", "z" * 64 + " f"])
    def test_rejects_malformed(self, bad: str) -> None:
        with pytest.raises(ValueError):
            dl.parse_sha256sums(bad)


class TestFileSha:
    def test_matches_hashlib(self, tmp_path: Path) -> None:
        p = tmp_path / "a.bin"
        data = b"x" * (3 * 1024 * 1024 + 7)  # spans several read chunks
        p.write_bytes(data)
        assert dl.file_sha256(p) == _sha(data)

    def test_is_verified(self, tmp_path: Path) -> None:
        p = tmp_path / "a"
        p.write_bytes(b"hello")
        assert dl.is_verified(p, _sha(b"hello"))
        assert not dl.is_verified(p, _sha(b"other"))
        assert not dl.is_verified(tmp_path / "missing", _sha(b"hello"))


class TestCandidateUrls:
    def test_mirrors_first_then_official(self) -> None:
        urls = dl.candidate_urls("https://o/x/", ["https://m1/", "https://m2"], "hosp/a.csv.gz")
        assert urls == ["https://m1/hosp/a.csv.gz", "https://m2/hosp/a.csv.gz", "https://o/x/hosp/a.csv.gz"]

    def test_no_mirrors(self) -> None:
        assert dl.candidate_urls("https://o/", [], "a") == ["https://o/a"]


class TestManifest:
    def test_record_creates_and_merges(self, tmp_path: Path) -> None:
        m = tmp_path / "download_manifest.json"
        dl.record_manifest(m, "eicu_demo", "lab.csv.gz", sha256="a" * 64, source="https://x/lab.csv.gz", size=3)
        dl.record_manifest(m, "eicu_demo", "patient.csv.gz", sha256="b" * 64, source="cached", size=4)
        dl.record_manifest(m, "mimic_demo", "hosp/a.csv.gz", sha256="c" * 64, source="https://y", size=5)
        data = dl.read_manifest(m)
        assert set(data["datasets"]) == {"eicu_demo", "mimic_demo"}
        assert data["datasets"]["eicu_demo"]["lab.csv.gz"]["source"] == "https://x/lab.csv.gz"
        assert data["datasets"]["eicu_demo"]["patient.csv.gz"]["size"] == 4

    def test_cached_does_not_overwrite_real_source(self, tmp_path: Path) -> None:
        m = tmp_path / "m.json"
        dl.record_manifest(m, "d", "f", sha256="a" * 64, source="https://hf/f", size=1)
        dl.record_manifest(m, "d", "f", sha256="a" * 64, source="cached", size=1)
        assert dl.read_manifest(m)["datasets"]["d"]["f"]["source"] == "https://hf/f"

    def test_read_missing_manifest_is_empty(self, tmp_path: Path) -> None:
        assert dl.read_manifest(tmp_path / "nope.json") == {"datasets": {}}

    def test_record_sums_source(self, tmp_path: Path) -> None:
        m = tmp_path / "m.json"
        dl.record_sums_source(m, "d", "https://physionet.org/files/d/1/SHA256SUMS.txt")
        assert dl.read_manifest(m)["sha256sums"]["d"].startswith("https://physionet.org/")


class TestVerifyRequired:
    def _setup(self, tmp_path: Path, files: dict[str, bytes], on_disk: dict[str, bytes]) -> dict:
        ds = tmp_path / "ds"
        ds.mkdir()
        (ds / "SHA256SUMS.txt").write_text("".join(f"{_sha(b)} {name}\n" for name, b in files.items()))
        for name, b in on_disk.items():
            p = ds / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
        return {"ds": {"official": "https://physionet.org/x/", "files": list(files)}}

    def test_all_good(self, tmp_path: Path) -> None:
        spec = self._setup(tmp_path, {"a.csv.gz": b"1", "sub/b.csv.gz": b"2"}, {"a.csv.gz": b"1", "sub/b.csv.gz": b"2"})
        assert dl.verify_required(tmp_path, spec) == []

    def test_missing_file(self, tmp_path: Path) -> None:
        spec = self._setup(tmp_path, {"a.csv.gz": b"1", "b.csv.gz": b"2"}, {"a.csv.gz": b"1"})
        problems = dl.verify_required(tmp_path, spec)
        assert len(problems) == 1 and "b.csv.gz" in problems[0] and "missing" in problems[0]

    def test_corrupt_file(self, tmp_path: Path) -> None:
        spec = self._setup(tmp_path, {"a.csv.gz": b"1"}, {"a.csv.gz": b"tampered"})
        problems = dl.verify_required(tmp_path, spec)
        assert len(problems) == 1 and "checksum" in problems[0]

    def test_missing_sums_file(self, tmp_path: Path) -> None:
        (tmp_path / "ds").mkdir()
        spec = {"ds": {"official": "u", "files": ["a"]}}
        problems = dl.verify_required(tmp_path, spec)
        assert len(problems) == 1 and "SHA256SUMS" in problems[0]

    def test_file_not_in_sums(self, tmp_path: Path) -> None:
        spec = self._setup(tmp_path, {"a.csv.gz": b"1"}, {"a.csv.gz": b"1"})
        spec["ds"]["files"].append("extra.csv.gz")
        problems = dl.verify_required(tmp_path, spec)
        assert len(problems) == 1 and "extra.csv.gz" in problems[0]

    def test_only_filters_datasets(self, tmp_path: Path) -> None:
        spec = self._setup(tmp_path, {"a.csv.gz": b"1"}, {"a.csv.gz": b"1"})
        spec["other"] = {"official": "u", "files": ["zzz"]}
        assert dl.verify_required(tmp_path, spec, only=["ds"]) == []
        assert dl.verify_required(tmp_path, spec) != []

    def test_partial_file_is_not_verified(self, tmp_path: Path) -> None:
        spec = self._setup(tmp_path, {"a.csv.gz": b"12345"}, {"a.csv.gz": b"123"})
        assert dl.verify_required(tmp_path, spec)


class TestSumsUrl:
    def test_always_official(self) -> None:
        spec = {"official": "https://physionet.org/files/x/1/", "mirrors": ["https://hf/m/"]}
        assert dl.sums_url(spec) == "https://physionet.org/files/x/1/SHA256SUMS.txt"

    def test_rejects_non_physionet_official(self) -> None:
        with pytest.raises(ValueError):
            dl.sums_url({"official": "https://huggingface.co/x/"})


class TestFetchVerified:
    """fetch_verified must only ever leave a file on disk whose hash matches."""

    def test_skips_when_already_verified(self, tmp_path: Path) -> None:
        dest = tmp_path / "f"
        dest.write_bytes(b"good")
        calls: list[str] = []
        status = dl.fetch_verified(["u"], dest, _sha(b"good"), fetch=lambda u, p: calls.append(u))
        assert status == "cached" and calls == []

    def test_falls_back_on_bad_hash(self, tmp_path: Path) -> None:
        dest = tmp_path / "f"
        payload = {"bad": b"tampered", "good": b"real"}

        def fetch(url: str, part: Path) -> None:
            part.write_bytes(payload[url])

        status = dl.fetch_verified(["bad", "good"], dest, _sha(b"real"), fetch=fetch)
        assert status == "good"
        assert dest.read_bytes() == b"real"
        assert not list(tmp_path.glob("*.part"))

    def test_falls_back_on_exception(self, tmp_path: Path) -> None:
        dest = tmp_path / "f"

        def fetch(url: str, part: Path) -> None:
            if url == "down":
                raise OSError("connection reset")
            part.write_bytes(b"real")

        assert dl.fetch_verified(["down", "ok"], dest, _sha(b"real"), fetch=fetch) == "ok"

    def test_replaces_corrupt_existing_file(self, tmp_path: Path) -> None:
        dest = tmp_path / "f"
        dest.write_bytes(b"corrupt")
        dl.fetch_verified(["u"], dest, _sha(b"real"), fetch=lambda u, p: p.write_bytes(b"real"))
        assert dest.read_bytes() == b"real"

    def test_raises_when_all_sources_fail(self, tmp_path: Path) -> None:
        dest = tmp_path / "f"
        with pytest.raises(dl.DownloadError):
            dl.fetch_verified(["a", "b"], dest, _sha(b"real"), fetch=lambda u, p: p.write_bytes(b"nope"))
        assert not dest.exists()

    def test_bad_part_from_one_source_not_resumed_by_next(self, tmp_path: Path) -> None:
        """A rejected partial download must be deleted, not resumed by the next source."""
        dest = tmp_path / "f"
        seen_sizes: list[int] = []

        def fetch(url: str, part: Path) -> None:
            seen_sizes.append(part.stat().st_size if part.exists() else 0)
            part.write_bytes(b"junk" if url == "a" else b"real")

        dl.fetch_verified(["a", "b"], dest, _sha(b"real"), fetch=fetch)
        assert seen_sizes == [0, 0]
