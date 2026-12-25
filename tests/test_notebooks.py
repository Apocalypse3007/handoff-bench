"""The launcher notebook is code we cannot unit-test by importing, so check its shape.

A broken notebook costs a wasted GPU session rather than a failed assertion, which is exactly the
kind of mistake worth catching here: valid JSON, Python that parses, and the handful of invariants
that make a run resumable instead of throwaway.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from handoffbench.config import repo_root

KAGGLE = repo_root() / "notebooks" / "kaggle" / "grpo.ipynb"
COLAB = repo_root() / "notebooks" / "colab" / "grpo.ipynb"
NOTEBOOKS = (KAGGLE, COLAB)

REPO_URL = "https://github.com/Apocalypse3007/handoff-bench.git"
EPISODE_SETS = ("train_single", "probe_single", "test_single")


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _cells(path: Path, kind: str) -> list[str]:
    return ["".join(c["source"]) for c in _load(path)["cells"] if c["cell_type"] == kind]


def _code(path: Path) -> str:
    return "\n".join(_cells(path, "code"))


def _text(path: Path) -> str:
    return "\n".join(_cells(path, "code") + _cells(path, "markdown"))


def test_these_are_the_only_launchers() -> None:
    """Two runners, no more: Kaggle for its published quota, Colab when a phone number is a problem.

    Both read the same config and the same package, so neither can drift from the experiment; a
    third notebook appearing here almost certainly would.
    """
    found = sorted(p.relative_to(repo_root()).as_posix()
                   for p in (repo_root() / "notebooks").rglob("*.ipynb"))
    assert found == ["notebooks/colab/grpo.ipynb", "notebooks/kaggle/grpo.ipynb"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.parent.name)
class TestNotebookShape:
    def test_the_file_exists(self, path: Path) -> None:
        assert path.is_file(), f"{path} is missing"

    def test_it_is_valid_json_in_nbformat_4(self, path: Path) -> None:
        nb = _load(path)
        assert nb["nbformat"] == 4
        assert isinstance(nb["cells"], list) and nb["cells"]

    def test_every_cell_has_a_known_type_and_list_source(self, path: Path) -> None:
        for i, cell in enumerate(_load(path)["cells"]):
            assert cell["cell_type"] in {"code", "markdown"}, f"cell {i}: {cell['cell_type']}"
            assert isinstance(cell["source"], list), f"cell {i}: source must be a list of lines"

    def test_every_code_cell_parses_as_python(self, path: Path) -> None:
        for i, source in enumerate(_cells(path, "code")):
            try:
                ast.parse(source)
            except SyntaxError as exc:  # pragma: no cover - only on a broken notebook
                pytest.fail(f"{path.parent.name} code cell {i} does not parse: {exc}")

    def test_no_outputs_are_committed(self, path: Path) -> None:
        for i, cell in enumerate(_load(path)["cells"]):
            if cell["cell_type"] == "code":
                assert not cell.get("outputs"), f"cell {i} carries committed output"

    def test_it_clones_the_real_repo(self, path: Path) -> None:
        assert REPO_URL in _code(path)

    def test_it_installs_the_rl_extra_editable(self, path: Path) -> None:
        code = _code(path)
        assert "[rl]" in code
        assert "-e" in code

    def test_it_loads_all_three_episode_sets(self, path: Path) -> None:
        text = _text(path)
        for name in EPISODE_SETS:
            assert name in text, f"{name} is never referenced"

    def test_it_trains_and_evaluates_both_sides(self, path: Path) -> None:
        code = _code(path)
        assert "eval_base.json" in code, "no baseline evaluation"
        assert "eval_grpo.json" in code, "no post-training evaluation"
        assert "train(" in code, "no training call"

    def test_it_pins_one_gpu_before_importing_torch(self, path: Path) -> None:
        """Trainer wraps the model in DataParallel when it sees two devices; CUDA reads this once."""
        setup = next(s for s in _cells(path, "code") if "CUDA_VISIBLE_DEVICES" in s)
        assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in setup
        first = _cells(path, "code")[0]
        assert "CUDA_VISIBLE_DEVICES" in first, "must be set in the first code cell"
        assert "import torch" not in first, "torch must not be imported before it is set"

    def test_it_sets_the_allocator_before_importing_torch(self, path: Path) -> None:
        """Both launchers, not just one. This was in the Colab cell and not the Kaggle one, and the
        Kaggle run died on a 3.48 GiB contiguous request with 6.75 GiB reserved but unallocated --
        the fragmentation this flag exists to prevent. Like CUDA_VISIBLE_DEVICES it is read once,
        when the CUDA context is created, so setting it after torch is imported does nothing."""
        first = _cells(path, "code")[0]
        assert 'os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"' in first, (
            "the allocator flag must be set in the first code cell"
        )
        assert "import torch" not in first, "torch must not be imported before it is set"

    def test_it_reports_collapse_warnings(self, path: Path) -> None:
        assert 'summary["warnings"]' in _code(path)

    def test_it_credits_the_source_databases(self, path: Path) -> None:
        text = _text(path)
        assert "MIMIC-IV" in text and "eICU" in text
        assert "Open Database License" in text


class TestKaggleNotebook:
    def test_it_finds_the_dataset_by_contents_not_by_mount_name(self) -> None:
        """A forgotten attachment should name itself, not surface as a bare FileNotFoundError."""
        code = _code(KAGGLE)
        assert "/kaggle/input" in code
        assert "os.walk(INPUT)" in code
        assert "/kaggle/input/handoffbench-episodes" not in code, "mount path must not be hardcoded"
        assert "not attached to this notebook" in code

    def test_it_refuses_an_old_dataset_version(self) -> None:
        """Datasets are versioned and a notebook can pin an old one; the prompt is baked into them."""
        code = _code(KAGGLE)
        assert "old answer-first schema" in code

    def test_it_writes_into_the_working_directory(self) -> None:
        assert "/kaggle/working" in _code(KAGGLE)

    def test_it_tells_the_reader_to_commit_rather_than_run_interactively(self) -> None:
        assert "Save & Run All" in _text(KAGGLE)

    def test_the_metadata_asks_for_a_gpu_and_internet(self) -> None:
        meta = json.loads((KAGGLE.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["enable_gpu"] is True
        assert meta["enable_internet"] is True
        assert meta["dataset_sources"], "the episode dataset must be attached"


class TestColabNotebook:
    def test_it_mounts_drive(self) -> None:
        code = _code(COLAB)
        assert "from google.colab import drive" in code
        assert "drive.mount" in code

    def test_checkpoints_go_to_drive_so_a_disconnect_is_survivable(self) -> None:
        code = _code(COLAB)
        assert 'DRIVE = "/content/drive/MyDrive/handoffbench"' in code
        assert 'OUT = f"{DRIVE}/grpo"' in code, "OUT must live on Drive, not /content"

    def test_it_reads_the_episodes_from_drive(self) -> None:
        assert 'DATA = f"{DRIVE}/episodes"' in _code(COLAB)

    def test_it_fails_loudly_when_the_episodes_are_not_uploaded(self) -> None:
        code = _code(COLAB)
        assert "missing episode files" in code
        assert "raise SystemExit" in code

    def test_it_fails_loudly_when_no_gpu_is_attached(self) -> None:
        code = _code(COLAB)
        assert "torch.cuda.is_available()" in code
        assert "Change runtime type" in code

    def test_it_warns_about_the_idle_timeout(self) -> None:
        text = _text(COLAB)
        assert "idle" in text.lower()
        assert "90" in text, "the ~90 minute idle timeout should be stated"

    def test_it_says_training_resumes_from_the_latest_checkpoint(self) -> None:
        assert "resume" in _text(COLAB).lower()

    def test_it_refreshes_an_existing_clone(self) -> None:
        """/content survives a kernel restart, so a stale clone would ignore a pushed fix."""
        code = _code(COLAB)
        assert '"fetch"' in code and '"reset"' in code
        assert "origin/main" in code

    def test_it_reuses_a_saved_baseline_instead_of_recomputing_it(self) -> None:
        """The untrained model cannot change; re-measuring it costs 20 minutes of a ~4 h session."""
        code = _code(COLAB)
        assert "BASE_JSON" in code
        assert "os.path.isfile(BASE_JSON)" in code

    def test_it_sets_the_allocator_to_expandable_segments(self) -> None:
        code = _code(COLAB)
        assert "PYTORCH_CUDA_ALLOC_CONF" in code
        assert "expandable_segments:True" in code
        drive_cell = next(s for s in _cells(COLAB, "code") if "PYTORCH_CUDA_ALLOC_CONF" in s)
        assert drive_cell.index("PYTORCH_CUDA_ALLOC_CONF") < drive_cell.index("google.colab"), \
            "the allocator setting must precede any import that may initialise CUDA"

    def test_the_metadata_requests_a_gpu_runtime(self) -> None:
        meta = _load(COLAB)["metadata"]
        assert meta["accelerator"] == "GPU"
        assert meta["colab"]["gpuType"] == "T4"

    def test_it_does_not_pin_torch_over_colabs_cuda_build(self) -> None:
        # Colab ships a CUDA torch; the rl extra must not replace it with a CPU wheel.
        assert "torch==" not in _code(COLAB)
        pyproject = (repo_root() / "pyproject.toml").read_text(encoding="utf-8")
        rl = pyproject.split("rl = [", 1)[1].split("]", 1)[0]
        assert "torch" not in rl, "the rl extra must leave torch to the host platform"
