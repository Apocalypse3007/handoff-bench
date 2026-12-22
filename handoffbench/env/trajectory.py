"""Trajectory logging (SPEC §9.7).

Everything a run produces is appended to `runs/{run_id}/trajectories.jsonl` and flushed after each
episode, so a killed run resumes from what is already on disk rather than starting again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

from pydantic import BaseModel, ConfigDict, Field


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str                      # system | assistant | user
    content: str
    parsed_action: dict[str, Any] | None = None
    tool_result: str | None = None
    latency_ms: float | None = None
    tokens: dict[str, int] | None = None


class Trajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    model: str
    provider: str
    prompt_version: str
    prompt_variant: str
    turns: list[Turn] = Field(default_factory=list)
    tool_calls: int = 0
    initial_submit: dict[str, Any] | None = None
    final_submit: dict[str, Any] | None = None
    recovered: bool | None = None
    format_failure: bool = False
    error: str | None = None
    reward: float | None = None
    reward_components: dict[str, float] | None = None

    def key(self) -> tuple[str, str, str]:
        """What makes a trajectory unique within a run: one per episode, model and prompt variant."""
        return (self.episode_id, self.model, self.prompt_variant)


def trajectory_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "trajectories.jsonl"


def _ends_with_newline(path: Path) -> bool:
    """False when a run was killed mid-write and left a torn last line."""
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) == b"\n"


def append_trajectory(trajectory: Trajectory, run_dir: str | Path) -> Path:
    """Append one finished trajectory and flush it to disk immediately.

    A killed run can leave a last line with no newline. Appending straight onto it would glue the next
    trajectory to that fragment and lose it too, so the newline is repaired first.
    """
    path = trajectory_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    repair = path.exists() and path.stat().st_size > 0 and not _ends_with_newline(path)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        if repair:
            fh.write("\n")
        fh.write(trajectory.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return path


def iter_trajectories(run_dir: str | Path) -> Iterator[Trajectory]:
    """Read back what a run has finished. A truncated last line is skipped, not fatal: a run killed
    mid-write should still resume."""
    path = trajectory_path(run_dir)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield Trajectory.model_validate_json(line)
        except Exception:
            continue


def finished_keys(run_dir: str | Path) -> set[tuple[str, str, str]]:
    """Keys already on disk, so a resumed run skips them (SPEC §12.2)."""
    return {t.key() for t in iter_trajectories(run_dir)}


def write_summary(run_dir: str | Path, summary: dict[str, Any]) -> Path:
    path = Path(run_dir) / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return path


def count_by(trajectories: Iterable[Trajectory], attr: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in trajectories:
        key = str(getattr(t, attr))
        out[key] = out.get(key, 0) + 1
    return out
