"""Repository paths and YAML config loading."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


@lru_cache(maxsize=1)
def repo_root() -> Path:
    """Repo root: $HB_ROOT if set, else the nearest ancestor of this file holding pyproject.toml."""
    env = os.environ.get("HB_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def load_yaml(rel_path: str | Path) -> dict[str, Any]:
    path = Path(rel_path)
    if not path.is_absolute():
        path = repo_root() / path
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    return data


def data_config() -> dict[str, Any]:
    return load_yaml("configs/data.yaml")


def resolve(rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else repo_root() / p
