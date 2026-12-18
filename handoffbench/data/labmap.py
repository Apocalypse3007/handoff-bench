"""Verify lab / inputevent identifiers against the real dictionaries. Fail loudly with candidates."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import pandas as pd


class LabMapError(RuntimeError):
    pass


def _norm(s: object) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def label_candidates(query: str, labels: Iterable[str]) -> list[str]:
    q = _norm(query)
    return sorted({str(lab) for lab in labels if q in _norm(lab)})


def verify_mimic_itemids(expected: dict[str, dict[str, Any]], dictionary: pd.DataFrame) -> dict[str, int]:
    """expected: {key: {itemid, label}}; dictionary: d_labitems / d_items with itemid + label.

    Every itemid must exist and carry the expected label (case/space-insensitive). All failures are
    reported together, each with candidate itemids found by searching the expected label's first word.
    """
    by_id = dict(zip(dictionary["itemid"].astype(int), dictionary["label"].astype(str)))
    problems: list[str] = []
    out: dict[str, int] = {}
    for key, spec in expected.items():
        itemid, label = int(spec["itemid"]), str(spec["label"])
        actual = by_id.get(itemid)
        if actual is not None and _norm(actual) == _norm(label):
            out[key] = itemid
            continue
        word = _norm(label).split(" ")[0].strip("(),")
        cands = [f"{i}={lab!r}" for i, lab in by_id.items() if word and word in _norm(lab)]
        got = "missing" if actual is None else f"label {actual!r}"
        problems.append(f"{key}: itemid {itemid} expected {label!r}, got {got}; candidates: {cands[:15]}")
    if problems:
        raise LabMapError("itemid verification failed:\n  " + "\n  ".join(problems))
    return out


def verify_eicu_labnames(expected: dict[str, str], labnames: pd.Series) -> dict[str, str]:
    """Each expected labname must exist verbatim among distinct labname values."""
    distinct = set(labnames.dropna().astype(str))
    problems = []
    for analyte, name in expected.items():
        if name not in distinct:
            cands = label_candidates(name.split(" ")[0], distinct) or label_candidates(analyte, distinct)
            problems.append(f"{analyte}: labname {name!r} not found; candidates: {cands[:15]}")
    if problems:
        raise LabMapError("eICU labname verification failed:\n  " + "\n  ".join(problems))
    return dict(expected)
