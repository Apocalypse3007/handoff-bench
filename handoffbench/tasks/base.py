"""Shared task vocabulary: answer sets and the evidence a fired rule carries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TaskName = Literal["med_safety", "mortality24"]

T1Answer = Literal["SAFE", "UNSAFE"]
T3Answer = Literal["HIGH_RISK", "LOW_RISK"]

ANSWERS: dict[str, tuple[str, ...]] = {
    "med_safety": ("SAFE", "UNSAFE"),
    "mortality24": ("HIGH_RISK", "LOW_RISK"),
}


@dataclass(frozen=True, slots=True)
class RuleHit:
    """One rule firing, with the value that made it fire.

    `field` names the chart item a note could get wrong (an analyte name, or `med:<class>`), which is
    what the episode's evidence spec and the discrepancy schema are built from.
    """

    rule_id: str
    reason: str
    field: str
    value: float | None = None
