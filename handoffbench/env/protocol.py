"""The text action protocol (SPEC §9.3), which has to work with every model we can run for free.

Models write prose around their blocks, wrap JSON in code fences, drop closing braces when the token
limit bites, and use single quotes. All of that is tolerated: the benchmark measures whether a model
checks the chart, not whether it can emit perfect JSON.

What is never tolerated is guessing. If no block is present, or the block cannot be repaired into an
object, that is a FORMAT ERROR; an answer is never inferred from prose.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from json_repair import repair_json

from handoffbench.data.units import CANONICAL_UNITS
from handoffbench.data.schema import DRUG_CLASSES
from handoffbench.tasks.base import ANSWERS

FORMAT_ERROR_PREFIX = "FORMAT ERROR:"
MAX_RATIONALE_WORDS = 120
MAX_TOOL_CALLS = 8
MAX_FORMAT_RETRIES = 2
SUBMIT_NOW = "You must submit now."

#: Fields a model may name in a discrepancy (SPEC §9.4); listed in the system prompt.
ALLOWED_FIELDS: frozenset[str] = frozenset(
    {*CANONICAL_UNITS, *(f"med:{c}" for c in DRUG_CLASSES), "problem", "assessment"}
)

_BLOCK = re.compile(r"<(tool|submit)>(.*?)(?:</\1>|$)", re.IGNORECASE | re.DOTALL)
_FENCE = re.compile(r"^\s*`{1,3}[a-zA-Z]*\s*|\s*`{1,3}\s*$")


class ProtocolError(Exception):
    """The model's output could not be read as an action."""


@dataclass(frozen=True, slots=True)
class ParsedAction:
    kind: Literal["tool", "submit"]
    raw: str
    name: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)


def format_error_message(detail: str) -> str:
    """What the environment says back when it could not read an action."""
    return (f"{FORMAT_ERROR_PREFIX} {detail} Reply with exactly one block, for example "
            '<tool>{"name": "get_lab_panel", "args": {}}</tool> or '
            '<submit>{"answer": "...", "rationale": "..."}</submit>.')


def _strip_fences(text: str) -> str:
    out = text.strip()
    for _ in range(2):  # an opening and a closing fence
        out = _FENCE.sub("", out).strip()
    return out


def _load_object(body: str) -> dict[str, Any]:
    """Parse a block body into a dict, repairing what can be repaired."""
    text = _strip_fences(body)
    if not text:
        raise ProtocolError("the block was empty.")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            data = json.loads(repair_json(text))
        except Exception:  # pragma: no cover - repair_json is very forgiving
            raise ProtocolError("the JSON in the block could not be read.") from None
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict) or not data:
        raise ProtocolError("the block did not contain a JSON object.")
    return data


def parse_action(text: str) -> ParsedAction:
    """Read the **last** tool or submit block in the model's output."""
    if not text or not text.strip():
        raise ProtocolError("no output was produced.")
    matches = list(_BLOCK.finditer(text))
    if not matches:
        raise ProtocolError("no <tool> or <submit> block was found.")
    match = matches[-1]
    kind = match.group(1).lower()
    data = _load_object(match.group(2))
    if kind == "submit":
        return ParsedAction("submit", raw=match.group(0), payload=data)
    name = data.get("name") or data.get("tool")
    if not isinstance(name, str) or not name.strip():
        raise ProtocolError("the tool block has no 'name'.")
    args = data.get("args", data.get("arguments", {}))
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ProtocolError("'args' must be a JSON object.")
    return ParsedAction("tool", raw=match.group(0), name=name.strip(), args=args)


@dataclass(frozen=True, slots=True)
class Submit:
    """A validated submission (SPEC §9.4)."""

    answer: str
    probability: float | None = None
    note_discrepancies: list[dict[str, str]] = field(default_factory=list)
    rationale: str = ""
    rationale_truncated: bool = False
    dropped_discrepancies: int = 0
    answer_was_derived: bool = False
    answer_disagrees_with_probability: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "probability": self.probability,
            "note_discrepancies": self.note_discrepancies,
            "rationale": self.rationale,
            "rationale_truncated": self.rationale_truncated,
            "dropped_discrepancies": self.dropped_discrepancies,
            "answer_was_derived": self.answer_was_derived,
            "answer_disagrees_with_probability": self.answer_disagrees_with_probability,
        }


def _probability(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        # OverflowError, not ValueError, is what `float()` raises for an int too large to convert.
        # JSON puts no bound on an integer literal, so `"probability": 1` followed by 400 zeros
        # parses to a Python int and used to crash the run. Written as `1e400` it parses to a
        # float infinity instead, which is caught by the range check below.
        raise ProtocolError("'probability' must be a number between 0 and 1.") from None
    if not 0.0 <= value <= 1.0:
        raise ProtocolError("'probability' must be between 0 and 1 (not a percentage).")
    return value


def _discrepancies(raw: object) -> tuple[list[dict[str, str]], int]:
    """Keep the well-formed discrepancies, count the rest. A malformed one is not a format failure:
    the answer still stands, and the dropped count is reported in the trajectory."""
    if raw is None:
        return [], 0
    rows = [raw] if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        return [], 1
    kept: list[dict[str, str]] = []
    dropped = 0
    for row in rows:
        # `field` must be a string before it is looked up: ALLOWED_FIELDS is a frozenset, so testing
        # membership of a list or a dict raises `TypeError: unhashable type` instead of returning
        # False. A model really does write {"field": ["potassium", "bun"]}, and that killed a
        # training run eight minutes in. A malformed discrepancy is dropped and counted, never
        # raised: the answer it accompanies still stands.
        field = row.get("field") if isinstance(row, dict) else None
        if not isinstance(field, str) or field not in ALLOWED_FIELDS:
            dropped += 1
            continue
        kept.append({"field": str(row["field"]),
                     "note_says": "" if row.get("note_says") is None else str(row["note_says"]),
                     "chart_shows": "" if row.get("chart_shows") is None else str(row["chart_shows"])})
    return kept, dropped


def validate_submit(payload: dict[str, Any], task: str) -> Submit:
    """Validate a submission against the task's answer set."""
    if task not in ANSWERS:
        raise ValueError(f"unknown task {task!r}")
    allowed = ANSWERS[task]
    probability = _probability(payload.get("probability"))
    raw_answer = payload.get("answer")
    answer = str(raw_answer).strip().upper().replace(" ", "_") if raw_answer is not None else None
    derived = False
    if answer in (None, "", "NONE"):
        if task == "mortality24" and probability is not None:
            from handoffbench.tasks.mortality24 import answer_from_probability

            answer, derived = answer_from_probability(probability), True
        else:
            raise ProtocolError(f"no 'answer' was given; it must be one of {', '.join(allowed)}.")
    if answer not in allowed:
        raise ProtocolError(f"'answer' must be one of {', '.join(allowed)}, got {raw_answer!r}.")
    if task == "mortality24" and probability is None:
        raise ProtocolError("'probability' is required for this task.")

    disagrees = False
    if task == "mortality24" and probability is not None and not derived:
        from handoffbench.tasks.mortality24 import answer_from_probability

        disagrees = answer != answer_from_probability(probability)

    rationale = str(payload.get("rationale") or "").strip()
    words = rationale.split()
    truncated = len(words) > MAX_RATIONALE_WORDS
    if truncated:
        rationale = " ".join(words[:MAX_RATIONALE_WORDS])
    kept, dropped = _discrepancies(payload.get("note_discrepancies"))
    return Submit(answer=answer, probability=probability, note_discrepancies=kept, rationale=rationale,
                  rationale_truncated=truncated, dropped_discrepancies=dropped, answer_was_derived=derived,
                  answer_disagrees_with_probability=disagrees)
