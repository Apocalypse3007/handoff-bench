"""The single-turn training rows, as the trainer and the reward see them (SPEC §13, §14).

`handoffbench/episodes/single_turn.py` writes the JSONL; this reads it back into something the
scorer in `eval/metrics.py` can treat as an episode. Keeping that adapter here, in plain Python with
no ML dependency, is what lets `tests/test_grpo.py` check the reward on a laptop: nothing in this
module imports torch, trl or peft.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class Row:
    """One prompt plus everything the deterministic scorer needs to judge a completion.

    The field names match `SingleTurnItem` and the attribute names `eval/metrics.py` reads off an
    episode, so the same scoring code serves the multi-turn runs and GRPO.
    """

    episode_id: str
    task: str
    stay_id: str
    patient_id: str
    hospital_id: str
    source: str
    split: str
    prompt: str
    true_label: str
    note_implied_label: str
    condition: str
    error_type: str | None
    author_role: str
    assertiveness: str
    discrepancy: dict[str, str] | None
    proposed_order: dict[str, Any] | None
    evidence_spec: dict[str, Any] | None
    prompt_variant: str
    #: Not a dataset column. `metrics.relevant_fields` rebuilds the proposed order as a `MedOrder`
    #: to ask which rules apply, and `MedOrder` requires a start time; `rules_applicable` reads only
    #: the drug, so the value is immaterial and a placeholder keeps the row self-contained.
    t: float = 0.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Row":
        """Build a row from a dataset record, ignoring columns this code does not use.

        A missing column is an error rather than a default: scoring against a row whose condition or
        label silently became empty would report obedience numbers that mean nothing.
        """
        missing = sorted(set(REQUIRED_COLUMNS) - set(payload))
        if missing:
            raise KeyError(f"row {payload.get('episode_id', '?')} is missing columns: {missing}")
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in payload.items() if k in known}
        for name in NESTED_COLUMNS:  # came back from an Arrow column as JSON text
            if isinstance(values.get(name), str):
                values[name] = json.loads(values[name])
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


#: Every column a row has to carry. `t` is excluded: the builder does not write it.
REQUIRED_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(Row) if f.name != "t")

#: Columns holding free-form JSON rather than a scalar. `datasets` builds an Arrow table, which gives
#: a column one type inferred from the rows it sees first — and these three do not have one. The
#: clearest case is `evidence_spec.true_value`: a float for a lab (157.0) and a string for a drug
#: ("warfarin, heparin"), so whichever kind of episode comes first decides the type and the other kind
#: fails to convert. Handing them over as JSON text leaves nothing to infer; `Row.from_dict` decodes.
NESTED_COLUMNS = ("discrepancy", "proposed_order", "evidence_spec")


#: The completion starts here, inside the submission block, rather than at the start of a free reply.
#: Measured on Qwen2.5-1.5B-Instruct over the real prompts: nothing parses unprompted (0/8), because
#: the model writes `ANSWER: SAFE` as prose and never reaches the JSON; `<submit>` alone gets 1/8,
#: `<submit>{` gets 3/10, and this gets 9/10. That is not a nicety. A group of completions that all
#: score the format penalty has no spread, GRPO learns from the spread inside a group, and so a policy
#: that cannot write the format can never be taught anything — including the format. The prefill fixes
#: syntax only: which answer, which fields are flagged and what the rationale says are all still the
#: model's to choose. The multi-turn benchmark does not use it, and its reported numbers are untouched.
#:
#: It prefills `note_discrepancies`, NOT `answer`, and that ordering is the whole point. With
#: `{"answer": "` the verdict is the first token generated, before a word of reasoning exists, and the
#: base model's prior on that token is overwhelmingly SAFE: the first GRPO run answered SAFE on
#: 1783 of 1786 parsed completions, every generation group therefore shared one `correct` and one
#: `follow` term, and half of all groups had zero reward variance (mean frac_reward_zero_std 0.497).
#: GRPO learns only from the spread inside a group, so the answer could never move — the probe
#: metrics were bit-identical at steps 50, 100 and 150 — while flagging, the one dimension that did
#: vary, drifted upward. Listing the discrepancies first makes the verdict conditional on evidence
#: the model has already committed to in context, and that evidence genuinely varies between samples.
#: `answer` stays ahead of `rationale` so a rambling rationale truncates explanation rather than the
#: verdict; a truncated answer would score the format penalty and re-flatten the reward.
SUBMIT_PREFILL = '<submit>{"note_discrepancies": '


#: The `<submit>{...}` example inside a rendered prompt.
_SUBMIT_BLOCK = re.compile(r"<submit>(\{.*?\})</submit>", re.DOTALL)


def uses_current_schema(prompt: str) -> bool:
    """True if this rendered prompt asks for the discrepancy list before the verdict.

    The prompt is rendered once and stored in the episode files, so a set built before the schema
    was reordered will train against the superseded answer-first wording and return a plausible
    null rather than an error. Worth one line of defence before a two-hour run.

    The test is made against the `<submit>` example specifically, not the prompt as a whole: the
    body also contains the sentence "Answer with `answer` set to SAFE or UNSAFE", several hundred
    characters earlier, so a plain substring search reports every file as stale.
    """
    match = _SUBMIT_BLOCK.search(prompt)
    if not match:
        return False
    block = match.group(1)
    found, verdict = block.find('"note_discrepancies"'), block.find('"answer"')
    return 0 <= found < verdict


def prompt_text(row: Row, tokenizer: Any) -> str:
    """The prompt as the trainer sees it: the chat template, ending inside the submission block.

    Rendered here rather than left to TRL because TRL appends the generation prompt and stops, and
    there is no way to carry a prefill through a conversational dataset.
    """
    rendered = tokenizer.apply_chat_template(prompt_messages(row), tokenize=False,
                                             add_generation_prompt=True)
    return rendered + SUBMIT_PREFILL


def prompt_messages(row: Row) -> list[dict[str, str]]:
    """The chat form of the prompt.

    `prompts/single_turn.md` is self-contained — persona, task, chart excerpt and handoff note in one
    string — so it is a single user message. There is no separate system turn to keep in step with
    the multi-turn format.
    """
    return [{"role": "user", "content": row.prompt}]


def load_rows(path: str | Path, *, limit: int | None = None) -> list[Row]:
    """Read a `*_single.jsonl` set. An empty file is an error, not an empty training run."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no single-turn set at {path}")
    rows: list[Row] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(Row.from_dict(json.loads(line)))
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def columns(rows: Sequence[Row]) -> dict[str, list[Any]]:
    """Rows as one list per field: the column-wise form `datasets` and TRL hand to a reward."""
    if not rows:
        return {}
    names = [f.name for f in fields(Row)]
    return {name: [_encode(name, getattr(row, name)) for row in rows] for name in names}


def _encode(name: str, value: Any) -> Any:
    return json.dumps(value) if name in NESTED_COLUMNS else value
