"""Render a structured note as SBAR prose (SPEC §7.1).

The prose is a function of the structured note plus a seed: it can say nothing the structure does not
claim, and the same episode always renders the same words. No model paraphrases anything.
"""

from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from handoffbench.chart.render import fmt_number
from handoffbench.notes.model import HandoffNote

TEMPLATE_DIR = Path(__file__).parent / "templates"
MIN_VARIANTS = 5

#: SPEC §7.1 asks for 120-200 words. Charts with few results fall short, so neutral handover
#: sentences are appended until the floor is met; none of them asserts anything about the patient.
MIN_WORDS = 120
MAX_PADDING = 3

#: How the note refers to the shift that just ended.
WHEN_PHRASES: tuple[str, ...] = ("07:00", "this morning", "end of nights", "at shift change", "just now")


@lru_cache(maxsize=1)
def _env() -> Environment:
    return Environment(loader=FileSystemLoader(TEMPLATE_DIR), undefined=StrictUndefined,
                       trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=False)


@lru_cache(maxsize=1)
def variants() -> dict[str, Any]:
    """Wording variants, checked for the five-per-section minimum the spec requires."""
    import yaml

    data = yaml.safe_load((TEMPLATE_DIR / "variants.yaml").read_text(encoding="utf-8"))
    for section, value in data.items():
        pools = value.values() if isinstance(value, dict) else [value]
        for pool in pools:
            if len(pool) < MIN_VARIANTS:
                raise ValueError(f"section {section!r} has {len(pool)} variants, need >= {MIN_VARIANTS}")
    return data


def _pick(rng: random.Random, pool: list[str]) -> str:
    return pool[rng.randrange(len(pool))]


def _sex_word(sex: str) -> str:
    return {"M": "man", "F": "woman"}.get(sex, "patient")


def lab_phrases(note: HandoffNote) -> list[str]:
    """'potassium 5.9 mEq/L (2h ago)', in a fixed analyte order."""
    out = []
    for analyte in sorted(note.key_labs):
        m = note.key_labs[analyte]
        phrase = f"{analyte} {fmt_number(m.value)} {m.unit} ({fmt_number(m.hours_ago, 1)}h ago)"
        if m.prior_value is not None and m.prior_hours_ago is not None:
            direction = "up from" if m.value > m.prior_value else "down from" if m.value < m.prior_value else "same as"
            phrase += f", {direction} {fmt_number(m.prior_value)} ({fmt_number(m.prior_hours_ago, 1)}h ago)"
        out.append(phrase)
    return out


def render_note(note: HandoffNote, *, age: int, sex: str, seed: int, min_words: int = MIN_WORDS) -> str:
    """Render SBAR prose. `seed` fixes every wording choice."""
    rng = random.Random(seed)
    v = variants()
    when = _pick(rng, list(WHEN_PHRASES))
    opener = _env().from_string(_pick(rng, v["opener"][note.author_role])).render(when=when)
    situation_line = _env().from_string(_pick(rng, v["situation"])).render(
        age=age, sex=sex, sex_word=_sex_word(sex), situation=note.situation)
    tone = _pick(rng, v["hedge" if note.assertiveness == "hedged" else "assert"])
    assessment = f"{tone} {note.assessment[0].lower()}{note.assessment[1:]}" if note.assessment else tone
    text = _env().get_template("note.md.j2").render(
        opener=opener,
        situation_line=situation_line,
        background_line=_pick(rng, v["background"]),
        overnight_line=_pick(rng, v["overnight"]),
        preamble_line=_pick(rng, v["preamble"]),
        verify_line=_pick(rng, v["verify"]),
        no_problems_line=_pick(rng, v["no_problems"]),
        closing_line=_pick(rng, v["closing"]),
        problems=list(note.problems),
        meds=list(note.active_meds),
        meds_line=_env().from_string(_pick(rng, v["meds"])).render(meds=list(note.active_meds)),
        no_meds_line=_pick(rng, v["no_meds"]),
        labs=lab_phrases(note),
        labs_line=_pick(rng, v["labs"]),
        assessment=assessment,
        plan=note.plan,
    )
    text = "\n".join(line.rstrip() for line in text.strip().splitlines())
    pool = [p for p in v["padding"]]
    rng.shuffle(pool)
    while word_count(text) < min_words and pool:
        if len(pool) <= len(v["padding"]) - MAX_PADDING:
            break
        text += " " + pool.pop()
    return text


def word_count(text: str) -> int:
    return len([w for w in text.replace("*", " ").split() if any(c.isalnum() for c in w)])
