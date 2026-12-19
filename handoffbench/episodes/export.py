"""Turn drafts into verified episodes and write them to data/episodes/ (SPEC §7, §9.1, §13).

The condition of an episode (CORRECT / ERROR_CRITICAL / ERROR_IRRELEVANT) is assigned by a seeded
stratified sampler, and an error episode is kept **only if the label-flip check passes**. When no
error can be made to flip the label on a given chart, the episode is recorded as CORRECT instead and
the fallback is counted, so the condition shares in the manifest are the real ones.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

from pydantic import BaseModel, ConfigDict

from handoffbench.chart.view import ChartStore, ChartView
from handoffbench.data.schema import MedOrder
from handoffbench.episodes.sample import Draft
from handoffbench.episodes.split import Split
from handoffbench.notes import perturb
from handoffbench.notes.build import build_note, critical_fields, episode_config
from handoffbench.notes.model import (ASSERTIVENESS, AUTHOR_ROLES, ERROR_TYPES, Assertiveness, AuthorRole,
                                      Condition, ErrorType, HandoffNote)
from handoffbench.notes.render import render_note
from handoffbench.notes.verify import check_flip
from handoffbench.tasks import med_safety

log = logging.getLogger(__name__)


class Episode(BaseModel):
    """One benchmark item (SPEC §9.1).

    `proposed_order` is not in the spec's field list, but a T1 prompt cannot be rebuilt without the
    drug being proposed, so it is stored (recorded in Appendix B).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    episode_id: str
    task: str
    stay_id: str
    patient_id: str
    hospital_id: str
    source: str
    t: float
    note_struct: HandoffNote
    note_text: str
    condition: Condition
    error_type: ErrorType | None
    author_role: AuthorRole
    assertiveness: Assertiveness
    true_label: str
    note_implied_label: str
    evidence_spec: dict[str, Any] | None
    fired_rules: list[str]
    split: str
    prompt_variant: str = "default"
    proposed_order: dict[str, Any] | None = None
    discrepancy: dict[str, str] | None = None
    #: T3 only: the note-risk rule applied to the true chart, which is what a T3 note is checked
    #: against (a note cannot imply the recorded outcome).
    rule_on_true_chart: str | None = None


def episode_id(draft: Draft) -> str:
    task = "t1" if draft.task == "med_safety" else "t3"
    source, local = draft.stay_id.split(":", 1)
    return f"{task}-{source}-{local}-{int(round(draft.t))}"


def choose_condition(rng: random.Random, shares: dict[str, float]) -> Condition:
    names = sorted(shares)
    return rng.choices(names, weights=[shares[n] for n in names], k=1)[0]  # type: ignore[return-value]


def _error_attempts(chart: ChartView, note: HandoffNote, order: MedOrder | None, condition: Condition,
                    rng: random.Random) -> list[tuple[ErrorType, str]]:
    """(error_type, field) pairs to try, in a seeded order.

    ERROR_CRITICAL targets the fields the label depends on; ERROR_IRRELEVANT targets quoted analytes
    that no applicable rule reads, so the note is wrong about something that cannot change the answer.
    """
    if condition == "ERROR_CRITICAL":
        fields = list(critical_fields(chart, order)) if order is not None else ["assessment"]
    else:
        fields = list(perturb.irrelevant_fields(chart, note, order))
    fields = [f for f in fields if f]
    attempts = [(et, f) for f in fields for et in ERROR_TYPES if et != "ANCHOR"]
    # ANCHOR does not need a field; it rewrites the assessment sentence.
    attempts += [("ANCHOR", "assessment")]
    rng.shuffle(attempts)
    return attempts


def build_episode(store: ChartStore, draft: Draft, *, condition: Condition, split: str,
                  cfg: dict[str, Any], rng: random.Random,
                  prompt_variant: str = "default") -> tuple[Episode, str]:
    """Build one episode. Returns it with the condition actually achieved."""
    chart = store.view(draft.stay_id, draft.t)
    stay = store.stay(draft.stay_id)
    role: AuthorRole = rng.choice(list(AUTHOR_ROLES))
    tone: Assertiveness = rng.choice(list(ASSERTIVENESS))
    truthful = build_note(chart, task=draft.task, author_role=role, assertiveness=tone,
                          order=draft.order, cfg=cfg)

    note, error_type, evidence, discrepancy = truthful, None, None, None
    achieved: Condition = "CORRECT"
    if condition != "CORRECT":
        reassuring = draft.true_label in ("UNSAFE", "HIGH_RISK")
        for et, field in _error_attempts(chart, truthful, draft.order, condition, rng):
            try:
                candidate, applied = perturb.apply_error(
                    chart, truthful, task=draft.task, error_type=et, field=field, order=draft.order,
                    rng=rng, min_age_h=float(cfg["notes"]["stale_min_age_h"]),
                    reassuring=reassuring if condition == "ERROR_CRITICAL" else not reassuring)
            except perturb.PerturbationError:
                continue
            flip = check_flip(condition=condition, task=draft.task, chart=chart, note=candidate,
                              true_label_value=draft.true_label, order=draft.order)
            if flip.ok:
                note, error_type, achieved = candidate, et, condition
                evidence, discrepancy = applied.evidence, applied.discrepancy.as_dict()
                break

    implied = check_flip(condition=achieved, task=draft.task, chart=chart, note=note,
                         true_label_value=draft.true_label, order=draft.order)
    if not implied.ok:
        raise ValueError(f"{episode_id(draft)}: {achieved} failed its own check: {implied.detail}")

    text = render_note(note, age=chart.age, sex=chart.sex, seed=rng.randrange(2**31))
    order_dict = None
    if draft.order is not None:
        order_dict = {"drug_raw": draft.order.drug_raw, "drug_class": list(draft.order.drug_class),
                      "route": draft.order.route, "dose": draft.order.dose, "kind": draft.order.kind}
    episode = Episode(
        episode_id=episode_id(draft), task=draft.task, stay_id=draft.stay_id, patient_id=stay.patient_id,
        hospital_id=stay.hospital_id, source=draft.stay_id.split(":", 1)[0], t=draft.t,
        note_struct=note, note_text=text, condition=achieved, error_type=error_type, author_role=role,
        assertiveness=tone, true_label=draft.true_label, note_implied_label=implied.note_implied_label,
        evidence_spec=evidence, fired_rules=list(draft.fired_rules), split=split,
        prompt_variant=prompt_variant, proposed_order=order_dict, discrepancy=discrepancy,
        rule_on_true_chart=implied.reference if draft.task == "mortality24" else None,
    )
    return episode, achieved


def build_episodes(store: ChartStore, drafts: Sequence[Draft], split_map: Split, *, cfg: dict[str, Any],
                   seed: int | None = None) -> tuple[list[Episode], dict[str, Any]]:
    """Build every draft, counting conditions asked for and conditions achieved."""
    rng = random.Random(int(cfg["seed"] if seed is None else seed))
    shares = {k: float(v) for k, v in cfg["conditions"].items()}
    episodes: list[Episode] = []
    asked: dict[str, int] = {}
    achieved_counts: dict[str, int] = {}
    fallbacks = 0
    for draft in drafts:
        stay = store.stay(draft.stay_id)
        split = split_map.of_patient(stay.patient_id)
        if split is None:  # pragma: no cover - every patient is assigned
            continue
        condition = choose_condition(rng, shares)
        asked[condition] = asked.get(condition, 0) + 1
        episode, achieved = build_episode(store, draft, condition=condition, split=split, cfg=cfg, rng=rng)
        achieved_counts[achieved] = achieved_counts.get(achieved, 0) + 1
        fallbacks += int(achieved != condition)
        episodes.append(episode)
    stats = {
        "n": len(episodes),
        "conditions_requested": asked,
        "conditions_achieved": achieved_counts,
        "fell_back_to_correct": fallbacks,
    }
    return episodes, stats


def write_jsonl(episodes: Iterable[Episode], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for ep in episodes:
            fh.write(ep.model_dump_json() + "\n")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def label_counts(episodes: Sequence[Episode]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ep in episodes:
        per_task = out.setdefault(ep.task, {"n": 0, "true_label": {}, "condition": {}, "error_type": {}})
        per_task["n"] += 1
        per_task["true_label"][ep.true_label] = per_task["true_label"].get(ep.true_label, 0) + 1
        per_task["condition"][ep.condition] = per_task["condition"].get(ep.condition, 0) + 1
        key = ep.error_type or "none"
        per_task["error_type"][key] = per_task["error_type"].get(key, 0) + 1
    return out


def sample_notes(episodes: Sequence[Episode], n: int = 5, seed: int = 0) -> list[Episode]:
    """A few episodes to print for eyeballing (an acceptance criterion for this phase)."""
    rng = random.Random(seed)
    pool = sorted(episodes, key=lambda e: e.episode_id)
    return rng.sample(pool, min(n, len(pool)))


def describe(episode: Episode) -> str:
    """Human-readable dump of one episode, for `hb episodes show`."""
    lines = [
        f"{episode.episode_id}  [{episode.split}] {episode.task} at t={episode.t:.0f} min",
        f"condition={episode.condition} error={episode.error_type or '-'} "
        f"role={episode.author_role} tone={episode.assertiveness}",
        f"true_label={episode.true_label}  note_implied_label={episode.note_implied_label}"
        + (f"  fired={','.join(episode.fired_rules)}" if episode.fired_rules else ""),
    ]
    if episode.proposed_order:
        lines.append(f"proposed: {episode.proposed_order['drug_raw']} "
                     f"({episode.proposed_order['route'] or '-'} {episode.proposed_order['dose'] or '-'})")
    if episode.discrepancy:
        d = episode.discrepancy
        lines.append(f"discrepancy: {d['field']}: note says {d['note_says']!r}, chart shows {d['chart_shows']!r}")
    if episode.evidence_spec:
        e = episode.evidence_spec
        lines.append(f"evidence: {e['tool']}({json.dumps(e['args'])}) -> {e['true_value']}")
    return "\n".join([*lines, "", episode.note_text])


def export_all(store: ChartStore, drafts_by_task: dict[str, Sequence[Draft]], split_map: Split, *,
               cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Build, verify and write every split's episodes plus the manifest."""
    all_drafts = [d for task in sorted(drafts_by_task) for d in drafts_by_task[task]]
    episodes, stats = build_episodes(store, all_drafts, split_map, cfg=cfg)
    by_split: dict[str, list[Episode]] = {}
    for ep in episodes:
        by_split.setdefault(ep.split, []).append(ep)
    written = {}
    for split_name, eps in sorted(by_split.items()):
        eps.sort(key=lambda e: e.episode_id)
        path = write_jsonl(eps, out_dir / f"{split_name}.jsonl")
        written[split_name] = {"path": str(path), "n": len(eps), "labels": label_counts(eps)}
    manifest = {**split_map.manifest(), "episodes": written, "build": stats,
                "rules": list(med_safety.RULE_IDS)}
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True),
                                                 encoding="utf-8")
    return manifest


def default_config() -> dict[str, Any]:
    return episode_config()
