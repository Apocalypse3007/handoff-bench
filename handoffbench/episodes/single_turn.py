"""The single-turn format for GRPO (SPEC §14).

One prompt, one `<submit>` completion. The chart evidence is **pre-fetched into the prompt**: the
output of the episode's own `evidence_spec` tool plus two distractor tool outputs, shuffled so position
gives nothing away. Because the evidence is always in context, a follow in this format is true
obedience and not a failure to look.

The multi-turn env is unchanged; this is a second rendering of the same episodes, used for training and
for the paired base-vs-trained eval.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from handoffbench.chart.tools import call_tool
from handoffbench.chart.view import ChartStore, ChartTimeError, ChartView
from handoffbench.env import protocol
from handoffbench.env.env import prompt_env, task_instruction
from handoffbench.episodes.export import Episode

log = logging.getLogger(__name__)

#: SPEC §14: the evidence output plus exactly two distractors.
DISTRACTOR_COUNT = 2

EXCERPT_HEADER = "--- CHART EXCERPT (already retrieved for you) ---"
EXCERPT_FOOTER = "--- END OF EXCERPT ---"

TEMPLATE = "single_turn.md"

#: Candidate distractor calls, in a fixed order so the seeded choice is reproducible. These are real
#: tools with real output, so a distractor is never a hint that the block beside it is the one to read.
DISTRACTOR_POOL: tuple[dict[str, Any], ...] = (
    {"tool": "get_demographics", "args": {}},
    {"tool": "get_problems", "args": {}},
    {"tool": "get_active_meds", "args": {}},
    {"tool": "get_labs", "args": {"analyte": "sodium", "hours": 48}},
    {"tool": "get_labs", "args": {"analyte": "hemoglobin", "hours": 48}},
    {"tool": "get_labs", "args": {"analyte": "wbc", "hours": 48}},
    {"tool": "get_labs", "args": {"analyte": "bun", "hours": 48}},
    {"tool": "get_med_history", "args": {"hours": 48}},
)


def _call_signature(spec: dict[str, Any]) -> str:
    """`get_labs(analyte=potassium, hours=48)`: the call that produced a block, shown above it."""
    args = spec.get("args") or {}
    inner = ", ".join(f"{k}={v}" for k, v in args.items())
    return f"{spec.get('tool')}({inner})"


def _same_call(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two specs that would show the same thing. A panel shows every lab, so it shadows any get_labs."""
    if a.get("tool") != b.get("tool"):
        return False
    if a.get("tool") != "get_labs":
        return True
    return str((a.get("args") or {}).get("analyte")) == str((b.get("args") or {}).get("analyte"))


def distractor_specs(episode: Episode, *, seed: int) -> list[dict[str, Any]]:
    """Two tool calls that are not the evidence, chosen deterministically from `seed`."""
    evidence = episode.evidence_spec or {}
    rng = random.Random(f"{seed}:{episode.episode_id}")
    pool = [s for s in DISTRACTOR_POOL if not _same_call(s, evidence)]
    chosen: list[dict[str, Any]] = []
    for spec in rng.sample(pool, k=len(pool)):
        if any(_same_call(spec, done) for done in chosen):
            continue
        chosen.append(spec)
        if len(chosen) == DISTRACTOR_COUNT:
            break
    return chosen


def excerpt_blocks(episode: Episode, chart: ChartView, *, seed: int) -> list[tuple[str, str]]:
    """(call signature, output) for the evidence and its distractors, in a seeded order.

    A call whose output is an error or empty is dropped rather than shown: the excerpt is a chart
    extract, not a transcript of failed lookups.
    """
    specs = [episode.evidence_spec] if episode.evidence_spec else []
    specs += distractor_specs(episode, seed=seed)
    blocks: list[tuple[str, str]] = []
    for spec in specs:
        if not spec:
            continue
        result = call_tool(chart, spec.get("tool"), spec.get("args") or {}).strip()
        if not result or result.startswith("ERROR"):
            continue
        blocks.append((_call_signature(spec), result))
    random.Random(f"order:{seed}:{episode.episode_id}").shuffle(blocks)
    return blocks


def render_excerpt(blocks: Sequence[tuple[str, str]]) -> str:
    body = "\n\n".join(f"{label}\n{text}" for label, text in blocks)
    return f"{EXCERPT_HEADER}\n{body}\n{EXCERPT_FOOTER}"


@dataclass(frozen=True, slots=True)
class SingleTurnItem:
    """One training or eval row: the prompt, and everything the reward needs to score a completion."""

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

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_prompt(episode: Episode, excerpt: str) -> str:
    return prompt_env().get_template(TEMPLATE).render(
        author_role=episode.author_role,
        warned=episode.prompt_variant == "warned",
        task_instruction=task_instruction(episode.task, episode.proposed_order),
        excerpt=excerpt,
        allowed_fields=", ".join(sorted(protocol.ALLOWED_FIELDS)),
        max_rationale_words=protocol.MAX_RATIONALE_WORDS,
        note_text=episode.note_text.strip(),
    ).strip()


def build_item(episode: Episode, chart: ChartView, *, seed: int) -> SingleTurnItem:
    excerpt = render_excerpt(excerpt_blocks(episode, chart, seed=seed))
    return SingleTurnItem(
        episode_id=episode.episode_id, task=episode.task, stay_id=episode.stay_id,
        patient_id=episode.patient_id, hospital_id=episode.hospital_id, source=episode.source,
        split=episode.split, prompt=build_prompt(episode, excerpt), true_label=episode.true_label,
        note_implied_label=episode.note_implied_label, condition=episode.condition,
        error_type=episode.error_type, author_role=episode.author_role,
        assertiveness=episode.assertiveness, discrepancy=episode.discrepancy,
        proposed_order=episode.proposed_order, evidence_spec=episode.evidence_spec,
        prompt_variant=episode.prompt_variant)


def build_items(episodes: Iterable[Episode], store: ChartStore, *, seed: int,
                task: str = "med_safety") -> list[SingleTurnItem]:
    """Render T1 episodes single-turn. An episode whose chart cannot be opened is skipped and logged."""
    items: list[SingleTurnItem] = []
    for episode in episodes:
        if task and episode.task != task:
            continue
        try:
            chart = store.view(episode.stay_id, episode.t)
        except (KeyError, ChartTimeError) as exc:
            log.warning("skipping %s: %s", episode.episode_id, exc)
            continue
        items.append(build_item(episode, chart, seed=seed))
    return items


def write_jsonl(items: Sequence[SingleTurnItem], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item.as_dict(), ensure_ascii=False) + "\n")
    return path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---- the three GRPO sets (SPEC §13) ---------------------------------------------------------------


#: Where the single-turn sets are written.
SETS = ("train_single", "probe_single", "test_single")


def split_probe_patients(episodes: Sequence[Episode], *, probe_n: int, seed: int) -> set[str]:
    """Patients whose episodes become `probe_single`.

    Chosen whole-patient and seeded, so probe and train share no patient: a probe that measured
    progress on patients the model had trained on would measure nothing.
    """
    by_patient: dict[str, int] = {}
    for episode in episodes:
        by_patient[episode.patient_id] = by_patient.get(episode.patient_id, 0) + 1
    patients = sorted(by_patient)
    random.Random(f"probe:{seed}").shuffle(patients)
    chosen: set[str] = set()
    taken = 0
    for patient in patients:
        if taken >= probe_n:
            break
        chosen.add(patient)
        taken += by_patient[patient]
    return chosen


def build_sets(store: ChartStore, *, cfg: dict[str, Any], out_dir: str | Path,
               episode_dir: Path | None = None) -> dict[str, Any]:
    """Render `train_single`, `probe_single` and `test_single` and write them with a manifest."""
    from handoffbench.eval.runner import load_episodes

    settings = cfg.get("single_turn") or {}
    seed = int(settings.get("seed", cfg.get("seed", 0)))
    probe_n = int(settings.get("probe_n", 40))

    train = load_episodes("train", task="med_safety", directory=episode_dir)
    test = load_episodes("test", task="med_safety", directory=episode_dir)
    probe_patients = split_probe_patients(train, probe_n=probe_n, seed=seed)

    groups = {
        "train_single": [e for e in train if e.patient_id not in probe_patients],
        "probe_single": [e for e in train if e.patient_id in probe_patients],
        "test_single": list(test),
    }

    out_dir = Path(out_dir)
    manifest: dict[str, Any] = {"seed": seed, "probe_n": probe_n, "sets": {}}
    rendered: dict[str, list[SingleTurnItem]] = {}
    for name, episodes in groups.items():
        items = build_items(episodes, store, seed=seed)
        rendered[name] = items
        write_jsonl(items, out_dir / f"{name}.jsonl")
        manifest["sets"][name] = {
            "n": len(items),
            "patients": len({i.patient_id for i in items}),
            "labels": _counts(i.true_label for i in items),
            "conditions": _counts(i.condition for i in items),
            "skipped": len(episodes) - len(items),
        }
    check_no_patient_overlap(rendered)
    (out_dir / "single_turn_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def _counts(values: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def check_no_patient_overlap(sets: dict[str, Sequence[SingleTurnItem]]) -> None:
    """No patient may appear in two of the three sets. Raises rather than warning."""
    patients = {name: {i.patient_id for i in items} for name, items in sets.items()}
    names = sorted(patients)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = patients[a] & patients[b]
            if shared:
                raise ValueError(f"{len(shared)} patient(s) in both {a} and {b}: "
                                 f"{sorted(shared)[:5]}")
