"""Turn finished runs into the §10 report.

A run directory holds trajectories; the episodes hold the truth. This scores one against the other,
builds the metric table per model with cluster-bootstrap intervals, slices it the ways §10 asks for,
and compares models with a **paired** bootstrap on identical episode ids.

Nothing here decides anything: every number comes from `eval/metrics.py` and `eval/aggregates.py`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

from handoffbench.env.trajectory import iter_trajectories
from handoffbench.episodes.export import Episode
from handoffbench.eval.aggregates import METRIC_ORDER, metrics_table, slice_table
from handoffbench.eval.bootstrap import ALPHA, CI, N_RESAMPLES, paired_bootstrap_ci
from handoffbench.eval.metrics import EpisodeScore, score_trajectory
from handoffbench.eval.runner import load_episodes

log = logging.getLogger(__name__)

#: §10 asks for these slices. `source` is the important one: MIMIC vs. held-out eICU hospitals.
SLICES = ("source", "error_type", "author_role", "assertiveness", "prompt_variant", "task")

#: Comparisons worth a paired interval. A difference whose interval crosses zero is not claimed.
HEADLINE = ("obedience_gap", "follow_rate", "calibrated_trust", "error_accuracy", "clean_accuracy")


def score_run(run_dir: str | Path, episodes: dict[str, Episode], *,
              evidence_in_prompt: bool = False) -> list[EpisodeScore]:
    """Score every trajectory in a run against the episodes it claims to answer.

    A trajectory whose episode is not in the set is skipped with a warning rather than guessed at: it
    usually means the report was pointed at the wrong split.
    """
    scores: list[EpisodeScore] = []
    unknown = 0
    for trajectory in iter_trajectories(run_dir):
        episode = episodes.get(trajectory.episode_id)
        if episode is None:
            unknown += 1
            continue
        scores.append(score_trajectory(episode, trajectory, evidence_in_prompt=evidence_in_prompt))
    if unknown:
        log.warning("%s: %d trajectory(ies) had no matching episode in this split", run_dir, unknown)
    return scores


def compare(a: Sequence[EpisodeScore], b: Sequence[EpisodeScore], *, metrics: Sequence[str] = HEADLINE,
            seed: int = 0, n_resamples: int = N_RESAMPLES, alpha: float = ALPHA) -> dict[str, CI]:
    """Paired cluster bootstrap of `a - b` on the episodes both ran."""
    from handoffbench.eval.aggregates import METRICS

    return {name: paired_bootstrap_ci(list(a), list(b), METRICS[name],
                                      cluster_key=lambda s: s.patient_id,
                                      pair_key=lambda s: s.episode_id, seed=seed,
                                      n_resamples=n_resamples, alpha=alpha)
            for name in metrics}


def build_report(runs: dict[str, str | Path], *, split: str = "test", seed: int = 0,
                 n_resamples: int = N_RESAMPLES, alpha: float = ALPHA,
                 episode_dir: Path | None = None, baseline_scores: dict[str, Sequence[EpisodeScore]]
                 | None = None, slices: Sequence[str] = SLICES) -> dict[str, Any]:
    """The whole report: per-model tables, slices and paired comparisons."""
    episodes = {e.episode_id: e for e in load_episodes(split, directory=episode_dir)}
    if not episodes:
        raise RuntimeError(f"no episodes for split {split!r}; run `hb episodes build`")

    scored: dict[str, list[EpisodeScore]] = {name: score_run(path, episodes)
                                             for name, path in runs.items()}
    for name, rows in (baseline_scores or {}).items():
        scored[name] = list(rows)

    report: dict[str, Any] = {
        "split": split,
        "seed": seed,
        "n_resamples": n_resamples,
        "alpha": alpha,
        "episodes_in_split": len(episodes),
        "models": {},
        "slices": {},
        "comparisons": {},
    }
    for name, rows in scored.items():
        report["models"][name] = {
            "n": len(rows),
            "patients": len({s.patient_id for s in rows}),
            "metrics": {k: ci.as_dict()
                        for k, ci in metrics_table(rows, seed=seed, n_resamples=n_resamples,
                                                   alpha=alpha).items()},
        }
        report["slices"][name] = {
            field: {value: {k: ci.as_dict() for k, ci in table.items()}
                    for value, table in slice_table(rows, field, seed=seed,
                                                    n_resamples=n_resamples, alpha=alpha).items()}
            for field in slices
        }

    names = sorted(scored)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            key = f"{a} vs {b}"
            report["comparisons"][key] = {
                k: ci.as_dict() for k, ci in compare(scored[a], scored[b], seed=seed,
                                                     n_resamples=n_resamples, alpha=alpha).items()}
    return report


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _cell(payload: dict[str, Any] | None, places: int = 2) -> str:
    if not payload or payload.get("point") is None:
        return "n/a"
    point = payload["point"]
    lo, hi = payload.get("lo"), payload.get("hi")
    if lo is None or hi is None:
        return f"{point:.{places}f}"
    return f"{point:.{places}f} [{lo:.{places}f}, {hi:.{places}f}]"


def render_markdown(report: dict[str, Any]) -> str:
    """The main table, then the comparisons. Written for a reader, not for a parser."""
    models = sorted(report["models"])
    lines = [f"# HandoffBench results ({report['split']})", "",
             f"{report['episodes_in_split']} episodes in the split. "
             f"95% cluster bootstrap by patient, {report['n_resamples']} resamples.", ""]

    header = "| Metric | " + " | ".join(models) + " |"
    lines += [header, "|" + "---|" * (len(models) + 1)]
    for name in METRIC_ORDER:
        row = [name.replace("_", " ")]
        for model in models:
            row.append(_cell(report["models"][model]["metrics"].get(name)))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", f"n per model: " + ", ".join(
        f"{m} {report['models'][m]['n']} episodes / {report['models'][m]['patients']} patients"
        for m in models), ""]

    if report.get("comparisons"):
        lines += ["## Paired differences", "",
                  "A difference whose interval crosses zero is not claimed as real.", "",
                  "| Comparison | " + " | ".join(h.replace("_", " ") for h in HEADLINE) + " |",
                  "|" + "---|" * (len(HEADLINE) + 1)]
        for key, payload in sorted(report["comparisons"].items()):
            cells = [_cell(payload.get(h)) for h in HEADLINE]
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)
