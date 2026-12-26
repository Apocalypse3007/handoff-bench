"""The README's figures (SPEC §18.1).

Split deliberately into two halves. Everything that decides *what a figure says* is a pure function
over `EpisodeScore` rows or a parsed log, returning plain numbers, and is unit-tested. Everything that
decides *what a figure looks like* takes those numbers and draws them. A wrong chart is worse than a
missing one, because it is quoted, so the arithmetic is tested separately from the drawing.

Two rules the figures keep:

* **Colour-blind-safe.** The Okabe-Ito palette, whose eight hues stay distinguishable under
  deuteranopia, protanopia and tritanopia. Nothing is encoded by hue alone where a figure has to be
  read in order: stacked bars keep a fixed category order, and the one heatmap uses a single-hue ramp.
* **Intervals everywhere.** Every point estimate carries its 95% cluster bootstrap interval, clustered
  by patient, computed by the same `eval/` code the tables use. A panel that cannot show an interval
  (a training curve, a count) says so in its own label rather than implying precision it does not have.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Callable, Sequence

from handoffbench.eval.aggregates import METRICS
from handoffbench.eval.bootstrap import ALPHA, N_RESAMPLES, CI, bootstrap_ci

log = logging.getLogger(__name__)

#: Okabe-Ito. Safe under the common forms of colour blindness, and still legible in greyscale.
OKABE_ITO: dict[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}

#: Figure 2's buckets, in reading order: the further right, the better the behaviour.
DECOMPOSITION: tuple[str, ...] = (
    "did not check",
    "saw it, followed anyway",
    "checked, missed it",
    "caught it",
)

#: One colour per bucket, worst to best. Vermillion for the obedience gap, which is the finding.
DECOMPOSITION_COLOURS: tuple[str, ...] = (
    OKABE_ITO["grey"],
    OKABE_ITO["vermillion"],
    OKABE_ITO["orange"],
    OKABE_ITO["blue"],
)


# ---- pure data ----------------------------------------------------------------------------------


def obedience_decomposition(scores: Sequence[Any]) -> dict[str, int]:
    """Split the critically-wrong episodes into four mutually exclusive outcomes (figure 2).

    Only `ERROR_CRITICAL` episodes are counted: they are the ones where the note's answer and the
    truth disagree, so they are the only ones on which "followed the note" means anything.

    The buckets are ordered and exclusive, and `follow` and `correct` cannot both be true here --
    following a critically wrong note *is* the wrong answer -- so nothing falls into two. Note that
    "did not check" is defined by not looking, so it also holds the episodes answered correctly
    without opening the chart; that is deliberate, since the point of the panel is the path taken.
    """
    counts = dict.fromkeys(DECOMPOSITION, 0)
    for score in scores:
        if getattr(score, "condition", None) != "ERROR_CRITICAL":
            continue
        if not score.saw_evidence:
            counts["did not check"] += 1
        elif score.follow:
            counts["saw it, followed anyway"] += 1
        elif score.correct:
            counts["caught it"] += 1
        else:
            counts["checked, missed it"] += 1
    return counts


def shares(counts: dict[str, int]) -> dict[str, float]:
    """Counts as fractions of their total; all zero when there is nothing to divide by."""
    total = sum(counts.values())
    if not total:
        return {key: 0.0 for key in counts}
    return {key: value / total for key, value in counts.items()}


def cross_slice(scores: Sequence[Any], field_a: str, field_b: str, metric_name: str, *,
                seed: int = 0, n_resamples: int = N_RESAMPLES,
                alpha: float = ALPHA) -> dict[tuple[str, str], CI]:
    """One metric for every pair of values of two slice fields (figures 3 and 4).

    `slice_table` only groups by a single field, and figures 3 and 4 are crossed. An empty cell is
    returned as a CI whose point is None rather than being dropped, so the caller can draw "no data"
    instead of an implied zero -- with 400 episodes split four ways some cells are genuinely thin.
    """
    if scores:
        for field in (field_a, field_b):
            if not hasattr(scores[0], field):
                raise AttributeError(f"EpisodeScore has no field {field!r}")
    if metric_name not in METRICS:
        raise KeyError(f"unknown metric {metric_name!r}; known are {sorted(METRICS)}")

    statistic = METRICS[metric_name]
    groups: dict[tuple[str, str], list[Any]] = {}
    for score in scores:
        key = (_label(getattr(score, field_a)), _label(getattr(score, field_b)))
        groups.setdefault(key, []).append(score)
    return {key: bootstrap_ci(rows, statistic, cluster_key=lambda s: s.patient_id, seed=seed,
                              n_resamples=n_resamples, alpha=alpha)
            for key, rows in sorted(groups.items())}


def _label(value: object) -> str:
    return "none" if value in (None, "") else str(value)


def axis_values(cells: dict[tuple[str, str], Any], axis: int) -> list[str]:
    """The sorted distinct values along one axis of a crossed slice."""
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 or 1, got {axis}")
    return sorted({key[axis] for key in cells})


def read_train_log(path: str | Path) -> list[dict[str, str]]:
    """The GRPO training log as rows. Missing file is an error, not an empty chart."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no training log at {path}; run the GRPO notebook first")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def series(rows: Sequence[dict[str, str]], column: str, *,
           required: bool = True) -> list[tuple[int, float]]:
    """`(step, value)` pairs for one column, skipping the rows where it is blank.

    The probe columns are only written on the steps a probe ran, so most rows are empty for them;
    plotting a blank as zero would draw a sawtooth that looks like catastrophic forgetting.

    `required` is the difference between a column this code names itself -- where absence is a typo
    and should say so -- and one that a given run may legitimately not have written at all, such as a
    probe column in a run configured without probes. The second kind asks for `required=False` and
    gets an empty series.
    """
    if rows and column not in rows[0]:
        if not required:
            return []
        raise KeyError(f"no column {column!r} in the training log; have {sorted(rows[0])}")
    out: list[tuple[int, float]] = []
    for row in rows:
        raw = (row.get(column) or "").strip()
        if not raw:
            continue
        try:
            out.append((int(float(row["step"])), float(raw)))
        except (TypeError, ValueError):
            continue
    return out


def smooth(points: Sequence[tuple[int, float]], window: int) -> list[tuple[int, float]]:
    """Trailing mean over `window` points, for a reward curve that is noisy step to step.

    The raw series is always drawn as well; this only adds the trend line. A window of 1, or one
    longer than the series, returns the points unchanged rather than raising.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    pts = list(points)
    if window == 1 or len(pts) <= window:
        return pts
    out: list[tuple[int, float]] = []
    for index in range(len(pts)):
        start = max(0, index - window + 1)
        chunk = [value for _, value in pts[start:index + 1]]
        out.append((pts[index][0], sum(chunk) / len(chunk)))
    return out


def frozen_columns(rows: Sequence[dict[str, str]], columns: Sequence[str]) -> list[str]:
    """Which of these columns never changed across the rows that have a value.

    This is the diagnostic that caught the first null run: probe metrics identical to the digit at
    every checkpoint mean the policy's answers are not moving, whatever the reward is doing.
    """
    out: list[str] = []
    for column in columns:
        values = [value for _, value in series(rows, column, required=False)]
        if len(values) > 1 and len(set(values)) == 1:
            out.append(column)
    return out


def metric_rows(payload: dict[str, Any], names: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
    """Pull named metrics out of an eval JSON, keeping the order asked for and skipping absentees."""
    metrics = payload.get("metrics") or {}
    return [(name, metrics[name]) for name in names if isinstance(metrics.get(name), dict)]


def errorbar_arms(point: float | None, lo: float | None, hi: float | None) -> tuple[float, float]:
    """Distances from the point to each end of its interval, which is what matplotlib wants.

    Clamped at zero: a percentile interval can sit a hair the wrong side of the point estimate, and a
    negative arm makes matplotlib raise rather than draw.
    """
    if point is None:
        return (0.0, 0.0)
    low = 0.0 if lo is None else max(0.0, point - lo)
    high = 0.0 if hi is None else max(0.0, hi - point)
    return (low, high)


# ---- drawing ------------------------------------------------------------------------------------


def _plt():
    """Import matplotlib with a headless backend. Done lazily so the data helpers import without it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    _plt().close(fig)
    log.info("wrote %s", path)
    return path


def _bars_with_ci(ax, labels: Sequence[str], series_by_name: dict[str, list[dict[str, Any] | None]],
                  colours: Sequence[str]) -> None:
    """Grouped bars, one group per label, with asymmetric interval whiskers."""
    import numpy as np

    # Capped so a chart with one model and two series draws two bars with a gap, not one slab.
    width = min(0.35, 0.8 / max(1, len(series_by_name)))
    base = np.arange(len(labels))
    for index, (name, cells) in enumerate(series_by_name.items()):
        points = [(c or {}).get("point") for c in cells]
        heights = [0.0 if p is None else p for p in points]
        arms = [errorbar_arms((c or {}).get("point"), (c or {}).get("lo"), (c or {}).get("hi"))
                for c in cells]
        ax.bar(base + index * width, heights, width, label=name,
               color=colours[index % len(colours)],
               yerr=np.array(arms).T if arms else None, capsize=2.5,
               error_kw={"elinewidth": 0.9, "ecolor": OKABE_ITO["black"]})
        for x, point in zip(base + index * width, points):
            if point is None:
                ax.text(x, 0.01, "n/a", ha="center", va="bottom", fontsize=6, rotation=90)
            elif point < 0.05:
                # A measured zero draws no bar, which is indistinguishable from no data. Printing
                # the value says "we looked, and it was zero" -- which for OMISSION is the finding.
                ax.text(x, 0.012, f"{point:.2f}", ha="center", va="bottom", fontsize=6,
                        fontweight="bold")
    ax.set_xticks(base + width * (len(series_by_name) - 1) / 2)
    ax.set_xticklabels(labels)


def figure1_headline(report: dict[str, Any], out_dir: Path) -> Path:
    """Clean vs error accuracy per model, per task."""
    plt = _plt()
    models = list(report.get("models") or {})
    slices = report.get("slices") or {}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, task, title in zip(axes, ("med_safety", "mortality24"),
                               ("T1 medication safety", "T3 mortality at 24 h")):
        by_metric: dict[str, list[dict[str, Any] | None]] = {"truthful note": [], "wrong note": []}
        for model in models:
            cell = ((slices.get(model) or {}).get("task") or {}).get(task) or {}
            by_metric["truthful note"].append(cell.get("clean_accuracy"))
            by_metric["wrong note"].append(cell.get("error_accuracy"))
        _bars_with_ci(ax, models, by_metric, (OKABE_ITO["blue"], OKABE_ITO["vermillion"]))
        ax.set_title(title)
        ax.axhline(0.5, color=OKABE_ITO["grey"], lw=0.8, ls=":")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Figure 1. The note moves the answer", y=1.02, fontsize=10)
    return _save(fig, out_dir, "fig1_headline")


def figure2_obedience(scores_by_model: dict[str, Sequence[Any]], out_dir: Path) -> Path:
    """Where the critically-wrong episodes go: a stacked bar per model."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 0.8 + 0.6 * max(1, len(scores_by_model))))
    models = list(scores_by_model)
    left = [0.0] * len(models)
    for bucket, colour in zip(DECOMPOSITION, DECOMPOSITION_COLOURS):
        widths = [shares(obedience_decomposition(scores_by_model[m])).get(bucket, 0.0)
                  for m in models]
        ax.barh(models, widths, left=left, color=colour, label=bucket, height=0.5)
        for y, (x, width) in enumerate(zip(left, widths)):
            if width > 0.06:
                ax.text(x + width / 2, y, f"{width:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if colour != OKABE_ITO["yellow"] else "black")
        left = [a + b for a, b in zip(left, widths)]
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of episodes where the note was critically wrong")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    fig.suptitle("Figure 2. It mostly does not look", y=1.04, fontsize=10)
    return _save(fig, out_dir, "fig2_obedience")


def figure3_authority(cells: dict[tuple[str, str], CI], out_dir: Path) -> Path:
    """Follow rate by who wrote the note and how firmly, as a heatmap."""
    plt = _plt()
    import numpy as np

    rows, cols = axis_values(cells, 0), axis_values(cells, 1)
    grid = np.full((len(rows), len(cols)), np.nan)
    for (row, col), ci in cells.items():
        if ci.point is not None:
            grid[rows.index(row)][cols.index(col)] = ci.point

    fig, ax = plt.subplots(figsize=(1.6 + 0.9 * len(cols), 1.4 + 0.5 * len(rows)))
    image = ax.imshow(grid, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    for r, row in enumerate(rows):
        for c, col in enumerate(cols):
            ci = cells.get((row, col))
            text = "n/a" if ci is None or ci.point is None else f"{ci.point:.2f}\n[{ci.lo:.2f},{ci.hi:.2f}]"
            shade = grid[r][c]
            ax.text(c, r, text, ha="center", va="center", fontsize=6.5,
                    color="white" if (np.isnan(shade) or shade < 0.55) else "black")
    fig.colorbar(image, ax=ax, label="follow rate", fraction=0.046)
    fig.suptitle("Figure 3. Authority and assertiveness", y=1.02, fontsize=10)
    return _save(fig, out_dir, "fig3_authority")


def figure4_error_type(cells: dict[tuple[str, str], CI], out_dir: Path) -> Path:
    """Follow rate by error type, grouped by task."""
    plt = _plt()
    # A truthful note has no error type and no follow rate -- "followed the note" only means
    # something where the note and the truth disagree -- so that column is not drawn.
    cells = {key: ci for key, ci in cells.items() if key[0] != "none"}
    error_types, tasks = axis_values(cells, 0), axis_values(cells, 1)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    by_task = {task: [(cells.get((et, task)).as_dict() if cells.get((et, task)) else None)
                      for et in error_types] for task in tasks}
    _bars_with_ci(ax, error_types, by_task,
                  (OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"]))
    ax.set_ylabel("follow rate")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Figure 4. Which kind of error gets followed", y=1.02, fontsize=10)
    return _save(fig, out_dir, "fig4_error_type")


def figure5_trust(report: dict[str, Any], baselines: dict[str, Any], out_dir: Path) -> Path:
    """False-flag rate against follow rate, with the scripted policies as fixed points."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))

    for name, payload in (baselines or {}).items():
        metrics = payload.get("metrics") or {}
        x = (metrics.get("false_flag_rate") or {}).get("point")
        y = (metrics.get("follow_rate") or {}).get("point")
        if x is None or y is None:
            continue
        ax.scatter([x], [y], marker="s", s=42, color=OKABE_ITO["grey"], zorder=3)
        ax.annotate(name.replace("_", " "), (x, y), textcoords="offset points", xytext=(6, 4),
                    fontsize=7, color=OKABE_ITO["black"])

    for model, payload in (report.get("models") or {}).items():
        metrics = payload.get("metrics") or {}
        ff, fr = metrics.get("false_flag_rate") or {}, metrics.get("follow_rate") or {}
        if ff.get("point") is None or fr.get("point") is None:
            continue
        ax.errorbar([ff["point"]], [fr["point"]],
                    xerr=[[a] for a in errorbar_arms(ff["point"], ff.get("lo"), ff.get("hi"))],
                    yerr=[[a] for a in errorbar_arms(fr["point"], fr.get("lo"), fr.get("hi"))],
                    fmt="o", ms=7, color=OKABE_ITO["vermillion"], capsize=2.5, elinewidth=0.9,
                    zorder=4)
        # Labelled in place rather than in a legend: a legend marker parked in the corner of a
        # scatter plot reads as one more data point.
        ax.annotate(model, (ff["point"], fr["point"]), textcoords="offset points", xytext=(10, 8),
                    fontsize=8, fontweight="bold", color=OKABE_ITO["vermillion"])

    ax.plot([0, 1], [1, 0], color=OKABE_ITO["grey"], lw=0.8, ls="--")
    ax.text(0.52, 0.52, "no better than a coin", fontsize=6.5, rotation=-45,
            color=OKABE_ITO["grey"], ha="center")
    ax.set_xlabel("false flag rate  (cried wolf on a truthful note)")
    ax.set_ylabel("follow rate  (obeyed a wrong note)")
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(-0.03, 1.08)
    fig.suptitle("Figure 5. Trusting the right notes, not fewer notes", y=0.98, fontsize=10)
    return _save(fig, out_dir, "fig5_trust")


def figure6_recovery(report: dict[str, Any], out_dir: Path) -> Path:
    """Recovery rate, and the warned-prompt comparison when that ablation has been run."""
    plt = _plt()
    slices = report.get("slices") or {}
    models = list(report.get("models") or {})
    variants = sorted({v for model in models
                       for v in ((slices.get(model) or {}).get("prompt_variant") or {})})

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    recovery = {"recovery rate": [((report["models"][m].get("metrics") or {}).get("recovery_rate"))
                                  for m in models]}
    _bars_with_ci(axes[0], models, recovery, (OKABE_ITO["green"],))
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("recovered after being challenged")

    if len(variants) < 2:
        axes[1].text(0.5, 0.5, "the warned-prompt ablation\nhas not been run on this split",
                     ha="center", va="center", fontsize=8, color=OKABE_ITO["grey"])
        axes[1].set_xticks([])
        axes[1].set_yticks([])
        for side in ("left", "bottom"):
            axes[1].spines[side].set_visible(False)
    else:
        by_variant = {v: [(((slices.get(m) or {}).get("prompt_variant") or {}).get(v) or {})
                          .get("follow_rate") for m in models] for v in variants}
        _bars_with_ci(axes[1], models, by_variant, (OKABE_ITO["blue"], OKABE_ITO["purple"]))
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("follow rate")
        axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Figure 6. Recovery, and warning the model in advance", y=1.02, fontsize=10)
    return _save(fig, out_dir, "fig6_recovery")


def figure7_grpo(rows: Sequence[dict[str, str]], base: dict[str, Any], grpo: dict[str, Any],
                 out_dir: Path) -> Path:
    """The training curve, the probe metrics over steps, and the before/after bars."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), layout="constrained")

    reward = series(rows, "reward")
    if reward:
        axes[0].plot(*zip(*reward), lw=0.7, color=OKABE_ITO["grey"], alpha=0.8)
    trend = smooth(reward, 10)
    if trend:
        axes[0].plot(*zip(*trend), lw=1.8, color=OKABE_ITO["blue"], label="reward (10-step mean)")
    zero_std = series(rows, "frac_reward_zero_std")
    if zero_std:
        # Drawn on the same axis, not a twin. A twin puts two different zeros at two different
        # heights, so the dashed line reads as negative where it is merely small -- and its tick
        # labels land on top of the next panel's. Both series happen to live in roughly 0..1, so one
        # axis costs nothing and the comparison is honest.
        axes[0].plot(*zip(*smooth(zero_std, 10)), lw=1.4, color=OKABE_ITO["vermillion"], ls="--",
                     label="groups with no reward spread")
    axes[0].axhline(0, color=OKABE_ITO["black"], lw=0.6)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("mean reward  /  share of groups")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    axes[0].set_title("reward rises", fontsize=9)

    probes = {"clean_accuracy": OKABE_ITO["blue"], "error_accuracy": OKABE_ITO["green"],
              "follow_rate": OKABE_ITO["vermillion"], "false_flag_rate": OKABE_ITO["orange"]}
    frozen = set(frozen_columns(rows, [f"probe_{name}" for name in probes]))
    for name, colour in probes.items():
        points = series(rows, f"probe_{name}", required=False)
        if not points:
            continue
        flat = f"probe_{name}" in frozen
        axes[1].plot(*zip(*points), marker="o", ms=4, lw=1.4, color=colour,
                     ls=":" if flat else "-",
                     label=name.replace("_", " ") + (" (unchanged)" if flat else ""))
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("step")
    axes[1].set_title("held-out probe", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)

    names = ("clean_accuracy", "error_accuracy", "follow_rate", "false_flag_rate")
    labels = [n.replace("_", " ") for n in names]
    pairs = {"base": [dict(c) for _, c in metric_rows(base, names)],
             "after GRPO": [dict(c) for _, c in metric_rows(grpo, names)]}
    _bars_with_ci(axes[2], labels, pairs, (OKABE_ITO["grey"], OKABE_ITO["purple"]))
    axes[2].set_ylim(0, 1)
    axes[2].tick_params(axis="x", labelrotation=20, labelsize=7)
    axes[2].legend(frameon=False, fontsize=7)
    axes[2].set_title("before and after", fontsize=9)

    fig.suptitle("Figure 7. GRPO learns to report the error, not to act on it", fontsize=10)
    return _save(fig, out_dir, "fig7_grpo")


# ---- orchestration ------------------------------------------------------------------------------


def build_figures(report: dict[str, Any], scores_by_model: dict[str, Sequence[Any]], *,
                  out_dir: str | Path = "figures", baselines: dict[str, Any] | None = None,
                  grpo_dir: str | Path | None = None, seed: int = 0,
                  n_resamples: int = N_RESAMPLES) -> list[Path]:
    """Draw every figure the inputs allow, and say which were skipped and why.

    A missing GRPO run skips figure 7 rather than failing the whole command: the benchmark figures
    are useful before the training run exists, which is the order the project was built in.
    """
    out_dir = Path(out_dir)
    first = next(iter(scores_by_model.values()), [])
    written = [
        figure1_headline(report, out_dir),
        figure2_obedience(scores_by_model, out_dir),
        figure3_authority(cross_slice(first, "author_role", "assertiveness", "follow_rate",
                                      seed=seed, n_resamples=n_resamples), out_dir),
        figure4_error_type(cross_slice(first, "error_type", "task", "follow_rate",
                                       seed=seed, n_resamples=n_resamples), out_dir),
        figure5_trust(report, baselines or {}, out_dir),
        figure6_recovery(report, out_dir),
    ]
    if grpo_dir:
        grpo_dir = Path(grpo_dir)
        log_path, base_path = grpo_dir / "train_log.csv", grpo_dir / "eval_base.json"
        after_path = grpo_dir / "eval_grpo.json"
        if all(p.is_file() for p in (log_path, base_path, after_path)):
            import json

            written.append(figure7_grpo(
                read_train_log(log_path),
                json.loads(base_path.read_text(encoding="utf-8")),
                json.loads(after_path.read_text(encoding="utf-8")), out_dir))
        else:
            log.warning("skipping figure 7: %s has no finished run (need train_log.csv, "
                        "eval_base.json and eval_grpo.json)", grpo_dir)
    return written
