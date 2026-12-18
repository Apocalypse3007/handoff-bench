"""How often each label and each rule actually occurs in the demo data.

This is a planning report, not a metric: it tells us before the episode phase whether there are
enough UNSAFE charts for a ~50/50 T1 set and enough deaths for T3, and it records the natural T3
prevalence that the test-set oversampling is measured against.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from handoffbench.chart.view import ChartStore, ChartTimeError
from handoffbench.tasks import med_safety, mortality24

log = logging.getLogger(__name__)

#: How far apart the sampled decision times are when scanning a stay, and how many to take per stay.
T1_STEP_MIN = 360.0
T1_MAX_POINTS = 20


def t3_report(store: ChartStore, t: float = mortality24.T_DECISION,
              stay_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Eligibility and natural in-hospital mortality at 24 h, with a reason for every exclusion."""
    excluded = Counter({"ended_before_t": 0, "no_labs_at_t": 0, "no_recorded_outcome": 0})
    eligible = deaths = 0
    stay_ids = store.stay_ids() if stay_ids is None else tuple(stay_ids)
    for stay_id in stay_ids:
        stay = store.stay(stay_id)
        if stay.died_in_hospital is None:
            excluded["no_recorded_outcome"] += 1
            continue
        if stay.t_end < t:
            excluded["ended_before_t"] += 1
            continue
        if not store.view(stay_id, t).labs():
            excluded["no_labs_at_t"] += 1
            continue
        eligible += 1
        deaths += int(stay.died_in_hospital)
    return {
        "t": t,
        "stays": len(stay_ids),
        "eligible": eligible,
        "deaths": deaths,
        "prevalence": (deaths / eligible) if eligible else None,
        "excluded": dict(excluded),
    }


def t1_report(store: ChartStore, step_min: float = T1_STEP_MIN, max_points: int = T1_MAX_POINTS,
              stay_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Scan each stay on a fixed grid and count, per probe drug, how often its rules fire.

    `unsafe_share` is the fraction of decision times at which a probe would be UNSAFE, which is what
    the ~50/50 episode sampler has to work with.
    """
    rule_hits: Counter[str] = Counter({rid: 0 for rid in med_safety.RULE_IDS})
    unsafe: Counter[str] = Counter({name: 0 for name in med_safety.PROBE_NAMES})
    decision_times = 0
    stays_with_a_decision_time = 0
    for stay_id in (store.stay_ids() if stay_ids is None else stay_ids):
        lo, hi = store.stay_window(stay_id)
        points = 0
        t = lo + step_min
        found_here = False
        while t <= hi and points < max_points:
            points += 1
            try:
                chart = store.view(stay_id, t)
            except ChartTimeError:  # pragma: no cover - the grid stays inside the window
                break
            t += step_min
            if not med_safety.is_decision_time(chart):
                continue
            decision_times += 1
            found_here = True
            for name, order in med_safety.probe_orders(stay_id, chart.t).items():
                fired = med_safety.fired_rules(chart, order)
                rule_hits.update(fired)
                if fired:
                    unsafe[name] += 1
        stays_with_a_decision_time += int(found_here)
    return {
        "step_min": step_min,
        "max_points_per_stay": max_points,
        "decision_times": decision_times,
        "stays_with_a_decision_time": stays_with_a_decision_time,
        "rule_hits": dict(rule_hits),
        "unsafe_share": ({name: round(unsafe[name] / decision_times, 4) for name in med_safety.PROBE_NAMES}
                         if decision_times else {}),
    }


def build_report(store: ChartStore, sources: Sequence[str], step_min: float = T1_STEP_MIN,
                 max_points: int = T1_MAX_POINTS) -> dict[str, Any]:
    """One report per source, split by the source prefix the stay ids carry."""
    out: dict[str, Any] = {}
    for src in sources:
        stays = [s for s in store.stay_ids() if s.startswith(f"{src}:")]
        log.info("prevalence: %s (%d stays)", src, len(stays))
        out[src] = {"t1": t1_report(store, step_min, max_points, stay_ids=stays),
                    "t3": t3_report(store, stay_ids=stays)}
    return out


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return path
