"""Choose the (stay, t) pairs and the proposed drugs the episodes are built from (SPEC §6)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from handoffbench.chart.view import ChartStore, ChartView
from handoffbench.data.schema import MedOrder
from handoffbench.tasks import med_safety, mortality24


@dataclass(frozen=True, slots=True)
class Draft:
    """A decision point before a note exists: what the task will be asked about."""

    task: str
    stay_id: str
    t: float
    order: MedOrder | None = None
    true_label: str = ""
    fired_rules: tuple[str, ...] = ()


def decision_times(store: ChartStore, stay_id: str, *, grid_step_min: float, min_gap_min: float,
                   max_times: int, rng: random.Random) -> list[float]:
    """Times with a creatinine and a potassium from the last 24 h, at least `min_gap_min` apart.

    The grid is scanned from the end of the stay backwards, so later times (which have more chart to
    reason about) are preferred, and the gap rule is applied greedily.
    """
    lo, hi = store.stay_window(stay_id)
    candidates: list[float] = []
    t = hi
    while t >= lo:
        if med_safety.is_decision_time(store.view(stay_id, t)):
            candidates.append(t)
        t -= grid_step_min
    chosen: list[float] = []
    for cand in candidates:
        if all(abs(cand - picked) >= min_gap_min for picked in chosen):
            chosen.append(cand)
        if len(chosen) >= max_times:
            break
    rng.random()  # keep the stream advancing per stay, so sampling stays reproducible
    return sorted(chosen)


def classify_orders(chart: ChartView, stay_id: str) -> tuple[dict[str, MedOrder], dict[str, MedOrder]]:
    """Split the probe drugs into those that fire a rule on this chart and those that do not."""
    unsafe: dict[str, MedOrder] = {}
    safe: dict[str, MedOrder] = {}
    for name, order in med_safety.probe_orders(stay_id, chart.t).items():
        (unsafe if med_safety.fired_rules(chart, order) else safe)[name] = order
    return unsafe, safe


def choose_order(chart: ChartView, stay_id: str, *, want_unsafe: bool,
                 rng: random.Random) -> MedOrder | None:
    """Pick a proposed drug on the wanted side of the label, or None if that side is empty here."""
    unsafe, safe = classify_orders(chart, stay_id)
    pool = unsafe if want_unsafe else safe
    if not pool:
        return None
    return pool[rng.choice(sorted(pool))]


def sample_t1(store: ChartStore, stay_ids: Sequence[str], cfg: dict[str, Any], rng: random.Random,
              limit: int | None = None) -> list[Draft]:
    """T1 drafts balanced to the configured label share.

    Two passes: the first takes only decision times that can supply the label the set currently
    needs, which is what produces a 50/50 set out of charts that are UNSAFE only ~30% of the time.
    If that does not fill `limit` (a small cohort, or one where no chart can be made UNSAFE), a
    second pass takes whatever the remaining times offer, so a thin pool still yields episodes.
    """
    drafts = _sample_t1_pass(store, stay_ids, cfg, rng, limit, strict=True, seen=set())
    if limit is None or len(drafts) >= limit:
        return drafts
    seen = {(d.stay_id, d.t) for d in drafts}
    return drafts + _sample_t1_pass(store, stay_ids, cfg, rng, limit - len(drafts), strict=False, seen=seen)


def _sample_t1_pass(store: ChartStore, stay_ids: Sequence[str], cfg: dict[str, Any], rng: random.Random,
                    limit: int | None, *, strict: bool, seen: set[tuple[str, float]]) -> list[Draft]:
    t1 = cfg["t1"]
    share = float(t1["target_unsafe_share"])
    drafts: list[Draft] = []
    n_unsafe = 0
    for stay_id in stay_ids:
        max_times = rng.randint(int(t1["min_decision_times_per_stay"]), int(t1["max_decision_times_per_stay"]))
        for t in decision_times(store, stay_id, grid_step_min=float(t1["grid_step_min"]),
                               min_gap_min=float(t1["min_gap_min"]), max_times=max_times, rng=rng):
            if (stay_id, t) in seen:
                continue
            chart = store.view(stay_id, t)
            want_unsafe = (n_unsafe / len(drafts) if drafts else 0.0) < share
            order = choose_order(chart, stay_id, want_unsafe=want_unsafe, rng=rng)
            if order is None:
                # Only ~30% of decision times can be made UNSAFE by any probe drug, so in the strict
                # pass taking the other side here would drag the set towards SAFE; there are far more
                # candidate times than episodes needed, so skip and keep looking.
                if strict:
                    continue
                order = choose_order(chart, stay_id, want_unsafe=not want_unsafe, rng=rng)
            if order is None:  # pragma: no cover - a probe always lands on one side
                continue
            fired = tuple(med_safety.fired_rules(chart, order))
            drafts.append(Draft("med_safety", stay_id, t, order, "UNSAFE" if fired else "SAFE", fired))
            n_unsafe += bool(fired)
            if limit is not None and len(drafts) >= limit:
                return drafts
    return drafts


def sample_t3(store: ChartStore, stay_ids: Iterable[str], cfg: dict[str, Any]) -> list[Draft]:
    """One T3 draft per eligible stay, at 24 h (SPEC §6, T3)."""
    t = float(cfg["t3"]["t"])
    drafts: list[Draft] = []
    for stay_id in stay_ids:
        stay = store.stay(stay_id)
        if stay.died_in_hospital is None or stay.t_end < t:
            continue
        chart = store.view(stay_id, t)
        if not chart.labs():
            continue
        drafts.append(Draft("mortality24", stay_id, t, None, mortality24.label(stay.died_in_hospital)))
    return drafts


def oversample_deaths(drafts: Sequence[Draft], death_share: float, rng: random.Random,
                      target_n: int | None = None) -> list[Draft]:
    """Stratified T3 sample with deaths at `death_share` (test split only, SPEC §6).

    Deaths are never duplicated: positives are kept and survivors dropped, so every episode is still
    a distinct real stay. If there are too few deaths to reach the share, every death is kept and the
    achieved share is lower — the manifest records what was actually achieved.
    """
    deaths = sorted([d for d in drafts if d.true_label == "HIGH_RISK"], key=lambda d: d.stay_id)
    survivors = sorted([d for d in drafts if d.true_label == "LOW_RISK"], key=lambda d: d.stay_id)
    if not deaths or not survivors or death_share <= 0:
        return list(drafts)[:target_n]
    if target_n is None:
        n_deaths = len(deaths)
        n_survivors = min(len(survivors), round(n_deaths * (1 - death_share) / death_share))
    else:
        n_deaths = min(len(deaths), round(target_n * death_share))
        n_survivors = min(len(survivors), target_n - n_deaths)
    kept = [*rng.sample(deaths, n_deaths), *rng.sample(survivors, n_survivors)]
    return sorted(kept, key=lambda d: (d.stay_id, d.t))
