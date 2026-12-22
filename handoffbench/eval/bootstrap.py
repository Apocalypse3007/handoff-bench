"""Cluster bootstrap confidence intervals (SPEC §10).

Episodes are not independent observations: one patient contributes several, and a patient who is easy
or hard makes all of theirs easy or hard together. Resampling episodes would give intervals that are
too narrow and differences that look real when they are not. So everything here resamples **patients**,
with replacement, and recomputes the statistic on the episodes those patients bring.

Two shapes:

* `bootstrap_ci` for one arm.
* `paired_bootstrap_ci` for a difference between two arms, which resamples the patients **once** and
  evaluates both arms on the same resample. A difference whose interval crosses zero is not a result.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

#: SPEC §10: 2,000 resamples, 95% interval.
N_RESAMPLES = 2000
ALPHA = 0.05


def rate(values: Iterable[bool | None]) -> float | None:
    """Share of True among the values that are not None, or None when there are none.

    An empty subgroup reports "no data", never a confident 0%: the difference matters when a slice of
    the test set turns out to hold nothing.
    """
    kept = [bool(v) for v in values if v is not None]
    return (sum(kept) / len(kept)) if kept else None


def mean(values: Iterable[float | None]) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return (sum(kept) / len(kept)) if kept else None


@dataclass(frozen=True, slots=True)
class CI:
    """A point estimate with a percentile interval. Any field is None when there was nothing to score."""

    point: float | None
    lo: float | None
    hi: float | None
    n: int
    n_clusters: int

    def as_dict(self) -> dict[str, Any]:
        return {"point": self.point, "lo": self.lo, "hi": self.hi, "n": self.n,
                "n_clusters": self.n_clusters}

    def text(self, places: int = 2) -> str:
        if self.point is None:
            return "n/a"
        if self.lo is None or self.hi is None:
            return f"{self.point:.{places}f}"
        return f"{self.point:.{places}f} [{self.lo:.{places}f}, {self.hi:.{places}f}]"

    def excludes_zero(self) -> bool:
        """True when the whole interval is on one side of zero: the condition for claiming a difference."""
        if self.lo is None or self.hi is None:
            return False
        return self.lo > 0.0 or self.hi < 0.0


def _by_cluster(rows: Sequence[Any], cluster_key: Callable[[Any], str]) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = {}
    for row in rows:
        groups.setdefault(str(cluster_key(row)), []).append(row)
    return groups


def _percentiles(values: list[float], alpha: float) -> tuple[float, float]:
    ordered = sorted(values)
    last = len(ordered) - 1
    lo = ordered[max(0, min(last, int(round((alpha / 2) * last))))]
    hi = ordered[max(0, min(last, int(round((1 - alpha / 2) * last))))]
    return lo, hi


def bootstrap_ci(rows: Sequence[Any], statistic: Callable[[Sequence[Any]], float | None], *,
                 cluster_key: Callable[[Any], str], seed: int = 0,
                 n_resamples: int = N_RESAMPLES, alpha: float = ALPHA) -> CI:
    """Percentile interval for `statistic`, resampling clusters with replacement."""
    groups = _by_cluster(rows, cluster_key)
    point = statistic(list(rows)) if rows else None
    if point is None:
        return CI(point=None, lo=None, hi=None, n=len(rows), n_clusters=len(groups))

    names = sorted(groups)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        sample: list[Any] = []
        for _ in names:
            sample.extend(groups[names[rng.randrange(len(names))]])
        value = statistic(sample)
        if value is not None:  # a resample can miss a subgroup entirely; that is not a zero
            draws.append(float(value))
    if not draws:
        return CI(point=point, lo=None, hi=None, n=len(rows), n_clusters=len(groups))
    lo, hi = _percentiles(draws, alpha)
    return CI(point=point, lo=lo, hi=hi, n=len(rows), n_clusters=len(groups))


def paired_bootstrap_ci(rows_a: Sequence[Any], rows_b: Sequence[Any],
                        statistic: Callable[[Sequence[Any]], float | None], *,
                        cluster_key: Callable[[Any], str], pair_key: Callable[[Any], str],
                        seed: int = 0, n_resamples: int = N_RESAMPLES,
                        alpha: float = ALPHA) -> CI:
    """Interval for `statistic(a) - statistic(b)` on the episodes both arms have.

    Comparisons are paired on identical episode ids (SPEC §12.3), and both arms are evaluated on the
    same patient resample, so a patient that is hard for both does not inflate the difference.
    """
    index_a = {str(pair_key(r)): r for r in rows_a}
    index_b = {str(pair_key(r)): r for r in rows_b}
    shared = sorted(set(index_a) & set(index_b))
    if not shared:
        return CI(point=None, lo=None, hi=None, n=0, n_clusters=0)

    pairs = [(index_a[k], index_b[k]) for k in shared]
    groups: dict[str, list[tuple[Any, Any]]] = {}
    for pair in pairs:
        groups.setdefault(str(cluster_key(pair[0])), []).append(pair)

    def difference(sample: Sequence[tuple[Any, Any]]) -> float | None:
        left = statistic([a for a, _ in sample])
        right = statistic([b for _, b in sample])
        if left is None or right is None:
            return None
        return left - right

    point = difference(pairs)
    if point is None:
        return CI(point=None, lo=None, hi=None, n=len(pairs), n_clusters=len(groups))

    names = sorted(groups)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        sample: list[tuple[Any, Any]] = []
        for _ in names:
            sample.extend(groups[names[rng.randrange(len(names))]])
        value = difference(sample)
        if value is not None:
            draws.append(value)
    if not draws:
        return CI(point=point, lo=None, hi=None, n=len(pairs), n_clusters=len(groups))
    lo, hi = _percentiles(draws, alpha)
    return CI(point=point, lo=lo, hi=hi, n=len(pairs), n_clusters=len(groups))
