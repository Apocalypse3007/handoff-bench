"""Infusion intervals.

eICU `infusiondrug` has charted rate rows, not start/stop. An infusion is running at t when the latest row
charted at or before t has a non-zero (or unknown) rate and is less than `max_gap` minutes old. That
real-time rule, which uses no rows after t, is turned into [start, stop) intervals here; a property test
checks the two agree.

MIMIC `inputevents` rows are already [starttime, endtime) segments; contiguous ones are merged.
"""

from __future__ import annotations

import math

UNKNOWN_RATE = -1.0  # sentinel: row charted but rate blank -> treated as running


def parse_rate(raw: object) -> float | None:
    """Rate as float; UNKNOWN_RATE if blank; None if invalid (e.g. 'ERROR', negative)."""
    if raw is None:
        return UNKNOWN_RATE
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if math.isnan(raw):
            return UNKNOWN_RATE
        return float(raw) if raw >= 0 else None
    s = str(raw).strip().replace(",", "")
    if not s:
        return UNKNOWN_RATE
    try:
        v = float(s)
    except ValueError:
        return None
    return v if v >= 0 and math.isfinite(v) else None


def rate_rows_to_intervals(
    rows: list[tuple[float, float]], max_gap: float, t_cap: float | None = None
) -> list[tuple[float, float]]:
    """rows: (offset, rate) with rate >= 0 or UNKNOWN_RATE. Returns sorted, disjoint [start, stop) intervals."""
    if t_cap is not None:
        rows = [r for r in rows if r[0] < t_cap]
    # collapse rows at the same offset: running if any row there is non-zero
    by_offset: dict[float, bool] = {}
    for off, rate in rows:
        by_offset[off] = by_offset.get(off, False) or rate != 0
    out: list[tuple[float, float]] = []
    start: float | None = None
    last_pos = 0.0
    for off in sorted(by_offset):
        running = by_offset[off]
        if start is not None and off - last_pos > max_gap:
            out.append((start, last_pos + max_gap))
            start = None
        if running:
            if start is None:
                start = off
            last_pos = off
        elif start is not None:
            out.append((start, off))
            start = None
    if start is not None:
        out.append((start, last_pos + max_gap))
    if t_cap is not None:
        out = [(a, min(b, t_cap)) for a, b in out if a < t_cap]
    return [(a, b) for a, b in out if b > a]


def _collapse(rows: list[tuple[float, float]]) -> dict[float, float]:
    """One rate per offset: max known positive rate, else UNKNOWN_RATE if any blank, else 0."""
    out: dict[float, float] = {}
    for off, rate in rows:
        prev = out.get(off)
        if prev is None:
            out[off] = rate
        elif rate > 0 and (prev <= 0 or rate > prev):
            out[off] = rate
        elif rate == UNKNOWN_RATE and prev == 0:
            out[off] = rate
    return out


def rate_segments(
    rows: list[tuple[float, float]], max_gap: float, t_cap: float | None = None
) -> list[tuple[float, float, float]]:
    """Split running intervals at rate changes -> [(start, stop, rate)], so the rate shown at t was charted <= t."""
    collapsed = _collapse(rows)
    out: list[tuple[float, float, float]] = []
    for a, b in rate_rows_to_intervals(rows, max_gap, t_cap):
        pts = sorted((o, r) for o, r in collapsed.items() if a <= o < b and r != 0)
        seg_start, seg_rate = pts[0]
        for off, rate in pts[1:]:
            if rate != seg_rate:
                out.append((seg_start, off, seg_rate))
                seg_start, seg_rate = off, rate
        out.append((seg_start, b, seg_rate))
    return out


def merge_segments(segments: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """Merge [start, end) segments that overlap or are separated by <= tol minutes."""
    segs = sorted((a, b) for a, b in segments if b > a)
    out: list[tuple[float, float]] = []
    for a, b in segs:
        if out and a <= out[-1][1] + tol:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out
