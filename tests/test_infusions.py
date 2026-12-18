import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from handoffbench.data import infusions as inf

GAP = 240.0


# ---- rate parsing ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [("25", 25.0), ("25.42", 25.42), (" 0 ", 0.0), (0, 0.0), (3.5, 3.5), ("1,000", 1000.0),
     (None, inf.UNKNOWN_RATE), ("", inf.UNKNOWN_RATE), (float("nan"), inf.UNKNOWN_RATE)],
)
def test_parse_rate(raw: object, expected: float) -> None:
    assert inf.parse_rate(raw) == expected


@pytest.mark.parametrize("raw", ["ERROR", "abc", "-5"])
def test_parse_rate_invalid(raw: object) -> None:
    assert inf.parse_rate(raw) is None


# ---- eICU charted-rate rows -> intervals ----------------------------------------------------
def test_single_row_runs_for_max_gap() -> None:
    assert inf.rate_rows_to_intervals([(100.0, 5.0)], GAP) == [(100.0, 340.0)]


def test_rows_within_gap_merge() -> None:
    rows = [(0.0, 5.0), (60.0, 5.0), (120.0, 8.0)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(0.0, 360.0)]


def test_rate_zero_stops() -> None:
    rows = [(0.0, 5.0), (60.0, 5.0), (90.0, 0.0)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(0.0, 90.0)]


def test_restart_after_zero_is_new_interval() -> None:
    rows = [(0.0, 5.0), (90.0, 0.0), (200.0, 3.0)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(0.0, 90.0), (200.0, 440.0)]


def test_gap_longer_than_max_splits() -> None:
    rows = [(0.0, 5.0), (1000.0, 5.0)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(0.0, 240.0), (1000.0, 1240.0)]


def test_gap_exactly_max_merges() -> None:
    rows = [(0.0, 5.0), (240.0, 5.0)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(0.0, 480.0)]


def test_leading_zero_rows_ignored() -> None:
    rows = [(0.0, 0.0), (30.0, 0.0), (60.0, 2.0)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(60.0, 300.0)]


def test_unknown_rate_counts_as_running() -> None:
    rows = [(0.0, inf.UNKNOWN_RATE)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(0.0, 240.0)]


def test_unsorted_input_is_sorted() -> None:
    rows = [(120.0, 8.0), (0.0, 5.0), (60.0, 5.0)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(0.0, 360.0)]


def test_same_offset_positive_wins() -> None:
    rows = [(0.0, 5.0), (60.0, 0.0), (60.0, 5.0)]
    assert inf.rate_rows_to_intervals(rows, GAP) == [(0.0, 300.0)]


def test_cap_at_stay_end() -> None:
    assert inf.rate_rows_to_intervals([(100.0, 5.0)], GAP, t_cap=200.0) == [(100.0, 200.0)]


def test_row_after_cap_dropped() -> None:
    assert inf.rate_rows_to_intervals([(100.0, 5.0), (500.0, 5.0)], GAP, t_cap=200.0) == [(100.0, 200.0)]


def test_empty() -> None:
    assert inf.rate_rows_to_intervals([], GAP) == []


def test_negative_offsets_ok() -> None:
    assert inf.rate_rows_to_intervals([(-300.0, 5.0), (-240.0, 5.0)], GAP) == [(-300.0, 0.0)]


def _realtime_active(rows: list[tuple[float, float]], t: float, gap: float) -> bool:
    """Reference semantics using only rows charted at or before t (no future knowledge)."""
    past = [r for r in rows if r[0] <= t]
    if not past:
        return False
    last_off = max(o for o, _ in past)
    rates_at_last = [r for o, r in past if o == last_off]
    running = any(r != 0 for r in rates_at_last)
    return running and (t - last_off) < gap


@settings(max_examples=400, deadline=None)
@given(
    rows=st.lists(
        st.tuples(st.integers(-500, 3000).map(float), st.sampled_from([0.0, 1.0, 5.0, inf.UNKNOWN_RATE])),
        max_size=12,
    ),
    t=st.integers(-600, 3600).map(float),
)
def test_intervals_match_realtime_semantics(rows: list[tuple[float, float]], t: float) -> None:
    """Interval form must never say 'active' using information from after t, and vice versa."""
    intervals = inf.rate_rows_to_intervals(rows, GAP)
    active = any(a <= t < b for a, b in intervals)
    assert active == _realtime_active(rows, t, GAP)


@settings(max_examples=200, deadline=None)
@given(
    rows=st.lists(st.tuples(st.integers(-500, 3000).map(float), st.sampled_from([0.0, 2.0])), max_size=12)
)
def test_intervals_sorted_disjoint_nonempty(rows: list[tuple[float, float]]) -> None:
    ivs = inf.rate_rows_to_intervals(rows, GAP)
    for a, b in ivs:
        assert a < b
    for (_, b1), (a2, _) in zip(ivs, ivs[1:]):
        assert b1 <= a2


@settings(max_examples=400, deadline=None)
@given(
    rows=st.lists(
        st.tuples(st.integers(-500, 3000).map(float), st.sampled_from([0.0, 1.0, 5.0, 9.0, inf.UNKNOWN_RATE])),
        max_size=12,
    ),
    t=st.integers(-600, 3600).map(float),
)
def test_segments_show_only_past_rate(rows: list[tuple[float, float]], t: float) -> None:
    segs = inf.rate_segments(rows, GAP)
    active = [s for s in segs if s[0] <= t < s[1]]
    assert len(active) <= 1  # segments are disjoint
    assert bool(active) == _realtime_active(rows, t, GAP)
    if active:
        past = [(o, r) for o, r in rows if o <= t and r != 0]
        last_off = max(o for o, _ in past)
        rates_then = [r for o, r in past if o == last_off]
        # shown rate = most recent running row charted <= t (max known rate at that offset, else unknown)
        expected = max((r for r in rates_then if r > 0), default=inf.UNKNOWN_RATE)
        assert active[0][2] == expected


# ---- MIMIC inputevents segments -> merged intervals -----------------------------------------
def test_merge_contiguous_segments() -> None:
    segs = [(0.0, 60.0), (60.0, 120.0), (121.0, 180.0)]
    assert inf.merge_segments(segs, tol=1.0) == [(0.0, 180.0)]


def test_merge_keeps_real_gaps() -> None:
    segs = [(0.0, 60.0), (90.0, 120.0)]
    assert inf.merge_segments(segs, tol=1.0) == [(0.0, 60.0), (90.0, 120.0)]


def test_merge_overlapping_and_unsorted() -> None:
    segs = [(50.0, 200.0), (0.0, 100.0), (150.0, 160.0)]
    assert inf.merge_segments(segs, tol=0.0) == [(0.0, 200.0)]


def test_merge_drops_zero_or_negative_length() -> None:
    assert inf.merge_segments([(5.0, 5.0), (10.0, 3.0)], tol=0.0) == []


def test_merge_empty() -> None:
    assert inf.merge_segments([], tol=1.0) == []
