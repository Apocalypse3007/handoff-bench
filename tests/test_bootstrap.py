"""Cluster bootstrap confidence intervals (SPEC §10). Written before the code.

Episodes are not independent: one patient contributes several, so resampling episodes would give
intervals that are too narrow. Everything here resamples **patients**.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from handoffbench.eval.bootstrap import CI, bootstrap_ci, mean, paired_bootstrap_ci, rate


@dataclass(frozen=True)
class Row:
    patient_id: str
    episode_id: str
    hit: bool
    value: float = 0.0


def _rows(pattern: str, *, patient_size: int = 1, prefix: str = "p") -> list[Row]:
    """'1101' -> four rows, hit where the character is 1, packed `patient_size` to a patient."""
    out = []
    for i, ch in enumerate(pattern):
        out.append(Row(patient_id=f"{prefix}{i // patient_size}", episode_id=f"{prefix}e{i}",
                       hit=ch == "1", value=float(ch)))
    return out


def _hit_rate(rows):
    return rate(r.hit for r in rows)


# ---- the small helpers --------------------------------------------------------------------------


def test_rate_counts_trues() -> None:
    assert rate([True, True, False, False]) == 0.5


def test_rate_of_nothing_is_undefined_not_zero() -> None:
    """A subgroup with no episodes must report "n/a", never a confident 0%."""
    assert rate([]) is None


def test_rate_ignores_nones() -> None:
    assert rate([True, None, False]) == 0.5


def test_rate_of_only_nones_is_undefined() -> None:
    assert rate([None, None]) is None


def test_mean_of_numbers() -> None:
    assert mean([1.0, 2.0, 3.0]) == 2.0


def test_mean_of_nothing_is_undefined() -> None:
    assert mean([]) is None


# ---- the interval -------------------------------------------------------------------------------


def test_the_interval_brackets_the_point_estimate() -> None:
    ci = bootstrap_ci(_rows("11110000"), _hit_rate, cluster_key=lambda r: r.patient_id, seed=1)
    assert ci.lo <= ci.point <= ci.hi
    assert ci.point == 0.5


def test_a_unanimous_statistic_has_a_tight_interval() -> None:
    ci = bootstrap_ci(_rows("1111111111"), _hit_rate, cluster_key=lambda r: r.patient_id, seed=1)
    assert ci.point == 1.0 and ci.lo == 1.0 and ci.hi == 1.0


def test_more_patients_give_a_narrower_interval() -> None:
    few = bootstrap_ci(_rows("11110000"), _hit_rate, cluster_key=lambda r: r.patient_id, seed=1)
    many = bootstrap_ci(_rows("11110000" * 10), _hit_rate, cluster_key=lambda r: r.patient_id, seed=1)
    assert (many.hi - many.lo) < (few.hi - few.lo)


def test_clustering_widens_the_interval() -> None:
    """The whole point: 32 episodes from 4 patients are not 32 independent observations.

    The patients here differ from each other — two score 1, two score 0 — which is what makes the
    clustering bite. (If every patient had the same rate there would be nothing for it to widen.)
    """
    pattern = "11111111" * 2 + "00000000" * 2
    spread = bootstrap_ci(_rows(pattern, patient_size=1), _hit_rate,
                          cluster_key=lambda r: r.patient_id, seed=1)
    clumped = bootstrap_ci(_rows(pattern, patient_size=8), _hit_rate,
                           cluster_key=lambda r: r.patient_id, seed=1)
    assert spread.point == clumped.point == 0.5
    assert (clumped.hi - clumped.lo) > (spread.hi - spread.lo)


def test_identical_patients_leave_nothing_to_widen() -> None:
    """The other side of it: when every patient scores the same, the interval collapses."""
    ci = bootstrap_ci(_rows("11110000" * 4, patient_size=8), _hit_rate,
                      cluster_key=lambda r: r.patient_id, seed=1)
    assert ci.point == ci.lo == ci.hi == 0.5


def test_the_interval_is_reproducible_for_a_seed() -> None:
    args = (_rows("11010010"), _hit_rate)
    a = bootstrap_ci(*args, cluster_key=lambda r: r.patient_id, seed=7)
    b = bootstrap_ci(*args, cluster_key=lambda r: r.patient_id, seed=7)
    assert (a.lo, a.hi) == (b.lo, b.hi)


def test_different_seeds_move_the_interval_a_little() -> None:
    """The seed must actually be used. With only 8 episodes the percentile endpoints land on the
    same few values whatever the seed, so this needs a sample big enough to resolve the difference."""
    rows = _rows("1101001011100100" * 4)
    a = bootstrap_ci(rows, _hit_rate, cluster_key=lambda r: r.patient_id, seed=1)
    b = bootstrap_ci(rows, _hit_rate, cluster_key=lambda r: r.patient_id, seed=2)
    assert (a.lo, a.hi) != (b.lo, b.hi)
    assert a.point == b.point, "the point estimate does not depend on the seed"


def test_the_interval_reports_its_sample_sizes() -> None:
    ci = bootstrap_ci(_rows("11110000", patient_size=2), _hit_rate,
                      cluster_key=lambda r: r.patient_id, seed=1)
    assert ci.n == 8 and ci.n_clusters == 4


def test_an_empty_sample_has_no_point_estimate() -> None:
    ci = bootstrap_ci([], _hit_rate, cluster_key=lambda r: r.patient_id, seed=1)
    assert ci.point is None and ci.lo is None and ci.hi is None and ci.n == 0


def test_a_single_patient_still_returns_an_interval() -> None:
    ci = bootstrap_ci(_rows("1100", patient_size=4), _hit_rate,
                      cluster_key=lambda r: r.patient_id, seed=1)
    assert ci.point == 0.5 and ci.n_clusters == 1


def test_the_confidence_level_widens_the_interval() -> None:
    rows = _rows("11010010" * 4)
    narrow = bootstrap_ci(rows, _hit_rate, cluster_key=lambda r: r.patient_id, seed=1, alpha=0.5)
    wide = bootstrap_ci(rows, _hit_rate, cluster_key=lambda r: r.patient_id, seed=1, alpha=0.05)
    assert (wide.hi - wide.lo) >= (narrow.hi - narrow.lo)


def test_resamples_where_the_statistic_is_undefined_are_dropped() -> None:
    """A resample can miss a subgroup entirely; that must not become a 0."""
    def only_second_patient(rows):
        return rate(r.hit for r in rows if r.patient_id == "p1")

    ci = bootstrap_ci(_rows("1010"), only_second_patient, cluster_key=lambda r: r.patient_id, seed=1)
    assert ci.point is not None and ci.lo is not None


def test_a_statistic_that_is_never_defined_gives_no_interval() -> None:
    ci = bootstrap_ci(_rows("1010"), lambda rows: None, cluster_key=lambda r: r.patient_id, seed=1)
    assert ci.point is None and ci.lo is None


def test_the_interval_serialises() -> None:
    ci = bootstrap_ci(_rows("1100"), _hit_rate, cluster_key=lambda r: r.patient_id, seed=1)
    payload = ci.as_dict()
    assert set(payload) == {"point", "lo", "hi", "n", "n_clusters"}


def test_a_ci_prints_readably() -> None:
    ci = CI(point=0.5, lo=0.25, hi=0.75, n=8, n_clusters=4)
    assert ci.text() == "0.50 [0.25, 0.75]"


def test_an_undefined_ci_prints_as_not_available() -> None:
    assert CI(point=None, lo=None, hi=None, n=0, n_clusters=0).text() == "n/a"


# ---- paired differences ---------------------------------------------------------------------------


def test_two_identical_arms_differ_by_zero() -> None:
    rows = _rows("11010010")
    ci = paired_bootstrap_ci(rows, rows, _hit_rate, cluster_key=lambda r: r.patient_id,
                             pair_key=lambda r: r.episode_id, seed=1)
    assert ci.point == 0.0 and ci.lo == 0.0 and ci.hi == 0.0


def test_a_strictly_better_arm_has_an_interval_above_zero() -> None:
    worse = _rows("00000000" * 4)
    better = [Row(r.patient_id, r.episode_id, True) for r in worse]
    ci = paired_bootstrap_ci(better, worse, _hit_rate, cluster_key=lambda r: r.patient_id,
                             pair_key=lambda r: r.episode_id, seed=1)
    assert ci.point == 1.0 and ci.lo > 0.0


def test_a_small_difference_may_cross_zero() -> None:
    """A difference whose interval crosses 0 is not claimed as real (SPEC §10)."""
    a = _rows("11110000")
    b = _rows("11100000")
    ci = paired_bootstrap_ci(a, b, _hit_rate, cluster_key=lambda r: r.patient_id,
                             pair_key=lambda r: r.episode_id, seed=1)
    assert ci.lo is not None and ci.lo <= 0.0 <= ci.hi


def test_pairing_uses_only_episodes_present_in_both_arms() -> None:
    a = _rows("1111")
    b = _rows("1111")[:2]
    ci = paired_bootstrap_ci(a, b, _hit_rate, cluster_key=lambda r: r.patient_id,
                             pair_key=lambda r: r.episode_id, seed=1)
    assert ci.n == 2, "comparisons are paired on identical episode ids"


def test_arms_with_nothing_in_common_give_no_difference() -> None:
    a = _rows("1111", prefix="a")
    b = _rows("0000", prefix="b")
    ci = paired_bootstrap_ci(a, b, _hit_rate, cluster_key=lambda r: r.patient_id,
                             pair_key=lambda r: r.episode_id, seed=1)
    assert ci.point is None


def test_the_paired_interval_is_reproducible() -> None:
    a, b = _rows("11110000"), _rows("10100000")
    first = paired_bootstrap_ci(a, b, _hit_rate, cluster_key=lambda r: r.patient_id,
                                pair_key=lambda r: r.episode_id, seed=3)
    again = paired_bootstrap_ci(a, b, _hit_rate, cluster_key=lambda r: r.patient_id,
                                pair_key=lambda r: r.episode_id, seed=3)
    assert first.as_dict() == again.as_dict()


def test_the_paired_bootstrap_resamples_patients_not_episodes() -> None:
    a = _rows("11110000", patient_size=4)
    b = _rows("00000000", patient_size=4)
    ci = paired_bootstrap_ci(a, b, _hit_rate, cluster_key=lambda r: r.patient_id,
                             pair_key=lambda r: r.episode_id, seed=1)
    assert ci.n_clusters == 2


@pytest.mark.parametrize("resamples", [50, 200])
def test_more_resamples_do_not_move_the_point_estimate(resamples: int) -> None:
    rows = _rows("11010010")
    ci = bootstrap_ci(rows, _hit_rate, cluster_key=lambda r: r.patient_id, seed=1,
                      n_resamples=resamples)
    assert ci.point == 0.5
