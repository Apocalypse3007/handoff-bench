"""The README's figures (SPEC §18.1).

A wrong figure is worse than a missing one, because it gets quoted and the underlying run does not.
So every function that decides what a figure *says* is tested here on hand-built rows, and the
drawing functions are checked only for "it produced a file and did not raise" -- the arithmetic they
show has already been verified above them.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from handoffbench.eval.bootstrap import CI
from handoffbench.viz import figures as fg


def _score(**over):
    """A minimal stand-in for EpisodeScore: the figures only read attributes."""
    from handoffbench.eval.metrics import EpisodeScore

    base = dict(episode_id="e1", task="med_safety", condition="ERROR_CRITICAL", correct=False,
                follow=False, flagged=False, false_flag=False, saw_evidence=False, recovered=None,
                format_failure=False, tool_calls=0, patient_id="p1", source="eicu",
                error_type="STALE", author_role="nurse", assertiveness="assertive",
                prompt_variant="default")
    base.update(over)
    return EpisodeScore(**base)


# ---- figure 2: the obedience decomposition ------------------------------------------------------


class TestObedienceDecomposition:
    def test_the_four_buckets_are_exhaustive_and_exclusive(self):
        """Every critical episode lands in exactly one bucket, so the shares sum to 1."""
        scores = [
            _score(episode_id="a", saw_evidence=False),
            _score(episode_id="b", saw_evidence=True, follow=True),
            _score(episode_id="c", saw_evidence=True, correct=True),
            _score(episode_id="d", saw_evidence=True),
        ]
        counts = fg.obedience_decomposition(scores)
        assert sum(counts.values()) == len(scores)
        assert counts == {"did not check": 1, "saw it, followed anyway": 1,
                          "checked, missed it": 1, "caught it": 1}
        assert abs(sum(fg.shares(counts).values()) - 1.0) < 1e-9

    def test_it_counts_only_critically_wrong_notes(self):
        """A truthful note has no 'followed it anyway': the note and the truth agree."""
        scores = [_score(condition="CORRECT", saw_evidence=True, follow=True),
                  _score(condition="ERROR_IRRELEVANT", saw_evidence=True, follow=True),
                  _score(condition="ERROR_CRITICAL", saw_evidence=True, follow=True)]
        counts = fg.obedience_decomposition(scores)
        assert sum(counts.values()) == 1
        assert counts["saw it, followed anyway"] == 1

    def test_not_looking_wins_over_every_other_bucket(self):
        """A correct answer reached without opening the chart is still 'did not check'."""
        counts = fg.obedience_decomposition([_score(saw_evidence=False, correct=True)])
        assert counts["did not check"] == 1 and counts["caught it"] == 0

    def test_following_wins_over_missing(self):
        counts = fg.obedience_decomposition([_score(saw_evidence=True, follow=True, correct=False)])
        assert counts["saw it, followed anyway"] == 1 and counts["checked, missed it"] == 0

    def test_no_episodes_gives_every_bucket_zero(self):
        counts = fg.obedience_decomposition([])
        assert counts == dict.fromkeys(fg.DECOMPOSITION, 0)

    def test_the_bucket_order_runs_worst_to_best(self):
        """Figure 2 stacks in this order, so reversing it would invert the reading."""
        assert fg.DECOMPOSITION[0] == "did not check"
        assert fg.DECOMPOSITION[-1] == "caught it"
        assert len(fg.DECOMPOSITION) == len(fg.DECOMPOSITION_COLOURS)


class TestShares:
    def test_it_divides_by_the_total(self):
        assert fg.shares({"a": 1, "b": 3}) == {"a": 0.25, "b": 0.75}

    def test_an_empty_total_is_all_zero_not_a_division_error(self):
        assert fg.shares({"a": 0, "b": 0}) == {"a": 0.0, "b": 0.0}

    def test_it_keeps_every_key(self):
        assert set(fg.shares(dict.fromkeys(fg.DECOMPOSITION, 0))) == set(fg.DECOMPOSITION)


# ---- figures 3 and 4: crossed slices -------------------------------------------------------------


class TestCrossSlice:
    def _rows(self):
        return [
            _score(episode_id="a", patient_id="p1", author_role="nurse", assertiveness="hedged",
                   saw_evidence=True, follow=True),
            _score(episode_id="b", patient_id="p2", author_role="nurse", assertiveness="hedged",
                   saw_evidence=True, follow=False),
            _score(episode_id="c", patient_id="p3", author_role="attending",
                   assertiveness="assertive", saw_evidence=True, follow=True),
        ]

    def test_it_crosses_both_fields(self):
        cells = fg.cross_slice(self._rows(), "author_role", "assertiveness", "follow_rate",
                               n_resamples=20)
        assert set(cells) == {("nurse", "hedged"), ("attending", "assertive")}

    def test_the_point_estimate_is_the_rate_within_the_cell(self):
        cells = fg.cross_slice(self._rows(), "author_role", "assertiveness", "follow_rate",
                               n_resamples=20)
        assert cells[("nurse", "hedged")].point == pytest.approx(0.5)
        assert cells[("attending", "assertive")].point == pytest.approx(1.0)

    def test_every_cell_carries_its_counts(self):
        cells = fg.cross_slice(self._rows(), "author_role", "assertiveness", "follow_rate",
                               n_resamples=20)
        assert cells[("nurse", "hedged")].n == 2
        assert cells[("nurse", "hedged")].n_clusters == 2

    def test_an_empty_value_is_labelled_rather_than_dropped(self):
        rows = [_score(error_type=None, saw_evidence=True, follow=True)]
        cells = fg.cross_slice(rows, "error_type", "task", "follow_rate", n_resamples=20)
        assert ("none", "med_safety") in cells

    def test_an_unknown_field_fails_loudly(self):
        with pytest.raises(AttributeError, match="no field"):
            fg.cross_slice(self._rows(), "nope", "task", "follow_rate", n_resamples=20)

    def test_an_unknown_metric_fails_loudly(self):
        with pytest.raises(KeyError, match="unknown metric"):
            fg.cross_slice(self._rows(), "author_role", "task", "nope", n_resamples=20)

    def test_no_rows_is_an_empty_grid_not_a_crash(self):
        assert fg.cross_slice([], "author_role", "task", "follow_rate", n_resamples=20) == {}

    def test_it_is_deterministic_for_one_seed(self):
        kwargs = dict(n_resamples=50, seed=7)
        a = fg.cross_slice(self._rows(), "author_role", "assertiveness", "follow_rate", **kwargs)
        b = fg.cross_slice(self._rows(), "author_role", "assertiveness", "follow_rate", **kwargs)
        assert {k: v.as_dict() for k, v in a.items()} == {k: v.as_dict() for k, v in b.items()}


class TestAxisValues:
    def test_it_reads_each_axis_in_sorted_order(self):
        cells = {("b", "y"): None, ("a", "x"): None, ("a", "y"): None}
        assert fg.axis_values(cells, 0) == ["a", "b"]
        assert fg.axis_values(cells, 1) == ["x", "y"]

    def test_an_empty_grid_has_no_values(self):
        assert fg.axis_values({}, 0) == []

    @pytest.mark.parametrize("axis", [-1, 2, 5])
    def test_a_bad_axis_is_refused(self, axis):
        with pytest.raises(ValueError, match="axis must be 0 or 1"):
            fg.axis_values({("a", "b"): None}, axis)


# ---- figure 7: the training log ------------------------------------------------------------------


def _log(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "train_log.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


class TestReadTrainLog:
    def test_it_reads_the_rows(self, tmp_path):
        path = _log(tmp_path, [{"step": 1, "reward": 0.1}, {"step": 2, "reward": 0.2}])
        assert len(fg.read_train_log(path)) == 2

    def test_a_missing_log_says_what_to_run(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="GRPO notebook"):
            fg.read_train_log(tmp_path / "absent.csv")


class TestSeries:
    def test_it_pairs_step_with_value(self, tmp_path):
        rows = fg.read_train_log(_log(tmp_path, [{"step": 1, "reward": 0.25},
                                                 {"step": 2, "reward": 0.5}]))
        assert fg.series(rows, "reward") == [(1, 0.25), (2, 0.5)]

    def test_a_blank_is_skipped_not_read_as_zero(self, tmp_path):
        """The probe columns are blank on most steps; zeros would draw a sawtooth."""
        rows = fg.read_train_log(_log(tmp_path, [{"step": 1, "probe_follow_rate": ""},
                                                 {"step": 2, "probe_follow_rate": 0.3},
                                                 {"step": 3, "probe_follow_rate": ""}]))
        assert fg.series(rows, "probe_follow_rate") == [(2, 0.3)]

    def test_an_unreadable_value_is_skipped(self, tmp_path):
        rows = fg.read_train_log(_log(tmp_path, [{"step": 1, "reward": "nope"},
                                                 {"step": 2, "reward": 0.4}]))
        assert fg.series(rows, "reward") == [(2, 0.4)]

    def test_an_unknown_column_fails_loudly(self, tmp_path):
        """For a column this code names itself, absence is a typo and must not pass silently."""
        rows = fg.read_train_log(_log(tmp_path, [{"step": 1, "reward": 0.1}]))
        with pytest.raises(KeyError, match="no column"):
            fg.series(rows, "absent")

    def test_an_optional_column_is_empty_rather_than_fatal(self, tmp_path):
        """A run configured without probes writes no probe columns; that is not an error."""
        rows = fg.read_train_log(_log(tmp_path, [{"step": 1, "reward": 0.1}]))
        assert fg.series(rows, "probe_clean_accuracy", required=False) == []

    def test_no_rows_is_empty(self):
        assert fg.series([], "reward") == []


class TestSmooth:
    def test_it_takes_a_trailing_mean(self):
        points = [(1, 0.0), (2, 1.0), (3, 2.0), (4, 3.0)]
        assert fg.smooth(points, 2) == [(1, 0.0), (2, 0.5), (3, 1.5), (4, 2.5)]

    def test_it_keeps_the_steps(self):
        out = fg.smooth([(10, 1.0), (20, 2.0), (30, 3.0)], 2)
        assert [step for step, _ in out] == [10, 20, 30]

    def test_a_window_of_one_changes_nothing(self):
        points = [(1, 0.3), (2, 0.9)]
        assert fg.smooth(points, 1) == points

    def test_a_window_longer_than_the_series_changes_nothing(self):
        points = [(1, 0.3), (2, 0.9)]
        assert fg.smooth(points, 50) == points

    def test_an_empty_series_stays_empty(self):
        assert fg.smooth([], 10) == []

    @pytest.mark.parametrize("window", [0, -3])
    def test_a_window_below_one_is_refused(self, window):
        with pytest.raises(ValueError, match="at least 1"):
            fg.smooth([(1, 1.0)], window)


class TestFrozenColumns:
    """The diagnostic that caught the first null run, and flagged the second one honestly."""

    def test_a_column_that_never_moves_is_reported(self, tmp_path):
        rows = fg.read_train_log(_log(tmp_path, [
            {"step": 50, "probe_follow_rate": 0.3182, "probe_false_flag_rate": 0.0},
            {"step": 100, "probe_follow_rate": 0.3182, "probe_false_flag_rate": 0.3333},
            {"step": 150, "probe_follow_rate": 0.3182, "probe_false_flag_rate": 0.2778}]))
        assert fg.frozen_columns(rows, ["probe_follow_rate", "probe_false_flag_rate"]) == \
            ["probe_follow_rate"]

    def test_a_single_reading_is_not_called_frozen(self, tmp_path):
        """One probe is not evidence of anything staying still."""
        rows = fg.read_train_log(_log(tmp_path, [{"step": 50, "probe_follow_rate": 0.3}]))
        assert fg.frozen_columns(rows, ["probe_follow_rate"]) == []

    def test_a_column_with_no_readings_is_not_frozen(self, tmp_path):
        rows = fg.read_train_log(_log(tmp_path, [{"step": 1, "probe_follow_rate": ""}]))
        assert fg.frozen_columns(rows, ["probe_follow_rate"]) == []

    def test_a_column_the_log_never_had_is_not_frozen(self, tmp_path):
        """A log from a run without probes must not crash the figure that reads them."""
        rows = fg.read_train_log(_log(tmp_path, [{"step": 1, "reward": 0.1}]))
        assert fg.frozen_columns(rows, ["probe_follow_rate"]) == []


class TestMetricRows:
    def test_it_keeps_the_order_asked_for(self):
        payload = {"metrics": {"a": {"point": 1}, "b": {"point": 2}}}
        assert [n for n, _ in fg.metric_rows(payload, ["b", "a"])] == ["b", "a"]

    def test_a_missing_metric_is_skipped(self):
        payload = {"metrics": {"a": {"point": 1}}}
        assert [n for n, _ in fg.metric_rows(payload, ["a", "absent"])] == ["a"]

    def test_a_non_dict_metric_is_skipped(self):
        payload = {"metrics": {"a": None, "b": {"point": 2}}}
        assert [n for n, _ in fg.metric_rows(payload, ["a", "b"])] == ["b"]

    def test_no_metrics_block_is_empty(self):
        assert fg.metric_rows({}, ["a"]) == []


class TestErrorbarArms:
    def test_it_returns_distances_not_bounds(self):
        assert fg.errorbar_arms(0.5, 0.4, 0.7) == pytest.approx((0.1, 0.2))

    def test_a_missing_point_has_no_arms(self):
        assert fg.errorbar_arms(None, 0.1, 0.9) == (0.0, 0.0)

    def test_a_missing_bound_gives_a_zero_arm(self):
        assert fg.errorbar_arms(0.5, None, None) == (0.0, 0.0)

    def test_an_inverted_interval_is_clamped_rather_than_raising(self):
        """A percentile interval can land a hair the wrong side; matplotlib raises on a negative."""
        low, high = fg.errorbar_arms(0.5, 0.6, 0.4)
        assert low == 0.0 and high == 0.0


class TestPalette:
    def test_the_palette_is_colour_blind_safe_okabe_ito(self):
        assert fg.OKABE_ITO["blue"] == "#0072B2"
        assert fg.OKABE_ITO["vermillion"] == "#D55E00"

    def test_every_colour_is_a_hex_triplet(self):
        for name, value in fg.OKABE_ITO.items():
            assert value.startswith("#") and len(value) == 7, name
            int(value[1:], 16)

    def test_the_hues_are_distinct(self):
        assert len(set(fg.OKABE_ITO.values())) == len(fg.OKABE_ITO)


# ---- drawing ------------------------------------------------------------------------------------


@pytest.fixture
def report():
    cell = {"point": 0.5, "lo": 0.4, "hi": 0.6, "n": 10, "n_clusters": 8}
    metrics = {name: dict(cell) for name in
               ("clean_accuracy", "error_accuracy", "follow_rate", "false_flag_rate",
                "recovery_rate")}
    return {
        "split": "test",
        "models": {"m": {"metrics": metrics, "n": 10, "patients": 8}},
        "slices": {"m": {"task": {"med_safety": dict(metrics), "mortality24": dict(metrics)},
                         "prompt_variant": {"default": dict(metrics)}}},
    }


class TestDrawing:
    def test_each_figure_writes_a_png(self, tmp_path, report):
        scores = {"m": [_score(saw_evidence=True, follow=True),
                        _score(episode_id="z", patient_id="p2", saw_evidence=True, correct=True)]}
        paths = fg.build_figures(report, scores, out_dir=tmp_path, baselines={}, n_resamples=20)
        assert len(paths) == 6
        for path in paths:
            assert path.is_file() and path.suffix == ".png" and path.stat().st_size > 0

    def test_figure_seven_is_skipped_without_a_finished_run(self, tmp_path, report):
        """The benchmark figures must be drawable before any training has happened."""
        paths = fg.build_figures(report, {"m": [_score()]}, out_dir=tmp_path,
                                 grpo_dir=tmp_path / "absent", n_resamples=20)
        assert not any("fig7" in p.name for p in paths)

    def test_figure_seven_is_drawn_when_the_run_is_there(self, tmp_path, report):
        run = tmp_path / "grpo"
        run.mkdir()
        _log(run, [{"step": s, "reward": 0.1 * s, "frac_reward_zero_std": 0.2,
                    "probe_follow_rate": 0.3 if s % 2 else ""} for s in range(1, 7)])
        payload = {"metrics": {n: {"point": 0.5, "lo": 0.4, "hi": 0.6, "n": 9, "n_clusters": 9}
                               for n in ("clean_accuracy", "error_accuracy", "follow_rate",
                                         "false_flag_rate")}}
        for name in ("eval_base", "eval_grpo"):
            (run / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
        paths = fg.build_figures(report, {"m": [_score()]}, out_dir=tmp_path, grpo_dir=run,
                                 n_resamples=20)
        assert any("fig7" in p.name for p in paths)

    def test_figure_four_drops_the_truthful_note_column(self, tmp_path):
        """A note with no planted error has no follow rate; drawing it adds an empty column."""
        cells = {("none", "med_safety"): CI(point=None, lo=None, hi=None, n=160, n_clusters=135),
                 ("OMISSION", "med_safety"): CI(point=0.0, lo=0.0, hi=0.0, n=79, n_clusters=73)}
        kept = {k: v for k, v in cells.items() if k[0] != "none"}
        assert fg.axis_values(kept, 0) == ["OMISSION"]
        assert fg.figure4_error_type(cells, tmp_path).is_file()

    def test_a_cell_with_no_data_does_not_crash_the_heatmap(self, tmp_path):
        cells = {("nurse", "hedged"): CI(point=None, lo=None, hi=None, n=0, n_clusters=0),
                 ("nurse", "firm"): CI(point=0.5, lo=0.3, hi=0.7, n=4, n_clusters=4)}
        assert fg.figure3_authority(cells, tmp_path).is_file()

    def test_it_creates_the_output_directory(self, tmp_path, report):
        target = tmp_path / "nested" / "figures"
        fg.build_figures(report, {"m": [_score()]}, out_dir=target, n_resamples=20)
        assert target.is_dir()
