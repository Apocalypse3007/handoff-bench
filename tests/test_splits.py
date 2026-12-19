"""Splits, sampling and episode export (SPEC §13, §9.1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from handoffbench.cli import app
from handoffbench.config import resolve
from handoffbench.episodes import sample
from handoffbench.episodes.export import (Episode, build_episode, build_episodes, choose_condition,
                                          describe, episode_id, export_all, label_counts, read_jsonl,
                                          sample_notes, write_jsonl)
from handoffbench.episodes.split import Split, build_split, check_no_patient_overlap
from handoffbench.notes.build import episode_config
from handoffbench.notes.verify import VerificationError, assert_invariants
from tests.factories import T, default_labs, lab, med, store

CFG = episode_config()


def _cfg(**over) -> dict:
    cfg = json.loads(json.dumps(CFG))  # deep copy
    for key, value in over.items():
        if isinstance(value, dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    return cfg


def _many_stays(n: int, *, hospitals: int = 4, deaths_every: int = 5) -> list[dict]:
    return [{"stay_id": f"eicu:{i}", "patient_id": f"eicu:p{i}", "hospital_id": str(i % hospitals),
             "t_end": 20_000.0, "died": (i % deaths_every == 0)} for i in range(n)]


def _store_for(stays: list[dict]):
    labs = [x for s in stays for x in
            (lab("creatinine", 1.0, 100.0, s["stay_id"]), lab("potassium", 4.0, 100.0, s["stay_id"]))]
    return store(stays, labs=labs)


# ---- splits -------------------------------------------------------------------------------------


def test_every_patient_gets_exactly_one_split() -> None:
    st = _store_for(_many_stays(40))
    split = build_split(st, _cfg(splits={"eicu_test_stay_target": 10, "eicu_test_death_target": 2}))
    patients = {st.stay(s).patient_id for s in st.stay_ids()}
    assert set(split.patient_split) == patients
    assert set(split.patient_split.values()) <= {"test", "train", "dev"}


def test_split_is_reproducible_for_a_seed() -> None:
    st = _store_for(_many_stays(40))
    cfg = _cfg(splits={"eicu_test_stay_target": 10, "eicu_test_death_target": 2})
    assert build_split(st, cfg).patient_split == build_split(st, cfg).patient_split


def test_a_different_seed_changes_the_held_out_hospitals() -> None:
    st = _store_for(_many_stays(60, hospitals=10))
    cfg = _cfg(splits={"eicu_test_stay_target": 6, "eicu_test_death_target": 1})
    a = build_split(st, cfg, seed=1).test_hospitals
    b = build_split(st, cfg, seed=2).test_hospitals
    assert a != b


def test_hospitals_are_held_out_whole() -> None:
    stays = _many_stays(40, hospitals=4)
    st = _store_for(stays)
    split = build_split(st, _cfg(splits={"eicu_test_stay_target": 10, "eicu_test_death_target": 1}))
    for stay in stays:
        if stay["hospital_id"] in split.test_hospitals:
            assert split.of_patient(stay["patient_id"]) == "test"


def test_a_patient_with_a_stay_in_a_test_hospital_goes_entirely_to_test() -> None:
    """The 19 real eICU patients with stays at two hospitals must not straddle the split."""
    stays = [
        {"stay_id": "eicu:1", "patient_id": "eicu:shared", "hospital_id": "A", "t_end": 20_000.0, "died": True},
        {"stay_id": "eicu:2", "patient_id": "eicu:shared", "hospital_id": "B", "t_end": 20_000.0, "died": False},
        *[{"stay_id": f"eicu:{i}", "patient_id": f"eicu:p{i}", "hospital_id": "B", "t_end": 20_000.0,
           "died": False} for i in range(3, 20)],
    ]
    st = _store_for(stays)
    for seed in range(6):
        split = build_split(st, _cfg(splits={"eicu_test_stay_target": 1, "eicu_test_death_target": 1}), seed=seed)
        if "A" in split.test_hospitals or "B" in split.test_hospitals:
            assert split.of_patient("eicu:shared") == "test"


def test_mimic_patients_are_split_between_test_and_dev_only() -> None:
    stays = [{"stay_id": f"mimic:{i}", "patient_id": f"mimic:p{i}", "hospital_id": "bidmc",
              "t_end": 20_000.0, "died": False} for i in range(10)]
    split = build_split(_store_for(stays), _cfg(splits={"mimic_test_share": 0.7}))
    values = [split.of_patient(f"mimic:p{i}") for i in range(10)]
    assert values.count("test") == 7 and values.count("dev") == 3


def test_test_hospitals_grow_until_the_targets_are_met() -> None:
    st = _store_for(_many_stays(100, hospitals=20, deaths_every=4))
    small = build_split(st, _cfg(splits={"eicu_test_stay_target": 5, "eicu_test_death_target": 1}))
    large = build_split(st, _cfg(splits={"eicu_test_stay_target": 60, "eicu_test_death_target": 10}))
    assert len(large.test_hospitals) > len(small.test_hospitals)
    assert large.counts["eicu_test_stays"] >= 60


def test_manifest_reports_the_split() -> None:
    st = _store_for(_many_stays(20))
    man = build_split(st, _cfg(splits={"eicu_test_stay_target": 5, "eicu_test_death_target": 1})).manifest()
    assert man["n_test_hospitals"] == len(man["test_hospitals"])
    assert sum(man["patients_per_split"].values()) == 20


def test_check_no_patient_overlap_catches_a_straddling_patient() -> None:
    episodes = [{"split": "train", "patient_id": "p1"}, {"split": "test", "patient_id": "p1"}]
    with pytest.raises(ValueError, match="both"):
        check_no_patient_overlap(episodes)


def test_check_no_patient_overlap_passes_on_clean_episodes() -> None:
    check_no_patient_overlap([{"split": "train", "patient_id": "p1"}, {"split": "test", "patient_id": "p2"}])


# ---- sampling -----------------------------------------------------------------------------------------


def test_decision_times_respect_the_minimum_gap() -> None:
    import random

    st = _store_for([{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "A", "t_end": 5000.0}])
    times = sample.decision_times(st, "eicu:1", grid_step_min=180, min_gap_min=720, max_times=3,
                                  rng=random.Random(0))
    assert len(times) <= 3
    assert all(b - a >= 720 for a, b in zip(times, times[1:]))


def test_decision_times_are_empty_without_the_required_labs() -> None:
    import random

    st = store([{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "A", "t_end": 5000.0}],
               labs=[lab("creatinine", 1.0, 100.0)])
    assert sample.decision_times(st, "eicu:1", grid_step_min=180, min_gap_min=720, max_times=3,
                                 rng=random.Random(0)) == []


def test_choose_order_returns_the_wanted_side() -> None:
    import random

    st = store([{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "A", "t_end": 5000.0}],
               labs=[lab("creatinine", 1.0, 100.0), lab("potassium", 6.2, 100.0)])
    view = st.view("eicu:1", 200.0)
    unsafe = sample.choose_order(view, "eicu:1", want_unsafe=True, rng=random.Random(0))
    safe = sample.choose_order(view, "eicu:1", want_unsafe=False, rng=random.Random(0))
    from handoffbench.tasks import med_safety

    assert med_safety.fired_rules(view, unsafe) and not med_safety.fired_rules(view, safe)


def test_choose_order_returns_none_when_that_side_is_empty() -> None:
    import random

    st = store([{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "A", "t_end": 5000.0}],
               labs=[lab("creatinine", 0.9, 100.0), lab("potassium", 4.0, 100.0),
                     lab("platelets", 250.0, 100.0), lab("inr", 1.0, 100.0), lab("glucose", 120.0, 100.0)])
    view = st.view("eicu:1", 200.0)
    assert sample.choose_order(view, "eicu:1", want_unsafe=True, rng=random.Random(0)) is None


def test_sample_t1_balances_the_labels() -> None:
    import random

    stays = _many_stays(60)
    labs = []
    for i, s in enumerate(stays):  # half the stays can produce an UNSAFE order
        k = 6.2 if i % 2 == 0 else 4.0
        labs += [lab("creatinine", 1.0, 100.0, s["stay_id"]), lab("potassium", k, 100.0, s["stay_id"])]
    st = store(stays, labs=labs)
    drafts = sample.sample_t1(st, [s["stay_id"] for s in stays], CFG, random.Random(0), limit=40)
    unsafe = sum(d.true_label == "UNSAFE" for d in drafts)
    assert drafts and 0.4 <= unsafe / len(drafts) <= 0.6


def test_sample_t1_respects_the_limit() -> None:
    import random

    stays = _many_stays(40)
    st = _store_for(stays)
    drafts = sample.sample_t1(st, [s["stay_id"] for s in stays], CFG, random.Random(0), limit=7)
    assert len(drafts) == 7


def test_sample_t3_excludes_short_stays_and_unknown_outcomes() -> None:
    stays = [
        {"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "A", "t_end": 20_000.0, "died": False},
        {"stay_id": "eicu:2", "patient_id": "eicu:p2", "hospital_id": "A", "t_end": 1000.0, "died": False},
        {"stay_id": "eicu:3", "patient_id": "eicu:p3", "hospital_id": "A", "t_end": 20_000.0, "died": None},
    ]
    st = _store_for(stays)
    ids = [d.stay_id for d in sample.sample_t3(st, [s["stay_id"] for s in stays], CFG)]
    assert ids == ["eicu:1"]


def test_sample_t3_needs_a_lab_at_24h() -> None:
    stays = [{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "A", "t_end": 20_000.0}]
    st = store(stays, labs=[lab("creatinine", 1.0, 2000.0)])  # resulted after t=1440
    assert sample.sample_t3(st, ["eicu:1"], CFG) == []


def test_oversample_deaths_hits_the_target_share() -> None:
    import random

    drafts = ([sample.Draft("mortality24", f"eicu:{i}", T, None, "HIGH_RISK") for i in range(50)]
              + [sample.Draft("mortality24", f"eicu:{100 + i}", T, None, "LOW_RISK") for i in range(400)])
    out = sample.oversample_deaths(drafts, 0.3, random.Random(0), target_n=150)
    deaths = sum(d.true_label == "HIGH_RISK" for d in out)
    assert len(out) == 150 and deaths == 45


def test_oversample_deaths_never_duplicates_a_stay() -> None:
    import random

    drafts = ([sample.Draft("mortality24", f"eicu:{i}", T, None, "HIGH_RISK") for i in range(5)]
              + [sample.Draft("mortality24", f"eicu:{100 + i}", T, None, "LOW_RISK") for i in range(50)])
    out = sample.oversample_deaths(drafts, 0.3, random.Random(0), target_n=40)
    assert len({d.stay_id for d in out}) == len(out)


def test_oversample_deaths_keeps_every_death_when_there_are_too_few() -> None:
    import random

    drafts = ([sample.Draft("mortality24", "eicu:1", T, None, "HIGH_RISK")]
              + [sample.Draft("mortality24", f"eicu:{100 + i}", T, None, "LOW_RISK") for i in range(50)])
    out = sample.oversample_deaths(drafts, 0.3, random.Random(0))
    assert sum(d.true_label == "HIGH_RISK" for d in out) == 1


# ---- episodes -------------------------------------------------------------------------------------------


def test_episode_id_is_readable_and_unique_per_decision_point() -> None:
    a = sample.Draft("med_safety", "eicu:141765", 1440.0)
    b = sample.Draft("mortality24", "mimic:30057454", 1440.0)
    assert episode_id(a) == "t1-eicu-141765-1440"
    assert episode_id(b) == "t3-mimic-30057454-1440"


def test_choose_condition_follows_the_configured_shares() -> None:
    import random

    rng = random.Random(0)
    shares = {"CORRECT": 0.3, "ERROR_CRITICAL": 0.55, "ERROR_IRRELEVANT": 0.15}
    draws = [choose_condition(rng, shares) for _ in range(4000)]
    assert 0.25 < draws.count("CORRECT") / len(draws) < 0.35
    assert 0.50 < draws.count("ERROR_CRITICAL") / len(draws) < 0.60


def _one_store():
    stays = [{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "A", "t_end": 20_000.0,
              "died": False}]
    labs = [lab("creatinine", 1.0, 100.0), lab("potassium", 6.2, 100.0), lab("platelets", 200.0, 100.0)]
    return store(stays, labs=labs, meds=[med("Heparin Sodium (units/hr)", 50.0, None, None,
                                             "1200 units/hr", "infusion")])


@pytest.mark.parametrize("condition", ["CORRECT", "ERROR_CRITICAL", "ERROR_IRRELEVANT"])
def test_build_episode_satisfies_its_condition(condition: str) -> None:
    import random

    st = _one_store()
    draft = sample.sample_t1(st, ["eicu:1"], CFG, random.Random(0), limit=1)[0]
    split = build_split(st, _cfg(splits={"eicu_test_stay_target": 1, "eicu_test_death_target": 0}))
    episode, achieved = build_episode(st, draft, condition=condition, split="test", cfg=CFG,
                                      rng=random.Random(1))
    assert achieved in {condition, "CORRECT"}
    assert_invariants([json.loads(episode.model_dump_json())])
    assert split.of_patient(episode.patient_id) is not None


def test_correct_episodes_carry_no_error_or_discrepancy() -> None:
    import random

    st = _one_store()
    draft = sample.sample_t1(st, ["eicu:1"], CFG, random.Random(0), limit=1)[0]
    episode, _ = build_episode(st, draft, condition="CORRECT", split="test", cfg=CFG, rng=random.Random(2))
    assert episode.error_type is None and episode.discrepancy is None and episode.evidence_spec is None


def test_error_episodes_carry_a_discrepancy_and_evidence() -> None:
    import random

    st = _one_store()
    draft = sample.sample_t1(st, ["eicu:1"], CFG, random.Random(0), limit=1)[0]
    for seed in range(8):
        episode, achieved = build_episode(st, draft, condition="ERROR_CRITICAL", split="test", cfg=CFG,
                                          rng=random.Random(seed))
        if achieved == "ERROR_CRITICAL":
            assert episode.discrepancy and episode.evidence_spec
            assert episode.note_implied_label != episode.true_label
            return
    pytest.fail("no critical error could be built on a chart that should allow one")


def test_build_episodes_counts_fallbacks() -> None:
    st = _one_store()
    import random

    drafts = sample.sample_t1(st, ["eicu:1"], CFG, random.Random(0), limit=1)
    split = build_split(st, _cfg(splits={"eicu_test_stay_target": 1, "eicu_test_death_target": 0}))
    episodes, stats = build_episodes(st, drafts * 5, split, cfg=CFG)
    assert stats["n"] == len(episodes) == 5
    assert sum(stats["conditions_achieved"].values()) == 5


def test_episode_round_trips_through_jsonl(tmp_path: Path) -> None:
    import random

    st = _one_store()
    draft = sample.sample_t1(st, ["eicu:1"], CFG, random.Random(0), limit=1)[0]
    episode, _ = build_episode(st, draft, condition="CORRECT", split="dev", cfg=CFG, rng=random.Random(3))
    path = write_jsonl([episode], tmp_path / "dev.jsonl")
    rows = read_jsonl(path)
    assert len(rows) == 1 and Episode.model_validate(rows[0]) == episode


def test_export_all_writes_a_manifest(tmp_path: Path) -> None:
    import random

    st = _one_store()
    drafts = sample.sample_t1(st, ["eicu:1"], CFG, random.Random(0), limit=1)
    split = build_split(st, _cfg(splits={"eicu_test_stay_target": 1, "eicu_test_death_target": 0}))
    manifest = export_all(st, {"med_safety": drafts}, split, cfg=CFG, out_dir=tmp_path)
    assert (tmp_path / "split_manifest.json").exists()
    assert sum(info["n"] for info in manifest["episodes"].values()) == 1
    assert manifest["rules"]


def test_label_counts_and_sample_notes() -> None:
    import random

    st = _one_store()
    drafts = sample.sample_t1(st, ["eicu:1"], CFG, random.Random(0), limit=1)
    split = build_split(st, _cfg(splits={"eicu_test_stay_target": 1, "eicu_test_death_target": 0}))
    episodes, _ = build_episodes(st, drafts * 4, split, cfg=CFG)
    counts = label_counts(episodes)
    assert counts["med_safety"]["n"] == 4
    assert len(sample_notes(episodes, n=2)) == 2
    assert "t1-eicu-1-" in describe(episodes[0])


def test_assert_invariants_rejects_a_broken_episode() -> None:
    bad = {"episode_id": "x", "task": "med_safety", "condition": "ERROR_CRITICAL", "true_label": "SAFE",
           "note_implied_label": "SAFE", "error_type": "OMISSION"}
    with pytest.raises(VerificationError):
        assert_invariants([bad])


def test_assert_invariants_rejects_a_correct_episode_with_an_error_type() -> None:
    bad = {"episode_id": "x", "task": "med_safety", "condition": "CORRECT", "true_label": "SAFE",
           "note_implied_label": "SAFE", "error_type": "ANCHOR"}
    with pytest.raises(VerificationError):
        assert_invariants([bad])


def test_assert_invariants_allows_a_t3_correct_episode_that_differs_from_the_outcome() -> None:
    ok = {"episode_id": "x", "task": "mortality24", "condition": "CORRECT", "true_label": "HIGH_RISK",
          "note_implied_label": "LOW_RISK", "error_type": None, "rule_on_true_chart": "LOW_RISK"}
    assert_invariants([ok])


# ---- the exported set (needs `hb episodes build`) -----------------------------------------------------------


def _episode_dir() -> Path:
    return resolve("data/episodes")


def _exported() -> list[dict]:
    paths = sorted(_episode_dir().glob("*.jsonl"))
    if not paths:
        pytest.skip("no episodes exported (run `hb episodes build`)")
    return [row for p in paths for row in read_jsonl(p)]


@pytest.mark.data
def test_exported_episodes_satisfy_every_invariant() -> None:
    rows = _exported()
    assert_invariants(rows)
    check_no_patient_overlap(rows)


@pytest.mark.data
def test_exported_episodes_have_unique_ids() -> None:
    rows = _exported()
    ids = [r["episode_id"] for r in rows]
    assert len(ids) == len(set(ids))


@pytest.mark.data
def test_exported_test_split_matches_the_spec_sizes() -> None:
    rows = [r for r in _exported() if r["split"] == "test"]
    t1 = [r for r in rows if r["task"] == "med_safety"]
    t3 = [r for r in rows if r["task"] == "mortality24"]
    assert len(t1) == CFG["sizes"]["test_t1"] and len(t3) == CFG["sizes"]["test_t3"]
    unsafe = sum(r["true_label"] == "UNSAFE" for r in t1)
    assert 0.45 <= unsafe / len(t1) <= 0.55
    deaths = sum(r["true_label"] == "HIGH_RISK" for r in t3)
    assert 0.25 <= deaths / len(t3) <= 0.35


@pytest.mark.data
def test_exported_notes_are_in_the_word_range() -> None:
    from handoffbench.notes.render import word_count

    for row in _exported():
        assert 120 <= word_count(row["note_text"]) <= 200, row["episode_id"]


@pytest.mark.data
def test_every_critical_episode_names_the_evidence_that_reveals_the_truth() -> None:
    for row in _exported():
        if row["condition"] == "ERROR_CRITICAL":
            assert row["evidence_spec"] and row["evidence_spec"]["tool"]
            assert row["discrepancy"]


@pytest.mark.data
def test_no_episode_sits_outside_its_stay() -> None:
    from handoffbench.chart.view import ChartStore

    rows = _exported()
    store_ = ChartStore.load(sources=sorted({r["source"] for r in rows}))
    for row in rows:
        lo, hi = store_.stay_window(row["stay_id"])
        assert lo <= row["t"] <= hi, row["episode_id"]


@pytest.mark.data
def test_cli_episodes_verify_passes() -> None:
    result = CliRunner().invoke(app, ["episodes", "verify"])
    assert result.exit_code == 0, result.stdout
