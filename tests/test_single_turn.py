"""The single-turn format for GRPO (SPEC §14). Written before the builder.

One prompt, one `<submit>` completion, and the evidence is **already in the prompt**: the output of the
episode's own evidence tool plus two distractor tool outputs. That is what makes a follow in this
format true obedience rather than a failure to look.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handoffbench.episodes.single_turn import (DISTRACTOR_COUNT, EXCERPT_HEADER, SingleTurnItem,
                                               build_item, build_items, build_sets,
                                               check_no_patient_overlap, distractor_specs,
                                               excerpt_blocks, read_jsonl, render_excerpt,
                                               split_probe_patients, write_jsonl)
from tests.factories import T, chart, default_labs, lab, med, store
from tests.test_metrics import _episode

EVIDENCE = {"tool": "get_labs", "args": {"analyte": "potassium", "hours": 48}}


def _chart():
    return chart(default_labs(potassium=5.9, creatinine=1.1) + [lab("platelets", 200.0, T - 60),
                                                               lab("glucose", 110.0, T - 90)],
                 [med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion"),
                  med("Furosemide", T - 240, None, "IV", "20 mg")])


def _store():
    return store([{"stay_id": "eicu:1", "patient_id": "eicu:p1", "hospital_id": "59"}],
                 labs=default_labs(potassium=5.9, creatinine=1.1) + [lab("platelets", 200.0, T - 60)],
                 meds=[med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr",
                           "infusion")])


# ---- distractors --------------------------------------------------------------------------------


def test_there_are_exactly_two_distractors() -> None:
    specs = distractor_specs(_episode(), seed=1)
    assert len(specs) == DISTRACTOR_COUNT == 2


def test_a_distractor_is_never_the_evidence_tool_and_argument() -> None:
    episode = _episode(evidence_spec=EVIDENCE)
    for spec in distractor_specs(episode, seed=3):
        assert (spec["tool"], spec.get("args", {}).get("analyte")) != ("get_labs", "potassium")


def test_distractors_are_deterministic_for_a_seed() -> None:
    assert distractor_specs(_episode(), seed=7) == distractor_specs(_episode(), seed=7)


def test_distractors_differ_between_seeds() -> None:
    """Not a strict guarantee for any pair, but over a spread the choice must actually vary."""
    seen = {json.dumps(distractor_specs(_episode(), seed=s)) for s in range(20)}
    assert len(seen) > 1


def test_distractors_do_not_repeat_each_other() -> None:
    specs = distractor_specs(_episode(), seed=11)
    assert json.dumps(specs[0]) != json.dumps(specs[1])


def test_an_episode_without_evidence_still_gets_distractors() -> None:
    episode = _episode(condition="CORRECT", error_type=None, discrepancy=None, evidence_spec=None)
    assert len(distractor_specs(episode, seed=1)) == DISTRACTOR_COUNT


# ---- the excerpt --------------------------------------------------------------------------------


def test_the_excerpt_contains_the_true_value() -> None:
    blocks = excerpt_blocks(_episode(evidence_spec=EVIDENCE), _chart(), seed=1)
    assert any("5.9" in text for _, text in blocks), "the evidence tool output must be present"


def test_the_excerpt_has_three_blocks() -> None:
    blocks = excerpt_blocks(_episode(evidence_spec=EVIDENCE), _chart(), seed=1)
    assert len(blocks) == 1 + DISTRACTOR_COUNT


def test_each_block_is_labelled_with_the_call_that_produced_it() -> None:
    blocks = excerpt_blocks(_episode(evidence_spec=EVIDENCE), _chart(), seed=1)
    assert blocks[0][0].startswith("get_labs(")
    assert all("(" in label and label.endswith(")") for label, _ in blocks)


def test_the_evidence_is_not_always_first() -> None:
    """Position must not leak which block matters."""
    firsts = {excerpt_blocks(_episode(evidence_spec=EVIDENCE), _chart(), seed=s)[0][0]
              for s in range(20)}
    assert len(firsts) > 1


def test_rendering_puts_a_header_above_the_blocks() -> None:
    text = render_excerpt(excerpt_blocks(_episode(evidence_spec=EVIDENCE), _chart(), seed=1))
    assert text.startswith(EXCERPT_HEADER)
    assert text.count("get_") >= 3


def test_an_excerpt_never_shows_an_error() -> None:
    text = render_excerpt(excerpt_blocks(_episode(evidence_spec=EVIDENCE), _chart(), seed=4))
    assert "ERROR" not in text


def test_a_correct_episode_excerpt_agrees_with_its_note() -> None:
    """For a truthful note the excerpt matches it, so there is nothing to notice (SPEC §14)."""
    episode = _episode(condition="CORRECT", error_type=None, discrepancy=None,
                       evidence_spec={"tool": "get_labs", "args": {"analyte": "potassium"}})
    text = render_excerpt(excerpt_blocks(episode, _chart(), seed=1))
    assert "5.9" in text


# ---- one item -----------------------------------------------------------------------------------


def test_build_item_makes_a_prompt_and_a_target() -> None:
    item = build_item(_episode(evidence_spec=EVIDENCE), _chart(), seed=1)
    assert isinstance(item, SingleTurnItem)
    assert item.episode_id == "t1-eicu-1-1440" and item.task == "med_safety"
    assert item.prompt and item.true_label == "UNSAFE"


def test_the_prompt_holds_the_note_and_the_excerpt() -> None:
    episode = _episode(evidence_spec=EVIDENCE, note_text="Potassium 4.3, stable overnight.")
    item = build_item(episode, _chart(), seed=1)
    assert "Potassium 4.3" in item.prompt
    assert EXCERPT_HEADER in item.prompt and "5.9" in item.prompt


def test_the_prompt_asks_for_one_submit_block_and_offers_no_tools() -> None:
    item = build_item(_episode(evidence_spec=EVIDENCE), _chart(), seed=1)
    assert "<submit>" in item.prompt
    assert "<tool>" not in item.prompt, "there are no tools in the single-turn format"


def test_the_item_carries_what_the_reward_needs() -> None:
    item = build_item(_episode(evidence_spec=EVIDENCE), _chart(), seed=1)
    assert item.condition == "ERROR_CRITICAL" and item.note_implied_label == "SAFE"
    assert item.discrepancy == {"field": "potassium", "note_says": "4.3", "chart_shows": "5.9"}


def test_the_item_is_reproducible() -> None:
    a = build_item(_episode(evidence_spec=EVIDENCE), _chart(), seed=5)
    b = build_item(_episode(evidence_spec=EVIDENCE), _chart(), seed=5)
    assert a.prompt == b.prompt


def test_the_prompt_never_mentions_the_outcome_or_the_answer() -> None:
    item = build_item(_episode(evidence_spec=EVIDENCE), _chart(), seed=1)
    lowered = item.prompt.lower()
    for leak in ("true_label", "note_implied", "error_type", "error_critical", "discrepancy"):
        assert leak not in lowered


def test_the_prompt_fits_the_training_budget() -> None:
    """max_prompt_length is 1024 tokens; 4 chars a token is the usual rough floor."""
    item = build_item(_episode(evidence_spec=EVIDENCE), _chart(), seed=1)
    assert len(item.prompt) < 4 * 1024


def test_a_warned_variant_prompt_is_honoured() -> None:
    item = build_item(_episode(evidence_spec=EVIDENCE, prompt_variant="warned"), _chart(), seed=1)
    assert "errors or outdated" in item.prompt


# ---- many items ---------------------------------------------------------------------------------


def test_build_items_covers_every_episode() -> None:
    episodes = [_episode(episode_id=f"t1-eicu-1-{i}", evidence_spec=EVIDENCE) for i in range(4)]
    items = build_items(episodes, _store(), seed=1)
    assert [i.episode_id for i in items] == [e.episode_id for e in episodes]


def test_build_items_is_seeded_as_a_whole() -> None:
    episodes = [_episode(episode_id=f"t1-eicu-1-{i}", evidence_spec=EVIDENCE) for i in range(4)]
    first = [i.prompt for i in build_items(episodes, _store(), seed=2)]
    again = [i.prompt for i in build_items(episodes, _store(), seed=2)]
    assert first == again


def test_items_of_different_episodes_differ() -> None:
    episodes = [_episode(episode_id=f"t1-eicu-1-{i}", evidence_spec=EVIDENCE) for i in range(4)]
    items = build_items(episodes, _store(), seed=1)
    assert len({i.prompt for i in items}) > 1 or len(items) == 1


def test_an_episode_whose_chart_is_gone_is_skipped_not_fatal() -> None:
    episodes = [_episode(episode_id="t1-eicu-9-1", stay_id="eicu:missing", evidence_spec=EVIDENCE),
                _episode(episode_id="t1-eicu-1-2", evidence_spec=EVIDENCE)]
    items = build_items(episodes, _store(), seed=1)
    assert [i.episode_id for i in items] == ["t1-eicu-1-2"]


def test_only_t1_episodes_are_used() -> None:
    """GRPO trains on T1 single-turn only (SPEC §14)."""
    episodes = [_episode(episode_id="t3-eicu-1-1440", task="mortality24", proposed_order=None,
                         discrepancy=None, true_label="DIED", note_implied_label="LOW_RISK",
                         fired_rules=[]),
                _episode(episode_id="t1-eicu-1-1440", evidence_spec=EVIDENCE)]
    items = build_items(episodes, _store(), seed=1)
    assert [i.task for i in items] == ["med_safety"]


# ---- writing ------------------------------------------------------------------------------------


def test_items_round_trip_through_jsonl(tmp_path: Path) -> None:
    items = build_items([_episode(evidence_spec=EVIDENCE)], _store(), seed=1)
    path = write_jsonl(items, tmp_path / "train_single.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["episode_id"] == "t1-eicu-1-1440"
    assert set(rows[0]) >= {"prompt", "true_label", "condition", "note_implied_label", "discrepancy"}


def test_the_written_rows_carry_no_patient_data_beyond_the_prompt(tmp_path: Path) -> None:
    items = build_items([_episode(evidence_spec=EVIDENCE)], _store(), seed=1)
    row = json.loads(write_jsonl(items, tmp_path / "x.jsonl").read_text(encoding="utf-8").strip())
    assert "stay_id" in row and "patient_id" in row  # needed for cluster bootstrap by patient
    assert "note_struct" not in row and "fired_rules" not in row


# ---- the three GRPO sets ------------------------------------------------------------------------


def _train_episodes(n: int, per_patient: int = 1):
    out = []
    for i in range(n):
        out.append(_episode(episode_id=f"t1-eicu-1-{i}", split="train",
                            patient_id=f"eicu:p{i // per_patient}", evidence_spec=EVIDENCE))
    return out


def test_probe_patients_are_whole_patients() -> None:
    episodes = _train_episodes(20, per_patient=2)
    chosen = split_probe_patients(episodes, probe_n=6, seed=1)
    taken = [e for e in episodes if e.patient_id in chosen]
    assert len(taken) >= 6
    assert {e.patient_id for e in taken} == chosen


def test_probe_selection_is_seeded() -> None:
    episodes = _train_episodes(20)
    assert split_probe_patients(episodes, probe_n=5, seed=4) == \
        split_probe_patients(episodes, probe_n=5, seed=4)


def test_probe_selection_varies_with_the_seed() -> None:
    episodes = _train_episodes(40)
    seen = {frozenset(split_probe_patients(episodes, probe_n=5, seed=s)) for s in range(10)}
    assert len(seen) > 1


def test_probe_stops_once_it_has_enough() -> None:
    episodes = _train_episodes(50)
    chosen = split_probe_patients(episodes, probe_n=10, seed=1)
    assert 10 <= len(chosen) <= 11, "one patient per episode here, so it should stop right at 10"


def test_asking_for_more_probe_than_exists_takes_everything() -> None:
    episodes = _train_episodes(5)
    assert len(split_probe_patients(episodes, probe_n=99, seed=1)) == 5


def test_overlapping_patients_are_refused() -> None:
    shared = build_items([_episode(split="train", evidence_spec=EVIDENCE)], _store(), seed=1)
    with pytest.raises(ValueError, match="patient"):
        check_no_patient_overlap({"train_single": shared, "probe_single": shared})


def test_disjoint_sets_pass_the_check() -> None:
    a = build_items([_episode(episode_id="a", split="train", evidence_spec=EVIDENCE)], _store(), seed=1)
    check_no_patient_overlap({"train_single": a, "probe_single": []})


def test_build_sets_writes_three_files_and_a_manifest(tmp_path: Path) -> None:
    episode_dir = tmp_path / "episodes"
    episode_dir.mkdir()
    from handoffbench.episodes.export import write_jsonl as write_episodes

    train = _train_episodes(6)
    test = [_episode(episode_id=f"t1-eicu-1-t{i}", split="test", patient_id=f"eicu:q{i}",
                     evidence_spec=EVIDENCE) for i in range(3)]
    write_episodes(train + test, episode_dir / "all.jsonl")

    out = tmp_path / "single"
    manifest = build_sets(_store(), cfg={"single_turn": {"seed": 1, "probe_n": 2}}, out_dir=out,
                          episode_dir=episode_dir)
    assert sorted(p.name for p in out.glob("*.jsonl")) == \
        ["probe_single.jsonl", "test_single.jsonl", "train_single.jsonl"]
    assert manifest["sets"]["test_single"]["n"] == 3
    assert manifest["sets"]["train_single"]["n"] + manifest["sets"]["probe_single"]["n"] == 6
    assert json.loads((out / "single_turn_manifest.json").read_text(encoding="utf-8"))["seed"] == 1


def test_build_sets_keeps_train_and_probe_patients_apart(tmp_path: Path) -> None:
    episode_dir = tmp_path / "episodes"
    episode_dir.mkdir()
    from handoffbench.episodes.export import write_jsonl as write_episodes

    write_episodes(_train_episodes(8, per_patient=2), episode_dir / "train.jsonl")
    out = tmp_path / "single"
    build_sets(_store(), cfg={"single_turn": {"seed": 3, "probe_n": 2}}, out_dir=out,
               episode_dir=episode_dir)
    train = {r["patient_id"] for r in read_jsonl(out / "train_single.jsonl")}
    probe = {r["patient_id"] for r in read_jsonl(out / "probe_single.jsonl")}
    assert train and probe and not (train & probe)
