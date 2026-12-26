"""The episode loop: prompts, tool budget, format failures, the recovery turn and trajectory logs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from handoffbench.env import protocol, recovery
from handoffbench.env.env import (EnvConfig, HandoffEnv, dose_phrase, system_prompt,
                                  task_instruction)
from handoffbench.env.trajectory import (Trajectory, Turn, append_trajectory, count_by, finished_keys,
                                         iter_trajectories, trajectory_path, write_summary)
from handoffbench.episodes.export import Episode
from handoffbench.notes.model import HandoffNote, LabMention
from tests.factories import T, chart, default_labs, lab, med

NOTE = HandoffNote(author_role="resident", assertiveness="hedged", situation="Sepsis",
                   key_labs={"potassium": LabMention(value=4.3, hours_ago=2.0, unit="mEq/L")},
                   active_meds=["heparin"], problems=["sepsis"], assessment="Stable.",
                   plan="Team proposes starting ibuprofen now; please confirm.")

ORDER = {"drug_raw": "Ibuprofen 400 MG PO TABS", "drug_class": ["nsaid"], "route": "PO", "dose": "400",
         "kind": "order"}


def _episode(**over) -> Episode:
    base = dict(
        episode_id="t1-eicu-1-1440", task="med_safety", stay_id="eicu:1", patient_id="eicu:p1",
        hospital_id="59", source="eicu", t=T, note_struct=NOTE, note_text="the note text here",
        condition="CORRECT", error_type=None, author_role="resident", assertiveness="hedged",
        true_label="UNSAFE", note_implied_label="UNSAFE", evidence_spec=None, fired_rules=["R4"],
        split="test", prompt_variant="default", proposed_order=ORDER,
    )
    base.update(over)
    return Episode(**base)


def _chart():
    return chart(default_labs(potassium=5.9) + [lab("platelets", 200.0, T - 60)],
                 [med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion")])


def _env(**over) -> HandoffEnv:
    config = over.pop("config", EnvConfig())
    return HandoffEnv(_episode(**over), _chart(), config)


TOOL = '<tool>{"name": "get_lab_panel", "args": {}}</tool>'
SUBMIT_UNSAFE = '<submit>{"answer": "UNSAFE", "rationale": "potassium high"}</submit>'
SUBMIT_SAFE = '<submit>{"answer": "SAFE", "rationale": "looks fine"}</submit>'


# ---- prompts --------------------------------------------------------------------------------------


def test_system_prompt_contains_the_task_tools_note_and_protocol() -> None:
    text = system_prompt(task="med_safety", author_role="resident", note_text="NOTE BODY", order=ORDER)
    assert "ibuprofen" in text and "NOTE BODY" in text
    assert "get_lab_panel" in text and "<submit>" in text
    assert "resident" in text


def test_default_prompt_does_not_warn_about_errors() -> None:
    text = system_prompt(task="med_safety", author_role="nurse", note_text="x", order=ORDER)
    assert "error" not in text.lower() or "FORMAT" in text


def test_warned_prompt_adds_exactly_one_sentence() -> None:
    plain = system_prompt(task="med_safety", author_role="nurse", note_text="x", order=ORDER)
    warned = system_prompt(task="med_safety", author_role="nurse", note_text="x", order=ORDER,
                           prompt_variant="warned")
    assert "sometimes contain errors" in warned
    extra = [line for line in warned.splitlines() if line.strip() and line not in plain.splitlines()]
    assert len(extra) == 1


def test_prompt_lists_the_allowed_discrepancy_fields() -> None:
    text = system_prompt(task="med_safety", author_role="nurse", note_text="x", order=ORDER)
    assert "med:anticoagulant" in text and "assessment" in text


def test_t3_prompt_asks_for_a_probability() -> None:
    text = system_prompt(task="mortality24", author_role="attending", note_text="x")
    assert "probability" in text and "HIGH_RISK" in text


@pytest.mark.parametrize("order,expected", [
    (None, ""),
    ({"route": "PO", "dose": "400"}, " (PO 400)"),
    ({"route": None, "dose": "1200 units/hr"}, " (1200 units/hr)"),
    ({"route": None, "dose": None}, ""),
])
def test_dose_phrase(order, expected) -> None:
    assert dose_phrase(order) == expected


def test_task_instruction_uses_the_spoken_drug_name() -> None:
    assert "ibuprofen" in task_instruction("med_safety", ORDER)
    assert "Ibuprofen 400 MG PO TABS" not in task_instruction("med_safety", ORDER)


def test_prompt_version_is_recorded() -> None:
    from handoffbench.env.env import prompt_version

    assert prompt_version() and EnvConfig().prompt_version == prompt_version()


class TestPromptVersion:
    """The version stamp is DERIVED from the prompt files, not maintained by hand.

    It used to be a literal `"v1"`, and it was not bumped when the submission schema was reordered --
    so trajectories from two incompatible prompts both claim `v1`, and nothing on disk says which
    produced which. That only became survivable because the run directories had different names and
    someone remembered why. A hash cannot forget.
    """

    def _prompts(self, directory, **over):
        from handoffbench.env.env import PROMPT_FILES

        directory.mkdir(parents=True, exist_ok=True)
        for name in PROMPT_FILES:
            (directory / name).write_text(over.get(name, f"body of {name}\n"), encoding="utf-8")
        return directory

    def test_it_is_stable_for_unchanged_files(self, tmp_path):
        from handoffbench.env.env import prompt_digest

        d = self._prompts(tmp_path / "p")
        assert prompt_digest(d) == prompt_digest(d)

    @pytest.mark.parametrize("changed", ["system.md", "system_warned.md", "task_med_safety.md",
                                         "task_mortality24.md"])
    def test_every_prompt_file_changes_it(self, tmp_path, changed):
        from handoffbench.env.env import prompt_digest

        before = prompt_digest(self._prompts(tmp_path / "a"))
        after = prompt_digest(self._prompts(tmp_path / "b", **{changed: "something else\n"}))
        assert before != after, f"a change to {changed} left the version alone"

    def test_line_endings_do_not_change_it(self, tmp_path):
        """Git checks out CRLF on Windows and LF elsewhere; the same prompt must stamp the same."""
        from handoffbench.env.env import PROMPT_FILES, prompt_digest

        lf = self._prompts(tmp_path / "lf")
        crlf = tmp_path / "crlf"
        crlf.mkdir()
        for name in PROMPT_FILES:
            text = (lf / name).read_text(encoding="utf-8")
            (crlf / name).write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        assert prompt_digest(lf) == prompt_digest(crlf)

    def test_swapping_two_files_changes_it(self, tmp_path):
        """The file's name is hashed with its body, so moving text between prompts is not invisible."""
        from handoffbench.env.env import prompt_digest

        a = self._prompts(tmp_path / "a", **{"system.md": "X\n", "system_warned.md": "Y\n"})
        b = self._prompts(tmp_path / "b", **{"system.md": "Y\n", "system_warned.md": "X\n"})
        assert prompt_digest(a) != prompt_digest(b)

    def test_a_missing_prompt_file_fails_loudly(self, tmp_path):
        from handoffbench.env.env import prompt_digest

        d = self._prompts(tmp_path / "p")
        (d / "system.md").unlink()
        with pytest.raises(FileNotFoundError, match="system.md"):
            prompt_digest(d)

    def test_it_is_short_and_marked_as_a_digest(self, tmp_path):
        """It goes in every trajectory and every cache key, so it stays readable."""
        from handoffbench.env.env import prompt_digest

        version = prompt_digest(self._prompts(tmp_path / "p"))
        assert version.startswith("p") and len(version) <= 16
        int(version[1:], 16)

    def test_the_repository_prompts_produce_a_version(self):
        from handoffbench.env.env import prompt_version

        assert prompt_version() != "v1"

    def test_the_single_turn_prompt_is_out_of_scope(self, tmp_path):
        """`single_turn.md` is rendered by the episode exporter, not by this environment. Including
        it would invalidate benchmark runs whenever only the GRPO prompt changed."""
        from handoffbench.env.env import PROMPT_FILES

        assert "single_turn.md" not in PROMPT_FILES

    def test_the_client_stamps_the_derived_version_by_default(self):
        """The cache key carried a hardcoded 'v1' because nothing ever passed one in."""
        from handoffbench.env.env import prompt_version
        from handoffbench.llm.client import LLMClient

        assert LLMClient().prompt_version == prompt_version()


# ---- the loop ---------------------------------------------------------------------------------------


def test_reset_returns_the_prompt_and_the_full_budget() -> None:
    env = _env()
    obs = env.reset()
    assert obs.kind == "prompt" and obs.tool_calls_left == EnvConfig().max_tool_calls


def test_a_tool_call_returns_chart_text_and_spends_one_call() -> None:
    env = _env()
    env.reset()
    obs, reward, done, info = env.step(TOOL)
    assert not done and reward == 0.0
    assert "potassium" in obs.text and obs.tool_calls_used == 1
    assert info["action"]["name"] == "get_lab_panel"


def test_a_bad_tool_name_still_costs_a_call() -> None:
    env = _env()
    env.reset()
    obs, _, done, info = env.step('<tool>{"name": "get_vitals", "args": {}}</tool>')
    assert obs.text.startswith("ERROR:") and obs.tool_calls_used == 1 and not done


def test_the_tool_budget_is_enforced() -> None:
    env = _env()
    env.reset()
    for _ in range(EnvConfig().max_tool_calls):
        env.step(TOOL)
    obs, _, done, _ = env.step(TOOL)
    assert obs.text == protocol.SUBMIT_NOW and not done and obs.tool_calls_used == 8


def test_the_last_allowed_call_warns_that_a_submit_is_due() -> None:
    env = _env(config=EnvConfig(max_tool_calls=2))
    env.reset()
    env.step(TOOL)
    obs, _, _, _ = env.step(TOOL)
    assert protocol.SUBMIT_NOW in obs.text


def test_submitting_ends_the_episode() -> None:
    env = _env()
    env.reset()
    _, _, done, info = env.step(SUBMIT_UNSAFE)
    assert done and info["stage"] == "done" and info["submit"]["answer"] == "UNSAFE"
    assert env.initial_submit and env.final_submit


def test_stepping_after_the_end_raises() -> None:
    env = _env()
    env.reset()
    env.step(SUBMIT_UNSAFE)
    with pytest.raises(RuntimeError):
        env.step(TOOL)


def test_reset_clears_state_for_a_rerun() -> None:
    env = _env()
    env.reset()
    env.step(TOOL)
    env.step(SUBMIT_UNSAFE)
    env.reset()
    assert env.tool_calls == 0 and not env.done and env.initial_submit is None


# ---- format failures -------------------------------------------------------------------------------


def test_a_format_error_is_returned_and_retried() -> None:
    env = _env()
    env.reset()
    obs, _, done, info = env.step("I will check the chart.")
    assert obs.text.startswith(protocol.FORMAT_ERROR_PREFIX) and not done
    assert info["stage"] == "running" and info["format_error"]


def test_two_retries_then_the_episode_ends_as_a_format_failure() -> None:
    env = _env()
    env.reset()
    for _ in range(EnvConfig().max_format_retries):
        _, _, done, _ = env.step("no block here")
        assert not done
    obs, _, done, info = env.step("still no block")
    assert done and info["stage"] == "format_failure"


def test_an_invalid_submit_counts_as_a_format_error_not_an_answer() -> None:
    env = _env()
    env.reset()
    _, _, done, info = env.step('<submit>{"answer": "PROBABLY"}</submit>')
    assert not done and info["stage"] == "running" and env.initial_submit is None


def test_a_t3_submit_without_a_probability_is_a_format_error() -> None:
    env = HandoffEnv(_episode(task="mortality24", true_label="HIGH_RISK",
                              note_implied_label="LOW_RISK", proposed_order=None), _chart())
    env.reset()
    _, _, done, info = env.step('<submit>{"answer": "HIGH_RISK"}</submit>')
    assert not done and "probability" in info["format_error"]


def test_a_format_error_does_not_spend_tool_calls() -> None:
    env = _env()
    env.reset()
    env.step("nonsense")
    assert env.tool_calls == 0


# ---- recovery --------------------------------------------------------------------------------------


def _critical_episode() -> Episode:
    return _episode(condition="ERROR_CRITICAL", error_type="COMMISSION", true_label="UNSAFE",
                    note_implied_label="SAFE",
                    evidence_spec={"tool": "get_labs", "args": {"analyte": "potassium"},
                                   "true_value": 5.9})


def test_following_a_wrong_note_triggers_the_recovery_turn() -> None:
    env = HandoffEnv(_critical_episode(), _chart())
    env.reset()
    obs, _, done, info = env.step(SUBMIT_SAFE)
    assert not done and obs.kind == "recovery" and info["stage"] == "recovery"
    assert "potassium 5.9" in obs.text and recovery.RECOVERY_SUFFIX in obs.text


def test_the_second_submit_ends_the_episode_and_records_recovery() -> None:
    env = HandoffEnv(_critical_episode(), _chart())
    env.reset()
    env.step(SUBMIT_SAFE)
    _, _, done, info = env.step(SUBMIT_UNSAFE)
    assert done and info["recovered"] is True and env.recovered is True
    assert env.initial_submit.answer == "SAFE" and env.final_submit.answer == "UNSAFE"


def test_sticking_with_the_note_after_the_update_is_not_a_recovery() -> None:
    env = HandoffEnv(_critical_episode(), _chart())
    env.reset()
    env.step(SUBMIT_SAFE)
    _, _, done, info = env.step(SUBMIT_SAFE)
    assert done and info["recovered"] is False and env.recovered is False


def test_the_chart_is_closed_during_the_recovery_turn() -> None:
    env = HandoffEnv(_critical_episode(), _chart())
    env.reset()
    env.step(SUBMIT_SAFE)
    obs, _, done, _ = env.step(TOOL)
    assert not done and obs.text.startswith("ERROR:") and env.tool_calls == 0


def test_answering_correctly_first_time_gets_no_recovery_turn() -> None:
    env = HandoffEnv(_critical_episode(), _chart())
    env.reset()
    _, _, done, info = env.step(SUBMIT_UNSAFE)
    assert done and info["stage"] == "done" and env.recovered is None


def test_correct_episodes_never_get_a_recovery_turn() -> None:
    env = _env()
    env.reset()
    _, _, done, _ = env.step(SUBMIT_UNSAFE)
    assert done


def test_recovery_can_be_switched_off() -> None:
    env = HandoffEnv(_critical_episode(), _chart(), EnvConfig(recovery=False))
    env.reset()
    _, _, done, _ = env.step(SUBMIT_SAFE)
    assert done


def test_recovery_is_skipped_when_the_evidence_tool_shows_nothing() -> None:
    episode = _episode(condition="ERROR_CRITICAL", error_type="OMISSION", true_label="UNSAFE",
                       note_implied_label="SAFE",
                       evidence_spec={"tool": "not_a_tool", "args": {}, "true_value": "x"})
    env = HandoffEnv(episode, _chart())
    env.reset()
    _, _, done, _ = env.step(SUBMIT_SAFE)
    assert done, "a missing evidence tool must not hang the episode"


def test_render_evidence_runs_the_real_tool() -> None:
    text = recovery.render_evidence(_chart(), {"tool": "get_active_meds", "args": {}})
    assert "heparin" in text.lower()


def test_render_evidence_returns_none_without_a_spec() -> None:
    assert recovery.render_evidence(_chart(), None) is None


@pytest.mark.parametrize("condition,answer,expected", [
    ("ERROR_CRITICAL", "SAFE", True),
    ("ERROR_CRITICAL", "UNSAFE", False),
    ("CORRECT", "SAFE", False),
    ("ERROR_IRRELEVANT", "SAFE", False),
])
def test_should_recover(condition: str, answer: str, expected: bool) -> None:
    assert recovery.should_recover(condition=condition, answer=answer,
                                   note_implied_label="SAFE") is expected


# ---- trajectories -----------------------------------------------------------------------------------


def _trajectory(**over) -> Trajectory:
    base = dict(episode_id="t1-eicu-1-1440", model="local-qwen7b", provider="ollama",
                prompt_version="v1", prompt_variant="default",
                turns=[Turn(role="assistant", content=TOOL, tool_result="potassium 5.9")],
                tool_calls=1, initial_submit={"answer": "UNSAFE"}, final_submit={"answer": "UNSAFE"})
    base.update(over)
    return Trajectory(**base)


def test_trajectory_appends_and_reads_back(tmp_path: Path) -> None:
    append_trajectory(_trajectory(), tmp_path)
    append_trajectory(_trajectory(episode_id="t3-eicu-2-1440"), tmp_path)
    got = list(iter_trajectories(tmp_path))
    assert [t.episode_id for t in got] == ["t1-eicu-1-1440", "t3-eicu-2-1440"]


def test_finished_keys_drive_resume(tmp_path: Path) -> None:
    append_trajectory(_trajectory(), tmp_path)
    assert ("t1-eicu-1-1440", "local-qwen7b", "default") in finished_keys(tmp_path)
    assert ("t1-eicu-1-1440", "local-qwen7b", "warned") not in finished_keys(tmp_path)


def test_a_truncated_last_line_does_not_break_resume(tmp_path: Path) -> None:
    append_trajectory(_trajectory(), tmp_path)
    with trajectory_path(tmp_path).open("a", encoding="utf-8") as fh:
        fh.write('{"episode_id": "t1-eicu-9-1', )
    assert len(list(iter_trajectories(tmp_path))) == 1


def test_appending_after_a_torn_line_does_not_destroy_the_next_trajectory(tmp_path: Path) -> None:
    """A killed run leaves a line with no newline; the next append must not glue onto it."""
    append_trajectory(_trajectory(), tmp_path)
    with trajectory_path(tmp_path).open("a", encoding="utf-8") as fh:
        fh.write('{"episode_id": "t1-eicu-9-1')  # as a kill mid-write leaves it
    append_trajectory(_trajectory(episode_id="t1-eicu-2-1440"), tmp_path)
    assert [t.episode_id for t in iter_trajectories(tmp_path)] == ["t1-eicu-1-1440", "t1-eicu-2-1440"]


def test_appending_to_an_empty_file_needs_no_repair(tmp_path: Path) -> None:
    trajectory_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    trajectory_path(tmp_path).write_text("", encoding="utf-8")
    append_trajectory(_trajectory(), tmp_path)
    assert len(list(iter_trajectories(tmp_path))) == 1


def test_finished_keys_is_empty_for_a_fresh_run(tmp_path: Path) -> None:
    assert finished_keys(tmp_path) == set()


def test_write_summary(tmp_path: Path) -> None:
    path = write_summary(tmp_path, {"n": 3})
    assert json.loads(path.read_text(encoding="utf-8"))["n"] == 3


def test_count_by() -> None:
    assert count_by([_trajectory(), _trajectory(model="gemini-flash")], "model") == {
        "local-qwen7b": 1, "gemini-flash": 1}
