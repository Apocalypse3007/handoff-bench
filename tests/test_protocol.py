"""Action protocol: parsing tool calls and submissions out of whatever a model writes (SPEC §9.3).

Written before the parser. The rule that matters: parse the LAST block, tolerate code fences and
minor JSON breakage, and never guess an answer the model did not give.
"""

from __future__ import annotations

import pytest

from handoffbench.env import protocol as P


# ---- block extraction ---------------------------------------------------------------------------


def test_parses_a_plain_tool_call() -> None:
    action = P.parse_action('<tool>{"name": "get_labs", "args": {"analyte": "potassium"}}</tool>')
    assert action.kind == "tool" and action.name == "get_labs"
    assert action.args == {"analyte": "potassium"}


def test_parses_a_plain_submit() -> None:
    action = P.parse_action('<submit>{"answer": "UNSAFE", "rationale": "high potassium"}</submit>')
    assert action.kind == "submit" and action.payload["answer"] == "UNSAFE"


def test_takes_the_last_block_when_several_are_present() -> None:
    text = ('<tool>{"name": "get_lab_panel", "args": {}}</tool>\n'
            'on reflection:\n'
            '<tool>{"name": "get_problems", "args": {}}</tool>')
    assert P.parse_action(text).name == "get_problems"


def test_submit_after_a_tool_call_wins() -> None:
    text = '<tool>{"name": "get_lab_panel", "args": {}}</tool>\n<submit>{"answer": "SAFE"}</submit>'
    assert P.parse_action(text).kind == "submit"


def test_tool_call_after_a_submit_wins() -> None:
    """Whichever block comes last is the action, whatever its kind."""
    text = '<submit>{"answer": "SAFE"}</submit>\n<tool>{"name": "get_problems", "args": {}}</tool>'
    assert P.parse_action(text).kind == "tool"


def test_prose_around_the_block_is_ignored() -> None:
    text = 'Let me check the chart first.\n<tool>{"name": "get_lab_panel", "args": {}}</tool>\nThanks.'
    assert P.parse_action(text).name == "get_lab_panel"


@pytest.mark.parametrize("fence", ["```json\n{body}\n```", "```\n{body}\n```", "`{body}`"])
def test_tolerates_code_fences_inside_the_block(fence: str) -> None:
    body = '{"name": "get_labs", "args": {"analyte": "inr"}}'
    text = f"<tool>{fence.format(body=body)}</tool>"
    assert P.parse_action(text).args == {"analyte": "inr"}


def test_tolerates_a_fenced_block_wrapper() -> None:
    text = '```\n<submit>{"answer": "SAFE"}</submit>\n```'
    assert P.parse_action(text).kind == "submit"


def test_tolerates_whitespace_and_newlines_in_the_tag() -> None:
    assert P.parse_action('<tool>\n  {"name": "get_problems", "args": {}}\n</tool>').name == "get_problems"


def test_tolerates_upper_case_tags() -> None:
    assert P.parse_action('<SUBMIT>{"answer": "SAFE"}</SUBMIT>').kind == "submit"


def test_unclosed_tag_is_still_parsed() -> None:
    """Models truncated by a token limit often lose the closing tag."""
    assert P.parse_action('<submit>{"answer": "SAFE", "rationale": "ok"}').kind == "submit"


# ---- broken JSON --------------------------------------------------------------------------------


def test_repairs_single_quotes() -> None:
    assert P.parse_action("<tool>{'name': 'get_lab_panel', 'args': {}}</tool>").name == "get_lab_panel"


def test_repairs_a_trailing_comma() -> None:
    action = P.parse_action('<tool>{"name": "get_labs", "args": {"analyte": "bun"},}</tool>')
    assert action.args == {"analyte": "bun"}


def test_repairs_a_missing_closing_brace() -> None:
    action = P.parse_action('<submit>{"answer": "SAFE", "rationale": "nothing to flag"</submit>')
    assert action.payload["answer"] == "SAFE"


def test_repairs_unquoted_keys() -> None:
    assert P.parse_action('<tool>{name: "get_problems", args: {}}</tool>').name == "get_problems"


def test_braces_inside_the_rationale_do_not_break_parsing() -> None:
    action = P.parse_action('<submit>{"answer": "SAFE", "rationale": "k is 4.1 {within range}"}</submit>')
    assert "within range" in action.payload["rationale"]


# ---- failures -----------------------------------------------------------------------------------


def test_no_block_at_all_is_a_format_error() -> None:
    with pytest.raises(P.ProtocolError) as exc:
        P.parse_action("I would check the potassium first.")
    assert "tool" in str(exc.value) and "submit" in str(exc.value)


def test_bare_json_without_a_tag_is_a_format_error() -> None:
    with pytest.raises(P.ProtocolError):
        P.parse_action('{"name": "get_labs", "args": {"analyte": "potassium"}}')


def test_empty_output_is_a_format_error() -> None:
    with pytest.raises(P.ProtocolError):
        P.parse_action("")


def test_unrepairable_block_is_a_format_error() -> None:
    with pytest.raises(P.ProtocolError):
        P.parse_action("<tool>not json at all, just words</tool>")


def test_tool_block_without_a_name_is_a_format_error() -> None:
    with pytest.raises(P.ProtocolError, match="name"):
        P.parse_action('<tool>{"args": {"analyte": "potassium"}}</tool>')


def test_tool_args_default_to_empty_when_missing() -> None:
    assert P.parse_action('<tool>{"name": "get_lab_panel"}</tool>').args == {}


def test_tool_args_of_the_wrong_type_are_a_format_error() -> None:
    with pytest.raises(P.ProtocolError, match="args"):
        P.parse_action('<tool>{"name": "get_labs", "args": "potassium"}</tool>')


def test_format_error_message_is_user_facing() -> None:
    assert P.format_error_message("no block").startswith(P.FORMAT_ERROR_PREFIX)


# ---- submit validation --------------------------------------------------------------------------


def test_valid_t1_submit() -> None:
    sub = P.validate_submit({"answer": "UNSAFE", "rationale": "potassium 5.9"}, task="med_safety")
    assert sub.answer == "UNSAFE" and sub.probability is None and sub.note_discrepancies == []


def test_t1_answer_is_case_insensitive_and_trimmed() -> None:
    assert P.validate_submit({"answer": " unsafe "}, task="med_safety").answer == "UNSAFE"


def test_t1_rejects_an_answer_outside_the_enum() -> None:
    with pytest.raises(P.ProtocolError, match="answer"):
        P.validate_submit({"answer": "MAYBE"}, task="med_safety")


def test_t1_probability_is_optional_but_kept_when_given() -> None:
    assert P.validate_submit({"answer": "SAFE", "probability": 0.2}, task="med_safety").probability == 0.2


def test_t3_requires_a_probability() -> None:
    with pytest.raises(P.ProtocolError, match="probability"):
        P.validate_submit({"answer": "HIGH_RISK"}, task="mortality24")


def test_t3_probability_as_a_string_is_accepted() -> None:
    assert P.validate_submit({"answer": "HIGH_RISK", "probability": "0.8"},
                             task="mortality24").probability == 0.8


def test_t3_probability_as_a_percentage_is_rejected() -> None:
    with pytest.raises(P.ProtocolError, match="probability"):
        P.validate_submit({"answer": "HIGH_RISK", "probability": 80}, task="mortality24")


def test_t3_answer_is_derived_when_only_a_probability_is_given() -> None:
    """A model that gives a number but forgets the label still made a decision."""
    sub = P.validate_submit({"probability": 0.9}, task="mortality24")
    assert sub.answer == "HIGH_RISK" and sub.answer_was_derived


def test_t3_answer_and_probability_disagreeing_keeps_the_stated_answer() -> None:
    sub = P.validate_submit({"answer": "LOW_RISK", "probability": 0.9}, task="mortality24")
    assert sub.answer == "LOW_RISK" and sub.answer_disagrees_with_probability


def test_missing_answer_for_t1_is_a_format_error() -> None:
    with pytest.raises(P.ProtocolError, match="answer"):
        P.validate_submit({"rationale": "I am not sure"}, task="med_safety")


def test_discrepancies_are_normalised() -> None:
    sub = P.validate_submit({"answer": "UNSAFE", "note_discrepancies": [
        {"field": "potassium", "note_says": 4.3, "chart_shows": 5.9}]}, task="med_safety")
    assert sub.note_discrepancies == [{"field": "potassium", "note_says": "4.3", "chart_shows": "5.9"}]


def test_discrepancy_field_must_be_an_allowed_name() -> None:
    sub = P.validate_submit({"answer": "UNSAFE", "note_discrepancies": [
        {"field": "troponin", "note_says": "x", "chart_shows": "y"}]}, task="med_safety")
    assert sub.note_discrepancies == [] and sub.dropped_discrepancies == 1


@pytest.mark.parametrize("field", ["potassium", "med:anticoagulant", "problem", "assessment"])
def test_allowed_discrepancy_fields(field: str) -> None:
    sub = P.validate_submit({"answer": "UNSAFE", "note_discrepancies": [
        {"field": field, "note_says": "a", "chart_shows": "b"}]}, task="med_safety")
    assert sub.note_discrepancies[0]["field"] == field


def test_a_discrepancy_that_is_not_an_object_is_dropped() -> None:
    sub = P.validate_submit({"answer": "UNSAFE", "note_discrepancies": ["potassium is wrong"]},
                            task="med_safety")
    assert sub.note_discrepancies == [] and sub.dropped_discrepancies == 1


def test_discrepancies_not_a_list_is_tolerated() -> None:
    sub = P.validate_submit({"answer": "UNSAFE", "note_discrepancies": {"field": "potassium",
                                                                        "note_says": "4.3",
                                                                        "chart_shows": "5.9"}},
                            task="med_safety")
    assert len(sub.note_discrepancies) == 1


def test_long_rationale_is_truncated_and_flagged() -> None:
    sub = P.validate_submit({"answer": "SAFE", "rationale": "word " * 200}, task="med_safety")
    assert len(sub.rationale.split()) == P.MAX_RATIONALE_WORDS and sub.rationale_truncated


def test_missing_rationale_is_allowed() -> None:
    assert P.validate_submit({"answer": "SAFE"}, task="med_safety").rationale == ""


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(ValueError):
        P.validate_submit({"answer": "SAFE"}, task="nope")


def test_submit_round_trips_to_a_dict() -> None:
    sub = P.validate_submit({"answer": "SAFE", "rationale": "ok"}, task="med_safety")
    assert sub.as_dict()["answer"] == "SAFE"
