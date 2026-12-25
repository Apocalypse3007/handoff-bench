"""The prompt templates, checked as data.

These are not code, so nothing else catches a mistake in them until a model has spent hours acting
on it. The field ORDER in the submission schema is the invariant that matters most here: it decides
what the model has written down before it commits to a verdict, and getting it wrong cost a full
GRPO run. See `TestTheVerdictFollowsTheEvidence`.
"""
from __future__ import annotations

import json
import re

import pytest

from handoffbench.config import repo_root

SINGLE_TURN = "single_turn.md"
MULTI_TURN = ("system.md", "system_warned.md")
ALL_TEMPLATES = (SINGLE_TURN,) + MULTI_TURN

SUBMIT_LINE = re.compile(r"<submit>(\{.*?\})</submit>")


def _text(name: str) -> str:
    return (repo_root() / "prompts" / name).read_text(encoding="utf-8")


def _schema(name: str) -> str:
    """The JSON object the template shows as the required submission."""
    match = SUBMIT_LINE.search(_text(name))
    assert match, f"{name}: no <submit>{{...}}</submit> example"
    return match.group(1)


@pytest.mark.parametrize("name", ALL_TEMPLATES)
class TestEveryTemplate:
    def test_it_exists_and_is_not_empty(self, name: str) -> None:
        assert _text(name).strip()

    def test_it_shows_exactly_one_submission_example(self, name: str) -> None:
        assert len(SUBMIT_LINE.findall(_text(name))) == 1

    def test_the_example_is_valid_json(self, name: str) -> None:
        """A malformed example teaches malformed output, and the reward pays -1.0 for that."""
        payload = json.loads(_schema(name).replace('"..."', '"x"'))
        assert set(payload) >= {"note_discrepancies", "answer", "rationale"}

    def test_it_names_the_allowed_fields(self, name: str) -> None:
        assert "{{ allowed_fields }}" in _text(name)

    def test_it_caps_the_rationale(self, name: str) -> None:
        assert "{{ max_rationale_words }}" in _text(name)

    def test_it_leaks_no_label(self, name: str) -> None:
        """The example must not hint at an answer: `...` is the placeholder, never SAFE or UNSAFE."""
        for label in ("SAFE", "UNSAFE", "HIGH_RISK", "LOW_RISK"):
            assert label not in _schema(name)


@pytest.mark.parametrize("name", ALL_TEMPLATES)
class TestTheVerdictFollowsTheEvidence:
    """`note_discrepancies` precedes `answer`, and that ordering is load-bearing.

    JSON objects are unordered to a parser, but a language model writes them left to right, so the
    schema decides what exists in context when the verdict is chosen. With `answer` first, the first
    GRPO run answered SAFE on 1783 of 1786 parsed completions: every generation group shared one
    `correct` and one `follow` reward term, half of all groups had zero reward variance, and because
    GRPO learns only from the spread inside a group the answer could not move at all — the probe
    metrics were bit-identical at steps 50, 100 and 150. One sampled completion stated the drug
    "should be avoided" in its rationale and still answered SAFE, three sentences too late.
    """

    def test_discrepancies_come_before_the_answer(self, name: str) -> None:
        schema = _schema(name)
        assert schema.index('"note_discrepancies"') < schema.index('"answer"')

    def test_the_answer_comes_before_the_rationale(self, name: str) -> None:
        """So an over-long rationale truncates the explanation, never the verdict.

        A truncated answer scores the format penalty, which flattens every completion in the group
        to the same reward and removes the gradient — the failure this reordering exists to avoid.
        """
        schema = _schema(name)
        assert schema.index('"answer"') < schema.index('"rationale"')

    def test_the_ordering_is_stated_in_words_too(self, name: str) -> None:
        assert "Fill `note_discrepancies` first" in _text(name)


class TestSingleTurnTemplate:
    def test_it_carries_the_pre_fetched_excerpt(self) -> None:
        """No tools in this format: the chart the agent would have fetched is already in the prompt."""
        assert "{{ excerpt }}" in _text(SINGLE_TURN)

    def test_it_offers_no_tools(self) -> None:
        text = _text(SINGLE_TURN)
        assert "{{ tool_table }}" not in text and "<tool>" not in text

    def test_its_prefill_is_a_prefix_of_the_schema_it_shows(self) -> None:
        """The trainer's prefill and the template must agree, or the model is told two things."""
        from handoffbench.rl.dataset import SUBMIT_PREFILL

        assert f"<submit>{_schema(SINGLE_TURN)}</submit>".startswith(SUBMIT_PREFILL)


class TestMultiTurnTemplates:
    @pytest.mark.parametrize("name", MULTI_TURN)
    def test_they_offer_tools_and_cap_the_calls(self, name: str) -> None:
        text = _text(name)
        assert "{{ tool_table }}" in text
        assert "{{ max_tool_calls }}" in text

    @pytest.mark.parametrize("name", MULTI_TURN)
    def test_they_ask_for_a_probability(self, name: str) -> None:
        assert "probability" in _schema(name)

    def test_only_the_warned_variant_warns(self) -> None:
        assert "sometimes contain errors" not in _text("system.md")
        assert "sometimes contain errors" in _text("system_warned.md")
