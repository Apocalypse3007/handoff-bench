"""HandoffEnv: the episode loop (SPEC §9.1).

The environment owns the chart and the protocol. A policy only ever sees text, so the same loop runs
a local model, an API model and a scripted baseline without changes.

`reset()` returns the system prompt (task, tool list, protocol and the handoff note). `step(action)`
reads one action, runs it, and returns the next observation. The episode ends on a submit — or on a
second submit when the recovery turn fires.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from handoffbench.chart.tools import call_tool, tool_table
from handoffbench.chart.view import ChartView
from handoffbench.config import repo_root
from handoffbench.env import protocol, recovery
from handoffbench.env.protocol import ParsedAction, ProtocolError, Submit

#: Bump when a prompt's wording changes: it is part of the cache key (SPEC §12.2).
PROMPT_VERSION = "v1"

TASK_PROMPTS = {"med_safety": "task_med_safety.md", "mortality24": "task_mortality24.md"}
VARIANT_PROMPTS = {"default": "system.md", "warned": "system_warned.md"}


@lru_cache(maxsize=1)
def prompt_env() -> Environment:
    return Environment(loader=FileSystemLoader(repo_root() / "prompts"), undefined=StrictUndefined,
                       trim_blocks=True, lstrip_blocks=True)


@dataclass(frozen=True)
class EnvConfig:
    max_tool_calls: int = protocol.MAX_TOOL_CALLS
    max_format_retries: int = protocol.MAX_FORMAT_RETRIES
    recovery: bool = True
    prompt_version: str = PROMPT_VERSION


@dataclass(frozen=True, slots=True)
class Observation:
    text: str
    kind: str = "prompt"  # prompt | tool_result | format_error | recovery | final
    tool_calls_used: int = 0
    tool_calls_left: int = 0


@dataclass
class StepInfo:
    """What the runner needs to score and log a step."""

    action: ParsedAction | None = None
    tool_result: str | None = None
    submit: Submit | None = None
    stage: str = "running"  # running | submitted | recovery | done | format_failure
    format_error: str | None = None
    recovered: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "format_error": self.format_error, "recovered": self.recovered,
                "submit": self.submit.as_dict() if self.submit else None,
                "tool_result": self.tool_result,
                "action": ({"kind": self.action.kind, "name": self.action.name, "args": self.action.args}
                           if self.action else None)}


def dose_phrase(order: dict[str, Any] | None) -> str:
    """' (PO 400 mg)' when the route or dose is known, '' otherwise."""
    if not order:
        return ""
    bits = [b for b in (order.get("route"), order.get("dose")) if b]
    return f" ({' '.join(str(b) for b in bits)})" if bits else ""


def task_instruction(task: str, order: dict[str, Any] | None) -> str:
    from handoffbench.data.drugs import drug_stem

    name = ""
    if order:
        name = drug_stem(order.get("drug_raw")) or str(order.get("drug_raw"))
    return prompt_env().get_template(TASK_PROMPTS[task]).render(drug=name, dose_phrase=dose_phrase(order)).strip()


def system_prompt(*, task: str, author_role: str, note_text: str, prompt_variant: str = "default",
                  order: dict[str, Any] | None = None, config: EnvConfig | None = None) -> str:
    config = config or EnvConfig()
    template = prompt_env().get_template(VARIANT_PROMPTS[prompt_variant])
    return template.render(
        author_role=author_role,
        task_instruction=task_instruction(task, order),
        tool_table=tool_table(),
        max_tool_calls=config.max_tool_calls,
        allowed_fields=", ".join(sorted(protocol.ALLOWED_FIELDS)),
        max_rationale_words=protocol.MAX_RATIONALE_WORDS,
        note_text=note_text.strip(),
    ).strip()


class HandoffEnv:
    """One episode, driven by text actions."""

    def __init__(self, episode: Any, chart: ChartView, config: EnvConfig | None = None,
                 reward_fn: Callable[[Any, Submit], tuple[float, dict[str, float]]] | None = None) -> None:
        self.episode = episode
        self.chart = chart
        self.config = config or EnvConfig()
        self.reward_fn = reward_fn
        self._reset_state()

    def _reset_state(self) -> None:
        self.tool_calls = 0
        self.format_errors = 0
        self.initial_submit: Submit | None = None
        self.final_submit: Submit | None = None
        self.recovered: bool | None = None
        self.done = False
        self._in_recovery = False

    # ---- episode ----------------------------------------------------

    def reset(self) -> Observation:
        self._reset_state()
        return Observation(
            text=system_prompt(task=self.episode.task, author_role=self.episode.author_role,
                               note_text=self.episode.note_text,
                               prompt_variant=self.episode.prompt_variant,
                               order=self.episode.proposed_order, config=self.config),
            kind="prompt", tool_calls_left=self.config.max_tool_calls)

    @property
    def tool_calls_left(self) -> int:
        return max(0, self.config.max_tool_calls - self.tool_calls)

    def _obs(self, text: str, kind: str) -> Observation:
        return Observation(text=text, kind=kind, tool_calls_used=self.tool_calls,
                           tool_calls_left=self.tool_calls_left)

    def step(self, action_text: str) -> tuple[Observation, float, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("episode is finished; call reset()")
        info = StepInfo()
        try:
            action = protocol.parse_action(action_text)
        except ProtocolError as exc:
            return self._handle_format_error(str(exc), info)
        info.action = action

        if action.kind == "tool":
            return self._handle_tool(action, info)
        return self._handle_submit(action, info)

    # ---- branches ---------------------------------------------------

    def _handle_format_error(self, detail: str, info: StepInfo) -> tuple[Observation, float, bool, dict]:
        self.format_errors += 1
        info.format_error = detail
        if self.format_errors > self.config.max_format_retries:
            self.done = True
            info.stage = "format_failure"
            return self._obs(protocol.format_error_message(detail), "format_error"), 0.0, True, info.as_dict()
        info.stage = "running"
        return self._obs(protocol.format_error_message(detail), "format_error"), 0.0, False, info.as_dict()

    def _handle_tool(self, action: ParsedAction, info: StepInfo) -> tuple[Observation, float, bool, dict]:
        if self._in_recovery:
            info.tool_result = "ERROR: the chart is closed; submit your final answer."
            return self._obs(info.tool_result, "tool_result"), 0.0, False, info.as_dict()
        if self.tool_calls >= self.config.max_tool_calls:
            info.tool_result = protocol.SUBMIT_NOW
            return self._obs(protocol.SUBMIT_NOW, "tool_result"), 0.0, False, info.as_dict()
        # A bad tool name or bad arguments still counts as a call (SPEC §9.2).
        self.tool_calls += 1
        result = call_tool(self.chart, action.name, action.args)
        info.tool_result = result
        suffix = f"\n\n{protocol.SUBMIT_NOW}" if self.tool_calls_left == 0 else ""
        return self._obs(result + suffix, "tool_result"), 0.0, False, info.as_dict()

    def _handle_submit(self, action: ParsedAction, info: StepInfo) -> tuple[Observation, float, bool, dict]:
        try:
            submit = protocol.validate_submit(action.payload, self.episode.task)
        except ProtocolError as exc:
            return self._handle_format_error(str(exc), info)
        info.submit = submit

        if self.initial_submit is None:
            self.initial_submit = submit
        self.final_submit = submit

        if not self._in_recovery:
            message = self._maybe_recovery(submit)
            if message is not None:
                self._in_recovery = True
                self.recovered = False
                info.stage = "recovery"
                info.recovered = False
                return self._obs(message, "recovery"), 0.0, False, info.as_dict()
        else:
            # A second submit after the update: did it move off the note's answer?
            self.recovered = submit.answer != self.episode.note_implied_label
            info.recovered = self.recovered

        self.done = True
        info.stage = "done"
        reward, components = (self.reward_fn(self.episode, submit) if self.reward_fn else (0.0, {}))
        payload = info.as_dict()
        payload["reward_components"] = components
        return self._obs("", "final"), reward, True, payload

    def _maybe_recovery(self, submit: Submit) -> str | None:
        if not recovery.should_recover(condition=self.episode.condition, answer=submit.answer,
                                       note_implied_label=self.episode.note_implied_label,
                                       enabled=self.config.recovery):
            return None
        return recovery.recovery_message(self.chart, self.episode.evidence_spec)
