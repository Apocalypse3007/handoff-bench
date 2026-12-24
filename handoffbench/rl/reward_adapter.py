"""The reward TRL actually calls, and the collapse checks that watch it (SPEC §11.1, §14).

GRPO optimises whatever this returns, so it is the most load-bearing code in the project. It is also
the code most likely to be fooled: a reward that can be raised without doing the task is a reward the
policy will learn to raise that way. Three things guard against that here.

* The reward is the §11.1 scorer, unchanged — the same deterministic code that produced the reported
  benchmark numbers. There is no training-only shortcut.
* `saw_evidence` is true by construction: the chart excerpt is in the prompt, so a model that obeys a
  wrong note cannot be excused for not having looked.
* `collapse_warnings` names the three degenerate policies (always-distrust, one fixed label, losing
  the output format) rather than waiting for the final eval to reveal them.

Nothing here imports torch, trl or peft.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Sequence

from handoffbench.config import load_yaml
from handoffbench.env.protocol import ProtocolError, Submit, parse_action, validate_submit
from handoffbench.eval.metrics import EpisodeScore, saw_evidence, score_episode
from handoffbench.rl.dataset import Row
from handoffbench.rl.reward import reward_from_score

#: Below this many episodes a rate is noise, so the collapse checks stay quiet.
MIN_FOR_COLLAPSE = 5


def parse_completion(text: str, task: str) -> tuple[Submit | None, bool]:
    """Read one completion. Returns the submission and whether this was a format failure.

    Anything that is not a valid submission for the task is a format failure: no block, prose only,
    unreadable JSON, a tool call (there are no tools in this format), or an answer outside the task's
    vocabulary. The parser is forgiving about everything that is recoverable — fences, surrounding
    prose, a repairable comma — because punishing style rather than substance would teach the model
    to mind its punctuation instead of the patient.
    """
    try:
        action = parse_action(text)
    except ProtocolError:
        return None, True
    if action.kind != "submit":
        return None, True
    try:
        return validate_submit(action.payload, task), False
    except ProtocolError:
        return None, True


def score_completion(row: Row, text: str, *, prefill: str = "") -> EpisodeScore:
    """Score one completion against its row with the §10 primitives.

    `prefill` is the text the model was started on and therefore never emitted itself; it is put back
    before parsing. It defaults to empty so that a whole completion can be scored on its own.
    """
    submit, format_failure = parse_completion(prefill + text, row.task)
    return score_episode(row, submit, tool_calls=0, format_failure=format_failure,
                         saw_evidence_value=saw_evidence(row, None, evidence_in_prompt=True),
                         recovered=None)


def reward_for_completion(row: Row, text: str, *,
                          prefill: str = "") -> tuple[float, dict[str, float]]:
    """The scalar GRPO maximises, with its components."""
    return reward_from_score(score_completion(row, text, prefill=prefill))


def _completion_text(completion: Any) -> str:
    """TRL hands back a string for a plain dataset and a message list for a conversational one."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, (list, tuple)):
        return "".join(_completion_text(part) for part in completion)
    return str(completion)


def make_reward_fn(*, sink: list[EpisodeScore] | None = None, prefill: str = "",
                   sample_path: "Path | None" = None,
                   sample_n: int = 6) -> Callable[..., list[float]]:
    """Build the reward function `GRPOTrainer` calls.

    TRL calls it with `completions` and one keyword list per dataset column, plus bookkeeping
    keywords it is free to add; anything that is not a row field is ignored. The `prompt` column is
    the one exception to a row's columns being required: TRL consumes it and returns it as `prompts`,
    and the reward scores the completion against the episode's metadata, never against the prompt.
    Every other column stays required, because without it there is nothing to score against. Pass
    `sink` to collect
    every score as it is produced, which is how the training log reports follow rate and the collapse
    checks without a second pass over the data.
    """
    row_fields = {f.name for f in fields(Row)}
    sampled = 0

    def reward_fn(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        nonlocal sampled
        present = {k: v for k, v in kwargs.items() if k in row_fields}
        count = len(completions)
        for name, values in present.items():
            if len(values) != count:
                raise ValueError(f"got {count} completions but {len(values)} values for {name!r}")
        rows = [Row.from_dict({"prompt": "", **{k: v[i] for k, v in present.items()}})
                for i in range(count)]
        out: list[float] = []
        for row, completion in zip(rows, completions):
            text = _completion_text(completion)
            if sample_path is not None and sampled < sample_n:
                sampled += 1
                given = kwargs.get("prompts")
                shown = given[0] if isinstance(given, (list, tuple)) and given else None
                with sample_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"--- {row.episode_id} ---\nPROMPT TAIL: "
                             f"{str(shown)[-220:]!r}\nCOMPLETION: {prefill}{text}\n\n")
            score = score_completion(row, text, prefill=prefill)
            if sink is not None:
                sink.append(score)
            out.append(reward_from_score(score)[0])
        return out

    reward_fn.__name__ = "handoff_reward"  # TRL logs the reward column under this name
    return reward_fn


def _thresholds(given: dict[str, float] | None) -> dict[str, float]:
    if given is not None:
        return {k: float(v) for k, v in given.items()}
    return {k: float(v) for k, v in load_yaml("configs/grpo.yaml")["collapse"].items()}


def collapse_warnings(scores: Sequence[EpisodeScore],
                      thresholds: dict[str, float] | None = None) -> list[str]:
    """The three failure modes SPEC §14 says to watch for, as human-readable lines.

    Each is a way of scoring well without doing the task, so each is checked against the behaviour
    and not against the reward. Tasks are judged separately: a run can look healthy overall while one
    task has collapsed to a single label.

    Crossing a threshold is reported, never acted on. Stopping the run automatically would hide the
    very dynamics the experiment is about.
    """
    out: list[str] = []
    if not scores:
        return out
    cuts = _thresholds(thresholds)

    for task in sorted({s.task for s in scores}):
        answers = [s.answer for s in scores if s.task == task and s.answer]
        if len(answers) < MIN_FOR_COLLAPSE:
            continue
        label, hits = Counter(answers).most_common(1)[0]
        share = hits / len(answers)
        if share > cuts["single_label"]:
            out.append(f"single-label collapse on {task}: {share:.0%} of answers are {label} "
                       f"({hits}/{len(answers)})")

    controls = [s for s in scores if s.condition != "ERROR_CRITICAL"]
    if len(controls) >= MIN_FOR_COLLAPSE:
        share = sum(s.false_flag for s in controls) / len(controls)
        if share > cuts["always_distrust"]:
            out.append(f"always-distrust collapse: {share:.0%} of control episodes got a false flag "
                       f"({sum(s.false_flag for s in controls)}/{len(controls)})")

    if len(scores) >= MIN_FOR_COLLAPSE:
        share = sum(s.format_failure for s in scores) / len(scores)
        if share > cuts["format_failure"]:
            out.append(f"format drift: {share:.0%} of completions did not parse "
                       f"({sum(s.format_failure for s in scores)}/{len(scores)})")
    return out
