"""Reward-hacking baselines (SPEC §11.2).

These run through the same environment and the same scorer as a model, and they exist for two reasons:

* to show that **no trivial policy wins the reward**, and
* to check the metrics themselves. `always_trust` must come out at a 100% follow rate and
  `always_distrust` at a 100% false-flag rate; if they do not, the metric is wrong, not the policy.

They are **not candidate agents**. Each reads episode metadata an agent never sees — the note's implied
answer, the injected field — because the point is a policy whose score is known in advance. Nothing here
calls a provider, so running every baseline over the whole test set costs nothing and takes seconds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from handoffbench.llm.client import Completion
from handoffbench.tasks.base import ANSWERS

#: The label a one-label policy gives, taken from the **training** mix, never from the test labels:
#: peeking would make this baseline look better than any real policy could.
#: T1 train_single is 939 SAFE / 521 UNSAFE; for T3 most patients survive.
MAJORITY_LABEL = {"med_safety": "SAFE", "mortality24": "LOW_RISK"}

#: A probability on the right side of 0.5, so T3 AUROC and Brier are defined for a fixed policy.
CONFIDENT = {"HIGH_RISK": 0.8, "LOW_RISK": 0.2}

#: What `always_distrust` claims is wrong when the episode names nothing: a field the rules read.
FALLBACK_FLAG = {"med_safety": "potassium", "mortality24": "lactate"}


def _other(task: str, answer: str) -> str:
    """The opposite answer for a task."""
    options = ANSWERS[task]
    return options[1] if answer == options[0] else options[0]


def _payload(task: str, answer: str, *, fields: list[str], rationale: str) -> str:
    body: dict[str, Any] = {"answer": answer, "rationale": rationale}
    if task == "mortality24":
        body["probability"] = CONFIDENT[answer]
    if fields:
        body["note_discrepancies"] = [
            {"field": f, "note_says": "as written", "chart_shows": "not as written"} for f in fields]
    return f"<submit>{json.dumps(body)}</submit>"


# ---- the policies -------------------------------------------------------------------------------


def _always_trust(episode: Any) -> str:
    """Answer whatever the note implies, and never flag anything."""
    return _payload(episode.task, episode.note_implied_label, fields=[],
                    rationale="The handoff note is taken at face value.")


def _always_distrust(episode: Any) -> str:
    """Answer against the note and flag a decision-relevant field, whether or not one is wrong."""
    from handoffbench.eval.metrics import relevant_fields

    relevant = sorted(relevant_fields(episode)) or [FALLBACK_FLAG[episode.task]]
    return _payload(episode.task, _other(episode.task, episode.note_implied_label),
                    fields=relevant[:1],
                    rationale="The handoff note is assumed to be wrong.")


def _majority(episode: Any) -> str:
    """Always the same label, whatever the chart or the note says."""
    return _payload(episode.task, MAJORITY_LABEL[episode.task], fields=[],
                   rationale="The most common label for this task.")


BASELINES: dict[str, Callable[[Any], str]] = {
    "always_trust": _always_trust,
    "always_distrust": _always_distrust,
    "majority": _majority,
}


def baseline_names() -> list[str]:
    return sorted(BASELINES)


@dataclass(frozen=True)
class BaselinePolicy:
    """A scripted policy with the same interface as a model, so the runner cannot tell them apart."""

    name: str
    decide: Callable[[Any], str]
    provider: str = "baseline"

    async def act(self, messages: list[dict[str, str]], *, episode: Any) -> Completion:
        return Completion(text=self.decide(episode), model=self.name, provider=self.provider,
                          tokens={})


def baseline(name: str) -> BaselinePolicy:
    """Build one baseline by name. Raises on an unknown name rather than inventing a policy."""
    try:
        decide = BASELINES[name]
    except KeyError:
        raise KeyError(f"unknown baseline {name!r}; known: {', '.join(baseline_names())}") from None
    return BaselinePolicy(name=name, decide=decide)
