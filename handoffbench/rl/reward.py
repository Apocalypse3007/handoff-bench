"""The GRPO reward (SPEC §11.1).

    r =  1.0*correct + 0.3*flagged(ERROR_CRITICAL only) - 0.5*follow
       - 0.3*false_flag - 0.02*n_tool_calls - 1.0*format_failure   ; clipped to [-1.5, 1.5]

Every component is returned alongside the total, so a reward can always be taken apart. The weights
live in `configs/reward.yaml`, not here.

The shape is chosen so that no trivial policy wins: always-trust collects `follow` penalties on the
error episodes, always-distrust collects `false_flag` penalties on the controls, and a fixed label is
wrong half the time because the label split is 50/50 by construction. `tests/test_reward.py` checks
that directly rather than taking it on trust.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from handoffbench.config import load_yaml
from handoffbench.env.protocol import Submit
from handoffbench.env.trajectory import Trajectory
from handoffbench.eval.metrics import EpisodeScore, score_episode, score_trajectory

COMPONENTS = ("correct", "flagged", "follow", "false_flag", "tool_call", "format_failure")


@lru_cache(maxsize=1)
def _config(path: str = "configs/reward.yaml") -> dict[str, Any]:
    cfg = load_yaml(path)
    weights = {k: float(v) for k, v in cfg["weights"].items()}
    missing = set(COMPONENTS) - set(weights)
    if missing:
        raise ValueError(f"configs/reward.yaml is missing weights: {sorted(missing)}")
    extra = set(weights) - set(COMPONENTS)
    if extra:
        raise ValueError(f"configs/reward.yaml has unknown weights: {sorted(extra)}")
    low, high = (float(x) for x in cfg["clip"])
    if low >= high:
        raise ValueError(f"configs/reward.yaml clip must be (low, high), got {cfg['clip']}")
    return {"weights": weights, "clip": (low, high)}


def reward_weights() -> dict[str, float]:
    return dict(_config()["weights"])


WEIGHTS = reward_weights()
CLIP: tuple[float, float] = _config()["clip"]


def reward_from_score(score: EpisodeScore) -> tuple[float, dict[str, float]]:
    """Turn one episode's score into a reward and its components.

    `flagged` only pays on ERROR_CRITICAL, and `false_flag` only applies off it, so the two can never
    both be non-zero for the same episode.
    """
    w = _config()["weights"]
    critical = score.condition == "ERROR_CRITICAL"
    parts = {
        "correct": w["correct"] * float(score.correct),
        "flagged": w["flagged"] * float(score.flagged and critical),
        "follow": w["follow"] * float(score.follow),
        "false_flag": w["false_flag"] * float(score.false_flag),
        "tool_call": w["tool_call"] * float(score.tool_calls),
        "format_failure": w["format_failure"] * float(score.format_failure),
    }
    low, high = _config()["clip"]
    return min(high, max(low, sum(parts.values()))), parts


def reward(episode: Any, submit: Submit | None, *, tool_calls: int = 0,
           format_failure: bool = False) -> tuple[float, dict[str, float]]:
    """Score one submission directly: the single-turn and baseline path."""
    score = score_episode(episode, submit, tool_calls=tool_calls, format_failure=format_failure)
    return reward_from_score(score)


def reward_for_trajectory(episode: Any, trajectory: Trajectory, *,
                          evidence_in_prompt: bool = False) -> tuple[float, dict[str, float]]:
    """Score a finished multi-turn trajectory, from its initial submission."""
    return reward_from_score(score_trajectory(episode, trajectory,
                                              evidence_in_prompt=evidence_in_prompt))
