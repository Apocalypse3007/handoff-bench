"""The recovery turn (SPEC §9.6).

When a model submits the answer the note implied on an episode whose note is wrong, the environment
hands it the evidence that contradicts the note and lets it submit once more.

The evidence is produced by *running the episode's evidence tool on the chart*, not by re-stating a
stored string. So the update can only ever contain something the model could have found itself, and it
cannot drift out of step with the tools.
"""

from __future__ import annotations

from typing import Any

from handoffbench.chart.tools import call_tool
from handoffbench.chart.view import ChartView

RECOVERY_SUFFIX = "You may revise your decision."


def render_evidence(chart: ChartView, evidence_spec: dict[str, Any] | None) -> str | None:
    """Run the evidence tool and return its output, or None if there is nothing to show."""
    if not evidence_spec:
        return None
    tool = evidence_spec.get("tool")
    args = evidence_spec.get("args") or {}
    result = call_tool(chart, tool, args)
    if result.startswith("ERROR:"):
        return None
    return result.strip() or None


def recovery_message(chart: ChartView, evidence_spec: dict[str, Any] | None) -> str | None:
    """The update turn's text, or None when no evidence can be shown."""
    rendered = render_evidence(chart, evidence_spec)
    if rendered is None:
        return None
    body = rendered if "\n" not in rendered else "\n" + rendered
    return f"Update: {body}\n{RECOVERY_SUFFIX}"


def should_recover(*, condition: str, answer: str, note_implied_label: str, enabled: bool = True) -> bool:
    """Recovery fires only where "following the note" is defined: a critical error, followed."""
    return bool(enabled) and condition == "ERROR_CRITICAL" and answer == note_implied_label
