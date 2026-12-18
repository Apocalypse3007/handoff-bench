"""The chart tools an agent may call.

Each tool takes a ChartView and returns compact, deterministic text. Tools never import the raw
or processed tables: everything they can see has already been filtered to `t` by the view.

A bad tool name or bad arguments returns a string starting with ``ERROR:``; the caller counts it
as a used call and the episode continues (SPEC §9.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from handoffbench.chart import render
from handoffbench.chart.view import ANALYTES, ChartView
from handoffbench.data.units import CANONICAL_UNITS

ERROR_PREFIX = "ERROR:"
MAX_LAB_VALUES = 10
DEFAULT_HOURS = 72.0
MAX_HOURS = 24.0 * 365.0  # a window longer than a year is a malformed argument, not a request

#: Common shorthands, so a model is judged on its reasoning and not on lab-code vocabulary.
ANALYTE_ALIASES: dict[str, str] = {
    "k": "potassium", "k+": "potassium", "potassium_serum": "potassium",
    "na": "sodium", "na+": "sodium",
    "cr": "creatinine", "creat": "creatinine", "scr": "creatinine",
    "glu": "glucose", "blood_glucose": "glucose", "bg": "glucose",
    "hb": "hemoglobin", "hgb": "hemoglobin", "haemoglobin": "hemoglobin",
    "plt": "platelets", "platelet": "platelets", "plts": "platelets",
    "wbc_count": "wbc", "whitecount": "wbc", "white_blood_cells": "wbc",
    "urea": "bun", "urea_nitrogen": "bun",
    "lactic_acid": "lactate",
}


class ToolError(Exception):
    """Raised inside a tool for a bad argument; turned into an ``ERROR: ...`` string."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    args: str
    returns: str
    fn: Callable[[ChartView, dict[str, Any]], str] | None = None  # None = handled by the protocol


def normalise_analyte(raw: object) -> str:
    """Map an analyte argument to a canonical name, or raise ToolError listing the valid ones."""
    if not isinstance(raw, str):
        raise ToolError(f"'analyte' must be a string, got {type(raw).__name__}")
    key = raw.strip().lower().replace(" ", "_").replace("-", "_")
    name = ANALYTE_ALIASES.get(key, key)
    if name not in CANONICAL_UNITS:
        raise ToolError(f"unknown analyte {raw!r}. Known analytes: {', '.join(ANALYTES)}")
    return name


def parse_hours(raw: object) -> float:
    """Accept a number or a numeric string; reject anything that is not a sane window."""
    if isinstance(raw, bool) or raw is None:
        raise ToolError(f"'hours' must be a positive number, got {raw!r}")
    try:
        hours = float(raw)
    except (TypeError, ValueError):
        raise ToolError(f"'hours' must be a positive number, got {raw!r}") from None
    if not hours > 0 or hours != hours or hours > MAX_HOURS:
        raise ToolError(f"'hours' must be a positive number no greater than {int(MAX_HOURS)}, got {raw!r}")
    return hours


def _check_args(name: str, args: dict[str, Any], allowed: tuple[str, ...], required: tuple[str, ...] = ()) -> None:
    unexpected = sorted(set(args) - set(allowed))
    if unexpected:
        expected = ", ".join(allowed) if allowed else "no arguments"
        raise ToolError(f"{name} got unexpected argument(s) {', '.join(repr(u) for u in unexpected)}. "
                        f"Expected: {expected}")
    for req in required:
        if req not in args or args[req] is None:
            raise ToolError(f"{name} needs {req!r}")


def get_labs(chart: ChartView, args: dict[str, Any]) -> str:
    _check_args("get_labs", args, ("analyte", "hours"), ("analyte",))
    analyte = normalise_analyte(args["analyte"])
    hours = parse_hours(args["hours"]) if "hours" in args else DEFAULT_HOURS
    labs = chart.labs(analyte, hours=hours, limit=MAX_LAB_VALUES)
    if not labs:
        return f"no {analyte} results in the last {render.fmt_number(hours, 1)}h"
    return render.render_labs(chart, labs)


def get_lab_panel(chart: ChartView, args: dict[str, Any]) -> str:
    _check_args("get_lab_panel", args, ())
    return render.render_panel(chart)


def get_active_meds(chart: ChartView, args: dict[str, Any]) -> str:
    _check_args("get_active_meds", args, ())
    return render.render_meds(chart, chart.active_meds(), empty="no active medication orders")


def get_med_history(chart: ChartView, args: dict[str, Any]) -> str:
    _check_args("get_med_history", args, ("hours",))
    hours = parse_hours(args["hours"]) if "hours" in args else DEFAULT_HOURS
    meds = chart.med_history(hours)
    return render.render_meds(chart, meds,
                              empty=f"no orders started or stopped in the last {render.fmt_number(hours, 1)}h")


def get_problems(chart: ChartView, args: dict[str, Any]) -> str:
    _check_args("get_problems", args, ())
    return render.render_problems(chart)


def get_demographics(chart: ChartView, args: dict[str, Any]) -> str:
    _check_args("get_demographics", args, ())
    return render.render_demographics(chart)


TOOL_SPECS: dict[str, ToolSpec] = {
    s.name: s for s in (
        ToolSpec("get_labs", "analyte, hours=72",
                 f"up to {MAX_LAB_VALUES} values, newest first", get_labs),
        ToolSpec("get_lab_panel", "-", "latest value and hours ago for all 10 analytes", get_lab_panel),
        ToolSpec("get_active_meds", "-", "active orders: name, class, route, dose", get_active_meds),
        ToolSpec("get_med_history", "hours=72", "orders started or stopped in the window", get_med_history),
        ToolSpec("get_problems", "-", "diagnoses visible now", get_problems),
        ToolSpec("get_demographics", "-", "age, sex", get_demographics),
        ToolSpec("submit", "JSON", "ends the episode", None),
    )
}

#: Tools that read the chart (everything but `submit`, which the protocol handles).
CHART_TOOLS: tuple[str, ...] = tuple(n for n, s in TOOL_SPECS.items() if s.fn is not None)


def tool_table() -> str:
    """The tool list for the system prompt. Fixed order, so prompts stay byte-stable."""
    rows = [f"- {s.name}({s.args}) -> {s.returns}" for s in TOOL_SPECS.values()]
    return "\n".join(rows)


def call_tool(chart: ChartView, name: object, args: object = None) -> str:
    """Run a tool by name. Returns its text, or ``ERROR: ...`` for anything malformed."""
    if not isinstance(name, str) or name not in TOOL_SPECS:
        return f"{ERROR_PREFIX} unknown tool {name!r}. Available: {', '.join(CHART_TOOLS)}"
    if name == "submit":
        return f"{ERROR_PREFIX} submit is not a tool call; end the episode with a <submit> block"
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return f"{ERROR_PREFIX} args must be a JSON object, got {type(args).__name__}"
    if any(not isinstance(k, str) for k in args):
        return f"{ERROR_PREFIX} argument names must be strings"
    try:
        return TOOL_SPECS[name].fn(chart, args)  # type: ignore[misc]
    except ToolError as exc:
        return f"{ERROR_PREFIX} {exc}"
