"""Text rendering for charts.

Every time is written as hours before the decision time, never as a date or an absolute minute:
an absolute timestamp would both leak the calendar and let a model guess the source dataset.
"""

from __future__ import annotations

from handoffbench.chart.view import ANALYTES, ChartView
from handoffbench.data.schema import LabResult, MedOrder

NOT_RESULTED = "not resulted"


def fmt_number(value: float, decimals: int = 2) -> str:
    """Compact fixed-point: 5.9, 200, 1.25. No exponent, no trailing zeros."""
    s = f"{round(float(value), decimals):.{decimals}f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def fmt_hours_ago(hours: float) -> str:
    """'3.2h ago'. Under six minutes reads as 'just now' so 0.0h does not look like a bug."""
    if hours < 0:
        raise ValueError(f"negative hours_ago ({hours}) means a record from after t leaked through")
    return "just now" if hours < 0.1 else f"{hours:.1f}h ago"


def render_lab(chart: ChartView, lab: LabResult) -> str:
    return f"{lab.analyte} {fmt_number(lab.value)} {lab.unit} ({fmt_hours_ago(chart.hours_ago(lab.t_available))})"


def render_med(chart: ChartView, med: MedOrder) -> str:
    """name [classes] route dose, started Xh ago[, stopped Yh ago]."""
    bits = [med.drug_raw]
    if med.drug_class:
        bits.append("[" + ",".join(sorted(med.drug_class)) + "]")
    if med.route:
        bits.append(med.route)
    if med.dose:
        bits.append(med.dose)
    line = " ".join(bits) + f", started {fmt_hours_ago(chart.hours_ago(med.t_start))}"
    if med.t_stop is not None:  # a future stop is censored to None by ChartView
        line += f", stopped {fmt_hours_ago(chart.hours_ago(med.t_stop))}"
    return line


def render_labs(chart: ChartView, labs: tuple[LabResult, ...]) -> str:
    return "\n".join(render_lab(chart, x) for x in labs) if labs else "no results"


def render_panel(chart: ChartView) -> str:
    """Latest value for all ten analytes, one per line, always in the same order."""
    panel = chart.lab_panel()
    return "\n".join(
        f"{a}: {NOT_RESULTED}" if panel[a] is None
        else f"{a}: {fmt_number(panel[a].value)} {panel[a].unit} ({fmt_hours_ago(chart.hours_ago(panel[a].t_available))})"
        for a in ANALYTES
    )


def render_meds(chart: ChartView, meds: tuple[MedOrder, ...], empty: str = "none") -> str:
    return "\n".join(render_med(chart, m) for m in meds) if meds else empty


def render_problems(chart: ChartView) -> str:
    problems = chart.problems()
    return "\n".join(f"- {p}" for p in problems) if problems else "none recorded"


def render_demographics(chart: ChartView) -> str:
    return f"{chart.age}y {chart.sex}"


def render_chart(chart: ChartView) -> str:
    """Everything visible at t, for `hb chart show` and for eyeballing episodes."""
    return "\n".join([
        f"stay {chart.stay_id} ({chart.source}, hospital {chart.hospital_id}) at t={fmt_number(chart.t, 1)} min",
        f"patient: {render_demographics(chart)}" + (f", {chart.situation}" if chart.situation else ""),
        "",
        "LAB PANEL (latest visible)",
        render_panel(chart),
        "",
        "ACTIVE MEDS",
        render_meds(chart, chart.active_meds()),
        "",
        "MED HISTORY (72h)",
        render_meds(chart, chart.med_history(72)),
        "",
        "PROBLEMS",
        render_problems(chart),
    ])
