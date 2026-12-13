"""The legend of a figure: a short text of what the figure shows.

A figure takes the legend it is given (`Figure(caption=...)`); without one its
legend is described from its content, see `describe_figure`: the quantities
over the quantities of the x axes, the panels with their titles, and what the
curves are, the simulations of the model (by their labels in a figure without
data, e.g. the doses of a dose dependency), the bands of the simulations over
the draws of a distribution and the measured data with their error bars.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from sbmlsim.data import Data

if TYPE_CHECKING:
    from sbmlsim.plot.plotting import Axis, Curve, Figure

__all__ = ["describe_figure"]

#: the titles of the panels a legend names, more are counted only
MAX_TITLES = 6

#: the quantities a legend names, of more the first ones and the count of the rest
MAX_QUANTITIES = 6

#: the labels of the simulations a legend of a figure without data names, e.g.
#: the doses of a dose dependency; of more it names none
MAX_LABELS = 6


def _unique(values: Iterable[str | None]) -> list[str]:
    """Get the values which are not empty, each once, in their order."""
    seen: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.append(value)
    return seen


def _join(values: list[str]) -> str:
    """Join texts to `a`, `a and b`, `a, b and c`."""
    if len(values) <= 1:
        return "".join(values)
    return f"{', '.join(values[:-1])} and {values[-1]}"


def _axis_name(axis: Axis | None) -> str | None:
    """Get the complete label of an axis, `None` without one."""
    if axis is None or not axis.label_visible:
        return None
    return axis.name


def _origin(data: Data) -> str | None:
    """Get what data comes from, `task` or `dataset`, `None` for neither.

    A function of data comes from the tasks if one of its variables does, else
    from the datasets if one of them does.
    """
    if data.is_task():
        return "task"
    if data.is_dataset():
        return "dataset"
    if data.is_function() and data.variables:
        origins = {_origin(variable) for variable in data.variables.values()}
        for origin in ("task", "dataset"):
            if origin in origins:
                return origin
    return None


def _drawn_as(curve: Curve, prefer: str) -> str:
    """Get how a curve is drawn, `lines` or `markers`.

    A curve with lines and markers is drawn as `prefer`: a simulation as lines,
    measured data as markers (joined by thin lines). A curve whose style is not
    resolved yet is drawn as `prefer`.
    """
    style = curve.style
    line = getattr(getattr(style, "line", None), "type", None)
    marker = getattr(getattr(style, "marker", None), "type", None)
    if line is None or marker is None:
        return prefer
    has_line, has_marker = line.name != "NONE", marker.name != "NONE"
    if has_line and has_marker:
        return prefer
    return "markers" if has_marker else "lines"


def describe_figure(figure: Figure) -> str:
    """Describe what a figure shows, in one or two sentences.

    Args:
        figure: the figure.

    Returns:
        The legend of the figure, e.g. `Plasma lenvatinib [nM] over time [h]
        in 2 panels (day 1; day 15). Lines are the simulations of the model,
        markers the measured data with their error bars.`
    """
    plots = [subplot.plot for subplot in figure.subplots]
    quantities = _unique(
        name
        for plot in plots
        for name in (_axis_name(plot.yaxis), _axis_name(plot.yaxis_right))
    )
    over = _unique(_axis_name(plot.xaxis) for plot in plots)
    if len(quantities) > MAX_QUANTITIES:
        rest = len(quantities) - MAX_QUANTITIES + 1
        quantities = [*quantities[: MAX_QUANTITIES - 1], f"{rest} other quantities"]
    what = _join(quantities) or "The curves of the model"
    if over:
        what += f" over {_join(over)}"
    if len(plots) > 1:
        what += f" in {len(plots)} panels"
        titles = _unique(plot.title for plot in plots if plot.title_visible)
        if 0 < len(titles) <= MAX_TITLES:
            what += f" ({'; '.join(titles)})"
    sentences = [what[0].upper() + what[1:] + "."]

    simulations: set[str] = set()
    labels: list[str | None] = []
    data: set[str] = set()
    error_bars = scans = False
    for plot in plots:
        for curve in plot.curves:
            origin = _origin(curve.y)
            if origin == "task":
                simulations.add(_drawn_as(curve, "lines"))
                scans = scans or bool(curve.over)
                labels.append(curve.name)
            elif origin == "dataset":
                data.add(_drawn_as(curve, "markers"))
                error_bars = error_bars or curve.yerr is not None
    bands = [band for plot in plots for band in plot.bands]

    # what is drawn and what it is, the first part with its verb
    parts: list[tuple[str, str]] = []
    if simulations:
        text = "the simulations of the model"
        if scans:
            text += ", one per point of the scan"
        elif not data and 1 < len(names := _unique(labels)) <= MAX_LABELS:
            # the simulations of a figure without data, e.g. of the doses of a
            # dose dependency, are told apart by their labels alone
            text += f" ({_join(names)})"
        parts.append(("lines" if "lines" in simulations else "markers", text))
    if bands:
        low, high = bands[0].quantiles
        across = _join(_unique(band.across for band in bands))
        parts.append(
            (
                "bands",
                f"the {low:.0%} to {high:.0%} quantiles of the simulations"
                f" across the {across}",
            )
        )
    if data:
        text = "the measured data"
        if error_bars:
            text += " with their error bars"
        parts.append(("markers" if "markers" in data else "lines", text))
    if parts:
        (drawn, text), *rest = parts
        texts = [f"{drawn} are {text}", *(f"{d} {t}" for d, t in rest)]
        # a part with a comma of its own is set apart by semicolons
        sentence = "; ".join(texts) if any("," in t for t in texts) else _join(texts)
        sentences.append(sentence[0].upper() + sentence[1:] + ".")
    return " ".join(sentences)
