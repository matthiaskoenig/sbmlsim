"""The figure model of an experiment resolved into a chart of the renderer.

`figure_chart` reads the data of every curve, band and shaded area of a
`Figure` from its experiment and writes them as the elements of a `Chart`,
the spec `figure/1` which the renderer of sbmlsim-core draws:

- a `SubPlot` is a plot of the chart at its cell and spans, its `Axis`es the
  axes of the plot in the unit the data is converted to (a unit id of a
  model is resolved to its unit, shown in its short form), the right y axis
  the axis `y2`;
- a curve of points is a curve with its error bars, a curve over the points
  of a scan a curve per point in the colours, line styles and legend labels
  of `sbmlsim.plot.points.point_styles`, from `COLORBAR_FROM` points with a
  colour bar of its first dimension over the range of its values (a band per
  point of a dimension of labels, `colorbar_arguments`) and one legend entry
  whose swatch is the middle colour of the points; a bar curve is a bar
  element, outlined by the line of its style, stacked bars are refused;
- a `Band` is a band of its quantiles with its median, its area at `AREA_Z`
  beneath every line of the plot and its median at `MEDIAN_Z` over the areas
  of every band; its opacity is its own or `FigureSettings.band_alpha`; a
  `ShadedArea` is an area at `AREA_Z`;
- the error bars of a curve and of bars have caps of the `capsize` of their
  curve, else of `FigureSettings.errorbar_capsize`;
- a linear y axis without a declared lower end whose values are all at 0 or
  above it starts at 0, cuts the error bars which reach below 0 at the axis and
  draws a marker at an edge of the plot whole: the rule of the renderer of
  sbmlsim-core 0.67.1, as the panels of sbmlsim-web draw such an axis, which
  sbmlsim leaves to it;
- a `Rule` of the plot and then of its figure is a rule at `RULE_Z`, beneath
  the lines and over the areas, or with `above` at `RULE_ABOVE_Z`, over the
  lines and markers, at its value in the unit of its axis, in the colour of
  the text without a colour of its own; a `LegendEntry` is a curve
  without points, the legend entry alone, after every other element of the
  plot, so the entries of the data come first;
- the `FigureSettings` are the size (`PX_PER_INCH` pixels per inch), the
  resolution of the PNG (`fig_dpi`), the fonts (a point is a pixel; the sizes
  of the x and y tick labels and the weights of the titles and the axis
  labels, `normal` or `bold`), the spacing of the grid and the place and
  scope of the legends.

A legend entry is a legend group of the chart: elements of one label and one
look share their group, so the renderer shows them once, also in the legend
of a row (`legend_scope="row"`). The look of an element without a colour is
its place among the elements without a colour of its plot, which the renderer
colours by it.

The renderer has two font weights (a weight of matplotlib of 600 or more,
or its names of them, is bold; the figure title and the plot titles share
one, bold when either is), no colour of a panel or of the figure, no style of
an axis line and no location of a legend inside a plot; these settings of
the figure model are not drawn. An axis whose `ticks_visible` is false hides
the labels of its ticks and keeps their marks, as matplotlib did. The grid of
a plot is the one of its x axis and of its left y axis, the right y axis
draws none, as in matplotlib. A plot shows the colour bar of every curve or
band which has one, stacked in their order, the same bar once. The points of
a curve of a colour of its own are shades of that colour, which no colour
scale of the renderer has, so they get no colour bar. The lines over
`COLORBAR_FROM` points or more share one legend entry, which toggles all of
them.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from tokenize import TokenError
from typing import TYPE_CHECKING, Any, Final, Literal
from zlib import crc32

import numpy as np
from pint.errors import PintError

from sbmlsim.data import evaluate_function, to_quantity
from sbmlsim.engine import import_core
from sbmlsim.log import warn_once
from sbmlsim.plot.chart import Chart, ChartAxis
from sbmlsim.plot.colors import color_alpha, normalize_color
from sbmlsim.plot.padding import line_values, without_padding
from sbmlsim.plot.plotting import (
    BAND_ALPHA,
    LEGEND_ENTRY_COLOR,
    AbstractCurve,
    Axis,
    AxisScale,
    Band,
    Curve,
    CurveType,
    Figure,
    FigureSettings,
    LegendEntry,
    LineType,
    MarkerType,
    Rule,
    ShadedArea,
    Style,
    YAxisPosition,
)
from sbmlsim.plot.points import (
    BandLine,
    Grids,
    Line,
    PointStyle,
    band_label,
    band_lines,
    colorbar_arguments,
    curve_lines,
    nan_quantiles,
    onto_grid,
    point_styles,
    prediction_bounds,
)
from sbmlsim.result.scan import POINT
from sbmlsim.simulator.formula import affine_direction
from sbmlsim.units import short_unit

if TYPE_CHECKING:
    import xarray as xr

    from sbmlsim.experiment import SimulationExperiment
    from sbmlsim.fit.error_model import ObservationNoise

__all__ = [
    "AREA_Z",
    "MEDIAN_Z",
    "POINTS_PREDICTION_OPACITY",
    "PREDICTION_Z",
    "PX_PER_INCH",
    "RULE_ABOVE_Z",
    "RULE_Z",
    "ElementOrigin",
    "figure_chart",
    "figure_elements",
    "over_opacity",
]

logger = logging.getLogger(__name__)

#: the pixels of a chart per inch of the figure model, so a point of a font
#: or a line is a pixel
PX_PER_INCH: Final = 72.0

#: the line types of the chart by the line types of the figure model
LINE_TYPES: Final[Mapping[LineType, str]] = {
    LineType.SOLID: "solid",
    LineType.DASH: "dashed",
    LineType.DOT: "dotted",
    LineType.DASHDOT: "dashdot",
    LineType.DASHDOTDOT: "dashdot",
    LineType.NONE: "none",
}

#: the marker types of the chart by the marker types of the figure model
MARKER_TYPES: Final[Mapping[MarkerType, str]] = {
    MarkerType.NONE: "none",
    MarkerType.CIRCLE: "circle",
    MarkerType.SQUARE: "square",
    MarkerType.DIAMOND: "diamond",
    MarkerType.TRIANGLEUP: "triangle",
    MarkerType.TRIANGLEDOWN: "triangle_down",
    MarkerType.TRIANGLELEFT: "triangle_left",
    MarkerType.TRIANGLERIGHT: "triangle_right",
    MarkerType.PLUS: "plus",
    MarkerType.XCROSS: "x",
    MarkerType.STAR: "star",
    MarkerType.HDASH: "plus",
    MarkerType.VDASH: "plus",
}

#: the line types of the chart by the line styles of the points of a second
#: `over` dimension, `sbmlsim.plot.points.LINE_STYLES`
POINT_LINE_TYPES: Final[Mapping[str, str]] = {
    "-": "solid",
    "--": "dashed",
    ":": "dotted",
    "-.": "dashdot",
}

#: the colour of the legend entries of the line styles of a second dimension
NEUTRAL: Final = "#666666"

#: the fill of a marker without fill, a hollow marker
HOLLOW: Final = "none"

#: the drawing order (`z` of the chart) of the areas of the bands and shaded
#: areas: beneath every line of a plot (0), above an image (-1), so the lines
#: are drawn over every area whatever their order, the areas among themselves
#: in the order of their curves
AREA_Z: Final = -0.5

#: the opacity of the prediction band of a band over the points of a scan
#: (`over`) relative to the one of its band, which is drawn at its own: the
#: areas of several doses add up where they overlap, so they stay as light as
#: the bands of the doses without one; a band of one point is drawn darker
#: over its prediction band instead, see `over_opacity`
POINTS_PREDICTION_OPACITY: Final = 0.5

#: the drawing order of the area of a prediction band: beneath the area of
#: every band of the draws (`AREA_Z`), so the lighter outer area of one band
#: never covers the inner area of another
PREDICTION_Z: Final = -0.6

#: the drawing order of the median of a band (`median_z` of `ChartPlot.band`,
#: sbmlsim-core 0.51.0): the default of a line, over the area of every band
MEDIAN_Z: Final = 0.0

#: the drawing order of a rule: beneath the lines and markers of a plot (0)
#: and over its areas (`AREA_Z`), as the line of a change under the data
RULE_Z: Final = -0.25

#: the drawing order of a rule with `above`: over the lines and markers of a
#: plot (0) and the medians of its bands (`MEDIAN_Z`), as matplotlib's
#: `axvline(zorder=3)` over the data, e.g. the dotted line of a change which
#: stays visible where the data covers it; the figure model sets no `z` above
#: it (every element sbmlsim draws is at 0 or beneath, `AREA_Z`, `RULE_Z`,
#: `MEDIAN_Z`), so a `z` setting of a curve must stay below it
RULE_ABOVE_Z: Final = 1.0

#: the methods of `ChartPlot` whose elements without a colour take the next
#: colour of the colour cycle of the renderer; a rule takes the colour of
#: the text and none of the cycle
CYCLED_METHODS: Final = frozenset({"curve", "bar", "band", "area"})

#: the font weights of matplotlib by name which the renderer draws bold
#: the defaults of the settings the renderer cannot carry
DEFAULT_FACECOLOR: Final = "white"

BOLD_WEIGHTS: Final = frozenset(
    {"semibold", "demibold", "demi", "bold", "heavy", "extra bold", "black"}
)

#: the curve types the renderer draws as bars, with whether they are horizontal
BAR_TYPES: Final[Mapping[CurveType, bool]] = {
    CurveType.BAR: False,
    CurveType.HORIZONTALBAR: True,
}

#: the errors of `SimulationExperiment.Q` for a unit it cannot resolve: pint
#: for a unit it does not know or cannot parse (`UndefinedUnitError` and the
#: syntax errors are `PintError`s, the tokenizer of a text which is no
#: expression a `TokenError`), a `ValueError` for a unit id which the models
#: of the experiment define differently
_UNIT_ERRORS: Final = (PintError, ValueError, TokenError)

type AxisKey = Literal["x", "y", "y2"]


def figure_chart(
    experiment: SimulationExperiment,
    figure: Figure,
    settings: FigureSettings | Mapping[str, Any] | None = None,
) -> Chart:
    """Resolve a figure of the figure model into a chart.

    Args:
        experiment: the experiment which ran, its data and figure settings.
        figure: the figure.
        settings: the settings of the run, see `figure_elements`.

    Returns:
        The chart.

    Raises:
        ValueError: see `figure_elements`.
    """
    chart, _ = figure_elements(experiment, figure, settings)
    return chart


def figure_elements(
    experiment: SimulationExperiment,
    figure: Figure,
    settings: FigureSettings | Mapping[str, Any] | None = None,
) -> tuple[Chart, list[ElementOrigin]]:
    """Resolve a figure of the figure model into a chart and the origin of its elements.

    The chart is the one of `figure_chart`, and the origin of every element
    names the curve, band or area of the figure model it draws and the point
    of a scan of a curve per point, so a live figure binds the elements of the
    very spec of the static figure to the simulations which draw them
    (`sbmlsim.live.live_figures`).

    Args:
        experiment: the experiment which ran, its data and figure settings.
        figure: the figure.
        settings: the settings of the run, a `FigureSettings` or overrides of
            the defaults, which the settings of the experiment and of the
            figure override, see `Figure.resolved_settings`.

    Returns:
        The chart and the origin of every element, in the order they were
        added.

    Raises:
        ValueError: for a stacked bar curve, a curve on the right y axis of a
            plot without one, a subplot without its cell, a category axis
            which is logarithmic and the errors of `curve_lines`,
            `band_lines` and `Data.get_data`.
    """
    resolved = figure.resolved_settings(experiment, run=settings)
    width, height = figure.size(resolved)
    _warn_unsupported(figure, resolved)
    chart = Chart(
        width * PX_PER_INCH,
        height * PX_PER_INCH,
        title=figure.name or None,
        rows=figure.num_rows,
        columns=figure.num_cols,
        wspace=resolved.fig_subplots_wspace,
        hspace=resolved.fig_subplots_hspace,
        fonts={
            "title": resolved.fig_titlesize,
            "plot_title": resolved.axes_titlesize,
            "label": resolved.axes_labelsize,
            "tick": resolved.xtick_labelsize,
            "tick_y": resolved.ytick_labelsize,
            "legend": resolved.legend_fontsize,
            # the figure title and the plot titles share one weight
            "title_weight": _weight(
                resolved.fig_titleweight, resolved.axes_titleweight
            ),
            "label_weight": _weight(resolved.axes_labelweight),
        },
        legend_scope=resolved.legend_scope,
        legend_position=resolved.legend_position,
        legend_loc=resolved.legend_loc,
        dpi=resolved.fig_dpi,
    )
    groups = _Groups()
    # the whole arrays of the tasks, which the data of many selections of one
    # array share, e.g. the lines of the draws of a curve
    arrays: dict[Hashable, tuple[xr.DataArray, str | None]] = {}
    # the time points of the bands of a ragged result, which the bands of
    # the variables of one task share
    grids = Grids()
    origins: list[ElementOrigin] = []
    for subplot in figure.subplots:
        plot = subplot.plot
        if subplot.row is None or subplot.col is None:
            raise ValueError(
                f"The plot '{plot.sid}' has no row and column in the figure "
                f"'{figure.sid}'."
            )
        builder = _PlotBuilder(
            experiment,
            plot.sid or "",
            groups,
            arrays,
            grids,
            band_alpha=resolved.band_alpha,
            capsize=resolved.errorbar_capsize,
        )
        y2 = builder.resolve(
            plot.xaxis, plot.yaxis, plot.yaxis_right, plot, figure.rules
        )
        chart_plot = chart.plot(
            subplot.row - 1,
            subplot.col - 1,
            row_span=subplot.row_span,
            column_span=subplot.col_span,
            title=plot.name if plot.name and plot.title_visible else None,
            x=builder.axis("x", plot.xaxis),
            y=builder.axis("y", plot.yaxis),
            y2=builder.axis("y2", y2) if y2 is not None else None,
            legend=plot.legend,
            legend_swatches=builder.swatches or None,
        )
        for mark in builder.marks:
            element_id = getattr(chart_plot, mark.method)(**mark.arguments)
            origins.append(
                ElementOrigin(
                    id=element_id,
                    kind=mark.method,
                    source=mark.source,
                    point=mark.point,
                    index=mark.index,
                    x_unit=builder.units["x"].convert,
                    y_unit=builder.units[mark.arguments.get("axis", "y")].convert,
                )
            )
        for colorbar in builder.colorbars:
            chart_plot.colorbar(**colorbar)
    return chart, origins


def _weight(*weights: str | float) -> Literal["normal", "bold"]:
    """Get the font weight of the renderer of weights of matplotlib, bold if one is."""
    for weight in weights:
        if isinstance(weight, int | float) and not isinstance(weight, bool):
            if weight >= 600:
                return "bold"
        else:
            text = str(weight).strip().lower()
            if text in BOLD_WEIGHTS:
                return "bold"
            try:
                if float(text) >= 600:
                    return "bold"
            except ValueError:
                pass
    return "normal"


def _warn_unsupported(figure: Figure, resolved: FigureSettings) -> None:
    """Warn once per figure of the settings figure/1 cannot carry."""
    if resolved.fig_facecolor != DEFAULT_FACECOLOR:
        logger.warning(
            "The figure '%s' sets fig_facecolor, which the renderer does not "
            "support: it has no background colour, the theme comes from CSS.",
            figure.sid,
        )


def _text(text: str | None) -> str | None:
    r"""Get a text of a label without its outer whitespace, `None` for no text.

    A `\n` inside the text breaks its lines.
    """
    if text is None:
        return None
    return text.strip() or None


@dataclass(frozen=True)
class _Unit:
    """The unit of an axis: the one the data is converted to and the one shown.

    Attributes:
        convert: the unit the data is converted to, `None` for its own unit.
        shown: the short form of the unit, `-` for a dimensionless one.
    """

    convert: str | None = None
    shown: str | None = None


def _unit(experiment: SimulationExperiment, unit: str | None) -> _Unit:
    """Resolve the unit of an axis, also a unit id of a model of the experiment.

    A unit pint and the models do not know is taken as it is; the conversion
    of the data reports it.
    """
    if not unit:
        return _Unit()
    try:
        units = experiment.Q(1.0, unit).units
    except _UNIT_ERRORS:
        return _Unit(unit, unit)
    return _Unit(str(units), short_unit(units) or "-")


@dataclass(frozen=True)
class ElementOrigin:
    """Where an element of a chart comes from in the figure model.

    Attributes:
        id: the id of the element in the spec of the chart.
        kind: the method of `ChartPlot` which added it, e.g. `curve`, `bar`,
            `band` or `area`.
        source: the curve, band or shaded area of the figure model it draws,
            `None` for an element which draws no data: a `Rule`, a
            `LegendEntry` or the entry of the line style of a second
            dimension, which a live figure draws as it is.
        point: the label of every `over` dimension of the point it draws, in
            their order, empty for an element without `over`.
        index: the position of that point along every `over` dimension.
        x_unit: the unit the x of the element is converted to, the one of the
            x axis of its plot, `None` for its own unit.
        y_unit: the unit the y of the element is converted to, the one of its
            y axis, `None` for its own unit.
    """

    id: str
    kind: str
    source: AbstractCurve | None
    point: tuple[Any, ...] = ()
    index: tuple[int, ...] = ()
    x_unit: str | None = None
    y_unit: str | None = None


@dataclass(frozen=True)
class _Mark:
    """An element of a plot: the method of `ChartPlot`, its arguments and its origin."""

    method: str
    arguments: dict[str, Any]
    source: AbstractCurve | None = None
    point: tuple[Any, ...] = ()
    index: tuple[int, ...] = ()
    #: the prediction band of the observations of a band, which takes the
    #: colour of the area of its band
    prediction: bool = False
    #: the opacity of the prediction band beneath the area of a band of the
    #: draws, `None` without one: the area is seen over it, see `over_opacity`
    beneath: float | None = None


def over_opacity(opacity: float, beneath: float) -> float:
    """Get the opacity an area is seen at over an area of the same colour.

    The area of a band of the draws lies over its prediction band, so it is
    seen at `1 - (1 - opacity) (1 - beneath)`, darker than either; its legend
    swatch is drawn at that opacity, so the legend shows the two areas as the
    plot does. The area of a band over its prediction band is itself drawn at
    `over_opacity(alpha, alpha)` of the opacity `alpha` of the band.

    Args:
        opacity: the opacity of the area.
        beneath: the opacity of the area beneath it.

    Returns:
        The opacity of both.
    """
    return 1.0 - (1.0 - opacity) * (1.0 - beneath)


class _Groups:
    """The legend groups of a chart: one per label and look of its elements."""

    def __init__(self) -> None:
        """Create the groups of a chart without any."""
        self._groups: dict[tuple[str, Hashable], str] = {}
        self._names: set[str] = set()

    def of(self, label: str, look: Hashable) -> str:
        """Get the group of the elements of a label and a look.

        Args:
            label: the label of the legend entry.
            look: what the entry looks like, hashable.

        Returns:
            The group, the label for its first look and `<label> (<n>)` for
            the n-th one.
        """
        key = (label, look)
        if key not in self._groups:
            name, n = label, 1
            while name in self._names:
                n += 1
                name = f"{label} ({n})"
            self._names.add(name)
            self._groups[key] = name
        return self._groups[key]


def _style_color(color: Any) -> tuple[str | None, float]:
    """Get a colour of the figure model as `#rrggbb` and its opacity."""
    if color is None:
        return None, 1.0
    return color_alpha(color.color)


def _curve_style(style: Style | None) -> dict[str, Any]:
    """Get the style keywords of `ChartPlot.curve` of the style of a curve.

    A part the style leaves unset is left to the renderer.
    """
    if style is None:
        return {}
    resolved = style.resolve_style()
    kwargs: dict[str, Any] = {}
    if resolved.line is not None:
        color, opacity = _style_color(resolved.line.color)
        if color is not None:
            kwargs["color"] = color
            kwargs["opacity"] = opacity
        if resolved.line.type is not None:
            kwargs["line"] = LINE_TYPES[resolved.line.type]
        if resolved.line.thickness:
            kwargs["width"] = float(resolved.line.thickness)
    marker = resolved.marker
    if marker is not None:
        kwargs["marker"] = MARKER_TYPES[marker.type]
        if marker.size:
            kwargs["size"] = float(marker.size)
        if marker.fill is not None:
            fill, alpha = _style_color(marker.fill)
            kwargs["marker_fill"] = HOLLOW if fill is None or alpha == 0.0 else fill
        if marker.line_color is not None:
            edge, _ = _style_color(marker.line_color)
            if edge is not None:
                kwargs["marker_edge"] = edge
        if marker.line_thickness:
            kwargs["marker_edge_width"] = float(marker.line_thickness)
    return kwargs


def _fill_style(style: Style | None) -> dict[str, Any]:
    """Get the color and fill keywords of a bar or an area of the style of its curve.

    The color is the colour of the line, else of the fill; the fill keeps the
    opacity of its colour, which is the opacity of the element only without a
    fill, so an alpha is applied once.
    """
    if style is None:
        return {}
    resolved = style.resolve_style()
    kwargs: dict[str, Any] = {}
    line, opacity = _style_color(resolved.line.color) if resolved.line else (None, 1.0)
    fill, fill_opacity = (
        _style_color(resolved.fill.color) if resolved.fill else (None, 1.0)
    )
    if line is not None:
        kwargs["color"] = line
        if fill is None:
            kwargs["opacity"] = opacity
    elif fill is not None:
        kwargs["color"] = fill
    if fill is not None:
        kwargs["fill"] = fill
        kwargs["fill_opacity"] = fill_opacity
    return kwargs


def _rule_style(style: Style | None) -> dict[str, Any]:
    """Get the style keywords of `ChartPlot.rule` of the style of a rule.

    The line of the style: its colour and opacity, its type and its width; a
    part the style leaves unset is left to the renderer.
    """
    return {
        key: value
        for key, value in _curve_style(style).items()
        if key in ("color", "opacity", "line", "width")
    }


#: the arguments of an element which are its data and not its look
_DATA_ARGUMENTS: Final = frozenset(
    {"x", "y", "low", "high", "median", "height", "xerr", "yerr", "err", "value"}
    | {"label", "legend", "axis"}
)


def _look(arguments: Mapping[str, Any], without: tuple[str, ...] = ()) -> Hashable:
    """Get the style of the arguments of an element, hashable."""
    return tuple(
        sorted(
            (k, v)
            for k, v in arguments.items()
            if k not in _DATA_ARGUMENTS and k not in without
        )
    )


def _names(values: Any) -> bool:
    """Get whether values are names of categories, i.e. texts."""
    array = np.asarray(values)
    return (
        array.dtype.kind in "OUS"
        and array.size > 0
        and all(isinstance(v, str) for v in array.ravel().tolist())
    )


@dataclass
class _PlotBuilder:
    """The elements of a plot of the figure model, resolved before its axes.

    Attributes:
        experiment: the experiment the data is read from.
        sid: the id of the plot, for the messages.
        groups: the legend groups of the chart.
        arrays: the whole arrays of the tasks of the figure, which the data of
            a selection is selected from, see `Data.get_data`.
        grids: the time points of the bands of a ragged result of the
            figure, see `onto_grid`.
        units: the unit of every axis.
        marks: the elements, in the order they are drawn.
        names: the axes which get names of categories.
        colorbars: the colour bars the plot shows, the keyword arguments of
            `ChartPlot.colorbar`, in the order of their curves.
        swatches: the swatch of a legend group whose elements differ in
            colour, the style keywords of `Chart.plot`.
        band_alpha: the opacity of the area of a band without its own,
            `FigureSettings.band_alpha`.
        capsize: the size of the caps of the error bars of a curve without
            its own, `FigureSettings.errorbar_capsize`.
        axes: the axis of the figure model of every axis of the chart, `None`
            for an axis the plot has not.
    """

    experiment: SimulationExperiment
    sid: str
    groups: _Groups
    arrays: dict[Hashable, tuple[xr.DataArray, str | None]] = field(
        default_factory=dict
    )
    grids: Grids = field(default_factory=Grids)
    units: dict[str, _Unit] = field(default_factory=dict)
    marks: list[_Mark] = field(default_factory=list)
    names: set[str] = field(default_factory=set)
    colorbars: list[dict[str, Any]] = field(default_factory=list)
    swatches: dict[str, dict[str, Any]] = field(default_factory=dict)
    band_alpha: float = BAND_ALPHA
    capsize: float = 0.0
    axes: dict[str, Axis | None] = field(default_factory=dict)

    def resolve(
        self,
        xaxis: Axis | None,
        yaxis: Axis | None,
        right: Axis | None,
        plot: Any,
        rules: Sequence[Rule] = (),
    ) -> Axis | None:
        """Resolve the units and the elements of a plot.

        Args:
            xaxis: the x axis.
            yaxis: the left y axis.
            right: the right y axis.
            plot: the plot of the figure model.
            rules: the rules of its figure, drawn after its own.

        Returns:
            The right y axis, `None` for a plot which draws nothing on it.

        Raises:
            ValueError: for a curve or a rule on the right y axis of a plot
                without one, or a rule whose unit is not the one of its axis.
        """
        curves: list[AbstractCurve] = sorted(
            [*plot.curves, *plot.areas, *plot.bands],
            key=lambda c: c.order if c.order is not None else 0,
        )
        all_rules: list[Rule] = [*plot.rules, *rules]
        on_right = any(
            c.yaxis_position == YAxisPosition.RIGHT for c in [*curves, *all_rules]
        )
        if on_right and right is None:
            raise ValueError(
                f"A curve or a rule of the plot '{self.sid}' is on the right y "
                f"axis, which the plot has not: set it with `Plot.set_yaxis_right`."
            )
        if right is not None and not on_right:
            logger.warning(
                "The plot '%s' has a right y axis, but nothing is drawn on it.",
                self.sid,
            )
            right = None
        for key, axis in (("x", xaxis), ("y", yaxis), ("y2", right)):
            self.units[key] = _unit(self.experiment, axis.unit if axis else None)
            self.axes[key] = axis
        for curve in curves:
            axis: AxisKey = "y2" if curve.yaxis_position == YAxisPosition.RIGHT else "y"
            if isinstance(curve, Curve):
                self._curve(curve, axis)
            elif isinstance(curve, Band):
                self._band(curve, axis)
            elif isinstance(curve, ShadedArea):
                self._area(curve, axis)
        for rule in all_rules:
            self._rule(rule)
        for entry in plot.legend_entries:
            self._legend_entry(entry)
        self._cycled_groups()
        self._over_swatches()
        return right

    def axis(self, key: AxisKey, axis: Axis | None) -> ChartAxis:
        """Get an axis of the chart of an axis of the figure model.

        A plot without the axis hides its label and ticks.

        Args:
            key: the axis of the plot.
            axis: the axis of the figure model, `None` for a plot without it.

        Raises:
            ValueError: for an axis of names of categories which is logarithmic.
        """
        if axis is None:
            return ChartAxis(label_visible=False, ticks_visible=False)
        override = axis.name_override
        if override is not None:
            label, unit = _text(override), None
        else:
            label, unit = _text(axis.label), self.units[key].shown
        log = axis.scale == AxisScale.LOG10
        scale: Literal["linear", "log", "category"] = "log" if log else "linear"
        if key in self.names:
            if log:
                raise ValueError(
                    f"The axis {key} of the plot '{self.sid}' is logarithmic and "
                    f"gets names of categories."
                )
            scale = "category"
        low, high, reverse = axis.min, axis.max, axis.reverse
        if log:
            if low is not None and low <= 0.0:
                logger.warning(
                    "The log axis %s of the plot '%s' has the lower bound %s, which "
                    "is not positive and is left out.",
                    key,
                    self.sid,
                    low,
                )
                low = None
            if high is not None and high <= 0.0:
                logger.warning(
                    "The log axis %s of the plot '%s' has the upper bound %s, which "
                    "is not positive and is left out.",
                    key,
                    self.sid,
                    high,
                )
                high = None
        if low is not None and high is not None and low > high:
            # the bounds of matplotlib in the other direction draw it reversed
            low, high, reverse = high, low, not reverse
        return ChartAxis(
            label=label,
            unit=unit,
            scale=scale,
            min=low,
            max=high,
            reverse=reverse,
            # the grid of a plot is the one of its left y axis, as matplotlib
            # drew it
            grid=axis.grid and key != "y2",
            label_visible=axis.label_visible,
            ticks_visible=axis.ticks_visible,
            # matplotlib keeps the marks of the ticks whose labels it hides
            tick_marks_visible=None if axis.ticks_visible else True,
        )

    def _data(self, curve: AbstractCurve, data: Any, axis: AxisKey) -> Any:
        """Get the values of data of a curve in the unit of an axis, `None` without data."""
        if data is None:
            return None
        return data.get_data(
            experiment=self.experiment,
            to_units=self.units[axis].convert,
            arrays=self.arrays,
        )

    def _positions(self, axis: AxisKey, values: Any) -> Any:
        """Note that an axis gets names of categories, if the values are names."""
        if _names(values):
            self.names.add(axis)
        return values

    def _readout(
        self, formula: str, source: xr.DataArray, axis: AxisKey
    ) -> xr.DataArray:
        """Evaluate the readout in the source unit, then convert to the axis unit."""
        values = evaluate_function(formula, {"y": source}, self.experiment.ureg)
        target = self.units[axis].convert
        if target is not None:
            values = values.copy(
                data=to_quantity(values, self.experiment.ureg).m_as(target)
            )
            values.attrs["units"] = target
        return values

    def _readout_prediction(
        self, band: Band, source: xr.DataArray, noise: ObservationNoise, axis: AxisKey
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Apply the readout after observation noise, in the fitted unit."""
        import xarray as xr

        formula = band.readout
        assert formula is not None
        direction = affine_direction(formula, "y")
        if direction:
            low, high = band.quantiles
            qs = (low, high) if direction > 0 else (1 - high, 1 - low)
            a, b = prediction_bounds(noise, source, band.across, qs)
            if direction < 0:
                a, b = b, a
            return self._readout(formula, a, axis), self._readout(formula, b, axis)

        # A nonmonotone transformation can put both tails on the same side.
        run = self.experiment.uncertainty
        seed = run.settings.seed if run is not None else 0
        key = (self.experiment.sid, band.y.task_id, band.y.selection)
        rng = np.random.default_rng([seed, crc32(repr(key).encode())])
        measured = source.copy(data=noise.sample(source.values, rng))
        return xr.apply_ufunc(
            nan_quantiles,
            self._readout(formula, measured, axis),
            input_core_dims=[[band.across]],
            output_core_dims=[[], []],
            kwargs={"qs": band.quantiles},
        )

    def _group(
        self,
        label: str,
        arguments: Mapping[str, Any],
        kind: str,
        cycle: tuple[int, int] | None = None,
        beneath: float | None = None,
    ) -> str:
        """Get the legend group of an element with a label and its arguments.

        The look of an element is its kind, its style, its error bars and the
        prediction band beneath the area of a band (`beneath`); an element
        without a colour takes the colour of the renderer at its position,
        `cycle`, so that position is part of its look.
        """
        look: tuple[Any, ...] = (
            kind,
            _look(arguments),
            arguments.get("xerr") is not None,
            arguments.get("yerr") is not None,
            arguments.get("median") is not None,
            beneath,
        )
        if cycle is not None:
            look = (*look, cycle)
        return self.groups.of(label, look)

    def _cycled_groups(self) -> None:
        """Give the elements without a colour and with a label their legend group.

        The renderer colours the elements of a plot without a colour of their
        own by their position among them and their number (every element of
        the plot is cycled), so two plots whose elements take the same place
        in the cycle draw them in the same colour and share their legend
        entry, e.g. in the legend of a row.
        """
        uncoloured = [
            m
            for m in self.marks
            if "color" not in m.arguments
            and m.method in CYCLED_METHODS
            and not m.prediction
        ]
        # a prediction band takes the colour the renderer gives its band, so
        # it is no element of the cycle itself
        for mark in self.marks:
            if mark.prediction and "color" not in mark.arguments:
                k = next(
                    k
                    for k, other in enumerate(uncoloured)
                    if other.source is mark.source and other.point == mark.point
                )
                mark.arguments["color"] = import_core().series_color(k, len(uncoloured))
                arguments = mark.arguments
                if "label" in arguments and "legend" not in arguments:
                    arguments["legend"] = self._group(
                        arguments["label"], arguments, mark.method
                    )
        for k, mark in enumerate(uncoloured):
            arguments = mark.arguments
            if "label" in arguments and "legend" not in arguments:
                arguments["legend"] = self._group(
                    arguments["label"],
                    arguments,
                    mark.method,
                    (k, len(uncoloured)),
                    mark.beneath,
                )

    def _over_swatches(self) -> None:
        """Give a band of the draws over a prediction band the swatch of both.

        The legend swatch of the area of the band is drawn at the opacity it
        is seen at over its prediction band (`over_opacity`), in its colour,
        so it is the darker of the two entries, as in the plot. A swatch a
        group has already, of the points of a colour bar, has it.
        """
        for mark in self.marks:
            group = mark.arguments.get("legend")
            if mark.beneath is None or group is None or group in self.swatches:
                continue
            self.swatches[group] = {
                key: mark.arguments[key]
                for key in ("color", "fill")
                if key in mark.arguments
            } | {
                "fill_opacity": over_opacity(
                    mark.arguments["fill_opacity"], mark.beneath
                )
            }

    def _add(
        self,
        method: str,
        arguments: dict[str, Any],
        label: str | None,
        legend: str | None = None,
        source: AbstractCurve | None = None,
        line: Line | BandLine | None = None,
        prediction: bool = False,
        beneath: float | None = None,
    ) -> str | None:
        """Add an element, in the legend group of its label and look by default.

        An element of the colour cycle without a colour gets its group when
        the plot is resolved, see `_cycled_groups`.

        Args:
            method: the method of `ChartPlot` which adds the element.
            arguments: its arguments.
            label: the label of its legend entry, `None` without one.
            legend: its legend group, the one of its label and look without.
            source: the curve, band or area of the figure model it draws,
                `None` for an element of the legend alone.
            line: the line of a point of the `over` dimensions it draws,
                `None` for an element without `over`.
            prediction: the element is the prediction band of the band of
                the same source and point, whose colour it takes.
            beneath: the opacity of the prediction band beneath the area of a
                band of the draws, `None` without one.

        Returns:
            The legend group of the element, `None` for an element without
            or one whose group is given later.
        """
        if label is not None:
            arguments["label"] = label
            if legend is not None:
                arguments["legend"] = legend
            elif "color" in arguments or method not in CYCLED_METHODS:
                arguments["legend"] = self._group(
                    label, arguments, method, beneath=beneath
                )
        elif legend is not None:
            arguments["legend"] = legend
        point, index = ((), ()) if line is None else (line.point, line.index)
        self.marks.append(
            _Mark(method, arguments, source, point, index, prediction, beneath)
        )
        return arguments.get("legend")

    def _set_colorbar(self, styles: PointStyle, color: str | None) -> None:
        """Give the plot the colour bar of the points of a curve or band.

        The points of a colour of their own are its shades, which no colour
        scale of the renderer has; they get no colour bar. A bar which the
        plot shows already, of another curve over the same points, is shown
        once.
        """
        arguments = colorbar_arguments(styles) if color is None else None
        if arguments is None:
            logger.debug(
                "The points of '%s' in the plot '%s' get no colour bar.",
                styles.title,
                self.sid,
            )
            return
        if arguments not in self.colorbars:
            self.colorbars.append(arguments)

    def _scan(self, curve: Curve | Band, over: Sequence[str]) -> tuple[list[Any], Any]:
        """Get the dimensions of a scan of `over` and the units of the model of a curve."""
        task = curve.y.task_id or curve.x.task_id
        dimensions = [
            self.experiment.scan_dimension(task, d) if task else None for d in over
        ]
        units = self.experiment.model_units(task) if task else {}
        return dimensions, units

    def _curve(self, curve: Curve, axis: AxisKey) -> None:
        """Add the elements of a curve: a curve, bars or a curve per point."""
        sid = curve.sid or curve.name or ""
        if curve.type not in BAR_TYPES and curve.type != CurveType.POINTS:
            raise ValueError(
                f"The curve '{sid}' is of the type {curve.type.name}: stacked bars "
                f"are not drawn, draw bars side by side ({CurveType.BAR.name}) or "
                f"points ({CurveType.POINTS.name})."
            )
        line = self._selected_line(curve, axis)
        if line is not None:
            lines = [line]
        else:
            x = self._data(curve, curve.x, "x")
            if curve.readout is None:
                y = self._data(curve, curve.y, axis)
            else:
                source = curve.y.get_data(self.experiment, arrays=self.arrays)
                y = self._readout(curve.readout, source, axis)
            xerr = self._data(curve, curve.xerr, "x")
            yerr = self._data(curve, curve.yerr, axis)
            lines = curve_lines(sid, curve.over, x, y, xerr, yerr)
        if curve.type in BAR_TYPES:
            (line,) = lines
            self._bar(curve, line, axis, BAR_TYPES[curve.type])
            return
        style = _curve_style(curve.style)
        if not curve.over:
            (line,) = lines
            self._add(
                "curve",
                {
                    "x": self._positions("x", line.x),
                    "y": line.y,
                    "xerr": line.xerr,
                    "yerr": line.yerr,
                    "axis": axis,
                    **style,
                    **self._caps(curve.capsize, line.xerr, line.yerr),
                },
                curve.name or None,
                source=curve,
            )
            return
        self._points(curve, lines, style, axis)

    def _caps(self, capsize: float | None, *errors: Any) -> dict[str, float]:
        """Get the caps of the error bars of an element, none without errors.

        Args:
            capsize: the caps of its curve, `None` for the ones of the figure.
            *errors: the errors of the element, `None` for none.

        Returns:
            The keyword `error_cap` of the element, empty for an element
            without errors, whose spec is the one without caps.
        """
        if all(error is None for error in errors):
            return {}
        return {"error_cap": self.capsize if capsize is None else capsize}

    def _selected_line(self, curve: Curve, axis: AxisKey) -> Line | None:
        """Get an aligned dataset curve or one point of a task directly with numpy.

        The line of `curve_lines` of a curve without `over` and errors whose
        x and y select one point of the whole arrays of one task, e.g. the
        line of a draw of a figure over the draws: the values are indexed in
        the arrays of the figure, without an array of their coordinates
        (`Data.selected_values`). The other curves are `None`.
        """
        if curve.readout is not None or curve.over:
            return None
        # Columns of the same unfiltered dataset already have identical
        # coordinates. Keep xarray alignment for different sources or filters.
        dataset = curve.x.dset_id
        if dataset and all(
            d is None or (not d.task_id and d.dset_id == dataset and not d.sel)
            for d in (curve.x, curve.y, curve.xerr, curve.yerr)
        ):
            xunit = self.units["x"].convert
            yunit = self.units[axis].convert
            x, y, xerr, yerr = without_padding(
                curve.x.dataset_values(self.experiment, xunit),
                curve.y.dataset_values(self.experiment, yunit),
                curve.xerr.dataset_values(self.experiment, xunit)
                if curve.xerr is not None
                else None,
                curve.yerr.dataset_values(self.experiment, yunit)
                if curve.yerr is not None
                else None,
            )
            return Line(point=(), index=(), x=x, y=y, xerr=xerr, yerr=yerr)
        if curve.xerr is not None or curve.yerr is not None:
            return None
        task = curve.x.task_id
        if task is None or task != curve.y.task_id:
            return None
        x = curve.x.selected_values(
            self.experiment, self.units["x"].convert, self.arrays
        )
        y = curve.y.selected_values(
            self.experiment, self.units[axis].convert, self.arrays
        )
        if x is None or y is None:
            return None
        (xs, xdims), (ys, ydims) = x, y
        # the dimensions of one task have the coordinates of its result, the
        # arrays are aligned; a curve of more than one dimension is the error
        # of `curve_lines`
        if xdims != ydims or xs.shape != ys.shape or len(xdims) > 1:
            return None
        lx, ly = without_padding(xs, ys)
        return Line(point=(), index=(), x=lx, y=ly)

    def _bar(self, curve: Curve, line: Line, axis: AxisKey, horizontal: bool) -> None:
        """Add a bar element, the positions on the y axis for horizontal bars."""
        if line.xerr is not None:
            logger.warning(
                "The bars '%s' of the plot '%s' draw the errors of their heights, "
                "not of their positions.",
                curve.sid or curve.name,
                self.sid,
            )
        self._add(
            "bar",
            {
                "x": self._positions(axis if horizontal else "x", line.x),
                "height": line.y,
                "err": line.yerr,
                "horizontal": horizontal,
                "axis": axis,
                **_fill_style(curve.style),
                **self._caps(curve.capsize, line.yerr),
            },
            curve.name or None,
            source=curve,
        )

    def _points(
        self,
        curve: Curve,
        lines: list[Line],
        style: dict[str, Any],
        axis: AxisKey,
    ) -> None:
        """Add a curve per point of the `over` dimensions of a curve.

        Under `COLORBAR_FROM` points of one dimension every line has its own
        legend entry, labelled by its point; with two dimensions the entries
        name the colours of the first and the line styles of the second; from
        `COLORBAR_FROM` points the lines share one entry of the name of the
        curve, if it has one, and a colour bar shows the first dimension.
        """
        dimensions, units = self._scan(curve, curve.over)
        color = style.get("color")
        styles = point_styles(lines, curve.over, color, dimensions, units)
        prefix = f"{curve.name}, " if curve.name else ""
        two = styles.linestyles is not None
        shared = (
            self.groups.of(curve.name, ("over", _look(style, ("color",))))
            if styles.colorbar and curve.name
            else None
        )
        colors = {}
        for k, line in enumerate(lines):
            i = line.index[0]
            arguments = {
                "x": self._positions("x", line.x),
                "y": line.y,
                "xerr": line.xerr,
                "yerr": line.yerr,
                "axis": axis,
                **style,
                **self._caps(curve.capsize, line.xerr, line.yerr),
                "color": styles.colors[i],
            }
            if arguments.get("marker_fill", HOLLOW) != HOLLOW:
                arguments["marker_fill"] = styles.colors[i]
            if two and styles.linestyles is not None:
                arguments["line"] = POINT_LINE_TYPES[styles.linestyles[line.index[1]]]
            if styles.colorbar:
                label = curve.name if k == 0 and shared else None
                self._add("curve", arguments, label, shared, curve, line)
            elif two:
                text = f"{prefix}{styles.labels[0][i]}"
                colors[i] = self._group(text, {**arguments, "line": "solid"}, "point")
                self._add("curve", arguments, None, colors[i], curve, line)
            else:
                text = f"{prefix}{styles.labels[0][i]}"
                self._add("curve", arguments, text, source=curve, line=line)
        if two and styles.linestyles is not None:
            proxy = {k: v for k, v in style.items() if k != "line"}
            if not styles.colorbar:
                for i, text in enumerate(styles.labels[0]):
                    arguments = {
                        **proxy,
                        "x": [],
                        "y": [],
                        "axis": axis,
                        "color": styles.colors[i],
                        "line": "solid",
                    }
                    if arguments.get("marker_fill", HOLLOW) != HOLLOW:
                        arguments["marker_fill"] = styles.colors[i]
                    self._add("curve", arguments, f"{prefix}{text}", colors.get(i))
            for linestyle, text in zip(
                styles.linestyles, styles.labels[1], strict=True
            ):
                arguments = {
                    **proxy,
                    "x": [],
                    "y": [],
                    "axis": axis,
                    "color": NEUTRAL,
                    "line": POINT_LINE_TYPES[linestyle],
                }
                if arguments.get("marker_fill", HOLLOW) != HOLLOW:
                    arguments["marker_fill"] = NEUTRAL
                self._add("curve", arguments, text)
        if shared is not None:
            swatch = {**style, "color": styles.middle}
            if swatch.get("marker_fill", HOLLOW) != HOLLOW:
                swatch["marker_fill"] = styles.middle
            if two:
                # the line styles are the entries of the second dimension
                swatch["line"] = "solid"
            self.swatches[shared] = swatch
        if styles.colorbar:
            self._set_colorbar(styles, color)

    def _band(self, band: Band, axis: AxisKey) -> None:
        """Add a band per point of `over`: its quantiles, filled, and its median.

        The legend entry of a band is its area, labelled `<name> (<low>-<high> %)`
        (`<name>, <point label> (<low>-<high> %)` with `over`); from
        `COLORBAR_FROM` points the bands share one entry of the name.

        The area is drawn at `AREA_Z`, beneath every line of the plot, and the
        median at `MEDIAN_Z`, the default of a line, so the area of one band
        covers neither the median of another nor a curve. A band with the
        fitted noise of its observations (`Band.noise`) first adds the
        prediction band of every point, beneath, see `_prediction`. A band of
        one point draws it at the opacity of the band and its own area at the
        opacity of two such areas, so the area is seen at three, clearly
        darker than the lighter outer prediction band in any colour of the
        cycle (an opacity of the band above about 0.3 lets the inner area
        saturate); a band over points draws its areas at their opacity and
        the prediction bands at `POINTS_PREDICTION_OPACITY` of it, so the
        bands of several doses stay apart. The legend swatch of an area over
        a prediction band is the area as it is seen (`over_opacity`).
        """
        sid = band.sid or band.name or ""
        x = self._data(band, band.x, "x")
        prediction = None
        if band.readout is None:
            y = self._data(band, band.y, axis)
            noise = self._noise(band, y)
        else:
            source = band.y.get_data(self.experiment, arrays=self.arrays)
            noise = self._noise(band, source)
            if POINT in source.dims or POINT in x.dims:
                # Interpolate simulations, before drawing independent measurement errors.
                x, source = onto_grid(sid, x, source, grids=self.grids)
            y = self._readout(band.readout, source, axis)
            if noise is not None:
                prediction = self._readout_prediction(band, source, noise, axis)
            noise = None
        bands: list[BandLine] = band_lines(
            sid,
            band.over,
            band.across,
            band.quantiles,
            x,
            y,
            grids=self.grids,
            noise=noise,
            prediction=prediction,
        )
        color = normalize_color(band.color) if band.color else None
        fill = normalize_color(band.fill) if band.fill else None
        alpha = band.alpha if band.alpha is not None else self.band_alpha
        styles: PointStyle | None = None
        if band.over:
            dimensions, units = self._scan(band, band.over)
            styles = point_styles(bands, band.over, color, dimensions, units)
        # the opacities of the prediction band and of the area of the band
        # over it: of one point the prediction band at the opacity of the band
        # and the area over it at two such areas, so it is seen at three; over
        # points the area at its own and the prediction band at
        # `POINTS_PREDICTION_OPACITY`, so the areas of the points stay apart
        outer, inner = (
            (alpha, over_opacity(alpha, alpha))
            if styles is None
            else (alpha * POINTS_PREDICTION_OPACITY, alpha)
        )
        # the shared swatch of a colour bar is the one of points over a
        # prediction band where every point has one
        predicted = all(b.prediction_low is not None for b in bands)
        shared = (
            self.groups.of(
                band_label(band.name, band.quantiles),
                ("bands", alpha, fill, band.median, predicted),
            )
            if styles is not None and styles.colorbar and band.name
            else None
        )
        # the prediction bands of the observations beneath every band of the draws
        for k, b in enumerate(bands):
            if b.prediction_low is not None:
                c = styles.colors[b.index[0]] if styles is not None else color
                self._prediction(band, b, axis, c, fill, outer, styles, k)
        for k, b in enumerate(bands):
            c = styles.colors[b.index[0]] if styles is not None else color
            beneath = outer if b.prediction_low is not None else None
            arguments: dict[str, Any] = {
                "x": b.x,
                "low": b.low,
                "high": b.high,
                "median": b.median if band.median else None,
                "fill_opacity": alpha if beneath is None else inner,
                "axis": axis,
                "z": AREA_Z,
            }
            if band.median:
                arguments["median_z"] = MEDIAN_Z
            if c is not None:
                arguments["color"] = c
            if fill is not None:
                arguments["fill"] = fill
            if styles is not None and styles.colorbar:
                label = (
                    band_label(band.name, band.quantiles) if k == 0 and shared else None
                )
                self._add("band", arguments, label, shared, band, b, beneath=beneath)
                continue
            name = (
                f"{band.name}, {styles.labels[0][b.index[0]]}"
                if styles is not None
                else band.name
            )
            label = band_label(name, band.quantiles)
            self._add("band", arguments, label, source=band, line=b, beneath=beneath)
        if shared is not None and styles is not None:
            self.swatches[shared] = {
                "color": styles.middle,
                **({"fill": fill} if fill is not None else {}),
                "fill_opacity": over_opacity(inner, outer) if predicted else alpha,
            }
        if styles is not None and styles.colorbar:
            self._set_colorbar(styles, color)

    def _noise(self, band: Band, y: Any) -> ObservationNoise | None:
        """Get the fitted noise of the observations of a band in the unit of its values.

        `None` for a band without one, and, with a warning once per process,
        experiment, plot and band (`sbmlsim.log.warn_once`), for an additive
        noise in a unit
        which is no unit of the values: the band of the draws is drawn alone.
        """
        if band.noise is None:
            return None
        unit = getattr(y, "attrs", {}).get("units")
        try:
            return band.noise.in_unit(
                None if unit is None else str(unit), self.experiment.Q
            )
        except ValueError as err:
            warn_once(
                logger,
                "The band '%s' of the plot '%s' of '%s' has no prediction band of "
                "its observations: %s",
                band.name or band.sid,
                self.sid,
                self.experiment.sid,
                err,
            )
            return None

    def _prediction(
        self,
        band: Band,
        line: BandLine,
        axis: AxisKey,
        color: str | None,
        fill: str | None,
        alpha: float,
        styles: PointStyle | None,
        k: int,
    ) -> None:
        """Add the prediction band of the observations of a point of a band.

        The area of the quantiles of the mixture of the fitted noise over the
        draws, beneath the area of every band of the draws (`PREDICTION_Z`), at
        the opacity `alpha` (see `_band`), in its colour (of the colour cycle
        the one the renderer gives its band, see `_cycled_groups`) and
        without a median, labelled `<name>, observations (<low>-<high> %)`;
        over a colour bar the points share one legend entry in the middle
        colour of the bar.
        """
        arguments: dict[str, Any] = {
            "x": line.x,
            "low": line.prediction_low,
            "high": line.prediction_high,
            "median": None,
            "fill_opacity": alpha,
            "axis": axis,
            "z": PREDICTION_Z,
        }
        if color is not None:
            arguments["color"] = color
        if fill is not None:
            arguments["fill"] = fill
        name = band.name
        if styles is not None and not styles.colorbar:
            name = f"{band.name}, {styles.labels[0][line.index[0]]}"
        label = band_label(
            f"{name}, observations" if name else "observations", band.quantiles
        )
        if styles is not None and styles.colorbar:
            # one legend entry of the points of the colour bar, in its middle
            # colour, as the band of the draws has
            shared = self.groups.of(label, ("prediction", alpha, fill))
            self.swatches[shared] = {
                "color": styles.middle,
                **({"fill": fill} if fill is not None else {}),
                "fill_opacity": alpha,
            }
            self._add(
                "band",
                arguments,
                label if k == 0 else None,
                shared,
                band,
                line,
                prediction=True,
            )
            return
        self._add("band", arguments, label, source=band, line=line, prediction=True)

    def _area(self, area: ShadedArea, axis: AxisKey) -> None:
        """Add the area of a shaded area, at `AREA_Z` beneath every line."""
        x, low, high = line_values(
            area.sid or area.name or "",
            self._data(area, area.x, "x"),
            self._data(area, area.yfrom, axis),
            self._data(area, area.yto, axis),
        )
        self._add(
            "area",
            {
                "x": x,
                "low": low,
                "high": high,
                "axis": axis,
                "z": AREA_Z,
                **_fill_style(area.style),
            },
            area.name or None,
            source=area,
        )

    def _rule(self, rule: Rule) -> None:
        """Add a rule at its value in the unit of its axis.

        The rule is drawn at `RULE_Z`, beneath the lines and markers of the
        plot, or with `above` at `RULE_ABOVE_Z`, over them.

        A rule is part of the extent of its axis, so a rule the axis cannot
        place is refused rather than drawn at a wrong value or stretching it:
        a value with a unit needs an axis with a unit, which its data is
        converted to, and a logarithmic axis a positive value.

        Raises:
            ValueError: for a rule with a unit on an axis without one, a unit
                of the rule which is not the one of its axis, or a value which
                is not positive on a logarithmic axis.
        """
        vertical = rule.orientation == "vertical"
        axis: AxisKey = (
            "x"
            if vertical
            else "y2"
            if rule.yaxis_position == YAxisPosition.RIGHT
            else "y"
        )
        value = rule.value
        target = self.units[axis].convert
        where = f"The rule '{rule.sid or rule.name}' of the plot '{self.sid}'"
        if rule.unit is not None and target is None:
            raise ValueError(
                f"{where} is at {rule.value} {rule.unit}, but its axis {axis} has "
                f"no unit, so its data is drawn in the units of its data: give "
                f"the axis a unit, e.g. `Axis(..., unit='{rule.unit}')`, or the "
                f"rule none."
            )
        if rule.unit is not None:
            try:
                value = float(self.experiment.Q(value, rule.unit).m_as(target))
            except _UNIT_ERRORS as err:
                raise ValueError(
                    f"{where} is at {rule.value} {rule.unit}, which is no value "
                    f"of its axis {axis} in '{target}'."
                ) from err
        scale = self.axes.get(axis)
        if scale is not None and scale.scale == AxisScale.LOG10 and not value > 0.0:
            raise ValueError(
                f"{where} is at {value}, which its logarithmic axis {axis} cannot show."
            )
        self._add(
            "rule",
            {
                "value": value,
                "orientation": rule.orientation,
                "axis": "y" if vertical else axis,
                "z": RULE_ABOVE_Z if rule.above else RULE_Z,
                **_rule_style(rule.style),
            },
            rule.name or None,
        )

    def _legend_entry(self, entry: LegendEntry) -> None:
        """Add a legend entry alone: a curve without points in its style.

        An entry without a colour is drawn in `LEGEND_ENTRY_COLOR`: a curve
        of the colour cycle would change the colours of the curves of the
        cycle of its plot, which the renderer picks by their number, and so
        their legend groups, which the plots of a row would no longer share.
        """
        empty: list[float] = []
        xerr = empty if entry.xerr else None
        yerr = empty if entry.yerr else None
        style = _curve_style(entry.style)
        style.setdefault("color", LEGEND_ENTRY_COLOR)
        self._add(
            "curve",
            {
                "x": empty,
                "y": empty,
                "xerr": xerr,
                "yerr": yerr,
                "axis": "y",
                **style,
                **self._caps(entry.capsize, xerr, yerr),
            },
            entry.name,
        )
