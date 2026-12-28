"""The figure model resolves into a chart of the renderer, `figure_chart`."""

import copy
import json
import logging
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from sbmlsim.data import Data, DataSet
from sbmlsim.engine import import_core
from sbmlsim.experiment import ExperimentRunner, SimulationExperiment
from sbmlsim.fit.error_model import ObservationNoise
from sbmlsim.plot import (
    Axis,
    Band,
    BandStyle,
    Curve,
    Figure,
    FigureSettings,
    LegendEntry,
    Plot,
    Rule,
)
from sbmlsim.plot.plotting import (
    BAND_ALPHA,
    LEGEND_ENTRY_COLOR,
    CurveType,
    ShadedArea,
    Style,
    YAxisPosition,
)
from sbmlsim.plot.points import Grids, _grid, nan_quantile
from sbmlsim.plot.resolve import (
    AREA_Z,
    MEDIAN_Z,
    POINTS_PREDICTION_OPACITY,
    PREDICTION_Z,
    _PlotBuilder,
    figure_chart,
    over_opacity,
)
from sbmlsim.simulator import Simulator
from sbmlsim.units import short_unit
from tests.plot.scan_experiment import ScanFigures

SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture(scope="module")
def experiment() -> SimulationExperiment:
    runner = ExperimentRunner(
        experiment_classes=[ScanFigures],
        simulator=Simulator(),
        base_path=Path("."),
        data_path=Path("."),
        on_error="raise",
    )
    experiment = runner.experiments["ScanFigures"]
    experiment.run(runner.simulator)
    return experiment


def _figure(
    experiment: SimulationExperiment,
    draw: Callable[[Plot], object],
    xaxis: Axis | None = None,
    yaxis: Axis | None = None,
    legend: bool = True,
    **settings: Any,
) -> Figure:
    figure = Figure(experiment=experiment, sid="fig", settings=settings or None)
    plot = figure.create_plots(
        xaxis=xaxis or Axis("time", unit="hr"),
        yaxis=yaxis or Axis("C", unit="mg/l"),
        legend=legend,
    )[0]
    draw(plot)
    return figure


def _plot(
    experiment: SimulationExperiment, draw: Callable[[Plot], object], **kwargs: Any
) -> dict:
    """The spec of the one plot of a figure which `draw` fills."""
    chart = figure_chart(experiment, _figure(experiment, draw, **kwargs))
    return chart.spec()["plots"][0]


def _legend(svg: str) -> list[str]:
    """The labels of the legend entries the renderer draws, in their order."""
    root = ET.fromstring(svg)
    return [
        text.text or ""
        for text in root.iter(f"{SVG}text")
        if text.get("class") == "sbmlsim-legend-label"
    ]


def _bar_colors(colorbar: dict, values: Any) -> list[str]:
    """The colours of a colour bar at values, with the part of its map."""
    scale = colorbar["scale"]
    return list(
        import_core().color_scale(
            scale["name"],
            scale["low"],
            scale["high"],
            list(values),
            log=scale["log"],
            start=scale.get("start", 0.0),
            end=scale.get("end", 1.0),
        )
    )


def _doses(plot: Plot, task: str = "task_doses", **kwargs: Any) -> None:
    plot.curve(
        x=Data("time", task=task), y=Data("[C]", task=task), over="dose", **kwargs
    )


def test_one_plot_per_subplot(experiment: SimulationExperiment) -> None:
    figure = Figure(experiment=experiment, sid="grid", num_rows=2, num_cols=3)
    plots = [
        Plot(sid=f"p{k}", xaxis=Axis("time"), yaxis=Axis("C"), name=f"plot {k}")
        for k in range(3)
    ]
    figure.add_subplot(plots[0], row=1, col=1, col_span=2)
    figure.add_subplot(plots[1], row=1, col=3, row_span=2)
    figure.add_subplot(plots[2], row=2, col=1)
    spec = figure_chart(experiment, figure).spec()
    assert spec["grid"]["rows"] == 2
    assert spec["grid"]["columns"] == 3
    assert [
        (p["row"], p["column"], p["row_span"], p["column_span"], p["title"])
        for p in spec["plots"]
    ] == [(0, 0, 1, 2, "plot 0"), (0, 2, 2, 1, "plot 1"), (1, 0, 1, 1, "plot 2")]


def test_axis_units_and_labels(experiment: SimulationExperiment) -> None:
    spec = _plot(
        experiment,
        lambda p: p.curve(
            x=Data("time", task="task_doses"),
            y=Data("[C]", task="task_doses"),
            over="dose",
        ),
        xaxis=Axis("time", unit="min"),
        yaxis=Axis("HCTZ\nurine\n", unit="mg/l", scale="log"),
    )
    assert spec["x"]["label"] == "time"
    assert spec["x"]["unit"] == "min"
    # the data is converted to the unit of the axis: 24 hr are 1440 min
    assert max(spec["elements"][0]["x"]) == pytest.approx(1440.0)
    # a line break inside a label is kept, the one at its end is not
    assert spec["y"]["label"] == "HCTZ\nurine"
    assert spec["y"]["unit"] == "mg/l"
    assert spec["y"]["scale"] == "log"

    # a unit id of the model is resolved to its unit, in its short form
    spec = _plot(
        experiment,
        lambda p: p.curve(
            x=Data("draw.ke", task="task_draws"), y=Data("draw.ke", task="task_draws")
        ),
        xaxis=Axis("ke", unit="per_hr"),
        yaxis=Axis("ke", unit="1/min"),
    )
    assert spec["x"]["unit"] == "1/h"
    assert spec["elements"][0]["x"] == pytest.approx(np.linspace(0.1, 0.4, 20))
    assert spec["elements"][0]["y"] == pytest.approx(np.linspace(0.1, 0.4, 20) / 60)

    # a name overrides the label and the unit, the data keeps the unit
    spec = _plot(
        experiment,
        lambda p: p.curve(
            x=Data("dose.PODOSE", task="task_doses"), y=Data("dose", task="task_doses")
        ),
        xaxis=Axis(name="Dosis (mg)", unit="mg"),
        yaxis=Axis("position", unit="dimensionless"),
    )
    assert spec["x"]["label"] == "Dosis (mg)"
    assert "unit" not in spec["x"]
    assert spec["y"]["unit"] == "-"


def test_a_plot_without_axes_hides_them(experiment: SimulationExperiment) -> None:
    figure = Figure(experiment=experiment, sid="bare")
    plot = figure.create_plots()[0]
    plot.title_visible = False
    plot.name = "hidden"
    _doses(plot)
    spec = figure_chart(experiment, figure).spec()["plots"][0]
    assert "title" not in spec
    for axis in ("x", "y"):
        assert spec[axis]["label_visible"] is False
        assert spec[axis]["ticks_visible"] is False
        assert "tick_marks_visible" not in spec[axis]


def test_axis_bounds_reverse_and_grid(experiment: SimulationExperiment) -> None:
    spec = _plot(
        experiment,
        _doses,
        xaxis=Axis("time", unit="hr", min=1, max=10, reverse=True, grid=True),
        yaxis=Axis(
            "C", unit="mg/l", scale="log", min=0.0, max=5.0, ticks_visible=False
        ),
    )
    assert (spec["x"]["min"], spec["x"]["max"]) == (1.0, 10.0)
    assert spec["x"]["reverse"] is True
    assert spec["x"]["grid"] is True
    # a bound which is not positive is no bound of a log axis
    assert "min" not in spec["y"]
    assert spec["y"]["max"] == 5.0
    assert spec["y"]["ticks_visible"] is False
    # matplotlib kept the marks of the ticks whose labels it hid
    assert spec["y"]["tick_marks_visible"] is True
    assert "tick_marks_visible" not in spec["x"]


def test_dataset_curve_uses_the_same_rows_for_values_and_errors(
    experiment: SimulationExperiment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct columns and the labelled path have the same units and padding."""
    frame = pd.DataFrame(
        {
            "time": [0.0, np.nan, 2.0],
            "time_unit": ["hr"] * 3,
            "mean": [1.0, 3.0, 5.0],
            "mean_sd": [0.2, 0.3, 0.4],
            "unit": ["mg/l"] * 3,
            "group": ["all"] * 3,
        },
        index=[5, 3, 1],
    )
    monkeypatch.setitem(experiment._datasets, "study", DataSet.from_df(frame))

    def draw(sel: dict[str, str]) -> dict:
        return _plot(
            experiment,
            lambda p: p.curve(
                x=Data("time", dataset="study", sel=sel),
                y=Data("mean", dataset="study", sel=sel),
                yerr=Data("mean_sd", dataset="study", sel=sel),
            ),
            xaxis=Axis("time", unit="min"),
            yaxis=Axis("C", unit="ug/l"),
        )

    labelled = draw({"group": "all"})

    def no_array(*args, **kwargs):
        pytest.fail("A curve with shared rows does not need labelled arrays")

    monkeypatch.setattr(Data, "_dataset_array", no_array)
    direct = draw({})
    assert direct == labelled
    (line,) = direct["elements"]
    assert line["x"] == pytest.approx([0.0, 120.0])
    assert line["y"] == pytest.approx([1000.0, 5000.0])
    assert line["yerr"] == pytest.approx([200.0, 400.0])


def test_curve_with_errors(experiment: SimulationExperiment) -> None:
    spec = _plot(
        experiment,
        lambda p: p.curve(
            x=Data("time", task="task_doses", sel={"dose": 1}),
            y=Data("[C]", task="task_doses", sel={"dose": 1}),
            yerr=Data("[C]", task="task_doses", sel={"dose": 1}),
            xerr=Data("time", task="task_doses", sel={"dose": 1}),
            label="data",
            color="tab:red",
            alpha=0.5,
            linestyle="--",
            marker="s",
            markersize=4,
        ),
    )
    (element,) = spec["elements"]
    assert element["kind"] == "curve"
    assert element["label"] == "data"
    assert element["yerr"] == pytest.approx(element["y"])
    assert element["xerr"] == pytest.approx(element["x"])
    style = element["style"]
    assert style["color"] == "#d62728"
    assert style["opacity"] == pytest.approx(0.5, abs=0.01)
    assert style["line"]["type"] == "dashed"
    assert style["marker"]["type"] == "square"
    assert style["marker"]["size"] == 4.0


def test_line_and_marker_types(experiment: SimulationExperiment) -> None:
    pairs = {
        "-": "solid",
        "--": "dashed",
        ":": "dotted",
        "-.": "dashdot",
        "dashdotdotted": "dashdot",
        "none": "none",
    }
    markers = {
        "o": "circle",
        "s": "square",
        "D": "diamond",
        "^": "triangle",
        "v": "triangle_down",
        "<": "triangle_left",
        ">": "triangle_right",
        "+": "plus",
        "x": "x",
        "*": "star",
        "_": "plus",
        "|": "plus",
        "": "none",
    }

    def draw(plot: Plot) -> None:
        for linestyle in pairs:
            _doses(plot, linestyle=linestyle)
        for marker in markers:
            _doses(plot, marker=marker)

    spec = _plot(experiment, draw)
    styles = [e["style"] for e in spec["elements"]]
    lines = [s["line"]["type"] for s in styles[: 3 * len(pairs) : 3]]
    assert lines == list(pairs.values())
    found = [s["marker"]["type"] for s in styles[3 * len(pairs) :: 3]]
    assert found == list(markers.values())


def test_over_lines_colours_and_legend(experiment: SimulationExperiment) -> None:
    figure = _figure(experiment, lambda p: _doses(p, label="C"))
    chart = figure_chart(experiment, figure)
    spec = chart.spec()["plots"][0]
    elements = spec["elements"]
    assert len(elements) == 3
    assert "colorbar" not in spec
    # the viridis colours at the values 50, 100 and 200 mg of the doses
    colors = import_core().color_scale("viridis", 0.0, 1.0, [0.0, 0.85 / 3, 0.85])
    assert [e["style"]["color"] for e in elements] == list(colors)
    assert len({e["legend"] for e in elements}) == 3
    assert _legend(chart.svg()) == [
        "C, PODOSE = 50 mg",
        "C, PODOSE = 100 mg",
        "C, PODOSE = 200 mg",
    ]


def test_shades_of_the_colour_of_a_curve(experiment: SimulationExperiment) -> None:
    spec = _plot(experiment, lambda p: _doses(p, color="tab:red"))
    colors = [e["style"]["color"] for e in spec["elements"]]
    assert colors[-1] == "#d62728"
    assert len(set(colors)) == 3


def test_two_dimensions_colour_and_line_style(experiment: SimulationExperiment) -> None:
    figure = _figure(
        experiment,
        lambda p: p.curve(
            x=Data("time", task="task_grid2"),
            y=Data("[C]", task="task_grid2"),
            over=("dose", "rate"),
            label="C",
        ),
    )
    chart = figure_chart(experiment, figure)
    elements = chart.spec()["plots"][0]["elements"]
    lines = [e for e in elements if e["x"]]
    assert len(lines) == 6
    assert [e["style"]["line"]["type"] for e in lines] == ["solid", "dashed"] * 3
    assert _legend(chart.svg()) == [
        "C, PODOSE = 50 mg",
        "C, PODOSE = 100 mg",
        "C, PODOSE = 200 mg",
        "ke = 0.1 1/h",
        "ke = 0.3 1/h",
    ]


def test_colorbar_from_11_points(experiment: SimulationExperiment) -> None:
    figure = _figure(experiment, lambda p: _doses(p, task="task_many", label="C"))
    chart = figure_chart(experiment, figure)
    spec = chart.spec()["plots"][0]
    elements = spec["elements"]
    assert len(elements) == 12
    # one legend entry of the curve, the lines share its group
    assert len({e["legend"] for e in elements}) == 1
    assert _legend(chart.svg()) == ["C"]
    colorbar = spec["colorbar"]
    assert colorbar["label"] == "PODOSE [mg]"
    scale = colorbar["scale"]
    assert scale["name"] == "viridis"
    assert scale["log"] is False
    # the bar spans the data and no value which no line has, in the part of
    # the map the lines take
    assert scale["low"] == pytest.approx(10.0)
    assert scale["high"] == pytest.approx(120.0)
    assert "start" not in scale
    assert scale["end"] == 0.85
    assert "categorical" not in colorbar
    # the colours of the lines are the colours of the bar at their values
    values = np.linspace(10.0, 120.0, 12)
    assert [e["style"]["color"] for e in elements] == _bar_colors(colorbar, values)
    # the swatch of the shared entry is the middle colour of the bar
    (group,) = {e["legend"] for e in elements}
    (middle,) = import_core().color_scale("viridis", 0.0, 1.0, [0.425])
    assert spec["legend_swatches"][group]["color"] == middle
    svg = chart.svg()
    assert "139" not in svg


def test_a_logarithmic_colorbar_of_geometric_doses(
    experiment: SimulationExperiment,
) -> None:
    spec = _plot(experiment, lambda p: _doses(p, task="task_geom"))
    scale = spec["colorbar"]["scale"]
    assert scale["log"] is True
    assert (scale["low"], scale["high"]) == pytest.approx((1.0, 1000.0))
    colors = _bar_colors(spec["colorbar"], np.geomspace(1, 1000, 12))
    assert [e["style"]["color"] for e in spec["elements"]] == colors
    # the lines share the legend entry of the curve
    assert len({e["legend"] for e in spec["elements"]}) == 1
    assert sum("label" in e for e in spec["elements"]) == 1


def test_band_quantiles_and_median(experiment: SimulationExperiment) -> None:
    figure = _figure(
        experiment,
        lambda p: p.band(
            x=Data("time", task="task_draws"),
            y=Data("[C]", task="task_draws"),
            across="draw",
            name="C",
            color="tab:blue",
        ),
    )
    chart = figure_chart(experiment, figure)
    (band,) = chart.spec()["plots"][0]["elements"]
    assert band["kind"] == "band"
    y = Data("[C]", task="task_draws").get_data(experiment, to_units="mg/l")
    values = np.asarray(y.transpose("time", "draw").values)
    assert band["low"] == pytest.approx(nan_quantile(values, 0.05))
    assert band["high"] == pytest.approx(nan_quantile(values, 0.95))
    assert band["median"] == pytest.approx(nan_quantile(values, 0.5))
    assert band["style"]["color"] == "#1f77b4"
    assert band["style"]["fill"]["opacity"] == pytest.approx(BAND_ALPHA)
    # the area beneath the lines, the median at the place of a line
    assert (band["z"], band["median_z"]) == (AREA_Z, MEDIAN_Z)
    assert _legend(chart.svg()) == ["C (5-95 %)"]


@pytest.mark.parametrize(
    ("noise", "cdf"),
    [
        # the additive SD of 0.5 mg/l, in the unit of the data of its group
        (
            ObservationNoise(kind="additive", a=500.0, unit="µg/l", group="C"),
            lambda q, f: norm.cdf((q - f) / 0.5),
        ),
        (
            ObservationNoise(kind="log", s=0.2, group="C"),
            lambda q, f: norm.cdf((np.log(q) - np.log(f)) / 0.2),
        ),
    ],
)
def test_a_band_of_a_fitted_error_model_draws_the_prediction_band_beneath(
    experiment: SimulationExperiment, noise: ObservationNoise, cdf: Callable
) -> None:
    """The quantiles of the mixture of the noise over the draws, the lighter outer band."""
    figure = _figure(
        experiment,
        lambda p: p.band(
            x=Data("time", task="task_draws"),
            y=Data("[C]", task="task_draws"),
            across="draw",
            name="C",
            color="tab:blue",
            noise=noise,
        ),
    )
    chart = figure_chart(experiment, figure)
    prediction, band = chart.spec()["plots"][0]["elements"]
    assert (prediction["kind"], band["kind"]) == ("band", "band")
    y = Data("[C]", task="task_draws").get_data(experiment, to_units="mg/l")
    values = np.asarray(y.transpose("time", "draw").values)
    # the band of the draws is the one without the noise
    assert band["low"] == pytest.approx(nan_quantile(values, 0.05))
    assert band["high"] == pytest.approx(nan_quantile(values, 0.95))
    # the prediction band solves the distribution function of the mixture
    low = np.asarray(prediction["low"], dtype=float)
    high = np.asarray(prediction["high"], dtype=float)
    positive = np.all(values > 0, axis=1)
    for t in np.flatnonzero(positive):
        assert np.mean(cdf(low[t], values[t])) == pytest.approx(0.05, abs=1e-9)
        assert np.mean(cdf(high[t], values[t])) == pytest.approx(0.95, abs=1e-9)
    assert np.all(low[positive] <= np.asarray(band["low"])[positive])
    assert np.all(high[positive] >= np.asarray(band["high"])[positive])
    assert "median" not in prediction
    assert prediction["style"]["color"] == band["style"]["color"]
    # the prediction band at the opacity of the band, the band over it at the
    # opacity of two such areas, so it is seen at three
    inner = over_opacity(BAND_ALPHA, BAND_ALPHA)
    assert prediction["style"]["fill"]["opacity"] == pytest.approx(BAND_ALPHA)
    assert band["style"]["fill"]["opacity"] == pytest.approx(inner)
    assert (prediction["z"], band["z"]) == (PREDICTION_Z, AREA_Z)
    svg = chart.svg()
    assert _legend(svg) == ["C, observations (5-95 %)", "C (5-95 %)"]
    # the swatch of the band is the area as it is seen over the prediction band
    seen = over_opacity(inner, BAND_ALPHA)
    assert seen == pytest.approx(1 - (1 - BAND_ALPHA) ** 3)
    assert _swatch_opacities(svg) == pytest.approx([BAND_ALPHA, seen], abs=1e-2)


def _swatch_opacities(svg: str) -> list[float]:
    """The opacities of the areas of the legend swatches, in their order."""
    root = ET.fromstring(svg)
    return [
        float(rect.get("fill-opacity", "1"))
        for group in root.iter(f"{SVG}g")
        if group.get("class") == "sbmlsim-legend-swatch"
        for rect in group.iter(f"{SVG}rect")
    ]


def test_the_bands_of_points_keep_their_opacity_over_their_prediction_bands(
    experiment: SimulationExperiment,
) -> None:
    """The areas of several doses add up, so they are as light as without noise."""
    figure = _figure(
        experiment,
        lambda p: p.band(
            x=Data("time", task="task_dose_draws"),
            y=Data("[C]", task="task_dose_draws"),
            across="draw",
            over="dose",
            name="C",
            noise=ObservationNoise(kind="log", s=0.2, group="C"),
        ),
    )
    chart = figure_chart(experiment, figure)
    spec = chart.spec()["plots"][0]
    predictions, bands = spec["elements"][:3], spec["elements"][3:]
    assert all(e["z"] == PREDICTION_Z for e in predictions)
    assert [e["style"]["fill"]["opacity"] for e in predictions] == pytest.approx(
        [BAND_ALPHA * POINTS_PREDICTION_OPACITY] * 3
    )
    assert [e["style"]["fill"]["opacity"] for e in bands] == pytest.approx(
        [BAND_ALPHA] * 3
    )
    # the swatch of a band is its area as it is seen over its prediction band
    seen = over_opacity(BAND_ALPHA, BAND_ALPHA * POINTS_PREDICTION_OPACITY)
    assert _swatch_opacities(chart.svg()) == pytest.approx(
        [BAND_ALPHA * POINTS_PREDICTION_OPACITY] * 3 + [seen] * 3, abs=1e-2
    )


def test_a_band_with_and_one_without_a_prediction_band_are_two_entries(
    experiment: SimulationExperiment,
) -> None:
    """A band over its prediction band looks darker, so it is no entry of a band without."""

    def bands(p: Plot) -> None:
        for noise in (ObservationNoise(kind="log", s=0.2, group="C"), None):
            p.band(
                x=Data("time", task="task_draws"),
                y=Data("[C]", task="task_draws"),
                across="draw",
                name="C",
                color="tab:blue",
                noise=noise,
            )

    chart = figure_chart(experiment, _figure(experiment, bands))
    spec = chart.spec()["plots"][0]
    _, over, alone = spec["elements"]
    assert over["legend"] != alone["legend"]
    assert alone["style"]["fill"]["opacity"] == pytest.approx(BAND_ALPHA)
    assert set(spec["legend_swatches"]) == {over["legend"]}
    assert _legend(chart.svg()) == [
        "C, observations (5-95 %)",
        "C (5-95 %)",
        "C (5-95 %)",
    ]


def test_a_prediction_band_takes_the_colour_of_its_band_of_the_cycle(
    experiment: SimulationExperiment,
) -> None:
    """Bands without a colour: each prediction band in the colour of its band, beneath both."""
    noise = ObservationNoise(kind="log", s=0.2, group="C")

    def bands(p: Plot) -> None:
        for name, task in (("C", "task_draws"), ("D", "task_draws")):
            p.band(
                x=Data("time", task=task),
                y=Data("[C]", task=task),
                across="draw",
                name=name,
                noise=noise,
            )

    chart = figure_chart(experiment, _figure(experiment, bands))
    elements = chart.spec()["plots"][0]["elements"]
    assert [e.get("label") for e in elements] == [
        "C, observations (5-95 %)",
        "C (5-95 %)",
        "D, observations (5-95 %)",
        "D (5-95 %)",
    ]
    predictions, draws = elements[::2], elements[1::2]
    # the bands of the draws are the cycle, the prediction bands take their colours
    assert all("color" not in e["style"] for e in draws)
    core = import_core()
    assert [e["style"]["color"] for e in predictions] == [
        core.series_color(0, 2),
        core.series_color(1, 2),
    ]
    svg = chart.svg()
    assert core.series_color(0, 2) in svg and core.series_color(1, 2) in svg
    # every prediction band beneath every band of the draws
    assert all(e["z"] == PREDICTION_Z < AREA_Z for e in predictions)
    assert all(e["z"] == AREA_Z for e in draws)
    # the swatch of a band of the cycle over its prediction band: the area as it
    # is seen, in the colour the renderer gives the band
    swatches = chart.spec()["plots"][0]["legend_swatches"]
    assert set(swatches) == {e["legend"] for e in draws}
    assert all("color" not in swatch for swatch in swatches.values())
    seen = 1 - (1 - BAND_ALPHA) ** 3
    assert _swatch_opacities(svg) == pytest.approx(
        [BAND_ALPHA, seen, BAND_ALPHA, seen], abs=1e-2
    )


def test_a_band_with_noise_has_quantiles_within_0_and_1(
    experiment: SimulationExperiment,
) -> None:
    with pytest.raises(ValueError, match=r"within \(0, 1\)"):
        Plot(sid="p").band(
            x=Data("time", task="task_draws"),
            y=Data("[C]", task="task_draws"),
            across="draw",
            quantiles=(0.0, 1.0),
            noise=ObservationNoise(kind="log", s=0.2),
        )


def test_a_band_of_a_noise_in_a_unit_of_other_values_draws_its_draws_alone(
    experiment: SimulationExperiment, caplog: pytest.LogCaptureFixture
) -> None:
    noise = ObservationNoise(kind="additive", a=1.0, unit="mmol", group="C")
    with caplog.at_level(logging.WARNING):
        # a figure is resolved per format and per build, the warning is one
        for _ in range(3):
            spec = _plot(
                experiment,
                lambda p: p.band(
                    x=Data("time", task="task_draws"),
                    y=Data("[C]", task="task_draws"),
                    across="draw",
                    name="C",
                    noise=noise,
                ),
            )
    assert [e["kind"] for e in spec["elements"]] == ["band"]
    assert (
        "The band 'C' of the plot 'fig__plot0' of 'ScanFigures' has no prediction "
        "band" in caplog.text
    )
    assert caplog.text.count("has no prediction band") == 1


def test_a_band_per_dose(experiment: SimulationExperiment) -> None:
    figure = _figure(
        experiment,
        lambda p: p.band(
            x=Data("time", task="task_dose_draws"),
            y=Data("[C]", task="task_dose_draws"),
            across="draw",
            over="dose",
            median=False,
            name="C",
        ),
    )
    chart = figure_chart(experiment, figure)
    bands = chart.spec()["plots"][0]["elements"]
    assert len(bands) == 3
    assert all("median" not in b for b in bands)
    assert _legend(chart.svg()) == [
        "C, PODOSE = 50 mg (5-95 %)",
        "C, PODOSE = 100 mg (5-95 %)",
        "C, PODOSE = 200 mg (5-95 %)",
    ]


def test_shaded_area(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        x = Data("time", task="task_doses", sel={"dose": 0})
        plot.add_area(
            ShadedArea(
                x=x,
                yfrom=Data("[C]", task="task_doses", sel={"dose": 0}),
                yto=Data("[C]", task="task_doses", sel={"dose": 2}),
                label="range",
                style=Style.from_mpl_kwargs(color="tab:green", alpha=0.4),
            )
        )

    figure = _figure(experiment, draw)
    chart = figure_chart(experiment, figure)
    (area,) = chart.spec()["plots"][0]["elements"]
    assert area["kind"] == "area"
    assert len(area["from"]) == len(area["to"]) == len(area["x"])
    assert area["style"]["fill"]["color"] == "#2ca02c"
    assert area["style"]["fill"]["opacity"] == pytest.approx(0.4, abs=0.01)
    # the alpha of the colour is the opacity of the fill, once
    assert area["style"]["opacity"] == 1.0
    # beneath every line, among the areas of the bands in the order of its curve
    assert area["z"] == AREA_Z
    assert _legend(chart.svg()) == ["range"]


def test_right_axis(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        plot.set_yaxis_right("C", unit="g/l")
        _doses(plot, label="C")
        plot.curve(
            x=Data("time", task="task_doses", sel={"dose": 0}),
            y=Data("[C]", task="task_doses", sel={"dose": 0}),
            label="right",
            yaxis_position=YAxisPosition.RIGHT,
        )

    spec = _plot(experiment, draw)
    assert spec["y2"]["label"] == "C"
    assert spec["y2"]["unit"] == "g/l"
    right = [e for e in spec["elements"] if e["axis"] == "y2"]
    assert [e["label"] for e in right] == ["right"]
    # the concentration in mg/l in the unit g/l of the axis
    assert max(right[0]["y"]) < 1.0

    def wrong(plot: Plot) -> None:
        plot.curve(
            x=Data("time", task="task_doses", sel={"dose": 0}),
            y=Data("[C]", task="task_doses", sel={"dose": 0}),
            yaxis_position=YAxisPosition.RIGHT,
        )

    with pytest.raises(ValueError, match="right y axis"):
        _plot(experiment, wrong)


def test_log_axis_with_zero_data(experiment: SimulationExperiment) -> None:
    figure = _figure(experiment, _doses, yaxis=Axis("C", unit="mg/l", scale="log"))
    chart = figure_chart(experiment, figure)
    # the first value of every timecourse is 0, which a log axis cannot show
    assert chart.spec()["plots"][0]["elements"][0]["y"][0] == 0.0
    ET.fromstring(chart.svg())
    geometry = import_core().figure_geometry(chart.to_json())
    assert geometry["plots"][0]["y"]["low"] > 0.0


def test_ragged_scan_nan_padding_renders(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        _doses(plot, task="task_ragged", label="C")
        # 0 / 0 at the start of the simulation is a gap
        c = Data("[C]", task="task_doses", sel={"dose": 0})
        plot.curve(
            x=Data("time", task="task_doses", sel={"dose": 0}),
            y=Data("gap", function="c / c * c", variables={"c": c}),
        )
        plot.band(
            x=Data("time", task="task_ragged"),
            y=Data("[C]", task="task_ragged"),
            across="dose",
            name="band",
        )

    figure = _figure(experiment, draw)
    chart = figure_chart(experiment, figure)
    text = chart.to_json()
    assert "NaN" not in text
    assert "null" in text
    json.loads(text)
    ET.fromstring(chart.svg())


def test_ragged_observation_readout_renders_on_the_figure_grid(
    experiment: SimulationExperiment,
) -> None:
    def draw(plot: Plot) -> None:
        plot.band(
            x=Data("time", task="task_ragged"),
            y=Data("[C]", task="task_ragged"),
            across="dose",
            name="signed C",
            noise=ObservationNoise("additive", a=0.2, unit="mg/l"),
            readout="-abs(y)",
        )

    chart = figure_chart(experiment, _figure(experiment, draw))
    prediction, confidence = chart.spec()["plots"][0]["elements"]
    # The renderer can simplify the smooth confidence band more aggressively.
    for element in (prediction, confidence):
        assert np.all(np.diff(element["x"]) > 0)
    assert prediction["x"][0] == confidence["x"][0]
    assert prediction["x"][-1] == confidence["x"][-1]
    assert confidence["median"][0] == pytest.approx(0)
    assert prediction["low"][0] != prediction["high"][0]
    assert _legend(chart.svg()) == [
        "signed C, observations (5-95 %)",
        "signed C (5-95 %)",
    ]


def test_settings_map(experiment: SimulationExperiment) -> None:
    spec = figure_chart(experiment, _figure(experiment, _doses)).spec()
    defaults = FigureSettings()
    assert (spec["width"], spec["height"]) == (504.0, 360.0)
    assert spec["fonts"] == {
        "title": defaults.fig_titlesize,
        "plot_title": defaults.axes_titlesize,
        "label": defaults.axes_labelsize,
        "tick": defaults.xtick_labelsize,
        "tick_y": defaults.ytick_labelsize,
        "legend": defaults.legend_fontsize,
        "title_weight": "bold",
        "label_weight": "bold",
    }
    assert spec["grid"]["wspace"] == defaults.fig_subplots_wspace
    assert spec["legend"] == {"scope": "plot", "position": "inside"}

    figure = _figure(
        experiment,
        _doses,
        panel_width=3.0,
        legend_position="outside",
        legend_fontsize=9,
        fig_subplots_hspace=0.5,
    )
    spec = figure_chart(experiment, figure, {"legend_scope": "row"}).spec()
    assert spec["width"] == 216.0
    assert spec["fonts"]["legend"] == 9.0
    assert spec["grid"]["hspace"] == 0.5
    assert spec["legend"] == {"scope": "row", "position": "outside"}


def test_the_plot_legend_and_the_title(experiment: SimulationExperiment) -> None:
    figure = _figure(experiment, lambda p: _doses(p, label="C"), legend=False)
    figure.name = "Doses"
    spec = figure_chart(experiment, figure).spec()
    assert spec["title"] == "Doses"
    assert spec["plots"][0]["legend"] is False


def test_equal_entries_of_a_row_share_their_group(
    experiment: SimulationExperiment,
) -> None:
    figure = Figure(experiment=experiment, sid="row", num_cols=2)
    for plot in figure.create_plots(xaxis=Axis("time", unit="hr"), yaxis=Axis("C")):
        plot.curve(
            x=Data("time", task="task_doses", sel={"dose": 0}),
            y=Data("[C]", task="task_doses", sel={"dose": 0}),
            label="simulation",
            color="black",
        )
    chart = figure_chart(experiment, figure, {"legend_scope": "row"})
    groups = [p["elements"][0]["legend"] for p in chart.spec()["plots"]]
    assert groups[0] == groups[1]
    assert _legend(chart.svg()) == ["simulation"]


def test_bars(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        for kind in (CurveType.BAR, CurveType.HORIZONTALBAR):
            plot.curve(
                x=Data("dose.PODOSE", task="task_doses"),
                y=Data("pk.cmax", task="task_doses"),
                type=kind,
                color="tab:orange",
            )

    spec = _plot(experiment, draw, xaxis=Axis("dose", unit="mg"))
    vertical, horizontal = spec["elements"]
    assert vertical["kind"] == horizontal["kind"] == "bar"
    assert vertical["horizontal"] is False
    assert horizontal["horizontal"] is True
    assert vertical["x"] == pytest.approx([50.0, 100.0, 200.0])
    assert vertical["style"]["color"] == "#ff7f0e"


@pytest.mark.parametrize("kind", [CurveType.BARSTACKED, CurveType.HORIZONTALBARSTACKED])
def test_stacked_bar_refused(experiment: SimulationExperiment, kind: CurveType) -> None:
    def draw(plot: Plot) -> None:
        plot.curve(
            x=Data("dose.PODOSE", task="task_doses"),
            y=Data("pk.cmax", task="task_doses"),
            type=kind,
        )

    with pytest.raises(ValueError, match=kind.name):
        _plot(experiment, draw)


@pytest.fixture(scope="module")
def hctz_figures() -> list[tuple[SimulationExperiment, Figure]]:
    from examples.hctz_fitting.project import PROJECT

    runner = PROJECT.experiment_runner(
        PROJECT.experiment_classes(),
        simulator=PROJECT.simulator.simulator(1),
        on_error="raise",
    )
    figures = []
    for experiment in runner.experiments.values():
        experiment.run(runner.simulator)
        figures += [(experiment, figure) for figure in experiment._figures.values()]
    return figures


def test_every_hctz_figure_renders(
    hctz_figures: list[tuple[SimulationExperiment, Figure]],
) -> None:
    assert len(hctz_figures) == 8
    for experiment, figure in hctz_figures:
        chart = figure_chart(experiment, figure)
        assert "NaN" not in chart.to_json()
        root = ET.fromstring(chart.svg())
        assert root.tag == f"{SVG}svg"
        assert len(chart.spec()["plots"]) == len(figure.subplots)


def test_a_colorbar_of_a_dimension_of_labels(experiment: SimulationExperiment) -> None:
    spec = _plot(
        experiment,
        lambda p: p.curve(
            x=Data("time", task="task_cond"),
            y=Data("[C]", task="task_cond"),
            over="cond",
        ),
    )
    colorbar = spec["colorbar"]
    assert colorbar["label"] == "cond"
    # a band per point, labelled by its label
    assert colorbar["categorical"] is True
    assert colorbar["tick_labels"] == [str(10 * k) for k in range(12)]
    scale = colorbar["scale"]
    assert (scale["low"], scale["high"]) == (0.0, 11.0)
    colors = _bar_colors(colorbar, range(12))
    assert [e["style"]["color"] for e in spec["elements"]] == colors


def test_a_curve_of_its_own_colour_shares_the_middle_shade(
    experiment: SimulationExperiment,
) -> None:
    spec = _plot(
        experiment, lambda p: _doses(p, task="task_many", color="tab:red", label="C")
    )
    # no colour map of the renderer has the shades of a colour
    assert "colorbar" not in spec
    assert len(spec["elements"]) == 12
    colors = [e["style"]["color"] for e in spec["elements"]]
    (swatch,) = spec["legend_swatches"].values()
    assert swatch["color"] not in ("#d62728", colors[0])


def test_every_colour_bar_of_a_plot_is_kept(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        _doses(plot, task="task_many", label="linear")
        _doses(plot, task="task_many", label="again", linestyle="--")
        _doses(plot, task="task_geom", label="geometric")

    chart, spec = _chart_of(experiment, draw)
    assert "colorbar" not in spec
    # the same bar of two curves is shown once
    bars = spec["colorbars"]
    assert [b["scale"]["log"] for b in bars] == [False, True]
    assert all(b["label"] == "PODOSE [mg]" for b in bars)
    chart.svg()


def test_the_ticks_of_x_and_y_take_their_own_sizes(
    experiment: SimulationExperiment,
) -> None:
    figure = _figure(experiment, _doses, xtick_labelsize=12, ytick_labelsize=17)
    fonts = figure_chart(experiment, figure).spec()["fonts"]
    assert (fonts["tick"], fonts["tick_y"]) == (12.0, 17.0)


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ({}, {"title_weight": "bold", "label_weight": "bold"}),
        (
            {
                "fig_titleweight": "normal",
                "axes_titleweight": "normal",
                "axes_labelweight": "normal",
            },
            # written, since the title of the renderer is bold without
            {"title_weight": "normal", "label_weight": "normal"},
        ),
        (
            {"fig_titleweight": "normal", "axes_labelweight": 700},
            {"title_weight": "bold", "label_weight": "bold"},
        ),
        ({"axes_titleweight": "light", "fig_titleweight": "semibold"}, None),
    ],
)
def test_the_font_weights(
    experiment: SimulationExperiment, weights: dict, expected: dict | None
) -> None:
    figure = _figure(experiment, _doses, **weights)
    fonts = figure_chart(experiment, figure).spec()["fonts"]
    found = {k: v for k, v in fonts.items() if k.endswith("_weight")}
    if expected is not None:
        assert found == expected
    else:
        assert found == {"title_weight": "bold", "label_weight": "bold"}


def test_the_right_axis_draws_no_grid(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        plot.set_yaxis_right("C", unit="g/l", grid=True)
        plot.curve(
            x=Data("time", task="task_doses", sel={"dose": 0}),
            y=Data("[C]", task="task_doses", sel={"dose": 0}),
            yaxis_position=YAxisPosition.RIGHT,
        )

    spec = _plot(experiment, draw, yaxis=Axis("C", unit="mg/l", grid=True))
    assert spec["y"]["grid"] is True
    assert spec["y2"]["grid"] is False


# ---------------------------------------------------------------------------
# ported from the tests of the serializers of matplotlib and plotly (what is
# drawn, not how a library draws it)
# ---------------------------------------------------------------------------
def _chart_of(experiment: SimulationExperiment, draw: Callable[[Plot], object]) -> Any:
    chart = figure_chart(experiment, _figure(experiment, draw))
    return chart, chart.spec()["plots"][0]


def test_two_curves_over_one_dimension_keep_their_names_in_the_legend(
    experiment: SimulationExperiment,
) -> None:
    def draw(plot: Plot) -> None:
        _doses(plot, label="C")
        _doses(plot, label="C again", color="tab:red")

    chart, _ = _chart_of(experiment, draw)
    labels = _legend(chart.svg())
    assert labels[0].startswith("C, ") and labels[3].startswith("C again, ")


def test_a_value_per_simulation_over_its_dimension(
    experiment: SimulationExperiment,
) -> None:
    spec = _plot(
        experiment,
        lambda p: p.curve(
            x=Data("dose.PODOSE", task="task_doses"),
            y=Data("pk.cmax", task="task_doses"),
            label="cmax",
        ),
        xaxis=Axis("PODOSE", unit="mg"),
        yaxis=Axis("cmax", unit="mg/l"),
    )
    (line,) = spec["elements"]
    assert line["x"] == pytest.approx([50.0, 100.0, 200.0])
    assert np.all(np.diff(line["y"]) > 0)


def test_a_band_on_the_right_axis(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        plot.set_yaxis_right("C right", unit="mg/l")
        plot.band(
            Data("time", task="task_draws"),
            Data("[C]", task="task_draws"),
            across="draw",
            name="C",
            yaxis_position=YAxisPosition.RIGHT,
        )

    (band,) = _plot(experiment, draw)["elements"]
    assert (band["kind"], band["axis"]) == ("band", "y2")


def test_selected_points_are_labelled_by_their_labels(
    experiment: SimulationExperiment,
) -> None:
    def draw(plot: Plot) -> None:
        plot.curve(
            x=Data("time", task="task_doses", sel={"dose": [2, 1]}),
            y=Data("[C]", task="task_doses", sel={"dose": [2, 1]}),
            over="dose",
            label="C",
        )

    chart, spec = _chart_of(experiment, draw)
    assert _legend(chart.svg()) == ["C, PODOSE = 200 mg", "C, PODOSE = 100 mg"]
    high, low = spec["elements"]
    assert np.nanmax(np.asarray(high["y"], dtype=float)) > np.nanmax(
        np.asarray(low["y"], dtype=float)
    )
    # the two points are the two ends of the colours
    ends = import_core().color_scale("viridis", 0.0, 1.0, [0.85, 0.0])
    assert [high["style"]["color"], low["style"]["color"]] == list(ends)


def test_a_selected_second_dimension_draws_with_its_own_labels(
    experiment: SimulationExperiment,
) -> None:
    def draw(plot: Plot) -> None:
        plot.curve(
            x=Data("time", task="task_grid5", sel={"rate": [3, 1]}),
            y=Data("[C]", task="task_grid5", sel={"rate": [3, 1]}),
            over=("dose", "rate"),
            label="C",
        )

    chart, spec = _chart_of(experiment, draw)
    assert len([e for e in spec["elements"] if e["x"]]) == 6
    unit = short_unit(experiment.model_units("task_grid5").get("ke", ""))
    assert _legend(chart.svg())[3:] == [
        f"ke = 0.4 {unit}".rstrip(),
        f"ke = 0.2 {unit}".rstrip(),
    ]


def test_decreasing_doses_keep_line_and_bar_consistent(
    experiment: SimulationExperiment,
) -> None:
    spec = _plot(experiment, lambda p: _doses(p, task="task_decreasing"))
    scale = spec["colorbar"]["scale"]
    assert scale["log"] is False
    assert (scale["low"], scale["high"]) == pytest.approx((10.0, 120.0))
    colors = _bar_colors(spec["colorbar"], np.linspace(120.0, 10.0, 12))
    assert [e["style"]["color"] for e in spec["elements"]] == colors


def test_a_named_band_with_a_colour_bar_keeps_its_legend_entry(
    experiment: SimulationExperiment,
) -> None:
    chart, spec = _chart_of(
        experiment,
        lambda p: p.band(
            Data("time", task="task_many_draws"),
            Data("[C]", task="task_many_draws"),
            across="draw",
            over="dose",
            name="C",
        ),
    )
    assert _legend(chart.svg()) == ["C (5-95 %)"]
    assert spec["colorbar"]["label"] == "PODOSE [mg]"


def _two_bands(plot: Plot, quantiles: tuple[float, float] = (0.25, 0.75)) -> None:
    for name, q in [("a", (0.05, 0.95)), ("b", quantiles)]:
        plot.band(
            Data("time", task="task_draws"),
            Data("[C]", task="task_draws"),
            across="draw",
            name=name,
            quantiles=q,
        )


def test_two_bands_have_an_entry_each(experiment: SimulationExperiment) -> None:
    chart, _ = _chart_of(experiment, _two_bands)
    assert _legend(chart.svg()) == ["a (5-95 %)", "b (25-75 %)"]
    chart, _ = _chart_of(experiment, lambda p: _two_bands(p, quantiles=(0.05, 0.95)))
    assert _legend(chart.svg()) == ["a (5-95 %)", "b (5-95 %)"]


@pytest.mark.parametrize("median", [True, False], ids=["median", "no median"])
def test_the_legend_has_one_entry_per_band_with_its_area_in_its_colour(
    experiment: SimulationExperiment, median: bool
) -> None:
    """A band has one legend entry, its area in its colour, with its quantiles (#302)."""

    def draw(plot: Plot) -> None:
        for name, color, quantiles in [
            ("a", "black", (0.0, 1.0)),
            ("b", "blue", (0.05, 0.95)),
        ]:
            plot.band(
                Data("time", task="task_draws"),
                Data("[C]", task="task_draws"),
                across="draw",
                quantiles=quantiles,
                median=median,
                name=name,
                color=color,
            )
        plot.curve(
            x=Data("time", task="task_doses", sel={"dose": 0}),
            y=Data("[C]", task="task_doses", sel={"dose": 0}),
            label="sim",
            color="black",
        )

    chart, spec = _chart_of(experiment, draw)
    assert _legend(chart.svg()) == ["a (0-100 %)", "b (5-95 %)", "sim"]
    a, b = (e for e in spec["elements"] if e["kind"] == "band")
    assert ("median" in a, "median" in b) == (median, median)
    assert (a["style"]["color"], b["style"]["color"]) == ("#000000", "#0000ff")
    assert a["style"]["fill"]["opacity"] == pytest.approx(BAND_ALPHA)


def test_the_median_of_a_band_without_a_name(experiment: SimulationExperiment) -> None:
    """A band without a name has the entry of its range."""

    def draw(plot: Plot) -> None:
        band = plot.band(
            Data("time", task="task_draws"),
            Data("[C]", task="task_draws"),
            across="draw",
        )
        band.name = None

    chart, spec = _chart_of(experiment, draw)
    (band,) = spec["elements"]
    assert "median" in band
    assert _legend(chart.svg()) == ["5-95 %"]


def test_the_bands_of_two_panels_keep_their_own_legend_groups(
    experiment: SimulationExperiment,
) -> None:
    figure = Figure(experiment=experiment, sid="fig", num_rows=1, num_cols=2)
    plots = figure.create_plots(
        xaxis=Axis("time", unit="hr"), yaxis=Axis("C", unit="mg/l"), legend=True
    )
    for plot, name in zip(plots, ("a", "b"), strict=True):
        plot.band(
            Data("time", task="task_draws"),
            Data("[C]", task="task_draws"),
            across="draw",
            name=name,
        )
    chart = figure_chart(experiment, figure)
    groups = [p["elements"][0]["legend"] for p in chart.spec()["plots"]]
    assert groups[0] != groups[1]
    assert _legend(chart.svg()) == ["a (5-95 %)", "b (5-95 %)"]


def test_the_legend_entries_of_two_dimensions_carry_the_markers(
    experiment: SimulationExperiment,
) -> None:
    spec = _plot(
        experiment,
        lambda p: p.curve(
            x=Data("time", task="task_grid2"),
            y=Data("[C]", task="task_grid2"),
            over=("dose", "rate"),
            label="C",
            marker="o",
        ),
    )
    assert {e["style"]["marker"]["type"] for e in spec["elements"]} == {"circle"}


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ((700,), "bold"),
        ((600.0,), "bold"),
        ((599,), "normal"),
        ((400,), "normal"),
        (("normal",), "normal"),
        (("bold",), "bold"),
        (("semibold",), "bold"),
        (("Heavy",), "bold"),
        (("700",), "bold"),
        ((" 600 ",), "bold"),
        (("500",), "normal"),
        ((400, "bold"), "bold"),
    ],
)
def test_weight_maps_to_bold_from_600(weights: tuple, expected: str) -> None:
    """A weight of matplotlib is bold from 600 on, as a number, text or name."""
    from sbmlsim.plot.resolve import _weight

    assert _weight(*weights) == expected


def _title_figure(
    experiment: SimulationExperiment, figure_title: bool, plot_title: bool, **settings
) -> Figure:
    figure = _figure(
        experiment, _doses, axes_titlesize=11.0, fig_titlesize=22.0, **settings
    )
    figure.name = "Figure" if figure_title else ""
    figure.subplots[0].plot.name = "Plot" if plot_title else ""
    return figure


@pytest.mark.parametrize("figure_title", [True, False])
@pytest.mark.parametrize("plot_title", [True, False])
def test_independent_title_sizes(
    experiment: SimulationExperiment,
    caplog: pytest.LogCaptureFixture,
    figure_title: bool,
    plot_title: bool,
) -> None:
    figure = _title_figure(experiment, figure_title, plot_title)
    with caplog.at_level("WARNING"):
        chart = figure_chart(experiment, figure)
    fonts = chart.spec()["fonts"]
    assert fonts["title"] == 22.0
    assert fonts["plot_title"] == 11.0
    assert "one title size" not in caplog.text
    if figure_title and plot_title:
        root = ET.fromstring(chart.svg())
        sizes = {
            "".join(node.itertext()): node.attrib["font-size"]
            for node in root.iter(f"{SVG}text")
        }
        assert float(sizes["Figure"]) == 22.0
        assert float(sizes["Plot"]) == 11.0
        assert chart.png().startswith(b"\x89PNG")


def test_unsupported_settings_warn(
    experiment: SimulationExperiment, caplog: pytest.LogCaptureFixture
) -> None:
    """A background colour is warned about per figure, a legend location not."""
    with caplog.at_level("WARNING"):
        figure_chart(experiment, _figure(experiment, _doses))
    assert not caplog.records
    figure = _figure(experiment, _doses, fig_facecolor="black", legend_loc="upper left")
    with caplog.at_level("WARNING"):
        figure_chart(experiment, figure)
    messages = [r.getMessage() for r in caplog.records]
    assert sum("fig_facecolor" in m for m in messages) == 1
    assert not any("legend_loc" in m for m in messages)


def test_the_line_of_a_point_is_the_one_of_its_selection(
    experiment: SimulationExperiment, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line of every draw is indexed with numpy, as `isel` selects it.

    The chart of the lines of the draws of a curve and of the simulations of a
    ragged result is the one of the selections of their arrays; a band of the
    time of the task shares the arrays and the grid of its x.
    """

    def draw(plot: Plot) -> None:
        for k in range(20):
            plot.curve(
                x=Data("time", task="task_draws", sel={"draw": k}),
                y=Data("[C]", task="task_draws", sel={"draw": k}),
                alpha=0.3,
            )
        for dose in range(3):
            plot.curve(
                x=Data("time", task="task_ragged", sel={"dose": dose}),
                y=Data("[C]", task="task_ragged", sel={"dose": dose}),
            )
        for name in ("C", "C again"):
            plot.band(
                Data("time", task="task_ragged"),
                Data("[C]", task="task_ragged"),
                across="dose",
                name=name,
            )

    original = _PlotBuilder._selected_line
    lines: list[Any] = []

    def counted(builder: _PlotBuilder, curve: Any, axis: Any) -> Any:
        lines.append(original(builder, curve, axis))
        return lines[-1]

    monkeypatch.setattr(_PlotBuilder, "_selected_line", counted)
    fast = figure_chart(experiment, _figure(experiment, draw)).to_json()
    assert len(lines) == 23 and all(line is not None for line in lines)
    monkeypatch.setattr(_PlotBuilder, "_selected_line", lambda *_: None)
    # every band finds its own grid
    monkeypatch.setattr(Grids, "of", lambda _, sid, xs, n: _grid(sid, xs, n))
    assert figure_chart(experiment, _figure(experiment, draw)).to_json() == fast


# ----------------------------------------------------------------------------
# the fill, the opacity and the drawing order of bands
# ----------------------------------------------------------------------------
def _dose_bands(plot: Plot, **placebo: Any) -> None:
    """Three bands which overlap, the first a placebo, and a curve over them."""
    for name, color, extra in [
        ("placebo", "black", placebo),
        ("a", "tab:blue", {}),
        ("b", "tab:red", {}),
    ]:
        plot.band(
            Data("time", task="task_draws"),
            Data("[C]", task="task_draws"),
            across="draw",
            name=name,
            color=color,
            **extra,
        )
    plot.curve(
        x=Data("time", task="task_doses", sel={"dose": 0}),
        y=Data("[C]", task="task_doses", sel={"dose": 0}),
        label="sim",
        color="black",
    )


def test_the_areas_of_bands_are_drawn_beneath_every_line(
    experiment: SimulationExperiment,
) -> None:
    """The area of a band covers neither the median of another band nor a curve."""
    chart, spec = _chart_of(experiment, _dose_bands)
    elements = spec["elements"]
    # one element per band, its area at AREA_Z, its median at MEDIAN_Z
    assert [e["kind"] for e in elements] == ["band"] * 3 + ["curve"]
    assert [e["label"] for e in elements[:3]] == [
        "placebo (5-95 %)",
        "a (5-95 %)",
        "b (5-95 %)",
    ]
    assert all((e["z"], e["median_z"]) == (AREA_Z, MEDIAN_Z) for e in elements[:3])
    assert elements[3].get("z") is None
    assert _legend(chart.svg()) == [
        "placebo (5-95 %)",
        "a (5-95 %)",
        "b (5-95 %)",
        "sim",
    ]
    # the renderer draws every area, in the order of the bands, before a line
    root = ET.fromstring(chart.svg())
    drawn = [
        g.get("class", "").split()[-1]
        for g in root.iter(f"{SVG}g")
        if "sbmlsim-element" in g.get("class", "")
    ]
    assert drawn == ["sbmlsim-band"] * 3 + ["sbmlsim-median"] * 3 + ["sbmlsim-curve"]


def test_a_pick_on_a_median_is_its_band(experiment: SimulationExperiment) -> None:
    """The read-out of a median shows its band: its label, low, high and median.

    A median drawn as a curve of its own was read out as that curve, its id
    and x and y, at a pointer on or near the median line.
    """
    chart, spec = _chart_of(experiment, _dose_bands)
    core = import_core()
    text = chart.to_json()
    bands = {e["id"]: e for e in spec["elements"] if e["kind"] == "band"}
    hits = []
    for x in range(0, int(chart.width), 7):
        for y in range(0, int(chart.height), 7):
            hit = core.pick(text, float(x), float(y), 8.0)
            if hit is not None:
                hits.append(hit)
    on_bands = [h for h in hits if h["element"] in bands]
    assert len(on_bands) > 100
    assert all(
        set(h["values"]) == {"x", "low", "high", "median"}
        and h["label"] == bands[h["element"]]["label"]
        for h in on_bands
    )
    assert {h["element"] for h in hits} <= {*bands, spec["elements"][-1]["id"]}


def test_a_band_has_a_fill_and_an_opacity_of_its_own(
    experiment: SimulationExperiment,
) -> None:
    """A light grey area under a black median, more opaque than the others."""
    _, spec = _chart_of(experiment, lambda p: _dose_bands(p, fill="0.8", alpha=0.35))
    placebo, a, _ = (e for e in spec["elements"] if e["kind"] == "band")
    # the median in the colour of the band, the area in its fill
    assert placebo["style"]["color"] == "#000000"
    assert placebo["style"]["fill"] == {"color": "#cccccc", "opacity": 0.35}
    assert a["style"]["fill"] == {"opacity": BAND_ALPHA}


def test_the_opacity_of_bands_is_a_figure_setting(
    experiment: SimulationExperiment,
) -> None:
    """`FigureSettings.band_alpha` is the opacity of a band without its own."""
    chart = figure_chart(
        experiment,
        _figure(experiment, lambda p: _dose_bands(p, alpha=0.5), band_alpha=0.1),
    )
    areas = [e for e in chart.spec()["plots"][0]["elements"] if e["kind"] == "band"]
    assert [a["style"]["fill"]["opacity"] for a in areas] == [0.5, 0.1, 0.1]
    with pytest.raises(ValueError, match="within"):
        FigureSettings(band_alpha=1.5)
    # a number of any type is stored as a float, a text or a bool is refused
    alpha = np.float32(0.25)
    settings = FigureSettings(band_alpha=alpha)  # ty: ignore[invalid-argument-type]
    assert type(settings.band_alpha) is float
    assert FigureSettings(band_alpha=1).band_alpha == 1.0
    # a figure has an opacity of its bands, `None` would leave it to the renderer
    with pytest.raises(TypeError, match="number"):
        FigureSettings(band_alpha=None)  # ty: ignore[invalid-argument-type]
    for wrong in ("0.3", True):
        with pytest.raises(TypeError, match="number"):
            FigureSettings(band_alpha=wrong)  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="number"):
            BandStyle(alpha=wrong)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="within"):
        Band(Data("time", task="t"), Data("[C]", task="t"), across="draw", alpha=-0.1)


def test_a_band_of_no_colour_has_its_median_over_the_areas(
    experiment: SimulationExperiment,
) -> None:
    """A band in the colour of the renderer is drawn as a band of a colour."""
    _, spec = _chart_of(
        experiment,
        lambda p: p.band(
            Data("time", task="task_draws"), Data("[C]", task="task_draws"), "draw"
        ),
    )
    (band,) = spec["elements"]
    assert "median" in band
    assert "color" not in band["style"]
    assert (band["z"], band["median_z"]) == (AREA_Z, MEDIAN_Z)


def test_the_order_of_bands_is_the_order_of_their_areas(
    experiment: SimulationExperiment,
) -> None:
    """A band of a lower order lies beneath the others, whenever it was added."""

    def draw(plot: Plot) -> None:
        _dose_bands(plot)
        plot.bands[0].order = 100
        plot.bands = list(plot.bands)

    _, spec = _chart_of(experiment, draw)
    areas = [e["label"] for e in spec["elements"] if e["kind"] == "band"]
    assert areas == ["a (5-95 %)", "b (5-95 %)", "placebo (5-95 %)"]


def test_a_curve_and_a_band_carry_their_band_styles() -> None:
    """The styles are part of the dictionaries of the figure model."""
    style = BandStyle(alpha=0.25, fill="lightgrey")
    curve = Curve(Data("time", task="t"), Data("[C]", task="t"), band=style)
    assert curve.band is style
    assert curve.to_dict()["band"] is style
    band = Band(
        Data("time", task="t"), Data("[C]", task="t"), across="draw", fill="lightgrey"
    )
    assert (band.to_dict()["fill"], band.to_dict()["alpha"]) == ("lightgrey", None)
    with pytest.raises(ValueError, match="within"):
        BandStyle(alpha=2)


# the caps of error bars, the rules and the legend entries alone


def _dose_data(plot: Plot, **kwargs: Any) -> None:
    """A curve of one dose with errors of y."""
    plot.curve(
        x=Data("time", task="task_doses", sel={"dose": 1}),
        y=Data("[C]", task="task_doses", sel={"dose": 1}),
        yerr=Data("[C]", task="task_doses", sel={"dose": 1}),
        color="black",
        **kwargs,
    )


def test_error_bars_have_the_caps_of_the_figure_settings(
    experiment: SimulationExperiment,
) -> None:
    # the caps of the figures of matplotlib, 3 points, by default
    (element,) = _plot(experiment, _dose_data)["elements"]
    assert element["error_cap"] == 3.0
    assert FigureSettings().errorbar_capsize == 3.0
    # a setting of the figure and the capsize of a curve, which wins
    (element,) = _plot(experiment, _dose_data, errorbar_capsize=5.0)["elements"]
    assert element["error_cap"] == 5.0
    (element,) = _plot(
        experiment, lambda p: _dose_data(p, capsize=0), errorbar_capsize=5.0
    )["elements"]
    # no caps, the default of the renderer
    assert "error_cap" not in element
    # a curve without errors has no caps in its spec
    (element,) = _plot(
        experiment,
        lambda p: p.curve(
            x=Data("time", task="task_doses", sel={"dose": 1}),
            y=Data("[C]", task="task_doses", sel={"dose": 1}),
        ),
    )["elements"]
    assert "error_cap" not in element


def test_the_caps_are_drawn_on_the_bars_of_errors(
    experiment: SimulationExperiment,
) -> None:
    def draw(plot: Plot) -> None:
        plot.curve(
            x=Data("dose.PODOSE", task="task_doses"),
            y=Data("pk.cmax", task="task_doses"),
            yerr=Data("pk.cmax", task="task_doses"),
            type=CurveType.BAR,
            capsize=4,
        )

    (bars,) = _plot(experiment, draw, xaxis=Axis("dose", unit="mg"))["elements"]
    assert bars["kind"] == "bar"
    assert bars["error_cap"] == 4.0


def test_the_curves_over_points_have_caps(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        plot.curve(
            x=Data("time", task="task_doses"),
            y=Data("[C]", task="task_doses"),
            yerr=Data("[C]", task="task_doses"),
            over="dose",
        )

    elements = _plot(experiment, draw)["elements"]
    assert [e["error_cap"] for e in elements] == [3.0] * len(elements)


@pytest.mark.parametrize("capsize", [-1.0, float("nan"), float("inf")])
def test_a_capsize_which_is_no_size_is_refused(capsize: float) -> None:
    with pytest.raises(ValueError, match="capsize of the curve 'c'"):
        Curve(x=Data("time", task="t"), y=Data("X", task="t"), sid="c", capsize=capsize)
    with pytest.raises(ValueError, match="capsize of the error bars of a figure"):
        FigureSettings(errorbar_capsize=capsize)
    with pytest.raises(TypeError, match="capsize of the curve 'c'"):
        Curve(x=Data("time", task="t"), y=Data("X", task="t"), sid="c", capsize="3")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="not None"):
        FigureSettings(errorbar_capsize=None)  # ty: ignore[invalid-argument-type]


def _with_rule(plot: Plot) -> None:
    _dose_data(plot, label="data")
    plot.rule(90, unit="min", label="change", color="gray", linestyle=":")


def test_a_rule_is_at_its_value_in_the_unit_of_its_axis(
    experiment: SimulationExperiment,
) -> None:
    from sbmlsim.plot.resolve import RULE_Z

    data, rule = _plot(experiment, _with_rule)["elements"]
    assert rule["kind"] == "rule"
    assert rule["orientation"] == "vertical"
    # 90 min on an axis in hours
    assert rule["value"] == pytest.approx(1.5)
    assert rule["label"] == "change"
    assert rule["z"] == RULE_Z
    assert rule["style"]["color"] == "#808080"
    assert rule["style"]["line"]["type"] == "dotted"
    # beneath the data and over the areas
    assert AREA_Z < RULE_Z < data.get("z", 0.0)
    # a quantity is a value with its unit, and a value without a unit is in
    # the unit of its axis
    q = Rule(experiment.Q(2, "hr"), name="q")
    assert (q.value, q.unit) == (2.0, "hour")
    (rule,) = _plot(experiment, lambda p: p.add_rule(q))["elements"]
    assert rule["value"] == pytest.approx(2.0)
    (rule,) = _plot(experiment, lambda p: p.rule(7))["elements"]
    assert rule["value"] == 7.0


def test_a_rule_without_a_colour_takes_none_of_the_cycle(
    experiment: SimulationExperiment,
) -> None:
    def curves(plot: Plot) -> None:
        for dose in (0, 1):
            plot.curve(
                x=Data("time", task="task_doses", sel={"dose": dose}),
                y=Data("[C]", task="task_doses", sel={"dose": dose}),
                label=f"dose {dose}",
            )

    def ruled(plot: Plot) -> None:
        plot.rule(1, label="change")
        curves(plot)
        plot.rule(2, orientation="horizontal", label="threshold")

    plain = _plot(experiment, curves)["elements"]
    elements = _plot(experiment, ruled)["elements"]
    # the curves are the same, in their colours of the cycle and groups
    assert elements[:2] == plain
    first, second = elements[2:]
    # drawn in the colour of the text, with its legend entry of its own
    assert "color" not in first["style"]
    assert (first["label"], first["legend"]) == ("change", "change")
    assert (second["orientation"], second["value"]) == ("horizontal", 2.0)
    chart = figure_chart(experiment, _figure(experiment, ruled))
    assert _legend(chart.svg()) == ["dose 0", "dose 1", "change", "threshold"]


def test_a_rule_of_a_figure_is_drawn_in_every_plot(
    experiment: SimulationExperiment,
) -> None:
    figure = Figure(experiment=experiment, sid="ruled", num_cols=2)
    left, right = figure.create_plots(xaxis=Axis("time", unit="hr"), yaxis=Axis("C"))
    right.xaxis = Axis("time", unit="min")
    for plot in (left, right):
        _dose_data(plot, label="data")
    right.rule(10, unit="hr", label="own")
    figure.rule(3, unit="hr", label="Medium change", linestyle=":")
    chart = figure_chart(experiment, figure, {"legend_scope": "row"})
    plots = chart.spec()["plots"]
    rules = [[e for e in p["elements"] if e["kind"] == "rule"] for p in plots]
    # every plot at the value in the unit of its axis, the rules of the plot
    # first
    assert [[r["value"] for r in one] for one in rules] == [[3.0], [600.0, 180.0]]
    assert rules[0][0]["legend"] == rules[1][1]["legend"]
    # the legend of the row lists it once
    assert _legend(chart.svg()) == ["data", "Medium change", "own"]


def test_a_rule_the_axis_cannot_show_is_refused(
    experiment: SimulationExperiment,
) -> None:
    with pytest.raises(ValueError, match=r"rule 'r' of the plot .* 3.0 mg"):
        _plot(experiment, lambda p: p.add_rule(Rule(3, unit="mg", sid="r")))
    with pytest.raises(ValueError, match="right y axis, which the plot has not"):
        _plot(
            experiment,
            lambda p: p.rule(
                3, orientation="horizontal", yaxis_position=YAxisPosition.RIGHT
            ),
        )
    with pytest.raises(ValueError, match="vertical, at a value of the x axis"):
        Rule(3, yaxis_position=YAxisPosition.RIGHT)
    with pytest.raises(ValueError, match="orientation of the rule"):
        Rule(3, orientation="diagonal")
    with pytest.raises(ValueError, match="give one of them"):
        Rule(experiment.Q(3, "hr"), unit="min")
    with pytest.raises(ValueError, match="is finite"):
        Rule(float("nan"))
    with pytest.raises(TypeError, match="a number or a quantity"):
        Rule("3")  # ty: ignore[invalid-argument-type]


def test_a_horizontal_rule_on_the_right_axis(experiment: SimulationExperiment) -> None:
    def draw(plot: Plot) -> None:
        plot.set_yaxis_right("D", unit="g/l")
        plot.rule(
            500,
            unit="mg/l",
            orientation="horizontal",
            yaxis_position=YAxisPosition.RIGHT,
        )

    (rule,) = _plot(experiment, draw)["elements"]
    assert (rule["axis"], rule["value"]) == ("y2", pytest.approx(0.5))


def test_a_legend_entry_alone_is_the_key_of_the_data(
    experiment: SimulationExperiment,
) -> None:
    def draw(plot: Plot) -> None:
        _dose_data(plot)
        plot.legend_entry("Data, mean ± SD", yerr=True, color="#4d4d4d")
        _with_rule(plot)

    elements = _plot(experiment, draw)["elements"]
    # after the rule of the plot, so the entries of the data come first
    assert [e["kind"] for e in elements] == ["curve", "curve", "rule", "curve"]
    key = elements[-1]
    assert (key["x"], key["y"], key["yerr"]) == ([], [], [])
    assert "xerr" not in key
    assert key["label"] == "Data, mean ± SD"
    assert key["error_cap"] == 3.0
    # the markers of data: a square with a black edge and no line
    assert key["style"]["color"] == "#4d4d4d"
    assert key["style"]["marker"]["type"] == "square"
    assert key["style"]["marker"]["edge"] == "#000000"
    assert key["style"]["line"]["type"] == "none"
    chart = figure_chart(experiment, _figure(experiment, draw))
    assert _legend(chart.svg()) == ["C", "data", "change", "Data, mean ± SD"]
    # its swatch is a marker with an error bar and its caps
    root = ET.fromstring(chart.svg())
    (entry,) = [
        g
        for g in root.iter(f"{SVG}g")
        if g.get("class") == "sbmlsim-legend-entry"
        and g.get("data-legend") == key["legend"]
    ]
    paths = list(entry.iter(f"{SVG}path"))
    # the bar and its two caps
    assert len(paths) >= 3


def test_the_origin_of_a_rule_and_of_a_legend_entry_is_no_data(
    experiment: SimulationExperiment,
) -> None:
    from sbmlsim.plot.resolve import figure_elements

    def draw(plot: Plot) -> None:
        _with_rule(plot)
        plot.legend_entry("key", yerr=True)

    _, origins = figure_elements(experiment, _figure(experiment, draw))
    assert [(o.kind, o.source is None) for o in origins] == [
        ("curve", False),
        ("rule", True),
        ("curve", True),
    ]


def test_the_figure_model_keeps_its_rules_and_entries() -> None:
    figure = Figure(experiment=None, sid="f")
    plot = figure.create_plots()[0]
    rule = plot.rule(1.0, label="r")
    entry = plot.legend_entry("e")
    shared = figure.rule(2.0)
    assert (rule.sid, entry.sid, shared.sid) == (
        "f__plot0_rule0",
        "f__plot0_entry0",
        "f_rule0",
    )
    copied = copy.copy(plot)
    assert (copied.rules, copied.legend_entries) == ([rule], [entry])
    assert plot.to_dict()["rules"] == [rule]
    assert figure.to_dict()["rules"] == [shared]
    with pytest.raises(ValueError, match="has a name"):
        LegendEntry("")


def test_a_rule_with_a_unit_needs_an_axis_with_a_unit(
    experiment: SimulationExperiment,
) -> None:
    """A rule is never drawn at an unconverted value, which would stretch its axis."""
    with pytest.raises(ValueError, match=r"rule 'r' .* 180.0 min, but its axis x has"):
        _plot(
            experiment,
            lambda p: p.add_rule(Rule(180, unit="min", sid="r")),
            xaxis=Axis("time"),
        )
    # without a unit the value is one of the axis as it is drawn
    (rule,) = _plot(experiment, lambda p: p.rule(3), xaxis=Axis("time"))["elements"]
    assert rule["value"] == 3.0


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_a_rule_a_logarithmic_axis_cannot_show_is_refused(
    experiment: SimulationExperiment, orientation: str
) -> None:
    def axes(scale: str) -> dict[str, Axis]:
        return {
            "xaxis": Axis("time", unit="hr", scale=scale),
            "yaxis": Axis("C", unit="mg/l", scale=scale),
        }

    for value in (0.0, -1.0):
        with pytest.raises(ValueError, match=r"its logarithmic axis .* cannot show"):
            _plot(
                experiment,
                lambda p, v=value: p.rule(v, orientation=orientation),
                **axes("log"),
            )
    # a positive value is drawn, and any value on a linear axis
    (rule,) = _plot(
        experiment, lambda p: p.rule(2, orientation=orientation), **axes("log")
    )["elements"]
    assert rule["value"] == 2.0
    (rule,) = _plot(
        experiment, lambda p: p.rule(0, orientation=orientation), **axes("linear")
    )["elements"]
    assert rule["value"] == 0.0


def test_a_legend_entry_in_one_plot_keeps_the_row_legend(
    experiment: SimulationExperiment,
) -> None:
    """The acceptance layout: the key of the data in one plot of a row.

    The curves of the colour cycle of both plots share their entries in the
    legend of the row, the rule of the figure is listed once and the key of
    the data last; the key without a colour is the neutral grey, no colour of
    the cycle, so the curves of its plot keep their colours.
    """
    figure = Figure(experiment=experiment, sid="keyed", num_cols=2)
    plots = figure.create_plots(xaxis=Axis("time", unit="hr"), yaxis=Axis("C"))
    for plot in plots:
        plot.curve(
            x=Data("time", task="task_doses", sel={"dose": 0}),
            y=Data("[C]", task="task_doses", sel={"dose": 0}),
            label="sim",
        )
    plain = figure_chart(experiment, figure, {"legend_scope": "row"}).spec()
    figure.rule(3, unit="hr", label="Medium change", linestyle=":")
    entry = plots[0].legend_entry("Data, mean ± SD", yerr=True)
    chart = figure_chart(experiment, figure, {"legend_scope": "row"})
    spec = chart.spec()
    assert _legend(chart.svg()) == ["sim", "Medium change", "Data, mean ± SD"]

    def curves_of(chart_spec: dict) -> list[dict]:
        return [
            {k: v for k, v in p["elements"][0].items() if k != "id"}
            for p in chart_spec["plots"]
        ]

    curves = curves_of(spec)
    # the curves, but their ids, are the ones of the figure without the
    # rule and the key
    assert curves == curves_of(plain)
    assert curves[0]["legend"] == curves[1]["legend"] == "sim"
    key = spec["plots"][0]["elements"][-1]
    assert key["label"] == entry.name
    assert key["style"]["color"] == LEGEND_ENTRY_COLOR
    # the renderer draws the curves of both plots in one colour
    root = ET.fromstring(chart.svg())
    strokes = {
        path.get("stroke")
        for g in root.iter(f"{SVG}g")
        if "sbmlsim-curve" in g.get("class", "") and g.get("data-legend") == "sim"
        for path in g.iter(f"{SVG}path")
    }
    assert len(strokes) == 1


def test_a_rule_is_drawn_between_the_areas_and_the_medians_of_bands(
    experiment: SimulationExperiment,
) -> None:
    def draw(plot: Plot) -> None:
        _dose_bands(plot)
        plot.rule(3, label="change")

    chart, _ = _chart_of(experiment, draw)
    root = ET.fromstring(chart.svg())
    drawn = [
        g.get("class", "").split()[-1]
        for g in root.iter(f"{SVG}g")
        if "sbmlsim-element" in g.get("class", "")
    ]
    assert drawn == (
        ["sbmlsim-band"] * 3
        + ["sbmlsim-rule"]
        + ["sbmlsim-median"] * 3
        + ["sbmlsim-curve"]
    )
    assert _legend(chart.svg())[-1] == "change"


def test_a_rule_above_is_drawn_over_the_lines_and_markers(
    experiment: SimulationExperiment,
) -> None:
    from sbmlsim.plot.resolve import RULE_ABOVE_Z, RULE_Z

    def draw(plot: Plot) -> None:
        _dose_bands(plot)
        plot.rule(3, label="change", linestyle=":", above=True)
        _dose_data(plot, label="data", marker="o")
        plot.rule(2, label="beneath")

    chart, spec = _chart_of(experiment, draw)
    rules = {e["label"]: e for e in spec["elements"] if e["kind"] == "rule"}
    assert rules["change"]["z"] == RULE_ABOVE_Z
    assert rules["beneath"]["z"] == RULE_Z
    # over every line, marker and median, which the elements of the plot draw
    # at their default `z`, and the medians of the bands at `MEDIAN_Z`
    others = [e for e in spec["elements"] if e["kind"] != "rule"]
    assert all(e.get("z", 0.0) < RULE_ABOVE_Z for e in others)
    assert all(e.get("median_z", 0.0) < RULE_ABOVE_Z for e in others)
    # drawn last, after the curves of the data, whatever the order of the plot
    root = ET.fromstring(chart.svg())
    drawn = [
        g.get("data-element")
        for g in root.iter(f"{SVG}g")
        if "sbmlsim-element" in g.get("class", "")
    ]
    above = rules["change"]["id"]
    assert drawn[-1] == above and drawn.count(above) == 1
    assert drawn.index(rules["beneath"]["id"]) < drawn.index(above)
    # the legend keeps the order of the plot
    assert _legend(chart.svg())[-2:] == ["change", "beneath"]


def test_a_rule_above_of_a_figure_and_its_record(
    experiment: SimulationExperiment,
) -> None:
    from sbmlsim.plot.resolve import RULE_ABOVE_Z, RULE_Z

    figure = Figure(experiment=experiment, sid="ruled", num_cols=2)
    for plot in figure.create_plots(xaxis=Axis("time", unit="hr"), yaxis=Axis("C")):
        _dose_data(plot, label="data")
    shared = figure.rule(3, unit="hr", label="Medium change", above=True)
    assert shared.above and shared.to_dict()["above"] is True
    assert "above=True" in repr(shared)
    plots = figure_chart(experiment, figure).spec()["plots"]
    rules = [e for p in plots for e in p["elements"] if e["kind"] == "rule"]
    assert [r["z"] for r in rules] == [RULE_ABOVE_Z, RULE_ABOVE_Z]
    # beneath the data by default, as before
    assert not Rule(1.0).above and Rule(1.0).to_dict()["above"] is False
    (rule,) = _plot(experiment, lambda p: p.rule(1))["elements"]
    assert rule["z"] == RULE_Z
    with pytest.raises(TypeError, match="`above` of the rule 'r'"):
        Rule(1.0, name="r", above=1)  # ty: ignore[invalid-argument-type]


def test_a_rule_over_the_lines_of_a_colour_bar(
    experiment: SimulationExperiment,
) -> None:
    def draw(plot: Plot) -> None:
        _doses(plot, task="task_many", label="C")
        plot.rule(3, label="change")

    chart = figure_chart(experiment, _figure(experiment, draw))
    spec = chart.spec()["plots"][0]
    *lines, rule = spec["elements"]
    assert len(lines) == 12 and rule["kind"] == "rule"
    # the lines share their entry and keep their colour bar
    assert len({e["legend"] for e in lines}) == 1
    assert spec["colorbar"]["label"] == "PODOSE [mg]"
    assert _legend(chart.svg()) == ["C", "change"]


def _below_zero(plot: Plot, **kwargs: Any) -> None:
    """A curve of one dose whose errors, twice its values, reach below 0."""
    c = Data("[C]", task="task_doses", sel={"dose": 1})
    plot.curve(
        x=Data("time", task="task_doses", sel={"dose": 1}),
        y=c,
        yerr=Data("err", function="2 * c", variables={"c": c}),
        marker="o",
        **kwargs,
    )


def _y_limits(experiment: SimulationExperiment, figure: Figure) -> tuple[float, float]:
    """The limits of the y axis of the one plot of a figure as the renderer draws it."""
    chart = figure_chart(experiment, figure)
    geometry = import_core().figure_geometry(chart.to_json())
    y = geometry["plots"][0]["y"]
    return y["low"], y["high"]


def test_a_linear_axis_of_a_quantity_which_is_not_negative_starts_at_0(
    experiment: SimulationExperiment,
) -> None:
    # every value is at 0 or above it, the error bars reach below 0: the
    # renderer starts the axis at 0, where it cuts the bars, and not at
    # -1.0 * max; the spec declares no lower end, the rule is the renderer's
    plot = _plot(experiment, _below_zero)
    assert "min" not in plot["y"]
    low, high = _y_limits(experiment, _figure(experiment, _below_zero))
    assert low == 0.0
    (element,) = plot["elements"]
    largest = max(y + 2 * y for y in element["y"])
    assert high == pytest.approx(largest * (1 + 0.05))

    # a curve which starts at 0 without errors starts the axis at 0 too, its
    # marker at 0 drawn whole on the lower edge (sbmlsim-core 0.67.1)
    def bare(p: Plot) -> None:
        p.curve(
            x=Data("time", task="task_doses", sel={"dose": 1}),
            y=Data("[C]", task="task_doses", sel={"dose": 1}),
            marker="o",
        )

    assert "min" not in _plot(experiment, bare)["y"]
    low, _ = _y_limits(experiment, _figure(experiment, bare))
    assert low == 0.0
    svg = figure_chart(experiment, _figure(experiment, bare)).svg()
    assert "-clip-panel" in svg


def test_an_axis_below_0_or_declared_keeps_its_lower_limit(
    experiment: SimulationExperiment,
) -> None:
    # a value below 0, here a rule, is no quantity which is not negative
    def with_rule(p: Plot) -> None:
        _below_zero(p)
        p.rule(-1.0, orientation="horizontal")

    assert "min" not in _plot(experiment, with_rule)["y"]
    low, _ = _y_limits(experiment, _figure(experiment, with_rule))
    assert low < -1.0
    # a declared lower end wins, and a log axis keeps the rule of its decades
    declared = _plot(experiment, _below_zero, yaxis=Axis("C", unit="mg/l", min=-5.0))
    assert declared["y"]["min"] == -5.0
    low, _ = _y_limits(
        experiment,
        _figure(experiment, _below_zero, yaxis=Axis("C", unit="mg/l", min=-5.0)),
    )
    assert low == -5.0
    log = _plot(experiment, _below_zero, yaxis=Axis("C", unit="mg/l", scale="log"))
    assert "min" not in log["y"]
    low, _ = _y_limits(
        experiment,
        _figure(experiment, _below_zero, yaxis=Axis("C", unit="mg/l", scale="log")),
    )
    assert low > 0.0


@pytest.mark.parametrize(("formula", "direction"), [("y - 1", 1), ("1 - y", -1)])
def test_percent_change_uses_exact_ratio_quantiles(
    experiment: SimulationExperiment, formula: str, direction: int
) -> None:
    """A fixed reference gives zero change with a nonzero prediction interval."""
    data = Data("[C]", task="task_draws")
    ratio = Data("ratio", function="1 + 0 * c / max(c)", variables={"c": data})
    qs = (0.1, 0.75)
    plot = _plot(
        experiment,
        lambda p: p.band(
            x=Data("time", task="task_draws"),
            y=ratio,
            across="draw",
            quantiles=qs,
            noise=ObservationNoise("log", s=0.3),
            readout=formula,
        ),
        yaxis=Axis("Change", unit="percent"),
    )
    prediction, confidence = plot["elements"]
    np.testing.assert_allclose(confidence["median"], 0)
    for bound, q in zip(("low", "high"), qs, strict=True):
        expected = direction * 100 * np.expm1(direction * 0.3 * norm.ppf(q))
        np.testing.assert_allclose(prediction[bound], expected, rtol=1e-10)
