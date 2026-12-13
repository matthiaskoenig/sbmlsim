# Plots

Every figure of `sbmlsim` is drawn by the renderer of sbmlsim-core. There are two ways to describe one. The chart builder, `Chart`, is the direct way: you hand it numbers or quantities and it draws them, which is what you use for a quick look at a result in a notebook or a script. The figure model, `Figure`, is the description of what a simulation experiment draws: its curves name `Data` of the tasks and datasets instead of holding numbers, so the figure is stored in the JSON file of the experiment and the runner draws it after the run. The figure model resolves into a `Chart`, so both end in the same picture.

## The chart builder

A `Chart` is a grid of plots, `chart.plot(row, column, x=..., y=...)` adds one, and the methods of a plot add elements: `curve` (lines, markers and error bars), `band`, `area`, `bar`, `box`, `violin`, `histogram`, `heatmap`, `text`, `rule`, `polygon` and `colorbar`. Each returns the id of its element. The data are sequences, numpy arrays, pint quantities or xarray arrays. An axis, `ChartAxis(label=..., unit=...)`, converts the quantities on it to its unit, takes the unit of the first quantity when it has none and takes the `name` of an xarray array as its label, and the renderer shows it as `<label> [<unit>]`. This chart plots the HCTZ simulation of a 25 mg tablet next to the data of Patel et al. (1984), a band of two simulations next to it, and saves it three ways:

```python
import numpy as np

from sbmlsim import Q
from sbmlsim.plot import Chart, ChartAxis
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import Change, Dimension, Formula, Scan, Simulation
from sbmlsim.simulator import Simulator

simulator = Simulator()
cp = Formula("cp", "[Cve_hctz] * Mr_hctz", unit="ng/ml")
dose = Simulation(
    time_unit="hr", end=36, changes=[Change(0, {"PODOSE_hctz": Q(25, "mg")})]
)
res = simulator.run(HCTZ_SBML, dose, [cp])
data_time = Q([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24, 36], "hr")
data = Q([22.8, 71.6, 97.9, 107, 115, 92.6, 54.2, 39.3, 23.3, 9.0, 4.6], "ng/ml")
sd = Q([21.9, 32.4, 39.1, 36.0, 29.0, 21.1, 11.6, 9.5, 11.9, 6.3, 5.2], "ng/ml")

chart = Chart(width=720, height=300, columns=2, title="HCTZ 25 mg")
plasma = chart.plot(
    0,
    0,
    title="simulation and data",
    x=ChartAxis(label="time", unit="hr"),
    y=ChartAxis(label="HCTZ plasma", unit="ng/ml"),
)
plasma.curve(res.q["time"], res.q["cp"], label="simulation")
plasma.curve(
    data_time,
    data,
    yerr=sd,
    error_cap=3,
    line="none",
    marker="circle",
    color="black",
    label="Patel 1984",
)

doses = Dimension("dose", values={"PODOSE_hctz": Q([12.5, 50], "mg")})
grid = Q(np.linspace(0, 36, 73), "hr")
scan = simulator.run(HCTZ_SBML, Scan(dose, [doses]), [cp], time=grid)
band = chart.plot(
    0,
    1,
    title="12.5 mg to 50 mg",
    x=ChartAxis(label="time", unit="hr"),
    y=ChartAxis(label="HCTZ plasma", unit="ng/ml"),
)
band.band(scan.q["time"], scan.q["cp"][0], scan.q["cp"][1], label="range of the doses")

chart.save("hctz.svg")
chart.save("hctz.png", dpi=200)
chart.save("hctz.json")
```

![Output figure](images/outputs/plotting-01.svg)

The chart builder is the module `sbmlsim_core.chart` of sbmlsim-core, which `sbmlsim.plot` re-exports (`sbmlsim.plot.chart`, `sbmlsim.plot.colors`), so packages below sbmlsim, such as pkpdutils, draw the same charts without it. Its reference is the page [Charts](https://matthiaskoenig.github.io/sbmlsim-core/chart/) of sbmlsim-core: every element and its options with examples (colour bars and colour maps, heat maps over edges, contours, arrows, insets, stacked bars, markers and legends), how quantities and data arrays are read and their units shown, the colour names of matplotlib and the thinning of the lines of a chart to the points which can be seen. A quantity of the registry of sbmlsim is converted by that registry, so the units sbmlsim and a model define are known on every axis.

`error_cap=3` gives the error bars the caps every error bar of sbmlsim has, 3 points to each side of a bar, as the figures of an experiment and the fit report draw them (`ERROR_CAPSIZE` of `sbmlsim.plot.plotting`); the chart builder draws none by default. A chart shows itself in a notebook, where its SVG is the last expression of a cell. The SVG is the default format of the package, the PNG takes a `dpi` (the resolution is stored in the PNG), and the JSON is the spec of the contract `figure/1`, `chart.spec()` as compact JSON, which the renderer of sbmlsim-core, in Python or in the browser, draws again. In the file, a column of a curve, a band or an area of at least 64 values is the base64 of its doubles, `{"f64": "..."}`, which is exact to the bit and about 11 bytes per value; `sbmlsim_core.chart.plain_spec(json.loads(text))` turns the spec of a file back into `chart.spec()`, and `sbmlsim_core.chart.column_values` reads one column of either form as an array. A value which is not finite is a gap in a curve: `null` in a column of numbers, NaN in an encoded column.

## An experiment to plot

The examples on this page plot an experiment on the HCTZ model: a 25 mg tablet next to the data of Patel et al. (1984), a scan over four doses, 50 virtual patients whose dissolution and excretion rates vary by 30 % (a Latin hypercube, see [Sampling](sampling.md)), and the plasma chloride `[cl]` after placebo, 25 and 100 mg in 50 patients whose chloride and response to HCTZ vary. The experiment computes the plasma concentration `cp` and its PK parameters:

```python
from pathlib import Path
from typing import override

import pandas as pd

from sbmlsim import Q
from sbmlsim.data import Data, DataSet
from sbmlsim.experiment import ExperimentRunner, SimulationExperiment
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import (
    PK,
    Change,
    Dimension,
    Formula,
    Observable,
    Scan,
    Simulation,
    sampling,
)
from sbmlsim.simulator import Simulator
from sbmlsim.task import Task

patel1984 = pd.DataFrame(
    {
        "time": [0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24, 36],
        "cp": [22.8, 71.6, 97.9, 107, 115, 92.6, 54.2, 39.3, 23.3, 9.0, 4.6],
        "cp_sd": [21.9, 32.4, 39.1, 36.0, 29.0, 21.1, 11.6, 9.5, 11.9, 6.3, 5.2],
    }
)


def oral_dose() -> Simulation:
    return Simulation(
        time_unit="hr",
        end=36,
        changes=[Change(0, {"PODOSE_hctz": Q(25, "mg")})],
    )


class Hctz(SimulationExperiment):
    @override
    def datasets(self) -> dict[str, DataSet]:
        units = {"time": "hr", "cp": "ng/ml"}
        return {"patel1984": DataSet.from_df(patel1984, udict=units)}

    @override
    def models(self) -> dict[str, Path]:
        return {"hctz": HCTZ_SBML}

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        doses = Dimension("dose", values={"PODOSE_hctz": Q([12.5, 25, 50, 100], "mg")})
        patients = sampling.lhs(
            {
                "Ka_dis_hctz": sampling.LogNormal(cv=0.3),
                "KI__HCTZEX_k": sampling.LogNormal(cv=0.3),
            },
            50,
            seed=1,
            model=self._models["hctz"],
            id="patient",
        )
        arms = Dimension("arm", values={"PODOSE_hctz": Q([0, 25, 100], "mg")})
        responders = sampling.lhs(
            {
                "cl_ref": sampling.LogNormal(cv=0.03),
                "E50_hctz_nacl": sampling.LogNormal(cv=0.4),
                "Emax_hctz_cl": sampling.LogNormal(cv=0.3),
            },
            50,
            seed=1,
            model=self._models["hctz"],
            id="patient",
        )
        return {
            "po25": oral_dose(),
            "doses": Scan(oral_dose(), [doses]),
            "patients": Scan(oral_dose(), [patients]),
            "chloride": Scan(oral_dose(), [arms, responders]),
        }

    @override
    def observables(self) -> dict[str, Observable]:
        return {
            "cp": Formula("cp", "[Cve_hctz] * Mr_hctz", unit="ng/ml"),
            "pk": PK("pk", "cp", dose="PODOSE_hctz", route="oral"),
        }

    @override
    def tasks(self) -> dict[str, Task]:
        return {
            "task_po25": Task(model="hctz", simulation="po25"),
            "task_doses": Task(model="hctz", simulation="doses"),
            "task_patients": Task(model="hctz", simulation="patients"),
            "task_chloride": Task(model="hctz", simulation="chloride"),
        }

    @override
    def data(self) -> dict[str, Data]:
        data = [
            Data("cp", task="task_po25"),
            Data("Aurine_hctz", task="task_po25"),
            Data("cp", task="task_doses"),
            Data("pk.cmax", task="task_doses"),
            Data("cp", task="task_patients"),
            Data("[cl]", task="task_chloride"),
        ]
        return {d.sid: d for d in data}


runner = ExperimentRunner(Hctz, base_path=None, data_path=None, simulator=Simulator())
[result] = runner.run_experiments(Path("results"), keep_results=True)
experiment = result.experiment
for task, res in experiment.results.items():
    print(task, res)
```

```text title="Output"
task_po25 ScanResult(_point: 873; cp, Aurine_hctz)
task_doses ScanResult(dose: 4, _point: 1009; cp, pk.cmax)
task_patients ScanResult(patient: 50, _point: 911; cp)
task_chloride ScanResult(arm: 3, patient: 50, _point: 1025; [cl])
```

In a real project the figures are returned by the `figures()` method of the experiment, with `Figure(experiment=self, ...)`, and the runner writes them into the output folder (see [Simulation experiments](experiments.md)). While you design a figure it is quicker to draw it on an experiment that already ran: `figure_chart(experiment, figure)` from `sbmlsim.plot.resolve` returns a `Chart` of the renderer of sbmlsim-core, which a notebook shows. A figure drawn this way can only read data the run recorded, which is why the experiment lists the variables in `data()`.

## Figures, plots and axes

A `Figure` has `num_rows` x `num_cols` panels. `create_plots` makes one `Plot` per panel, each with a copy of the axes you pass. `add_data` adds a curve of a task or a dataset:

```python
from sbmlsim.plot import Axis, Figure
from sbmlsim.plot.resolve import figure_chart

fig = Figure(experiment=experiment, sid="fig_po25", num_cols=2)
plasma, urine = fig.create_plots(xaxis=Axis("time", unit="hr"))

plasma.set_title("plasma")
plasma.set_yaxis("HCTZ", unit="ng/ml")
plasma.add_data(task="task_po25", xid="time", yid="cp", label="simulation")
plasma.add_data(
    dataset="patel1984",
    xid="time",
    yid="cp",
    yid_sd="cp_sd",
    label="Patel 1984",
    color="black",
    marker="o",
    linestyle="",
)

urine.set_title("urine")
urine.set_yaxis("HCTZ", unit="µmol")
urine.add_data(task="task_po25", xid="time", yid="Aurine_hctz", label="simulation")

fig_po25 = figure_chart(experiment, fig)
```

![Output figure](images/outputs/plotting-03.svg)


`Figure.add_subplot(plot, row, col, row_span=2)` places a plot that spans several panels instead.

An `Axis` has a label and a unit, which make up the axis label, e.g. `HCTZ [ng/ml]`. The data on an axis are converted to its unit: the time of the model is in minutes and the amount in the urine in mmol, but the axes show hours and µmol. An axis also takes `scale` (`"linear"` or `"log"`), `min`, `max`, `grid=True` and `reverse=True`. `name=` sets the whole label yourself; it converts nothing, so an axis with a unit in its name and without `unit=` shows the data in the units they come in. `plot.set_yaxis_right(...)` adds a second y axis on the right, and a curve with `yaxis_position=YAxisPosition.RIGHT` (from `sbmlsim.plot.plotting`) is drawn against it.

A figure has a legend, a short text of what it shows, which the reports and the pages of a release show below the figure. `Figure(..., caption="...")` gives it; without one it is described from the content of the figure (`Figure.caption_text()`, `sbmlsim.plot.caption.describe_figure`): the quantities of the y axes over the quantities of the x axes, the panels with their titles, and what the curves are, the simulations of the model (one per point of a scan), the bands of the simulations over the draws and the measured data with their error bars, e.g. "HCTZ [ng/ml] and HCTZ [µmol] over time [h] in 2 panels (plasma; urine). Lines are the simulations of the model and markers the measured data with their error bars." The serialized experiment holds the legend of every figure (`caption`).

## Curves

`add_data` is a shortcut for `Plot.curve`, which takes `Data` objects (see [Data](data.md)): `add_data(task="task_po25", xid="time", yid="cp")` is the same as `curve(x=Data("time", task="task_po25"), y=Data("cp", task="task_po25"))`. With `Data` you can also plot a function of data or select points with `sel`.

Both take the styling keywords of matplotlib, such as `color`, `linestyle`, `linewidth`, `marker`, `markersize` and `alpha`. For a dataset, `yid_sd` or `yid_se` (and `xid_sd`, `xid_se`) add error bars, and the label gets ` ± SD` or ` ± SE`. `count` adds the number of subjects to the label, as a number or as the name of a column of the dataset.

A curve draws lines and markers by default. `type=CurveType.BAR` (from `sbmlsim.plot.plotting`) draws bars, and there are `BARSTACKED`, `HORIZONTALBAR` and `HORIZONTALBARSTACKED` as well. `ShadedArea` fills the area between two curves. `examples/curve_types` shows all of them.

## One curve per point of a scan

The data of a scan has one dimension per scan dimension. Name the dimension in `over=` to draw one line per point:

```python
fig = Figure(experiment=experiment, sid="fig_doses", num_cols=2)
timecourse, peak = fig.create_plots()

timecourse.set_xaxis("time", unit="hr")
timecourse.set_yaxis("HCTZ plasma", unit="ng/ml")
timecourse.curve(
    Data("time", task="task_doses"), Data("cp", task="task_doses"), over="dose"
)

peak.set_xaxis("dose", unit="mg")
peak.set_yaxis("cmax", unit="ng/ml")
peak.curve(
    Data("dose.PODOSE_hctz", task="task_doses"),
    Data("pk.cmax", task="task_doses"),
    label="simulation",
    color="black",
    marker="o",
)

fig_doses = figure_chart(experiment, fig)
```

![Output figure](images/outputs/plotting-04.svg)


The lines get the colours of the viridis colour map at the value the dimension sets, and the legend says what that value is. With `color=` they get shades of that colour instead. The colour scale is logarithmic when all values are positive and the largest is more than 100 times the smallest. From eleven points on, a colour bar replaces the legend entries: it spans the values of the points, from the smallest to the largest, in the part of the colour map the lines take, so the colour of the bar at a value is the colour of its line, and the lines share one legend entry drawn in their middle colour. A dimension which does not set one target gets a bar of one band per point, labelled by the labels of the points. The shades of a colour of its own are no colour map of the renderer, so such lines get no colour bar. A plot of several curves with colour bars shows all of them, the same bar once.

The right panel plots a value per simulation, `pk.cmax`, over the values of the dimension, `dose.PODOSE_hctz`. The x data is the coordinate `<dimension>.<target>` that every array of the task has.

More about `over`:

- Every other dimension of the scan must be selected with `Data(..., sel={...})`, otherwise the experiment raises an error when it is initialized. The order of the labels in `sel` is the order of the lines.
- `over=("dose", "condition")` adds a second dimension, which sets the line style (solid, dashed, dotted and dash-dot, so at most four points).
- A dimension that sets several targets, or that runs different simulations or models, is coloured by position and labelled `<dimension> = <label>`.
- Bar curves cannot use `over`.

## Bands

A band summarizes many simulations, e.g. the draws of a Latin hypercube. `plot.band` reduces the dimension `across` to two quantiles and draws the area between them, with the median as a line:

```python
bands = Figure(experiment=experiment, sid="fig_patients", num_cols=2)
linear, log = bands.create_plots(
    xaxis=Axis("time", unit="hr"), yaxis=Axis("HCTZ plasma", unit="ng/ml")
)
log.yaxis.scale = "log"
log.yaxis.min = 1
for plot in [linear, log]:
    plot.band(
        Data("time", task="task_patients"),
        Data("cp", task="task_patients"),
        across="patient",
        name="50 patients",
    )
    plot.add_data(
        dataset="patel1984",
        xid="time",
        yid="cp",
        yid_sd="cp_sd",
        label="Patel 1984",
        color="black",
        marker="o",
        linestyle="",
    )

fig_patients = figure_chart(experiment, bands)
```

![Output figure](images/outputs/plotting-05.svg)


The default quantiles are 5 % and 95 %; `quantiles=(0.25, 0.75)` changes them and `median=False` leaves out the median. `over=` draws one band per point of one other dimension. A band takes `color=`, the colour of its median and its area; without a colour it takes the next colour of the colour cycle.

The areas of a plot, of its bands and its shaded areas, are drawn beneath every line of it, the medians of the bands and the curves, so an area never covers a median or the data. The areas are drawn in the order of their bands and shaded areas, the one added first beneath the others; `order=` changes that order. Where the bands of several doses overlap, e.g. at a shared baseline, their areas add up: their opacity is `FigureSettings.band_alpha`, 0.2, low enough that the bands of four or five doses stay apart. The prediction bands of a fitted error model (see [Simulation experiments](experiments.md)) keep that: over the doses the prediction band of a dose is at half the opacity of its band, and only a band of one point is drawn darker over its prediction band. `alpha=` sets the opacity of one band and `fill=` the colour of its area, so a placebo can have a black median over a light grey area, drawn beneath the bands of the doses:

```python
arms = Figure(experiment=experiment, sid="fig_chloride")
plot = arms.create_plots(
    xaxis=Axis("time", unit="hr"), yaxis=Axis("chloride", unit="mM")
)[0]
for k, (name, color) in enumerate(
    [("placebo", "black"), ("25 mg", "tab:blue"), ("100 mg", "tab:red")]
):
    placebo = {"fill": "0.75", "alpha": 0.4} if k == 0 else {}
    plot.band(
        Data("time", task="task_chloride", sel={"arm": k}),
        Data("[cl]", task="task_chloride", sel={"arm": k}),
        across="patient",
        name=name,
        color=color,
        **placebo,
    )

fig_chloride = figure_chart(experiment, arms)
```

![Output figure](images/outputs/plotting-06.svg)

The bands an [uncertainty run](experiments.md#over-the-draws-of-the-fitted-parameters) makes of the curves of an experiment take the opacity and the fill of the `BandStyle` of their curve, `plot.add_data(..., band=BandStyle(fill="0.75", alpha=0.4))`, and the order of the curve.

The quantiles are computed when the figure is drawn, so you need no summary of the result. Every simulation here has its own time points, the steps of the integrator, so the draws are first interpolated onto 500 time points, dense where the simulations stepped densely.

## Log axes

By default a simulation returns the steps of the integrator, which start with tiny steps. A concentration that starts at zero is tiny there too, and the automatic limits of a log axis would span dozens of decades. A log axis therefore shows at most six decades below its largest value. Its ticks are at round values with plain labels: at the decades (`1`, `10`, `100`) when three decades or more are inside its limits, else at 1, 2 and 5 of every decade, and a label carries its power of ten only from 1e5 on or below 1e-3. Limits you set with `min` and `max` are kept, as `log.yaxis.min = 1` in the band figure above. A `Chart` of your own does the same, `max_decades` of its `ChartAxis` sets the decades.

## Styles

Instead of matplotlib keywords, a curve can take a `Style`, which bundles a `Line`, a `Marker` and a `Fill`. A style is an object, so several curves can share it:

```python
from sbmlsim.plot.plotting import ColorType, Line, LineType, Marker, MarkerType, Style

dashed = Style(line=Line(color=ColorType("tab:green"), type=LineType.DASH, thickness=2))
squares = Style(
    line=Line(color=ColorType("black"), type=LineType.NONE, thickness=1),
    marker=Marker(
        type=MarkerType.SQUARE,
        size=8,
        fill=ColorType("white"),
        line_color=ColorType("black"),
    ),
)

fig = Figure(experiment=experiment, sid="fig_style")
[plot] = fig.create_plots(
    xaxis=Axis("time", unit="hr"), yaxis=Axis("HCTZ plasma", unit="ng/ml")
)
plot.curve(
    Data("time", task="task_po25"),
    Data("cp", task="task_po25"),
    name="simulation",
    style=dashed,
)
plot.curve(
    Data("time", dataset="patel1984"),
    Data("cp", dataset="patel1984"),
    yerr=Data("cp_sd", dataset="patel1984"),
    name="Patel 1984",
    style=squares,
)
fig_style = figure_chart(experiment, fig)
```

![Output figure](images/outputs/plotting-07.svg)


Colours are `ColorType` objects, made from matplotlib colour names or hex strings.

## Rules, legend entries and error bars

A `Rule` is a line across a plot at a value of an axis, e.g. the time of a change: `plot.rule(3, unit="hr", label="change")` draws a vertical line at 3 h, a value which is converted to the unit of the x axis, and `orientation="horizontal"` a line at a value of a y axis, e.g. a threshold. `figure.rule(...)` draws it in every plot of a figure. A rule with a label has a legend entry of its own. Without a colour it is drawn in the colour of the text, which a page in a dark scheme draws light, and it takes no colour of the colour cycle, so the curves keep theirs. It is drawn beneath the lines and markers and over the bands, and with `above=True` over every line and marker of its plot (`plot.rule(3, unit="hr", above=True)`), e.g. the dotted line of a change which stays visible where the data covers it. A rule is part of the extent of its axis, as `axvline` of matplotlib, so a plot whose data ends before it is stretched to it. A rule with a unit needs an axis with a unit, and a rule on a logarithmic axis a positive value; a rule its axis cannot place is refused with an error.

A `LegendEntry` is an entry of a legend which draws no data, the key of the look of data whose curves carry no labels of their own: `plot.legend_entry("Data, mean ± SD", yerr=True)` is the swatch of a curve of data with its error bar. Without a style it is a square marker with a black edge and no line, as the data of `add_data`, and without a colour it is a neutral grey, which takes no colour of the colour cycle, so the curves keep their colours and their entries, also in the legend of a row whose other plots have no such entry. The rules of a plot, then the rules of its figure and then its legend entries come after its curves, so the legend lists the data first.

Error bars have caps of 3 points to each side of a bar, the caps of the figures of matplotlib: `FigureSettings.errorbar_capsize` sets them for a figure, an experiment or a run, and `capsize=` of a curve (or of `add_data` and of a legend entry) for one curve, 0 for none.

The figure has the key of the data in its left plot only and one legend of its row, `legend_scope="row"`, which lists the simulation and the rule once:

```python
fig = Figure(experiment=experiment, sid="fig_keyed", num_cols=2)
plasma, log = fig.create_plots(
    xaxis=Axis("time", unit="hr"), yaxis=Axis("HCTZ plasma", unit="ng/ml")
)
log.yaxis.scale = "log"
log.yaxis.min = 1
for plot in [plasma, log]:
    plot.add_data(task="task_po25", xid="time", yid="cp", label="simulation")
    plot.add_data(
        dataset="patel1984",
        xid="time",
        yid="cp",
        yid_sd="cp_sd",
        label=None,
        color="black",
        marker="o",
        linestyle="",
    )
fig.rule(3, unit="hr", label="tmax of the data", linestyle=":")
plasma.legend_entry("Patel 1984, mean ± SD", yerr=True, color="black", marker="o")

fig_keyed = figure_chart(experiment, fig, settings={"legend_scope": "row"})
```

![Output figure](images/outputs/plotting-08.svg)

## Figure settings

Sizes, fonts and legends are set with `FigureSettings`: `fig_dpi`, `panel_width`, `panel_height`, the font sizes and weights of titles, labels, ticks and legends, `legend_position`, `legend_scope` and the caps of the error bars, `errorbar_capsize`, among others. `legend_loc` places a legend inside its plot at a location of matplotlib: `best` (the default) at the first location of matplotlib's order of the least data where it covers no data, or a fixed one such as `upper left`; a legend at `best` goes outside, right of its plot, when every location covers data. `fig_facecolor` (other than white) is not supported: the renderer has no background colour, the theme comes from CSS, so a figure which sets it logs one warning. The renderer has one title size: `axes_titlesize` is used for a figure with plot titles and no figure title, `fig_titlesize` otherwise, and a figure with both takes `fig_titlesize` for the plot titles as well, which is logged. The renderer has two weights, `normal` and `bold`: a weight of 600 or more, or `semibold`, `bold`, `heavy` and `black`, is bold, and the title of the figure and the titles of its plots share one weight, bold when either is. `xtick_labelsize` and `ytick_labelsize` are the sizes of the tick labels of the x and the y axes, and an axis with `ticks_visible=False` hides its tick labels and keeps the tick marks. The settings come in four levels, and the more specific level wins:

1. the defaults of `FigureSettings`,
2. the run: `run_experiments(..., figure_settings={"fig_dpi": 300})`,
3. the experiment: the class attribute `figure_settings`, which subclasses inherit,
4. the figure: `Figure(..., settings={...})`.

```python
from types import MappingProxyType

from sbmlsim.plot import FigureSettings


class ModelExperiment(SimulationExperiment):
    """The base of all experiments of a model."""

    figure_settings = MappingProxyType({"legend_fontsize": 10, "axes_labelsize": 16})


fig = Figure(experiment=None, sid="fig1", num_cols=2, settings={"axes_labelsize": 14})
settings = FigureSettings.resolve(
    run={"fig_dpi": 300, "legend_fontsize": 12},
    experiment=ModelExperiment.figure_settings,
    figure=fig.settings,
)
print(settings.fig_dpi, settings.legend_fontsize, settings.axes_labelsize)
print(fig.size(settings))
```

```text title="Output"
300 10 14
(14.0, 5.0)
```

The experiment overrides the legend font size of the run, and the figure overrides the label size of the experiment. A figure without an explicit `width` and `height` is `num_cols * panel_width` by `num_rows * panel_height` inches. To extend the settings of a base experiment, write `MappingProxyType({**Base.figure_settings, "fig_dpi": 300})`. An unknown setting raises a `ValueError` that lists the valid ones.

`fig_dpi` is the resolution of a PNG. An SVG, and so an interactive figure of a report, has 72 pixels per inch, whatever `fig_dpi` is.

Older code set the settings on the class, `Figure.fig_dpi = 300`, which changed every later figure of the process. That now raises an `AttributeError` that tells you where the setting goes.

### Legends

By default each plot has its legend inside, at the first location in matplotlib's order of the least data where it covers no data, no point, line, error bar or interior of a band (`legend_loc="best"`); where every location covers data it goes right of the plot. `legend_loc` of the figure settings, of `Chart` or of `Chart.plot` (for one plot) puts it at a fixed location of matplotlib instead, e.g. `"upper left"` or `"lower center"`. `legend_position="outside"` puts it right of the plot, and the figure grows by the width of the legend, so the panels keep their size. When the plots of a row show the same entries, as the two panels of the band figure above, `legend_scope="row"` draws one legend per row with every entry once, inside a plot of the row where it covers no data and else right of the row:

```python
fig_row = figure_chart(experiment, bands, settings={"legend_scope": "row"})
```

![Output figure](images/outputs/plotting-10.svg)


The `legend` flag of a plot decides whether its entries go into the legend of the row.

## Formats

The renderer of sbmlsim-core draws every figure. The figure formats of a run are `svg` (the default) and `png`, e.g. `run_experiments(output_path, figure_formats=["svg", "png"])`, and the spec of the chart, `json`, is written beside every figure, its long columns encoded (see [The chart builder](#the-chart-builder)). A PNG has the resolution `fig_dpi` of the settings of its figure, which `FigureOutputs.savefig_dpi` of a project replaces; an SVG has no resolution. The format `html` of the interactive pages of plotly is gone and raises a `ValueError`. A `Chart` you build yourself is saved by the suffix of its path: `chart.save("figure.svg")`, `.png` (with `dpi=`) or `.json`.

## Interactivity

The spec is the whole figure. The HTML reports of the experiments and of a fit show every figure as its SVG file, with the script of its spec beside it (`<fig>.spec.js`, compact, its lines with the six significant digits of the smaller of a value and the span of its axis, `sbmlsim.report.figures.page_spec`, so the figure drawn from it is the one of the file within a hundredth of a pixel, with the same axes and the same read-out), and the script `figures.js`, written once beside the pages of a report (`sbmlsim.report.figures.write_figure_script`, the script `figure_script` of sbmlsim-core), loads the spec of a figure when it comes near the viewport, draws the figure again from it in the browser and makes it interactive: a click on a legend entry hides or shows its group, a click on a curve selects it and dims the others (a click on it again or Escape clears it), and the point under the pointer is read out with the units of the axes. A double click enlarges an interactive figure. The script loads nothing but the specs beside the pages, so a report works from `file://` and a page of many figures, e.g. the index of a report, carries the numbers of none of them; a page without the script shows the SVG files. Every figure of every page of a report is interactive this way, the index of the experiments and the figures of the report document of a fit included.

## Colours

The chart builder and the figure model take the colour names of matplotlib: a CSS name (`dimgrey`), a base colour of one letter (`k`), a tableau name (`tab:red`), an xkcd name (`xkcd:sky blue`), a colour of the default cycle (`C0` to `C9`), hex (`#rgb`, `#rrggbb`, with an alpha `#rrggbbaa`), a grey level as a text (`"0.4"`) and a tuple of floats. The spec holds `#rrggbb`: `sbmlsim.plot.colors.normalize_color` converts a name, and an alpha of the colour is multiplied into the opacity of the element or of its fill. `marker_fill="none"` draws a hollow marker, its edge alone.

```python
from sbmlsim.plot.colors import color_alpha, normalize_color

print(normalize_color("tab:green"), normalize_color("C3"), normalize_color("0.4"))
print(color_alpha("#ff000080"))
```

```text title="Output"
#2ca02c #d62728 #666666
('#ff0000', 0.5019607843137255)
```

## Your own figures

For a figure the description cannot express, override `charts()` and return a `Chart` (`sbmlsim.plot.Chart`) by key. It is drawn by the renderer like the other figures, in every format of the run with its spec, stored with the run and shown by the reports. Any other object, e.g. a matplotlib figure, is refused: the figure fails under its key with a `TypeError` which names `Chart`, and the other figures are written. Read the results with `self.results` and the settings with `FigureSettings.resolve(experiment=self.figure_settings)`; the settings of the run do not reach these figures. A variable of a result as a quantity, `res.q["cp"]`, is a pint quantity, which a `Chart` plots in its unit.

## Changed from matplotlib

Before the renderer every figure was drawn with matplotlib, and `label_axes(ax, "time", "HCTZ plasma")` of `sbmlsim.plot` wrote the units into the labels of its axes. The plot functions of the package, `plot_bands`, `plot_distribution`, `plot_heatmap`, `plot_indices`, `plot_morris`, `plot_profile`, `plot_profiles`, `plot_diff` and the figures of the fit report, now return a `Chart` and take no `ax=`: to put two of them side by side, build a `Chart` with a grid and add their elements, or save them apart. The units come from the quantities, and the axis label is `<name> [<unit>]` on its own. The figure keywords of matplotlib of the figure model (`linestyle`, `markersize`, `alpha`, ...) are still read, `fig_dpi` still sets the resolution of a PNG, and `charts()` takes charts only (since 0.51.0; a matplotlib figure was saved with a warning before). matplotlib is no longer imported by sbmlsim, and neither matplotlib nor seaborn is a dependency of sbmlsim: draw a figure of your own as a `Chart`. `sbmlsim.plot.serialization_matplotlib` and `sbmlsim.plot.axes` are gone without a replacement.

## Reports

The figures of a run end up in the HTML report of the experiments, see [Simulation experiments](experiments.md#reports).
