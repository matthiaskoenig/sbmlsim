# Simulation experiments

A simulation experiment describes one study in code: the model, the measured data, the simulations, and the figures that compare them. You write it as a python class, and an `ExperimentRunner` runs it and writes the results, the figures and a report. Parameter fits use the same classes, so a study you described once can be plotted, reported and fitted (see [Parameter fitting](fitting.md)).

For a quick simulation you do not need an experiment, `Simulator.run` is enough (see [Simulations](simulation.md)). An experiment pays off when you compare a model with data, keep many studies in one project, or want figures and reports you can regenerate.

## A first experiment

Patel et al. (1984) gave 25 mg of hydrochlorothiazide (HCTZ) to healthy volunteers and measured the drug in plasma. The experiment below holds their data, simulates the same dose with the HCTZ model that ships with `sbmlsim` and draws both in one figure:

```python
from pathlib import Path
from typing import override

import pandas as pd

from sbmlsim import Q
from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.plot import Axis, Figure
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import Change, Formula, Observable, Simulation
from sbmlsim.task import Task

patel1984 = pd.DataFrame(
    {
        "time": [0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24, 36],
        "cp": [22.8, 71.6, 97.9, 107, 115, 92.6, 54.2, 39.3, 23.3, 9.0, 4.6],
        "cp_sd": [21.9, 32.4, 39.1, 36.0, 29.0, 21.1, 11.6, 9.5, 11.9, 6.3, 5.2],
    }
)


class Patel1984(SimulationExperiment):
    """A single oral dose of 25 mg HCTZ (Patel et al. 1984)."""

    @override
    def datasets(self) -> dict[str, DataSet]:
        units = {"time": "hr", "cp": "ng/ml", "cp_sd": "ng/ml"}
        return {"hctz25": DataSet.from_df(patel1984, udict=units)}

    @override
    def models(self) -> dict[str, Path]:
        return {"hctz": HCTZ_SBML}

    @override
    def simulations(self) -> dict[str, Simulation]:
        po25 = Simulation(
            time_unit="hr",
            end=36,
            changes=[Change(0, {"PODOSE_hctz": Q(25, "mg")})],
        )
        return {"po25": po25}

    @override
    def observables(self) -> dict[str, Observable]:
        return {"cp": Formula("cp", "[Cve_hctz] * Mr_hctz", unit="ng/ml")}

    @override
    def tasks(self) -> dict[str, Task]:
        return {"task_po25": Task(model="hctz", simulation="po25")}

    @override
    def figures(self) -> dict[str, Figure]:
        fig = Figure(experiment=self, sid="fig_cp")
        [plot] = fig.create_plots(
            xaxis=Axis("time", unit="hr"), yaxis=Axis("HCTZ plasma", unit="ng/ml")
        )
        plot.set_title("HCTZ 25 mg")
        plot.add_data(task="task_po25", xid="time", yid="cp", label="simulation")
        plot.add_data(
            dataset="hctz25",
            xid="time",
            yid="cp",
            yid_sd="cp_sd",
            label="Patel 1984",
            color="black",
            marker="o",
            linestyle="",
        )
        return {"fig_cp": fig}
```

Every method returns a dictionary, and the parts refer to each other by its keys: the task `task_po25` runs the simulation `po25` on the model `hctz`, and the figure reads the task and the dataset `hctz25`. The observable `cp` turns the molar concentration of the model into ng/ml, the unit of the data.

The `ExperimentRunner` loads the models, runs the experiment and writes its outputs into a folder per experiment:

```python
from sbmlsim.experiment import ExperimentRunner
from sbmlsim.simulator import Simulator

runner = ExperimentRunner(
    Patel1984, base_path=None, data_path=None, simulator=Simulator()
)
results = runner.run_experiments(output_path=Path("results"), keep_results=True)
for path in sorted(Path("results").rglob("*.*")):
    print(path)
```

```text title="Output"
results/Patel1984/Patel1984.json
results/Patel1984/Patel1984_fig_cp.json
results/Patel1984/Patel1984_fig_cp.svg
results/Patel1984/datasets/Patel1984_hctz25.tsv
```

The run wrote the figure as SVG with the spec of its chart as JSON beside it, the dataset as TSV and the definition of the experiment as JSON.

In a terminal or a notebook the run also shows its progress: a bar over all experiments and a row for each experiment that is running, with what it is doing (its simulations, drawing or writing its figures, ...) and how far it got. At the end it prints how long each experiment took in each phase:

```text
⏱ Timings in seconds ───────────────────────────────────────────────────────────────────────────────
experiment      models  initialize  simulations  data  figures  outputs  total
────────────────────────────────────────────────────────────────────────────────────────────────
✓ Beermann1976    0.22        0.05         0.04  0.02     0.55     0.01   0.89  ━━━━━━━━━━━━
✓ Patel1984       0.23        0.09         0.21  0.03     0.63     0.02   1.20  ━━━━━━━━━━━━━━━━
✓ Weir1998        0.22        0.03         0.05  0.01     0.26     0.01   0.57  ━━━━━━━━
────────────────────────────────────────────────────────────────────────────────────────────────
total             0.67        0.17         0.30  0.05     1.43     0.04   2.66  ━━━━━━━━━━━━━━━━
share              25%          6%          11%    2%      54%       1%   100%
3 experiments, initialized in 0.36 s and run in 2.42 s on 3 workers
```

The phases are loading the models, initializing the experiment (its definitions and their checks), the simulations, evaluating the data of the fit mappings, the figures (drawing them and writing their files) and the outputs (datasets, results and JSON). A column `other` appears when time went elsewhere, for example into code that a subclass runs in its own `run`. In the terminal the bar of each row shows the phases in the colours of the column headers, so you see at a glance where the time goes; here the figures take more than half of it. The same numbers are in `ExperimentResult.timings`.

The progress and the timings are shown only when the output goes to a terminal or a notebook, not when it is redirected into a file. `run_experiments(progress=True)` always shows them, `progress=False` prints nothing at all.

To look at a figure in a notebook, ask the experiment for its charts, which the renderer of sbmlsim-core draws and a notebook shows:

```python
experiment = results[0].experiment
chart = experiment.create_figures()["fig_cp"]
```

![Output figure](images/outputs/experiments-03.svg)

## The parts of an experiment

An experiment overrides the methods it needs. Define them in this order, since each part can only refer to the parts before it:

- `datasets()`: measured data as `DataSet` objects, data frames with units. See [Data](data.md).
- `models()`: a path, an SBML string or an `AbstractModel` with changes (see [Models](models.md)). A relative path is resolved against the `base_path` of the experiment. The changes of a model are applied before every simulation of it, unless the simulation sets the same value itself.
- `simulations()`: `Simulation` or `Scan` objects, see [Simulations](simulation.md) and [Parameter scans](scans.md).
- `observables()`: `Formula`, `PK` and `Custom` observables, see [Observables](observables.md).
- `tasks()`: a `Task` runs one simulation on one model. Results are stored by task.
- `data()`: `Data` objects you want to read after the run that no figure or fit mapping reads already. See [Data](data.md).
- `fit_mappings()`: pairs of data and simulation for a fit, see [Parameter fitting](fitting.md).
- `figures()`: `Figure` objects with plots and curves, see [Plots](plotting.md).

A few rules apply to the keys. Each key must be a valid SBML id (letters, digits and `_`, not starting with a digit; no `-`, `.` or spaces), and each key must be unique in the whole experiment, so a task cannot have the same key as a simulation. The runner checks the keys when it creates the experiment and names all invalid keys in one error. It also checks what the data of a task read: a variable that is neither `time`, an observable, a dimension of the scan nor a variable of the model raises before anything is simulated.

Mark each method with `typing.override`. A type checker then reports a method that overrides nothing, such as a misspelled `simulation()`.

To save time, a task only records the variables that the data, figures and fit mappings of the experiment read. `run_experiments(reduced_selections=False)` records every variable of the model as well.

## Results

With `keep_results=True` the results stay in memory after the run. `experiment.results` holds one `ScanResult` per task. The values are in the units of the model, so the time is in minutes here, and an observable has the unit it declares. `res.q[...]` gives a variable as a quantity, which `.to(...)` converts:

```python
res = experiment.results["task_po25"]
print(res)
print(res.units)
print(f"end: {res.q['time'].max().to('hr'):~}")
print(f"peak: {res.q['cp'].max():~.1f}")
```

```text title="Output"
ScanResult(_point: 879; cp)
{'time': 'min', 'cp': 'nanogram / milliliter'}
end: 36.0 h
peak: 134.6 ng / ml
```

By default the runner releases the results once it has written the outputs, so a run of many experiments only holds the results of the experiment it is running. `experiment.results` then raises an error. `save_results=True` writes the result of every task as a netCDF file, `<experiment>_<task>.nc`, which `ScanResult.from_netcdf` reads back.

To read data in the units you want, such as a variable over the points of a scan, use `Data.get_data`, see [Data](data.md#reading-the-data-of-a-run).

## Running many experiments

`ExperimentRunner` takes a list of experiment classes. They are independent, so the runner runs them in parallel worker processes: with the default `n_workers=None` it starts one worker per four experiments, at most one per CPU, and a run of a few experiments stays in the calling process. `n_workers=1` runs everything in the calling process, another number starts that many workers. The 28 experiments of the HCTZ project run in 12 s in parallel instead of 21 s.

A worker imports the experiment classes again, which has two consequences:

- A script that runs experiments in parallel needs its code under `if __name__ == "__main__":`.
- The classes must be importable from a module. Classes defined in a function or in the main script, as in a notebook, run in the calling process. The same holds for a run with `keep_results=True`, with shown figures or with a unit registry of its own.

An experiment runs its scans on the threads of the engine, which a worker has as well: it takes its share of the CPUs, the CPUs which the workers that still run an experiment in python leave, one each, over the ones which run threads (`parallel.worker_cores`, at most the workers of the simulator), so a long experiment at the end of a run takes the cores the others left at its next scan. A run gives the simulator every CPU (`Project.run_experiments` without `scan_workers`), not as many threads as it has processes, also a run of one process, whose experiments run in the calling process. Of the experiments of a scan of `parallel.POOL_THRESHOLD` points or more only the most expensive runs in the calling process, beside the pool, which counts among the workers and takes its share as well (`parallel.beside`), and the others in the pool; a run of nothing but such experiments is serial. The table of the timings says how many experiments ran in the calling process and why. If a worker crashes, its experiment runs again in the calling process.

`run_experiments` (and `Project.run_experiments`, which calls it) starts the pool before the runner initializes the experiments, so the workers start, import the modules of the experiments and each initialize an experiment of the run, which loads its models, while the calling process initializes them; their first experiment then starts warm. For the 28 experiments of the HCTZ model of pkdb_models over its draws the workers simulated from about 6 s of the run instead of 12 s.

The workers report what they are doing to the progress display, so its rows are the experiments that are running in the workers. The models and the initialization in the timings are then the ones of the workers, which load the models again; the line below the table gives the time the runner took to initialize the experiments before the run.

## Over the draws of the fitted parameters

A run can repeat the experiments over draws of the fitted parameters of the model. A parameter whose value comes from an adopted fit carries the distribution of its uncertainty in the SBML (the package distrib), which the factory of a [project](project.md) writes with `PROJECT.fit_records().parameter("k", unit=U.per_min)`. `Project.run_experiments(..., uncertainty=UncertaintySettings(draws=100, seed=1234, quantiles=(0.05, 0.95)))` draws these parameters of the default variant once, a Latin hypercube in the dimension `uncertainty` with the correlation of the parameters of every adopted fit, of its [Laplace posterior](uncertainty.md#the-posterior-of-a-fit) or else of its Fisher information (see [The uncertainty in the SBML](uncertainty.md#the-uncertainty-in-the-sbml)), and gives every experiment the draws as its setting `uncertainty`, an `UncertaintyRun` (`run_experiments(..., uncertainty=...)` and `ExperimentRunner(..., uncertainty=...)` take one directly). `SimulationExperiment.initialize` then runs every simulation as a scan over the draws, so an experiment needs no code of its own:

- a parameter which a simulation, or a dimension of its scan, sets itself is not drawn, nor is one which its model does not have; a simulation without a drawn parameter runs once and keeps its curves,
- a curve over the time, or over the values of a dimension of its scan, becomes the band of the quantiles with the median, in the name, the colour and the order of the curve; the areas of the bands are drawn beneath every line of the plot, at the opacity `FigureSettings.band_alpha` (0.2) in the colour of the curve, which the `BandStyle` of the curve changes (see [Bands](plotting.md#bands)),
- a curve whose observable has an error model which an adopted fit estimated (see [Estimated error models](fitting.md#estimated-error-models)) also draws the prediction band of its observations beneath its band: where a new observation of the curve falls, the quantiles of the mixture of the fitted noise over the draws (`sbmlsim.fit.error_model.ObservationNoise.prediction_band`, the exact roots of its distribution function). Its area is in the colour of the band at the opacity of the band, and the area of the band of the draws over it at the opacity of two such areas, so the band of the draws is the darker inner band, seen at three areas, and the prediction band the lighter outer one, labelled `<name>, observations (5-95 %)`; the legend swatch of the band of the draws shows its area as it is seen (`sbmlsim.plot.resolve.over_opacity`). An opacity of the band above about 0.3 lets the inner band saturate. A band over the points of a scan (`over=`) keeps its opacity and draws its prediction bands at half of it (`POINTS_PREDICTION_OPACITY`), so the bands of several doses stay apart. The noise of a curve is the one of the error group of the experiment and the observed quantity of the curve (the selection of its `y`, the `y` of a fit mapping as written, e.g. `[Cve_mid]`), else of the one group of that quantity in any experiment, e.g. of an experiment of the validation; a quantity of two groups gets none, with a warning once per process. The noise is the estimated part of the error model, without the known SD of the rows of the data, so data of large errors of their own may lie outside the band. An additive SD converts to the unit of the axis, one of other dimensions draws the band of the draws alone, with a warning once per process. `UncertaintySettings(prediction=False)` draws the bands of the draws alone. The noise parameters are their point estimates, their own uncertainty is not drawn,
- a curve over another variable (e.g. an effect over a concentration) has no common x across the draws: it draws the simulation with the fitted values (`<simulation>_fitted`) over a thin line of every draw,
- the curves of the data stay,
- a draw which the engine cannot simulate is `NaN` and does not end the experiment: the quantiles of a band ignore it, so the band is the one of the draws which ran, and the run logs how many draws of which task failed (`UncertaintySettings(on_error="raise")` ends the experiment at the first draw which fails instead; a task every draw of which fails is an error either way). The draws reach the tails of the distributions of the fitted parameters, where a model is not always integrable.

A curve can display a derived quantity and take its observation noise from the original observable. Supply the source as `y` and a formula in `y` as `readout`. For example, for a dimensionless ratio with a known reference of 1, use the following curve on an axis with `unit="percent"`.

```python
from sbmlsim.data import Data
from sbmlsim.plot import Curve

change_axis = Axis("Change from reference", unit="percent")
change_curve = Curve(
    x=Data("time", task="task"),
    y=Data("ratio", task="task"),
    readout="y - 1",
    name="Change from reference",
)
```

Use `change_axis` as the y axis and add the curve with `plot.add_curve(change_curve)`. The inner band summarizes the formula evaluated on the simulated draws. The reference stays fixed at 1. For shifts and scales such as `y - 1` or `-y`, the outer band transforms the exact prediction quantiles of the source. A decreasing readout reverses the tails. For more general formulas the plot samples one independent observation per draw and time point on the source scale, evaluates the formula, converts to the axis unit, and takes pointwise quantiles. Use enough draws to resolve the tails. A ragged simulation is interpolated onto the figure grid before sampling. Re-rendering a run with the same seed reproduces the band.

The bands of several doses with a shared baseline overlap there. A placebo with a black median over a light grey area, beneath the bands of the doses, is a style of its curve:

```py
from sbmlsim.plot import BandStyle

plot.add_data(
    task="task_placebo",
    xid="time",
    yid="[cl]",
    label="placebo",
    color="black",
    band=BandStyle(fill="0.75", alpha=0.4),
    order=-1,
)
```

A figure an experiment draws itself (a `Chart` of `charts`) reads the draws from `self.uncertainty` and the dimension from `self.across()`, e.g. for `sbmlsim.result.scan.point_band`. The draws of the default variant run on every variant, so every variant must have the same fitted values and distributions: `sbmlsim.experiment.draws.check_fit_parameters(project)` lists the differences. In the run layer the draws are the field `uncertainty` of the kind [`simulate`](run.md#simulate-scan-sensitivity-and-uncertainty).

## When something fails

One failing experiment does not stop the run. An error in a definition, such as a bad key or a missing dataset, is logged with its traceback when the runner is created, and that experiment is skipped. An error during the run ends only that experiment, and a failing figure is skipped while the others are written.

At the end of the run, the log lists the failures. Each `ExperimentResult` records them in `error`, `failed_figures` and `failed`, and the report shows them. A figure that failed leaves no old file from an earlier run in the output folder.

To stop on errors instead:

- `run_experiments(raise_on_failure=True)` raises one `ExperimentRunError` after all experiments ran.
- `ExperimentRunner(..., on_error="raise")` raises an error of a definition right away.

## Reports

`ExperimentReport` renders the results of a run into an HTML report with the figures, models, simulations, datasets and the code of every experiment. The function `run_experiments` of `sbmlsim.experiment.runner` runs a list of experiments and writes the report in one call:

```python
from sbmlsim.experiment.runner import run_experiments

if __name__ == "__main__":
    run_experiments([Patel1984], output_path=Path("report"))
```

```text title="Output"
📋 Report ──────────────────────────────────────────────────────────────────────
experiments         1
report              file://./report/index.html
```

The last line of the output is a link to `report/index.html`, which most terminals open with a click, and `show_report=True` opens it in the web browser. The report links the source file of an experiment defined in a module; an experiment of a notebook has no file to link. To build the report from results you already have, call `ExperimentReport(results).create_report(output_path)` from `sbmlsim.report.experiment_report`; `report_type=ExperimentReport.ReportType.MARKDOWN` writes markdown instead of HTML.

## The JSON file

Every run writes `<experiment>.json` with the models, simulations, tasks, data and figures of the experiment. `experiment.to_json()` returns the same text:

```python
import json

definition = json.loads(experiment.to_json())
print(list(definition))
print(definition["simulations"]["po25"]["changes"])
```

```text title="Output"
['experiment_id', 'engine', 'base_path', 'data_path', 'models', 'tasks', 'observables', 'simulations', 'data', 'figures']
[{'times': [0], 'values': {'PODOSE_hctz': {'value': 25, 'unit': 'milligram'}}}]
```

Paths, quantities, enums, arrays and objects with a `to_dict()` method are written as such. Any other value raises a `TypeError`; the runner then logs the error and writes no JSON file for that experiment. If you put your own objects into an experiment, give them a `to_dict()` method that returns the fields that describe their behaviour.

## Examples

The [examples](https://github.com/matthiaskoenig/sbmlsim/tree/develop/examples) folder has complete experiments:

- `examples/initial_assignment`: a model with changes and two simulations.
- `examples/curve_types`: every curve type of the plots.
- `examples/glucose`: datasets and a dose response scan.
- `examples/experiment_scans.py`: PK parameters of midazolam over three doses, a band over parameter draws and a fit.
- `examples/hctz_fitting`: pharmacokinetic experiments with data from two studies and the fitting problems built on them.
