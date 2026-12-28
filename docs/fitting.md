# Parameter fitting

A fit changes parameters of a model until its simulations match measured data. You tell `sbmlsim` which data belongs to which simulation (fit mappings), which parameters it may change and within which bounds (fit parameters), and how to compare simulation and data (settings). It runs local or global optimizers of SciPy from many start points, and a report shows how well the fitted model describes the data.

This page continues the fit at the end of the [Tutorial](tutorial.md#fit-the-model-to-data). The examples use `examples/hctz_fitting`, the HCTZ model with the clinical studies of Patel et al. (1984) and Beermann et al. (1976). It is part of the repository, not of the installed package, so run the code from the root of a clone of [sbmlsim](https://github.com/matthiaskoenig/sbmlsim).

## A first fit

### Define the problem

The study of Patel et al. (1984) gave single oral doses of HCTZ to healthy volunteers and measured HCTZ in the plasma and the amount excreted into the urine. The simulation experiment `Patel1984` describes the study, and its fit mappings pair each measured curve with the simulated variable, e.g. `fm_25_tab` is the plasma concentration after a 25 mg tablet.

An `OptimizationProblem` collects the data and the parameters of a fit. Here the data of the 25 mg tablet is fitted (training data), and the 50 mg tablet is kept back to check the fit on data it was not fitted to (validation data). The fit estimates the dissolution rate of the tablet and the excretion rate of the kidneys:

```python
from examples.hctz_fitting import DATA_PATH, HCTZ_PATH
from examples.hctz_fitting.experiments.studies import Patel1984
from sbmlsim.fit import FitMappingCollection, FitParameter, MappingKind
from sbmlsim.fit.optimization import OptimizationProblem

problem = OptimizationProblem(
    opid="hctz_patel",
    mapping_collections=[
        FitMappingCollection(Patel1984, mappings=["fm_25_tab", "fm_25_tab_urine"]),
        FitMappingCollection(
            Patel1984,
            mappings=["fm_50_tab", "fm_50_tab_urine"],
            kind=MappingKind.VALIDATION,
        ),
    ],
    fit_parameters=[
        FitParameter(pid="Ka_dis_hctz", lower_bound=0.01, upper_bound=10, unit="1/hr"),
        FitParameter(pid="KI__HCTZEX_k", lower_bound=1e-5, upper_bound=1, unit="1/ml"),
    ],
    base_path=HCTZ_PATH,
    data_path=DATA_PATH,
)
```

`base_path` is the directory the models of the experiments are relative to, `data_path` the directory of their datasets.

### Run the optimization

`FitSettings` say how simulation and data are compared. The settings below divide every residual by the mean of its curve, so the plasma concentration and the amount in urine count the same although their values differ by orders of magnitude. Every curve gets the same weight whatever its number of points, and a point measured with a small standard deviation counts more than an uncertain one. `run_optimization` draws `size` random start points within the bounds, runs the local least squares optimizer from each and collects the results:

```python
from sbmlsim.fit import FitSettings
from sbmlsim.fit.options import ResidualType, WeightingCurvesType, WeightingPointsType
from sbmlsim.fit.runner import run_optimization

settings = FitSettings(
    residual=ResidualType.NORMALIZED,
    weighting_curves=(WeightingCurvesType.POINTS,),
    weighting_points=WeightingPointsType.ERROR_WEIGHTING,
)
fit = run_optimization(problem, settings, size=4, seed=1, show_progress=False)
print(fit.df_fits[["run", "cost", "Ka_dis_hctz", "KI__HCTZEX_k"]])
```

```text title="Output"
🚀 Optimization ────────────────────────────────────────────────────────────────

🎛 Parameters (2) ───────────────────────────────────────────────────────────────
parameter      start   lower   upper   unit
───────────────────────────────────────────
Ka_dis_hctz    -       0.01    10      1/hr
KI__HCTZEX_k   -       1e-05   1       1/ml
runs                4
workers             1 (threads of sbmlsim-core)
converged           4/4 runs
best cost           0.0496035
   run      cost  Ka_dis_hctz  KI__HCTZEX_k
0    0  0.049603     0.304800      0.005028
1    3  0.049603     0.304798      0.005028
2    2  0.049603     0.304798      0.005028
3    1  0.049603     0.304798      0.005028
```

`show_progress` says whether the fit reports what it does: on a terminal a bar per activity (the runs of the fit and the points of their jacobians), without one a line every 30 seconds, each with the count, the elapsed time, the estimate of the time which is left and the cores, the CPU and the memory of the run, see [Progress](run.md#progress-and-provenance). The setting is the same everywhere, `--progress` of `python -m sbmlsim.run` or `SBMLSIM_PROGRESS`.

Every run ends at about the same parameters, so the optimum is well defined. With a seed the start points, and therefore the result, are the same in every session.

### Look at the report

A `FitReport` evaluates parameter sets on the problem: metrics, figures and an HTML page. `from_optimization_result` reports the best parameter set of a fit:

```python
from pathlib import Path

from sbmlsim.fit.report import FitReport

report = FitReport.from_optimization_result(problem, fit, mapping_figures=False)
metrics = report.metrics_df()
print(metrics[["kind", "n", "NRMSE", "R2", "GMFE", "within_2fold"]].round(2))
report.create(Path("results"), name="hctz_patel")
```

```text title="Output"
         kind   n  NRMSE    R2  GMFE  within_2fold
0    training  21   0.15  0.98  1.19          95.0
1  validation  21   0.20  0.93  1.24          95.0

📋 Report ──────────────────────────────────────────────────────────────────────
directory           hctz_patel
parameter sets      hctz_patel_0
mappings            2 training, 2 validation
report              file://./results/hctz_patel/index.html
```

The metrics are computed separately for the training data and the validation data. `GMFE` is the geometric mean fold error and `within_2fold` the percentage of points whose prediction is within a factor of two of the data, see [Metrics](#metrics). `create` writes the report into `results/hctz_patel`, with `index.html` as its page. `mapping_figures=False` skips the figure of every fit mapping to keep this example fast. Without it, the report has a figure per mapping with the data and the simulated curve.

`report.points` is the table behind the figures of the report: one row per data point with its time `x`, the data `DV`, its standard deviation `DV_SD` and the prediction `IPRED`, all in the units of the model, which the columns `x_unit` and `unit` give. To draw the fitted curves against the data, simulate the doses with the fitted values and turn both into quantities:

```python
from sbmlsim import Q
from sbmlsim.plot import Chart, ChartAxis
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

fitted = fit.parameter_set()
fitted_changes = {pid: Q(v, fitted.units[pid]) for pid, v in fitted.values.items()}
points = report.points(fitted)

simulator = Simulator()
model = simulator.load(HCTZ_SBML)

chart = Chart(width=720, height=300, columns=2)
time_axis = ChartAxis(label="time", unit="hr")
ax1 = chart.plot(0, 0, x=time_axis, y=ChartAxis(label="HCTZ plasma", unit="µM"))
ax2 = chart.plot(0, 1, x=time_axis, y=ChartAxis(label="HCTZ urine", unit="µmol"))
for dose, kind, marker, color in [
    (25, "training", "circle", "#1f77b4"),
    (50, "validation", "square", "#ff7f0e"),
]:
    tablet = Simulation(
        time_unit="hr",
        end=48,
        preinit_changes={**fitted_changes, "PODOSE_hctz": Q(dose, "mg")},
    )
    res = simulator.run(model, tablet)
    for ax, key, yid, unit in [
        (ax1, f"fm_{dose}_tab", "[Cve_hctz]", "µM"),
        (ax2, f"fm_{dose}_tab_urine", "Aurine_hctz", "µmol"),
    ]:
        label = f"{dose} mg ({kind})"
        ax.curve(res.q["time"], res.q[yid], label=label, color=color)
        data = points[points.mapping == key]
        time = Q(data.x.to_numpy(), data.x_unit.iloc[0])
        dv = Q(data.DV.to_numpy(), data.unit.iloc[0])
        sd = Q(data.DV_SD.to_numpy(), data.unit.iloc[0])
        ax.curve(
            time, dv, yerr=sd, error_cap=3, line="none", marker=marker, color=color
        )
```

![Output figure](images/outputs/fitting-04.svg)

The fitted model follows the 25 mg data, although in the urine it rises faster than the data between 12 and 36 hours. For the 50 mg tablet, which the fit has not seen, it predicts about 10 % more HCTZ in the urine than was measured. The goodness of fit plots every prediction against its measurement on logarithmic axes, so plasma and urine fit into one plot. Points on the diagonal are perfect predictions, and the dotted lines mark a factor of two:

```python
positive = points[(points.DV > 0) & (points.IPRED > 0)]
limits = [positive[["DV", "IPRED"]].min().min() / 2, positive.DV.max() * 2]
chart = Chart(width=420, height=420)
plot = chart.plot(
    x=ChartAxis(
        label="measurement [model units]", scale="log", min=limits[0], max=limits[1]
    ),
    y=ChartAxis(
        label="prediction [model units]", scale="log", min=limits[0], max=limits[1]
    ),
)
for (kind, data), color in zip(positive.groupby("kind"), ["#1f77b4", "#ff7f0e"]):
    plot.curve(
        data.DV.to_numpy(),
        data.IPRED.to_numpy(),
        line="none",
        marker="circle",
        opacity=0.7,
        color=color,
        label=kind,
    )
plot.curve(limits, limits, color="#000000", width=1)
for factor in [2, 0.5]:
    plot.curve(limits, [factor * v for v in limits], line="dotted", color="#8b0000")
```

![Output figure](images/outputs/fitting-05.svg)

The report draws this figure and a Bland-Altman plot with a panel per kind of data, see [Report of a fit](#report-of-a-fit).

## Fit mappings

A `FitMapping` is defined in the `fit_mappings()` of a `SimulationExperiment` and pairs a reference, usually the measured data, with an observable, the simulated variable. Both are `FitData`: the reference reads columns of a dataset (`dataset=`), the observable a variable or observable of a task (`task=`). The [Tutorial](tutorial.md#fit-the-model-to-data) defines a complete experiment with one mapping, and `examples/hctz_fitting/experiments/studies/patel1984.py` has many.

- `xid` and `yid` are the x (usually `time`) and the y of the data.
- `yid_sd` or `yid_se` is the column of the standard deviation or the standard error of the data. A standard error is converted to a standard deviation with the number of subjects, `count`, an integer or a column of the dataset.
- `yid_gsd` is the column of the geometric standard deviation of data which are geometric means, a factor without a unit: `log(gmean)` has the standard deviation `log(gsd)`. The fit treats such a point as a mean with the coefficient of variation of the log-normal distribution, `sqrt(exp(log(gsd)^2) - 1)`, i.e. with the standard deviation `gmean * sqrt(exp(log(gsd)^2) - 1)`, so the weights of `ERROR_WEIGHTING` compare it with the means of other data. Its noise in the log-likelihood and in the PEtab export is log-normal with the standard deviation `log(gsd)`, and the report draws its error bars from `gmean / gsd` to `gmean * gsd`. It cannot be combined with `yid_sd` or `yid_se`.
- `sel` selects labels of the dimensions of a scan, or rows of a dataset by the values of its columns, see [Data](data.md).
- `FitMapping(metadata=...)` attaches a `MappingMetaData` to describe the curve, e.g. the tissue, the route or the dosing. Filters can select data by it, and reports show it and can group by it. `examples/hctz_fitting/experiments/metadata.py` is an example of a subclass.

`sbmlsim` checks that reference and observable have compatible units and converts the data to the units of the model.

### Values per simulation and over a dimension

A fit mapping does not have to be a timecourse. Its kind follows from the dimensions of the observable after `sel`:

- A timecourse has the time as x.
- A value per simulation has no x, e.g. the peak concentration of a `PK` observable: `FitData(self, task="task_doses", xid=None, yid="pk.cmax", sel={"dose": "standard"})`. Its reference is one or several rows of a dataset, e.g. the subjects of a study group selected with `sel={"group": "25mg"}`.
- Values over a dimension of a scan have the values of the dimension as x, e.g. `FitData(self, task="task_doses", xid="dose.PODOSE", yid="pk.cmax")` against data with the doses as x. The simulated values are interpolated linearly to the x of the data, so the dimension must be monotonic and cover the data.

Anything else raises when the problem is initialized and asks you to select a label with `sel=`. A prediction which is `NaN`, e.g. a PK parameter of a curve without a terminal phase, gets a large failure residual. A value of a dimension replaces a fitted parameter with the same target, so such a parameter has no effect on the points of the scan; the problem warns about it. `examples/experiment_scans.py` fits the metabolism of midazolam to a table of cmax over the dose. These mappings cannot be exported to PEtab.

## Training, validation and outlier data

What a fit does with a curve is decided by the `MappingKind` of its `FitMappingCollection`, so the same curve can be training data of one fit and validation data of another:

| kind | fitted | in the report | use it for |
| --- | --- | --- | --- |
| `TRAINING` (default) | yes | yes | the data the parameters are estimated from |
| `VALIDATION` | no | yes | checking the fit on data it has not seen |
| `OUTLIER` | no | yes | data which is not usable, but which you want to compare with the model |
| `EXCLUDED` | no | no | data the model does not describe, e.g. a study arm with a second drug the model knows nothing about |

With many studies, writing the collections by hand gets tedious. `FitMappings` (in `sbmlsim.fit.helpers`) loads all fit mappings of the experiments once, and `select` assigns the kinds in three steps:

1. Filters select the training data. A filter is a function of the key of a mapping and the `FitMapping`, e.g. a test of its metadata. A mapping which fails a filter is excluded.
2. Outliers are named by their keys. An outlier stays excluded if the filters exclude it.
3. Validation data is chosen from the rest, by keys or by a filter.

Here the fit uses all HCTZ amounts in urine of the two studies, drops one curve as an outlier and validates on the highest dose:

```python
from examples.hctz_fitting.experiments.studies import Beermann1976
from sbmlsim.fit.helpers import FitMappings

fit_mappings = FitMappings(
    experiment_classes=[Beermann1976, Patel1984],
    base_path=HCTZ_PATH,
    data_path=DATA_PATH,
)
selection = fit_mappings.select(
    filters=[lambda key, fit_mapping: key.endswith("_urine")],
    outliers={"fm_hctz_iv1_5_urine"},
    validation={"fm_200_tab_urine", "fm_200_sus_urine"},
    print_info=False,
)
selection.print(detail=False)
```

```text title="Output"
📊 Data (44 fit mappings) ──────────────────────────────────────────────────────
experiment     training   validation   outlier   excluded   mappings
────────────────────────────────────────────────────────────────────
Beermann1976   8          0            1         9          18
Patel1984      6          2            0         18         26

total          14         2            1         27         44
```

`selection.collections` holds the `FitMappingCollection`s, one per experiment and kind, and `selection.df` a table of every mapping with its kind and metadata. `select_mapping_collections` does it all in one call, `select_mappings(project, experiment_classes, ...)` with the paths of a [project](project.md). `examples/hctz_fitting/fitting/mapping_collections.py` names the outliers and the validation data once and defines each fit as a list of filters on the metadata.

`sbmlsim.fit.filters` has the filters of the common cases, frozen dataclasses which compare, pickle with a problem into the workers of a pool and say what they select: `metadata_filter(HCTZMappingMetaData, route={Route.PO}, excluded={"dosing": {Dosing.MULTI}})` selects by the fields of the metadata of a mapping, a dataclass derived from `MappingMetaData`, and checks the names of the fields and that the values are sets when it is built; `observable_filter({"Cve_hctz"})` selects by the observable of a mapping (`observable_id`, the index of its data), `named_filter({"Beermann1976": {"fm_hctz_iv1_5_urine"}})` by the key of a mapping in its study and `filter_keys` by the key in any study. The value of a field which `metadata_filter` compares is `MappingMetaData.filter_value(name)`, the field itself, which a metadata class overrides for a field it compares in another form, e.g. a sampling site which follows the tissue when it is not stated.

On an initialized problem, `mapping_counts()` gives the number of mappings of each kind.

## Parameters

A `FitParameter` names an entity of the model (`pid`) with its bounds and unit:

- `lower_bound` and `upper_bound` are the box the optimizer searches.
- `unit` is a unit of pint or of the unit ids of the model, e.g. `per_min`. Without it the value is in the unit of the model.
- `start_value` is where every run starts with `sampling=SamplingType.START` (see [Running the optimization](#running-the-optimization)). A parameter with an infinite bound is not sampled and needs it as well.
- `description` describes the parameter in the report. Without it, the report uses its name in the model.
- `prior` is a prior of PEtab v2, a distribution of [sampling](sampling.md) or an [`Uncertain`](uncertainty.md) value, e.g. `Uncertain(Q(1.2, "1/hr"), cv=0.3)`. A fit of the objective `posterior` minimizes the negative log posterior with it (see [The objective](#the-objective)), the other objectives leave it out. It is exported to PEtab and evaluated by `log_prior` of the PEtab layer. `FitDefinition(prior_correlation=...)` correlates the priors of some parameters, see [Priors and the posterior of a fit](uncertainty.md#priors-and-the-posterior-of-a-fit).

The optimizer searches the parameters on the `parameter_scale` of the settings: `LOG10` by default, because a rate constant often spans orders of magnitude, or `LOG` and `LINEAR`. A logarithmic scale needs finite positive bounds. `FitParameter(scale=...)` sets the scale of a single parameter, e.g. `LINEAR` for one which can be zero or negative. Bounds, start values and results are always in the units of the model.

### One parameter for part of the data

Sometimes a parameter should be estimated from only part of the data. The dissolution rate of a tablet, for example, has no effect after an intravenous dose. `target` names the entity of the model the value is written to, and `mappings` is a filter (or a list of filters) of the fit mappings the parameter applies to. Simulations the parameter does not reach keep the value of the model. Several parameters with the same target can cover different parts of the data, e.g. a dissolution rate for tablets and another for capsules.

sbmlsim-core holds the value of such a version in a constant of the model of the fit and sets its target to it in the simulations of the data it covers, so the other simulations keep the value of their model and the sensitivities of the fit carry the version.

```python
from examples.hctz_fitting.experiments.metadata import Route
from sbmlsim.fit import FitMapping
from sbmlsim.fit.display import print_parameters


def is_oral(key: str, fit_mapping: FitMapping) -> bool:
    """Select the oral data."""
    return fit_mapping.metadata.route == Route.PO


by_route = OptimizationProblem(
    opid="hctz_routes",
    mapping_collections=[
        FitMappingCollection(
            Beermann1976, mappings=["fm_hctz_iv35_4_urine", "fm_hctz_po5_1_urine"]
        ),
    ],
    fit_parameters=[
        FitParameter(
            pid="Ka_dis_hctz_po",
            target="Ka_dis_hctz",
            mappings=is_oral,
            lower_bound=0.01,
            upper_bound=10,
            unit="1/hr",
        ),
        FitParameter(pid="KI__HCTZEX_k", lower_bound=1e-5, upper_bound=1, unit="1/ml"),
    ],
    base_path=HCTZ_PATH,
    data_path=DATA_PATH,
)
by_route.initialize(settings)
print_parameters(by_route.parameters, by_route.parameter_mapping.coverage())
```

```text title="Output"
🎛 Parameters (2) ───────────────────────────────────────────────────────────────
parameter        target         start   lower   upper   unit
────────────────────────────────────────────────────────────
Ka_dis_hctz_po   Ka_dis_hctz    -       0.01    10      1/hr
KI__HCTZEX_k     KI__HCTZEX_k   -       1e-05   1       1/ml
parameter        target         simulations   not covered
───────────────────────────────────────────────────────────────────────────────
Ka_dis_hctz_po   Ka_dis_hctz    1 of 2        Beermann1976|fm_hctz_iv35_4_urine
KI__HCTZEX_k     KI__HCTZEX_k   2 of 2        -
```

The coverage table shows that `Ka_dis_hctz_po` reaches one of the two simulations and leaves out the intravenous one. The fit and its report print the same table. The problem checks the parameters when it is initialized: two parameters must not write the same target in one simulation, a filter must select either all or none of the mappings which share a simulation, and the parameters of one target must have the same unit. A filter which selects nothing only warns.

A filter must be a function defined at the top level of a module, not a lambda: a problem is pickled with it. The PEtab export writes the selected mappings, not the filter, see [PEtab](petab.md).

## Settings

`FitSettings` decide how the cost is computed and how the simulations of the fit are integrated. A fit stores its settings with its result, and its report uses the same ones.

```python
from sbmlsim.fit.display import print_settings

print_settings(settings)
```

```text title="Output"
⚙ Settings ─────────────────────────────────────────────────────────────────────
setting              value
─────────────────────────────────────────────────────────────────────────
objective            least_squares
residual             NORMALIZED
loss function        LINEAR
weighting curves     POINTS
weighting points     ERROR_WEIGHTING
count weighting      row
relative tolerance   1.0e-06
absolute tolerance   amount 1.0e-10, concentration 1.0e-10, other 1.0e-10
initial time step    0
data at a change     before
```

### The objective

`objective` decides what the fit minimizes (`ObjectiveType`, a string is converted):

- `least_squares` (default): the weighted least squares of the residuals, see [Residuals and weights](#residuals-and-weights). The spread of the data weights the points, it is data and not a parameter.
- `likelihood`: the negative log-likelihood of the training data, i.e. the maximum likelihood estimate. Every fit mapping has a noise model, the `noise` of its `FitMapping` (a `NoiseModel`: a noise formula and a distribution, `normal`, `log-normal`, `laplace` or `log-laplace`), or without one the normal noise of the standard deviations of its data (of the mean of the absolute values of data without errors), see [The log-likelihood](petab.md#the-log-likelihood). The estimated noise of an [error model](#estimated-error-models) covers what the standard deviations of the data do not. A parameter of a noise formula of a `NoiseModel` of a mapping is estimated with the parameters of the model, e.g. the standard deviation of an observable: `NoiseModel(formula="sd_cp")` with a `FitParameter("sd_cp", ...)`, a parameter the model gets with `AbstractModel(parameters={"sd_cp": 1.0})`. The residual type, the weights and the loss function do not enter.
- `posterior`: the negative log posterior, the negative log-likelihood minus the log density of the priors of the parameters (`FitParameter(prior=...)`), i.e. the maximum a posteriori estimate. A parameter without a prior has the uniform prior over its bounds, which is a constant. Correlated priors (`prior_correlation`) are whitened, see [Priors and the posterior of a fit](uncertainty.md#priors-and-the-posterior-of-a-fit), whose Laplace approximation of the posterior is the uncertainty of the estimate.

The cost of a fit of the likelihood is the negative log-likelihood or log posterior itself, so the threshold of the [profile likelihood](identifiability.md) is the one of the likelihood ratio. The least squares optimizer minimizes it as a sum of squares: every data point has the residual of its data, `(y - m) / σ`, and one of the scale of its noise, `sqrt(log(2 π σ²) + c)` with a constant `c`, which is not part of the cost. A problem of PEtab which is read without the `sbmlsim` extension is fitted with `likelihood`, as PEtab defines its objective. A likelihood needs the data as it was measured, it cannot be combined with the residuals relative to the baseline.

A likelihood runs in sbmlsim-core (#613, #626), whatever its noise distribution and whether or not the fit moves the scale of the noise. A normal or log-normal noise whose scale the fit does not move is a curve of `noise` that scale: the term of the scale is constant, so the residual of every point is the one of a weighted least squares. Every other noise model is the `likelihood` of its curve (sbmlsim-core 0.24.0), the distribution of its noise, which gives the curve a second row per measurement for the scale of that noise, and the scale of a noise the fit moves, e.g. `sd_cp` or a formula which reads the observable, is a column of the model of the fit (the `noise_column` of the curve) and no number, which the engine reads in the row of every measurement as python evaluates the formula there. A log kind reads the logarithm of its observable off a column of the model of the fit and compares it with the logarithms of its measurements. The cost of a run is shifted by the constants of those rows, so the engine reports the negative log-likelihood itself. A posterior runs in the engine as well: the prior of a parameter is one row of the request, the kind of the prior with the parameters of PEtab (every kind of PEtab v2, also of a parameter whose unit is not the one of its target), the offset which keeps that row positive and the logarithm of the mass of the prior between the bounds of its parameter, which the engine subtracts from the density of the kind, since a distribution function is no term of a density; the correlated priors are one block, the multivariate normal of their scores, whose rows are the whitened scores and one more per log-normal prior. Those rows come after every row of the curves and are the last residuals of the problem, which is why the Fisher information drops them and stays the information of the data alone (the curvature of the priors belongs to the [Laplace posterior](uncertainty.md#the-posterior-of-a-fit)). A problem the engine does not fit is refused when it is initialized, naming the gap: a measurement of a log kind which is not positive, whose logarithm has no density, a noise whose placeholder has no value per measurement, and a correlated prior of a parameter whose unit is not the one of its target.

### Estimated error models

The standard deviation of the data is the known part of its noise. A fit of the likelihood or the posterior estimates the part it does not cover, the variability between the studies and the error of the model, with an error model (`ErrorModel`, `sbmlsim.fit.error_model`). For a row `i` of a fit mapping of the group `g` with the simulation `f_i`:

| kind | noise | standard deviation |
| --- | --- | --- |
| `additive` | normal | `sqrt(SD_i^2 + a_g^2)` |
| `proportional` | normal | `sqrt(SD_i^2 + (b_g * f_i)^2)` |
| `combined` | normal | `sqrt(SD_i^2 + a_g^2 + (b_g * f_i)^2)` |
| `log` (default) | log-normal | `sqrt(SDlog_i^2 + s_g^2)` |

`SD_i` is the standard deviation of the row, a standard error converted with the count of its row (`SE * sqrt(n)`), and 0 for a row without an error, which has the estimated part alone (not the largest error of its curve, and not the scale of the data of a curve without errors, the noise without an error model). `SDlog_i` is the standard deviation of the logarithm: `log(gsd)` of a geometric mean, `sqrt(log(1 + (SD_i / y_i)^2))` of an arithmetic one. `log` suits concentrations and amounts, whose data spans orders of magnitude: `s_g` is a relative error, independent of the unit. Its training data has to be positive, a row of `y <= 0` is refused with the mapping and the row named; an evaluated mapping (validation or outlier) of such data keeps the noise of its errors. `ErrorModel(kind="log", on_nonpositive="exclude")` leaves such rows out instead (an opt-in, the default `"raise"` refuses them), of the training and the evaluated mappings alike, and logs the rows of every mapping it leaves out at the INFO level: a predose value of 0 or a value below the limit of quantification which was entered as 0 says that the concentration is below a limit, not what it is. The rows are left out of the problem, so its cost, its metrics and its PEtab export do not have them; a fit of least squares of the same mappings has them. The errors of the left out rows are not used, neither for the noise nor to fill the missing errors of the mapping. A left out row at the start of a curve still starts it, see [Data at the time of a change](#data-at-the-time-of-a-change). Training data of which no value is positive is refused; an evaluated mapping of no positive value (e.g. a placebo arm) keeps its rows with the noise of its errors.

`ErrorModel(kind="log", on_predose="exclude")` leaves out the rows of a timecourse over time before the first dose, at the start of its simulation, where the model is 0 for every value of the parameters, of the training and the evaluated mappings alike, and logs them at the INFO level as `on_nonpositive` does (an opt-in, the default `"keep"` keeps them). The doses of a simulation are changes at its start or later, and a sample at the time of a dose is taken before it, so a row at the start is a row before the first dose. In the time of the data the start is shifted by the `time_shift` of the simulation (within the resolution of its time): a profile of the last of several doses, whose time 0 is the last dose, starts at the first dose before it, so its trough at 0 is kept. A row before the start is outside of the simulation and refused, as without the option. Before its first dose a drug without a baseline is exactly 0 in the model, for every value of the parameters: such a row holds no information on the parameters, and a value `> 0` there (an endogenous or a dietary baseline which the model does not describe, a carryover, the residue of the assay or of a digitization) has a log-normal noise whose log-likelihood is not finite, so no start of a fit reaches a finite cost. `initialize` evaluates the model at the start values and at the middle of the bounds (in the space of the optimizer), and leaves out a row of a value `> 0` whose prediction is exactly 0 at both, and a row of a value `<= 0`; a baseline of the model (an endogenous substance), a dose into the observed compartment at the start and an effect are `> 0` there and keep their rows, which inform the parameters. This is the practice of the population pharmacokinetics, which leaves the samples before the first dose out of the estimation and keeps the troughs of a multiple dosing. A simulation which starts before its first dose (a run-in) keeps its rows before the dose; start it at the dose. The rows of a mapping of no time (a value per simulation, a scan over another dimension, a timecourse over another selection) are kept. The rows left out join those of `on_nonpositive`: a training mapping of no row left is refused, an evaluated mapping of no row left keeps its rows with the noise of its errors, a left out start of a curve at a reset is refused, and a fit of least squares has them.

```python
from sbmlsim.fit import ErrorModel, FitSettings
from sbmlsim.fit.options import ObjectiveType

# one error model for every mapping without a noise model of its own
likelihood_settings = FitSettings(
    objective=ObjectiveType.LIKELIHOOD, error_model=ErrorModel(kind="log")
)
```

A `FitMapping` chooses its group with `error_group="plasma"` and its own kind with `error_model=ErrorModel(kind="combined")`, which applies with or without an error model of the settings. The group of a mapping is its observed quantity without one, the `y` of its observable, e.g. `[Cve_cod]`: the mappings of one quantity share their noise parameters, and `error_group` pools several quantities, e.g. plasma and serum. The mappings of a group have one error model, two kinds in one group are refused. A mapping with its own `noise=` keeps it, it has no error model or error group. Least squares reads no noise: `FitSettings` refuses an error model with `least_squares`, and the error models and error groups of the mappings are not read there, which a warning names.

The parameters of a group with training data, `sigma_a__<group>`, `sigma_b__<group>` and `sigma_s__<group>` (the group as an SId, `[Cve_cod]` is `Cve_cod`), are parameters of the fit (`NoiseFitParameter`), after the parameters of the model: `problem.pids` has them, and the fit, the profiles, the Fisher information, the posterior and the parameter sets handle them like any parameter; sbmlsim-core estimates them as the estimated noise parameters of the document of the problem (`fitproblem/1.1`). `problem.noise_parameters` lists them, `problem.model_parameters` the others; `problem.noise_pids(settings)` gives their ids without initializing the problem, from the fit mappings alone, which loads no model (the plan of the profiles of a fit uses it). They are searched on the log10 scale with the bounds `[1e-3, 10]` for `b` and `s`, and `[1e-3, 10]` times the mean absolute value of the training data of the group for `a`, which has the unit of the observable; the start is the geometric mean of the bounds. `ErrorModel(bounds={"s": (0.01, 1.0)}, start={"s": 0.2})` overrides them. A mapping of a group without training data keeps the noise of its errors. `initialize` adds them, so a definition does not give them, and the start of one is the one of its error model again after every `initialize`; a start point of a project which gives one is refused, its start is `ErrorModel(start=...)`, and a fit a project starts from gives the parameters of the model alone. An additive SD (`a` of `additive` and `combined`) has the unit of its quantities, so a group of quantities of other units is refused with the mappings and their units named; the relative SDs of `proportional` and `log` have no unit. They are parts of their fit and no values of a model: an adopted fit (`sbmlsim.fit.records`) does not adopt them, and the priors of a propagation (`prior_distributions`) and the designs of a fit (`fit_repeats`, and `fit_parameters` and `posterior_parameters` of the Fisher information and the Laplace posterior, which name them in `noise`) leave them out: they draw the marginal of the parameters of the model, the block of the covariance of the whole fit (`FisherInformation.marginal`, `ParameterPosterior.marginal`).

The result of a fit records its error groups with the experiment and the observed quantity of every mapping of a group (`error_groups` of `optimization_result.json`, `OptimizationProblem.error_groups`), so the adopted fit knows the noise of the observations of a curve (`AdoptedRecords.noise`, `Project.fitted_noise`): a run over the draws of the fitted parameters draws the prediction band of its observations beneath the band of the draws (see [Simulation experiments](experiments.md#over-the-draws-of-the-fitted-parameters)), and so does a panel with an uncertainty (see [Interactive panels](serve.md#prediction-bands-of-a-fitted-error-model)). A result of sbmlsim 0.74 or earlier with noise parameters lacks them and is refused by the migration: fit it again.

For a fixed reference of 1, use the prediction quantiles of the fitted ratio to calculate percent change. Each row below is a time point and each column is a parameter draw. For a fitted project, replace the example noise with `project.fitted_noise().of("ratio", experiment.sid)` and check for `None` if the observable has no fitted noise.

```python
import numpy as np

from sbmlsim.fit.error_model import ObservationNoise

ratio = np.array([[1.0, 1.0, 1.0], [0.8, 0.9, 1.1]])
noise = ObservationNoise("log", s=0.2)
low, high = noise.prediction_band(ratio, (0.05, 0.95))
change_low = 100 * (low - 1)
change_high = 100 * (high - 1)
```

A nonmonotone formula can put both tails of the ratio on the same side of the result. In that case, draw observations with `noise.sample(ratio, np.random.default_rng(42))`, apply the formula to each observation and take the quantiles of the transformed values.

The report shows the noise parameters in a table of their own, the AIC and the BIC count them, and the residuals of the data points (`IWRES` of `datapoints.tsv`, the residual box plot) are the standardized residuals `(y - f) / sigma` with the estimated noise, of the logarithms for a log-normal noise. The NRMSE and the twofold share do not depend on the noise. A [PEtab export](petab.md#estimated-error-models) writes the noise formula of every observable and the noise parameters as estimated parameters.

### Residuals and weights

The cost of `least_squares` is `0.5 * sum(w * r**2)` over the data points of the training data, with the residuals `r` and the weights `w`:

- `residual`: `ABSOLUTE` (default), the data minus the prediction, or `NORMALIZED`, divided by the mean of the curve. Use `NORMALIZED` when curves of very different magnitude enter one fit.
- `weighting_curves`: `MAPPING` multiplies a curve by the `weights` of its `FitMappingCollection`, or with `FitMappingCollection(use_mapping_weights=True)` by the `weight` of its `FitMapping`, which defaults to the number of subjects (`count`); a count column whose rows differ weights every data point with the count of its own row (see `count_weighting` below). `POINTS` divides a curve by its number of points, so that a curve with many points does not dominate. Both can be combined; without either, every point counts the same.
- `weighting_points`: `NO_WEIGHTING` (default) or `ERROR_WEIGHTING`, which weights a point by `mean / SD`, the inverse of its coefficient of variation. A curve without standard deviations gets the weight of a coefficient of variation of 0.5. A row with a standard error and no count raises when the problem is initialized.
- `count_weighting`: the weight of a mapping whose count differs per row under `MAPPING` (with `use_mapping_weights` and no `weight` of the mapping). `row` (default) weights every data point with the count of its row, `w_{i,k} = n_{i,k}` times the other weights, in place of one count `n_k` of the curve: a data point which is the mean of `n` subjects has the variance `sigma^2 / n`, so `n` is its weight, as for a curve of one count. With `POINTS` the counts of the rows are divided by the number of points; with `ERROR_WEIGHTING` they multiply `mean / SD` of the point, whose SD is converted from a standard error with the count of the same row. The counts are the ones of the data points with a value, so counts which differ only in rows without a value are one count of the curve. Only the weighted least squares reads the weights: a fit of the likelihood or the posterior is the same with either rule. A row of such a mapping without a positive count raises when the problem is initialized. `smallest` weights the curve with the smallest count of its rows, the rule of sbmlsim 0.59 and earlier, which is warned of per mapping. The stored settings of a fit name their rule and are compared as every other setting: a record without one is migrated (`python -m sbmlsim.run migrate`, `smallest` unless `--count-weighting row` is given, see [Records of an earlier version](#records-of-an-earlier-version)), and the runs of a fit of different rules are not combined, so a fit never mixes rules. A count which is the same in every row is the weight of the curve with either rule. The count of every row stays the count of its point in the report and the document of the problem; the document carries the weight of every point with its count (`weights.points`), the report names the rule in its settings and its methods, and a PEtab export carries the count of every measurement of such a mapping in its extension.

    A weight of exactly zero is a measurement which carries no information: `ERROR_WEIGHTING` gives it to a measurement of zero, a zero baseline, and the weight of a `FitMapping` gives it to every point of that mapping. Such a point is carried as a curve of an infinite standard deviation (sbmlsim-core 0.21.0), whose residual and whose row of the jacobian are zero, so it stays in the residual vector of the request in its place and the fit of the engine is still the fit of the problem. An infinite weight, which is an error of exactly zero, and a weight which is no number have no standard deviation of a curve: the problem is refused when it is initialized, naming the mapping. Normalized residuals divide by the mean of the curve, so training data of a zero mean is refused alike, while validation and outlier data of a zero mean has normalized residuals of `NaN` in the report of the fit.
- `loss_function`: `LINEAR` (default) or the robust `SOFT_L1`, `CAUCHY` and `ARCTAN` of `scipy.optimize.least_squares`, which reduce the influence of outliers.

The settings `relative_tolerance`, `absolute_tolerance` and `initial_time_step` are those of the integrator of sbmlsim-core, see [Simulations](simulation.md#selections-and-integrator-settings). CVODE takes variable steps, and the output of a simulation is the one of its plan, the times of the data or the steps of the integrator.

### Data at the time of a change

At the time of a `Change`, e.g. a dose or the emptying of the bladder, a simulation has two states: the one before the change and the one after it (see [Simulations](simulation.md#the-semantics)). Most measurements at that time are taken before the change: cumulative urine at the end of a collection period is the amount collected until then, not `0`, and a sample at the time of a dose is a pre-dose sample. So by default a data point at the time of a change after the start is compared with the state before the change (`data_at_change=DataAtChangeType.BEFORE`).

The first points of a curve are the exception: if a curve has later points, its points at the start of the curve take the state after the change, because the curve starts there, e.g. a urine collection which starts at `0` at a reset. The start of a curve is the smallest time of its data, before the rows an error model leaves out (`on_nonpositive="exclude"`), so a left out `0` at the start of a cumulative amount still starts the curve. A curve whose data does not start at its start gives it: urine collected from the dose whose first row is the end of the first collection, at the reset of the urine, is `FitMapping(..., start=0)` (a number in the unit of the x of the reference data, or a quantity), so that row is the amount collected until the reset and not the emptied urine. A curve without a start whose first points are at a change after the start which assigns the observed quantity, with a value which is not `0`, is logged as a warning naming the mapping; a collection which starts at `0` at its reset is not. A curve of a single point takes the state before the change, e.g. the total amount of urine at the end of a collection. A data point counts as at the time of the change if it is within the resolution of the time of the simulation, and data at the start of a simulation always sees the state after the changes at the start. An event of the model is a jump as well: data at the time of an event takes the state after it.

`DataAtChangeType.AFTER` compares every data point at a change with the state after it, which is what PEtab does. A PEtab problem read without the `sbmlsim` extension uses `AFTER`. `problem.times_before_changes(k)` lists the times of the data of mapping `k` which take the state before a change.

## Running the optimization

`run_optimization(problem, settings, size, ...)` runs `size` optimizations and returns an `OptimizationResult`. The fit runs in sbmlsim-core (`OptimizationProblem.optimize`): the starts of the runs, the optimizer of every run and their evaluations run in the engine, on the threads of one batch, on the problem of the document the problem was initialized with. The optimizers are the ones of SciPy which sbmlsim runs, with SciPy's semantics: their optima agree with the ones of SciPy within the tolerances of the optimizer, not to the bit, and a seed gives the same runs for any number of threads. The engine reports a run as soon as it finished, so every run is stored and counted while the fit runs:

- `algorithm`: `OptimizationAlgorithmType.LEAST_SQUARE` (default, from `sbmlsim.fit.options`), the trust region reflective of `scipy.optimize.least_squares`, which needs many start points, or `DIFFERENTIAL_EVOLUTION`, the differential evolution of `scipy.optimize.differential_evolution` with the least squares polish of its best member, which needs few runs and finite bounds. Least squares from many start points is the default for every fit: on the fits of the HCTZ example it reached the optimum at a 4th to a 17th of the evaluations of differential evolution with the defaults of SciPy, and closer to it; differential evolution is the global check of a final fit.
- further keyword arguments are the arguments of the optimizer of SciPy which sbmlsim-core runs: of least squares `x_scale` (a number, one per parameter or `"jac"`), `diff_step`, `ftol`, `xtol`, `gtol` and `max_nfev`, of differential evolution `maxiter`, `popsize`, `tol`, `atol`, `mutation`, `recombination` and `polish`. Any other argument is refused before the problem is initialized, naming it (`OptimizationProblem.check_optimizer_arguments`, `sbmlsim_core.fitproblem.check_options`): another `method` than `trf`, e.g. `"lm"`, another `jac` than `"2-point"` or a function, a `loss` or `f_scale` of SciPy (the loss belongs in the settings), `workers` (the threads are `n_cores`), another `strategy`, `init` or `updating` of differential evolution and the polish of SciPy by L-BFGS-B (`polish=True`).
- `diff_step`: the relative step of the forward differences of the Jacobian of least squares. It defaults to the square root of `relative_tolerance` of the settings, `1e-3` for the default `1e-6`: a simulation is exact only to the tolerance of the integrator, and a smaller step, such as the default of SciPy, measures the noise of the integrator instead of the slope, so the optimizer stops next to its start.
- `ftol`, `xtol`, `gtol`: the tolerances of least squares. They default to `relative_tolerance` of the settings, at least `1e-8`, the default of SciPy: the cost is exact only to the tolerance of the integrator, steps below it chase its noise. On the fits of the HCTZ example this took 13 to 27 % fewer evaluations to the same optima. `max_nfev` defaults to SciPy's, 100 evaluations per parameter.
- `popsize`, `polish`: differential evolution has a population of `5` members per parameter (`DE_POPSIZE` of `sbmlsim.fit.optimization`, `15` in SciPy), updated once per generation (`updating="deferred"`, the scheme of Storn and Price), and its best member is polished by least squares (`polish="least_squares"`, `LEAST_SQUARES_POLISH`, `False` for none), unless they are given. On the fits of the HCTZ example this reached the optimum from every seed at a quarter of the evaluations of the defaults of SciPy, whose polishing by L-BFGS-B on the cost cost 360 evaluations without improving it. The run `k` of a fit draws its population from the stream of the seed of the fit advanced by `k`.
- `sampling`: how the start points of least squares are drawn within the bounds, `SamplingType.LOGUNIFORM_LHS` (default, from `sbmlsim.fit.options`), the Latin hypercube of the logarithms, `LOGUNIFORM`, `UNIFORM` and `UNIFORM_LHS`. sbmlsim-core draws them from the seed, the start values of sbmlsim 0.57 bit for bit (`OptimizationProblem.start_values`). Bounds over several decades need logarithmic start points: uniform ones lie almost all in the top decade, and on the fits of the HCTZ example 25 to 30 % of the uniform starts reached the optimum against 60 to 70 % of the logarithmic ones. `START` starts every run from the start values, to improve a known solution; one run is then enough for the local optimizer. Setting `problem.x0` changes the start values of a problem, also after it was initialized.
- `seed`: the seed of the start points and of the populations; `None` draws one.
- `n_cores`: the threads of sbmlsim-core the runs and their evaluations run on, `1` by default, `None` all cores but one; `serial=True` runs on one thread whatever `n_cores` says. The result of a seed does not depend on the number of threads.
- `indices`: the runs of the fit which run, all `size` runs by default; every given run keeps its index, its start, its stream of differential evolution and its file, so the pieces of a fit are the runs of the whole fit.
- `timeout`: seconds per run; a run which runs out of time keeps the best parameters it reached and did not converge (`MaxTime`).
- `runs_dir`: a directory every run is written to as JSON as soon as it finishes, so an interrupted fit keeps its finished runs. `OptimizationResult.from_directory` reads them back.
- The fit runs in sbmlsim-core. Where the optimizer ran is recorded with the fit, `OptimizationResult.optimizer_of` (`engine`; `python` for a record of a fit of sbmlsim 0.57 or earlier whose optimizer ran in python, `mixed` for a result whose pieces did not all run in one place), which the overview of its report and the summary of a run of the kind name.

A run converged when its status is one of `sbmlsim_core.FIT_CONVERGED`, the statuses of SciPy's success: of least squares `SolverConverged` (`gtol`), `RelativeCostTolerance` (`ftol`), `RelativeParamTolerance` (`xtol`) and `RelativeCostAndParamTolerance`, of differential evolution `PopulationConverged`, the status of its population. A run stopped at a budget (`MaxEvaluations`, `MaxIter`, `MaxTime`) did not converge; an evolution stopped at its `maxiter` did not either, whatever its polish did, whose status is the `polish_status` of the run. A run reports its status as `status` and `message`, the number of its evaluations as `nfev`, and it has no trajectory of the cost of its steps: the engine answers with the cost of a run. A run of differential evolution starts from no point of its own, its `x0` is `None`.

Every evaluation of a problem runs in sbmlsim-core: `initialize` writes the problem as its document `fitproblem/1` (`sbmlsim.fit.problem_contract`, `OptimizationProblem.document`, built once), from which sbmlsim-core plans the requests of the fit, compiles the models of the fit and keeps the problem of the engine (`OptimizationProblem.core`, `sbmlsim.fit.core_problem`), whose residuals, cost, jacobian, evaluation of every mapping and curves of a report the problem answers with; a fit runs on a problem of the engine of its own, built from the same document. A fit evaluates in the engine core only: a problem of another engine is refused, and a simulation of another engine is verified with the runs of `Simulator`. A problem sbmlsim-core does not fit is refused when it is initialized, with the codes and the words of its gaps (`CoreProblemError`), e.g. a weight which is infinite, a measurement which is not positive under a logarithmic noise or a `Formula` which reads a `Custom` observable. A group which keeps the output of its simulation reads observable models and noise columns at the times of its data, a timecourse of it which reads a value per simulation reads the value of the run, and a group which keeps explicit output times and has a change between them outputs the time of the change for its timecourses and reduces its values per simulation without it, as sbmlsim 0.57 did. A parameter of equal bounds is evaluated at its value, e.g. for the report of stored parameters, and an optimization of it is refused, naming the parameter. The `Custom` observables of the experiments and the derived values of the hybridizations are functions of python, which sbmlsim-core asks the host for at every evaluation, also when it fits; the jacobian of a problem of derived values is the one of the finite differences.

A residual which is not finite, e.g. of the half-life of a `PK` observable without a terminal phase, fails the evaluation as a failed integration does: the residual is `1e3` and the cost is infinite, and the optimizers of sbmlsim-core step on the same residuals, so a run which starts there or a member of a population which lands there goes on. The failure residual is the same constant for every point, whatever the data: with absolute residuals of data of a large magnitude (e.g. concentrations in nM of thousands) it is smaller than the residuals of a valid point, so a trust region may be drawn toward a region where the simulation fails; the optimum of every run is evaluated again, and one which is a failed simulation has an infinite cost and did not converge. Such data is fitted with normalized residuals or with weights which bring the residuals near one. [Running a fit from the command line](#running-a-fit-from-the-command-line) shows `runs_dir` in use.

A run which fails with an error of its own, e.g. a hook of a hybridization which raises or an optimum which cannot be evaluated again, keeps its message in the result (the status `Failed`, an infinite cost, its start as its parameters), is stored as every run is and does not stop the other runs; a fit fails as a whole only for an error which is no run's, e.g. of its arguments. The failed runs are logged when the fit ends, a warning with their number and their messages; a fit none of whose runs reached a finite cost is an error naming the failures (`OptimizationResult.failed`, `failed_runs` and `failure_message`), and its result lists the failed runs with their messages under `failed_runs` of `optimization_result.json`. The command line of a fit (`fit_cli`) then writes `optimization_result.json` and its TSV next to the runs instead of a report and exits with 3, and the kind `fit` of the run layer writes its records and fails with 3, the code of a failed analysis, without the analyses, the report or the adoption which would have followed.

A fit which is interrupted (Ctrl-C) stops at the next iteration of its optimizers and keeps the runs which finished, its result carries `interrupted`; an interrupt before a run finished is an interrupt and no result. While the runs go on, the console shows how many are done and an estimate of the total time.

### Draws of distrib

A model with draws of distrib in its initial assignments, e.g. `k = normal(1, 0.1)` (see [Draws of distrib](simulation.md#draws-of-distrib)), draws them in a fit from the `draw_seed` of the problem, `OptimizationProblem(..., draw_seed=7)` or `FitDefinition(..., draw_seed=7)`, an integer in `[0, 2^64)` and separate from the `seed` of the start points. Simulation `i` of the problem (a condition of sbmlsim-core) draws from `child_seed(draw_seed, i)` of sbmlsim-core, the same at every evaluation, in every run, in the report and in the analyses of the problem, so the cost is a function of the parameters alone and a fit of the same `draw_seed` and `seed` gives the same runs. The seeds of the simulations of the experiments draw nothing in a fit. A problem of a model with draws and no `draw_seed` is refused when it is initialized (`CoreProblemError`), naming the draws and `draw_seed`.

A parameter of the fit can be a parameter the draw reads, e.g. the mean `mu` of `k = normal(mu, 0.1)`: the fit moves the distribution, and every simulation draws `k` from it with the uniform number of its child seed, so the cost is smooth in `mu`. The drawn value itself, `k`, is no parameter of a fit: a problem with a parameter of the target of a draw is refused when it is initialized, naming the parameter, the draw and the parameters the draw reads. A value which follows a draw, e.g. `kd = 2 * k`, is fitted as any value of an initial assignment, the value of the parameter replaces it in every simulation; it has no value as loaded (see [Draws of distrib](simulation.md#draws-of-distrib)), so its parameter starts from its `start_value`, which it requires. The same holds for a fixed value of an adopted fit (`fixed_values`): a fixed value of a value which follows a draw is set, one of the target of a draw is refused. The target of a draw includes the concentration `[S]` of a drawn species `S`. A [PEtab export](petab.md#draws-of-distrib) carries the `draw_seed`.

## Results and parameter sets

The `OptimizationResult` holds every run: `df_fits` is a table with the cost, the parameters and the message of every run, the best first, and `df_traces` the cost of every step of the runs of a record whose optimizer ran in python (sbmlsim 0.57 or earlier), empty for a fit of sbmlsim-core. It is saved with `to_json` and `to_tsv`, read with `OptimizationResult.from_json`, and `OptimizationResult.combine` merges the results of several fits.

A report is made from parameter sets. `fit.parameter_set()` is the best one and `fit.parameter_sets(size=n)` the `n` best, as `ParameterSets`, which you can store and read back as JSON:

```python
from sbmlsim.fit import ParameterSets

parameter_sets = fit.parameter_sets(size=2)
parameter_sets.to_json(Path("parameters.json"))
print(ParameterSets.from_json(Path("parameters.json")).to_df())
```

```text title="Output"
      parameter  unit  hctz_patel_0  hctz_patel_1
0   Ka_dis_hctz  1/hr      0.304800      0.304798
1  KI__HCTZEX_k  1/ml      0.005028      0.005028
```

A parameter set has the values, their units, the cost and its origin. `problem.parameter_set_model()` is the set of the values in the model, the natural reference to compare a fit with. The values of a set are converted to the units of the problem; an incompatible unit raises a `ValueError`.

## Report of a fit

A `FitReport` is made from a problem, its settings and one or more parameter sets. It does not need the fit, so you can report stored parameters later, or compare several sets in one report: every set is a column of the tables and a curve in the figures, and the first set is the reference.

```python
report = FitReport(problem, settings, ParameterSets.from_json(Path("parameters.json")))
```

`FitReport.from_optimization_result(problem, fit)` is the shortcut for a finished fit: it takes the settings from the result and adds the figures of the runs. `with_model=True` adds the values of the model as a reference set, so the report shows what the fit changed. `report.create(output_dir, name)` writes a folder with:

- `index.html`, an interactive page with the methods, the results and the figures of the fit, with search, filters by kind of data, sortable tables and figures whose legend entries toggle their curves and whose points are read out under the pointer (the script `figures.js` beside it). It works offline and can be archived or sent with `figures.js` and the specs in `plots/`; without them the figures are static.
- `report.pdf` with its sources `report.typ` and LaTeX (`report.tex` for `\input` in a manuscript, `report_standalone.tex`), and `references.bib`. Typst compiles the PDF, no LaTeX installation is needed; if it fails, the page says why and everything else is written.
- the figures in `plots/`: the optimization runs (the waterfall of their costs, and the traces of the cost of their steps for a record whose optimizer ran in python), goodness of fit, Bland-Altman plot, a figure per fit mapping with the data and the simulation, linear and logarithmic, and with an identifiability analysis the profiles: the figure of all profiles in pages of at most 15 profiles, `profiles`, `profiles_2` and so on, and a figure `profile_<pid>` per profile. The logarithmic panel of a mapping whose data have no positive value, e.g. changes from baseline which fall below it, starts below its smallest positive prediction, and an axis whose data are all equal is widened around them. Every figure is a chart of the renderer of sbmlsim-core, saved as `svg` (or `png` with `image_format="png"`) with its spec as `json` and the script of its spec as `<name>.spec.js` beside it, and `index.html` shows the SVG, whose spec `figures.js` loads when the figure comes near the viewport and draws as an interactive figure; the figures of the report document are written as `png` as well, which LaTeX includes, at `create(png_dpi=300)`. A PNG has at most 64 Mpx, the limit of an image of the renderer: a figure which would be larger at its resolution is drawn at the largest resolution within it, with a warning, and its SVG and spec are the whole figure (`sbmlsim.report.figures.png_resolution`).
- `report.txt`, `parameters.json`, the metrics as TSV (`metrics.tsv`, `metrics_mappings.tsv`, `metrics_observables.tsv`, `datapoints.tsv`), and the records of the fit (`optimization_result.json`, `fisher.json`, `fisher.tsv`, `identifiability.json`, `posterior.json`, `posterior.tsv`, `posterior_sample.json`, `posterior_sample.tsv`) where the report has them.

The methods describe only what the fit used: the parameters, the data per kind, the objective (the weighted least squares, or the negative log-likelihood with the noise models of the data and, for the posterior, the priors and their correlation), the optimizer and its options, the identifiability analysis, the posterior, its sampling and the provenance. The references are those it cites, see [References](references.md).

The goodness of fit and the Bland-Altman plot have one panel per kind of data, training, validation and outliers, with the points colored by study. The Bland-Altman plot shows the ratio of prediction and measurement against their mean, with the bias and the limits of agreement of the training data as fold factors. Both draw this band from the training data in every panel, so the validation data and the outliers are read against what the fit agrees to. Data points which are zero or negative have no ratio and are not drawn, and the title of a panel states the points drawn of all. A report whose training data have fewer than two points with a ratio, e.g. changes from baseline which are all negative, has no band: the figures draw no bias and no limits of agreement rather than a ratio of no data.

The figure of a fit mapping has the goodness of fit and the Bland-Altman plot of its points below its curves. The axes carry the unit of the data of the mapping. The agreement of data with a ratio is the ratio, with the band of the training data. Data with negative values, e.g. changes from baseline, have no ratio, and neither do data whose predictions are all zero: their figure shows the predictions against the data on linear axes and the difference `f(x) - y` against the mean `(f(x) + y) / 2`, with the bias and the limits of agreement `bias ± 1.96 SD` of the points of the mapping in the unit of the data. A value of zero, e.g. a concentration before the dose, has no ratio and is left out of the ratio of the other points.

`FitReport` takes further options:

- `mapping_figures=False` leaves out the figures of the fit mappings, a figure per mapping, which are milliseconds each.
- `groupings=[Grouping.by("tissue")]` (from `sbmlsim.fit.evaluation`) adds figures and metrics per group of a column of the data points, e.g. a field of the metadata. `Grouping.of_subsets("route", Subset("oral", is_oral), ...)` groups by named filters.
- `error_bars=True` draws the standard deviations of the data, `color_by="tissue"` colors the points by a column instead of the study.
- `context=ReportContext(title=..., description=..., parameter_descriptions=...)` (from `sbmlsim.fit.methods`) sets the title of the report and the text about the fit.
- `identifiability=` and `fisher=` add the results of the [identifiability](identifiability.md) analysis, `posterior=` the section of the [Laplace posterior](uncertainty.md#the-posterior-of-a-fit) and `sample=` the section of the [samples of the posterior](uncertainty.md#sampling-the-posterior) by Markov chain Monte Carlo.

To report a stored fit, `report_from_records(definition, directory, opid=...)` of `sbmlsim.fit.cli` reads the records of a report folder (`parameters.json`, `optimization_result.json`, `identifiability.json`, `fisher.json`) and returns the `FitReport`. It uses the settings the fit ran with and warns if the definition has changed since.

## Metrics

`FitMetrics(problem, parameter_set)` computes the metrics of a parameter set on an initialized problem, and `report.metrics(parameter_set)` does the same for a set of a report; sbmlsim-core computes the tables of the data points, of the mappings and of the kinds from the document of the problem, once per set, and refuses the metrics of a set whose evaluation fails, naming it. The table of the data points uses the names of population pharmacokinetics: `DV` is the measured value, `IPRED` the prediction, `IRES` the residual `DV - IPRED`, `NRES` the residual divided by the mean of its curve, and `IWRES` the weighted residual of the cost.

```python
columns = ["mapping", "kind", "n", "NRMSE", "GMFE", "AFE", "within_2fold"]
print(report.metrics(fitted).mappings_df()[columns].round(2))
```

```text title="Output"
           mapping        kind   n  NRMSE  GMFE   AFE  within_2fold
0        fm_25_tab    training  11   0.15  1.29  0.98         90.91
1  fm_25_tab_urine    training  10   0.14  1.09  1.07        100.00
2        fm_50_tab  validation  11   0.16  1.30  0.93         90.91
3  fm_50_tab_urine  validation  10   0.23  1.17  1.14        100.00
```

- `MSE`, `RMSE` and `R2` are computed from the values as they are, so curves with large values dominate them. R² is `NaN` for fewer than two points.
- `NRMSE` is the root mean square of `NRES`, so every curve counts the same whatever its magnitude.
- `RMSE_w` is the root mean square of `IWRES`, i.e. what the fit minimizes: the cost of the training data is `0.5 * n * RMSE_w**2`.
- `GMFE` (geometric mean fold error), `AFE` (average fold error, the bias: below 1 when the model predicts too low) and `within_2fold` are the usual criteria of pharmacokinetic predictions. `within_2fold` is the percentage of points within twofold of the data, `0.5 <= IPRED / DV <= 2`. Only points with a positive value and prediction count for them.
- `within_1sd` and `within_2sd` are the percentages of points within one and two standard deviations of the data.
- `AIC` and `BIC` compare models fitted to the same data; only their differences mean something.

The functions of `sbmlsim.fit.metrics` also work on plain arrays, e.g. `within_fold(data, predictions, fold=2.0)` and `rmse(residuals)`. `summary_df()` has one row per kind of data, `mappings_df()` one per fit mapping and `observables_df()` one per observable, e.g. plasma and urine. There is no row over all data, which would pool the data the fit was fitted to with data it dropped. A report writes these tables as TSV.

## Variability and the predictive check

A fit predicts every curve with one subject, the typical subject of its study group, while the subjects of a study differ from each other. `Variability` (from `sbmlsim.fit.variability`) declares how: a relative distribution per target, e.g. `LogNormal(cv=0.3)`, a factor with the median 1 and a coefficient of variation of 30 %. A subject has every target at its factor times the value its simulation gives the target, the value of the study group, of a fitted parameter or of the model, so the inputs of the studies stay as they are and the subjects vary around them (`problem.predictions(x, factors={...})`). `Covariance`s of [the uncertainty](uncertainty.md#covariances) correlate the factors, e.g. the omega matrix of the logarithms with `scale="log"`. The studies differ as well, in their populations, assays and protocols: `between=Variability(...)` is the variability between the studies, a factor per target which all subjects of a study share and multiply with their own.

`predictive_check` evaluates the mappings for many subjects and compares every data point with the distribution of its prediction over them. A data point of `N` subjects, the count of a group, is a mean, so it is compared with the means of virtual groups of `N` subjects (the geometric mean for data with a geometric standard deviation); a point without a count is one subject. The quantiles of the distribution are the band of a visual predictive check, and the coverage is the share of the data inside the outer quantiles, about 90 % for a model whose variability is the one of the data. With a variability between the studies the subjects of a parameter vector are `studies` studies of `n_subjects` subjects each, and a virtual group is drawn from one study. Given several parameter vectors, e.g. draws of the uncertainty of the fit, the studies and their subjects are nested in them and the distributions pooled. The factors of the subjects and the members of the groups are drawn by sbmlsim-core from the seed (its Sobol' sequence and xoshiro256++, the groups of every mapping, size of a group and study on a stream of their own), the same on every platform; up to sbmlsim 0.54.0 they came from scipy and numpy, so a seed gives other subjects and groups than in those releases:

```python
import numpy as np

from sbmlsim.fit.variability import Variability, predictive_check
from sbmlsim.simulation.sampling import LogNormal

variability = Variability(
    {"Ka_dis_hctz": LogNormal(cv=0.5), "KI__HCTZEX_k": LogNormal(cv=0.3)},
    between=Variability({"KI__HCTZEX_k": LogNormal(cv=0.2)}),
)
x = np.array([fitted.values[pid] for pid in problem.pids])
check = predictive_check(problem, x, variability, n_subjects=16, studies=8, seed=1)
print(check.points[["mapping", "x", "N", "DV", "q5", "q50", "q95", "inside"]].head(4))
print(check.coverage_by_mapping().round(2))
```

```text title="Output"
     mapping      x   N        DV        q5       q50       q95  inside
0  fm_25_tab   30.0  12  0.000077  0.000118  0.000150  0.000193   False
1  fm_25_tab   60.0  12  0.000241  0.000223  0.000288  0.000368    True
2  fm_25_tab   90.0  12  0.000329  0.000268  0.000351  0.000441    True
3  fm_25_tab  120.0  12  0.000359  0.000277  0.000366  0.000453    True
  experiment          mapping   n  coverage
0  Patel1984        fm_25_tab  11      0.91
1  Patel1984  fm_25_tab_urine  10      0.60
2  Patel1984        fm_50_tab  11      0.91
3  Patel1984  fm_50_tab_urine  10      0.50
```

The subjects alone give the mean of 12 subjects a band of about a third of the one of a single subject, the variability between the studies widens it. Here the bands hold 91 % of the points of the plasma and 60 % of the points of the urine; the first point of the plasma lies below its band. The scatter of the means of the studies is the variability of their subjects and between them plus the error of the measurements and of the model, so a low coverage says that the declared variability does not explain the data, or that the typical predictions are biased. sbmlsim-core runs the check from the document of the problem: the subjects of every vector are one batch of the simulations of the chosen mappings (`indices`, and of no other mapping) on the threads of the engine (`workers`), so a check costs `n_subjects` times the vectors evaluations of those mappings and does not depend on the number of threads. A subject whose simulation fails is counted in `check.failed` and has no prediction, and a typical subject which fails is refused. `check.points` has a row per data point with its band, the prediction `PRED` of the typical subject and whether the point is inside; the predictions of the subjects themselves are no part of the answer of sbmlsim-core.

## Identifiability

A fit always returns numbers, but the data may not determine them. The profile likelihood and the Fisher information answer how well each parameter is determined, see [Identifiability](identifiability.md).

## Running a fit from the command line

Most of a fit is the same for every model, so `sbmlsim.fit.cli` provides it and a model only defines its fits. A `FitDefinition` is everything a fit needs: a function which returns the mapping collections, the parameters, the paths and the settings. `run_fit` builds the problem, runs it and records its provenance; with `output_dir` every run is written to `<output_dir>/<opid>/runs`:

```python
from sbmlsim.fit.cli import FitDefinition, run_fit
from sbmlsim.fit.result import OptimizationResult


def urine_collections() -> dict[str, list[FitMappingCollection]]:
    """Select the data of the fit."""
    return selection.collections


definition = FitDefinition(
    mapping_collections=urine_collections,
    parameters=problem.parameters,
    base_path=HCTZ_PATH,
    data_path=DATA_PATH,
    settings=settings,
)
fits = run_fit(definition, opid="hctz_urine", size=2, seed=1, output_dir=Path("fits"))

recovered = OptimizationResult.from_directory(Path("fits/hctz_urine/runs"))
print(recovered.size, "runs read back")
provenance = recovered.provenance
print("versions:", ", ".join(provenance.versions))
print("checksums of", len(provenance.files), "files")
```

```text title="Output"
🚀 Optimization ────────────────────────────────────────────────────────────────

🎛 Parameters (2) ───────────────────────────────────────────────────────────────
parameter      start   lower   upper   unit
───────────────────────────────────────────
Ka_dis_hctz    -       0.01    10      1/hr
KI__HCTZEX_k   -       1e-05   1       1/ml
runs                2
workers             1 (threads of sbmlsim-core)
converged           2/2 runs
best cost           1.09898
2 runs read back
versions: python, sbmlsim, sbmlsim-core, scipy, numpy
checksums of 10 files
```

The provenance records the arguments and seeds of the fit, the versions of python, sbmlsim, sbmlsim-core, SciPy and NumPy, the git revision of the model repository, and the SHA-256 checksums of the models and data files. It is stored in every run and in the result, and the report shows it. `run_fit(strategy=OptimizationStrategy.SINGLE)` fits every experiment on its own instead of all together. A `FitRun` creates its report with `report()`, its identifiability analyses with `fisher()` and `identifiability()` and the Laplace approximation of its posterior with `posterior()`.

`fit_cli` and `report_cli` turn a dictionary of definitions into command line tools. `examples/hctz_fitting/fitting/fitting.py` defines the fits of the HCTZ model and calls `fit_cli`; `run_report.py` calls `report_cli`:

```bash
# fit the PK data with 10 runs on 4 cores
python -m examples.hctz_fitting.fitting.fitting --subset=PK --runs=10 --cores=4 \
    --seed=1234 --method=LSQ --strategy=ALL --name=PK_LSQ_ALL

# report a finished fit again, or compare the parameters of two fits
python -m examples.hctz_fitting.fitting.run_report results/fit/<fit id>/parameters.json
python -m examples.hctz_fitting.fitting.run_report run1/parameters.json run2/parameters.json
```

Every fit gets an id when it starts, `<problem>_<date>_<time>__<hash>`, e.g. `PK_20260908_144538__ea1ff`, which names its result and its report folder. `sbmlsim.fit.result.fit_subset` reads the problem back from an id and `fit_date` its day. Both tools take `--no-mapping-figures` for a fast report and `--group-by tissue` for the groupings of the report; `--help` lists all options.

## Adopted fits

The fits of a [project](project.md) whose parameters the model uses are its adopted fits, one per subset. The `fit` kind of the [run layer](run.md#fit) adopts a fit with `adopt`, together with `identifiability`: it writes the record of the fit, its parameters, profiles, Fisher information and report (`sbmlsim.fit.records.adopt_fit`), into `fits/<fit id>` of its output and `adopted.json` with the fit adopted for its subset, which a person commits into the directory of the fit records of the project, `fits_dir`. `Project.fit_records()` reads the records (`AdoptedRecords`): the fitted value of every parameter with its uncertainty, `ParameterUncertainty`, the confidence interval of the profile likelihood (the Fisher information for a parameter without a profile), the standard error of the Fisher information and the distribution of its draws as a formula of distrib, `lognormal(mu, sigma, lower, upper)` on a logarithmic scale, `normal(...)` on the linear one and `uniform(lower, upper)` for a profile open on both sides. A profile interval which collapsed onto the value gives no distribution, and the parameter keeps its value. A fit whose profiles found a better optimum beyond the threshold of the confidence intervals did not converge (`not_converged`, see [Identifiability](identifiability.md#what-you-get)), and adoption refuses it with an error which names the better optimum: the profile, the value and the cost. The `adopt` kind, the `fit` kind with `adopt` (which writes the records of the fit first) and `adopt_fit` (`NotConvergedError`) all refuse it. A factory gives a parameter of the model its value and its uncertainty with `fit_records().parameter("k", unit=U.per_min)`, the keyword arguments of a `Parameter` of sbmlutils; `sbmlsim.simulation.sampling.parameter_distributions` reads the distributions back from the SBML and `uncertainty_dimension` draws them into a dimension of a scan.

A fit of one subset keeps the adopted fits of the other subsets fixed at the values of their records: its problem simulates them as pre-initialization changes (`fixed_values` of `OptimizationProblem`, values of the document of the problem which sbmlsim-core sets before the initialization of every simulation), whatever the models hold, so the order of an adoption and of the factory does not matter, and a model which holds other values, because the factory has not run since an adoption, is named in a warning (`sbmlsim.fit.project_fits.stale_values`). The fit records these fits and their values in its provenance and its report names them (`record_adopted`); a problem built from the records of a fit (its report, profiles, Fisher information and PEtab problem, `problem_of_records`) keeps the values the fit kept fixed, and the credibility evaluates every adopted fit with the adopted fits of the other subsets now, the model the assessment is about; `start` starts least squares from a point, a finished fit or an adopted fit, which the plan resolves into the point; the plan of a fit refuses bounds which let a remainder `1 - a - b` of a model become negative. The kind `adopt` adopts a fit which finished without `adopt`. `sbmlsim.fit.project_fits` has these functions for a script of its own, `report_context` and `records_context` of `sbmlsim.fit.cli` the context of the report of a fit of a project, and the `report` kind with `adopted` reports the adopted fits from their records.

## Records of an earlier version

The readers of the records of a fit (`optimization_result.json` and the files of its runs, `parameters.json`, `identifiability.json`, `fisher.json`, `posterior.json`) read the schema of this version only and refuse a record which lacks one of its fields, naming the field: a record of sbmlsim 0.62 or earlier without `count_weighting` in its settings or with `variable_step_size`, without `optimizer_of`, a parameter set without `units`, `cost` or `provenance`, a Fisher information without its decomposition, profiles without `profiles_of`. Such a record is rewritten once, in place, with `python -m sbmlsim.run migrate` (the function `sbmlsim.fit.records.migrate`), which writes every field with the value the readers of sbmlsim 0.61 read for it and keeps every number of the record:

```bash
python -m sbmlsim.run migrate fits/PK_20261031_131420__650bf   # one record
python -m sbmlsim.run migrate fits --dry-run                    # every record below, writing nothing
python -m sbmlsim.run migrate fits/MP_... --count-weighting row # a fit which weighted every row
```

The count weighting of settings without one is `smallest`, the rule of sbmlsim 0.59 and earlier; a fit which weighted every row with its count (`row`) is migrated with `--count-weighting row`, and a record which names another rule than the given one is refused. Where the optimizer and the profiles of a record without a place ran is `python`, the only place before sbmlsim 0.28, and the decomposition of a Fisher information is computed as its readers computed it. `variable_step_size`, a setting of roadrunner which set nothing in sbmlsim-core, is dropped from the settings, and a parameter set without its units, cost or provenance gets none. The names of the engines which left are dropped: `engine` of the optimizer arguments of a run (`core` or `sbmlsim-core`, which `optimizer_of` states) and the arguments `engine`, `engine_fit`, `engine_profiles` and `jit_optimization` of the provenance; a record of another engine (`roadrunner`, `copasi`, `amici`) or of `engine_fit: false` is refused. A record which cannot be migrated (settings without `parameter_scale`, which the readers read in two ways, or a `scan_timeout` of a limit) is refused naming the file and the field before anything is written. A rewritten file keeps the text of every value the migration does not change, e.g. the trajectories of a differential evolution which a record holds as compact lines, and the order of its keys, the added keys after them, so it differs from the file it was read from by the fields the migration changed only and every number keeps its text; the fields it writes get the indentation of the file (a value of one line, e.g. a compact array, stays on one line), escape the characters which are not ASCII when the file does, and the final newline of the file is kept. A rewritten text which does not read back as the migrated record is refused before anything is written. A second run changes nothing. A profile likelihood of a fit which did not converge, written by sbmlsim 0.74 or earlier with intervals collapsed onto the fitted values and the class `identifiable`, is migrated to the class `not_converged` without intervals. Its costs and values are kept. The command prints `did not converge: <file>` for every such profile likelihood, also with `--dry-run` and also once it is migrated. An adopted record of such a fit is still read, with a warning: its parameters have no confidence interval and no distribution. A run of the run layer whose spec or stored records use a removed field is not resumable: migrate its records or run it again.

## PEtab

A fit can be exchanged with the tools of the PEtab ecosystem as a PEtab v2 problem, which `sbmlsim.fit.petab_v2` writes and reads, see [PEtab](petab.md). A fit with neural networks is a problem of [PEtab SciML](petab_sciml.md). `sbmlsim.fit.petab_omex` packages a problem as a COMBINE archive.
