# PEtab

[PEtab](https://petab.readthedocs.io) is a table based format for parameter estimation problems of systems biology models. `sbmlsim.fit.petab_v2` writes a fit of `sbmlsim` as a PEtab v2 problem and reads a PEtab v2 problem into a fit. With it you can hand a fit to other tools of the PEtab ecosystem, and fit problems from others, such as those of the [benchmark collection](petab_benchmark.md), with `sbmlsim`.

Problems that combine a model with neural networks use the extension PEtab SciML, see [PEtab SciML](petab_sciml.md). The [PEtab Test Suite](petab_testsuite.md) checks that the reader follows the standard.

You can fit a PEtab v2 problem without installing anything: the [PEtab dashboard](https://matthiaskoenig.github.io/sbmlsim-core/petab_app/) of sbmlsim-core opens a problem in the browser, links its tables, fits it with the engine of `sbmlsim` and draws the plots of the fit, on one of its example problems or on a problem of your own. Its page in the documentation of sbmlsim-core is [PEtab in the browser](https://matthiaskoenig.github.io/sbmlsim-core/petab_dashboard/) (`docs/petab_dashboard.md`).

## Writing a fit as PEtab

`to_petab` writes the YAML file of the problem, its tables and its models into a directory and returns the path of the YAML file:

```py
from pathlib import Path

from sbmlsim.fit.petab_v2 import to_petab

yaml_file = to_petab(problem, Path("results") / "petab", settings=settings)
```

`problem` is an `OptimizationProblem` and `settings` its `FitSettings`, as in [Parameter fitting](fitting.md). By default the parameters are written with their start values. To write the result of a fit instead, pass `parameter_set=` with a `ParameterSet`. A problem read back from the files then starts from the fitted values. The problem you export is not changed.

Next to `problem.yaml` the export writes a `README.md`, which describes this problem in words: the fit and the values it starts from (`origin=`, e.g. `"the best parameters of the fit PK_..."`), its settings and parameters, the files, the data which is written and the data which is not (the excluded data, the kinds which are not written and the mappings PEtab cannot express, each by name), every gap of the problem with what it means for a tool other than `sbmlsim`, the measurements at the time of a change and how the problem is read back. The README has no time and no path of the machine, so the same problem writes the same file; `readme=False` leaves it out.

This is how the parts of a fit end up in PEtab:

| `sbmlsim` | PEtab v2 |
| --- | --- |
| the model of a task | a model in `model_files`, each SBML file once |
| a `FitMappingCollection` whose mappings share a simulation | one experiment, with the id of the collection |
| a collection over several simulations, e.g. the doses of a study | one experiment per simulation, numbered after the collection |
| the pre-initialization changes of a `Simulation` | the condition of the first period of the experiment |
| a time of a `Change` | a period of the experiment, with the changes as its condition |
| a `SteadyState` | the period at `time=-inf` |
| a fit mapping | an observable; a selection like `[S1]` becomes math of the model |
| the reference data of a mapping | the measurements of its observable; their standard deviation is the noise parameter |
| a `FitParameter` | an estimated parameter, with its bounds and start value |

The training data, the validation data and the outliers are all written, and the kind of each mapping goes into the `sbmlsim` extension. Data marked `excluded` is left out.

## The training and the validation problem

A tool of PEtab fits every measurement of a problem, so a problem with the validation data and the outliers is not the fit for it. `to_petab_problems` writes a fit as two problems instead:

```py
from sbmlsim.fit.petab_v2 import to_petab_problems

exporters = to_petab_problems(
    problem, Path("results") / "petab", settings=settings, parameter_set=parameter_set
)
```

| problem | directory | data | parameters |
| --- | --- | --- | --- |
| training | `training/problem.yaml` | the training data, which the fit optimizes | estimated, starting from the values of the fit |
| validation | `validation/problem.yaml` | the validation data, which the fit does not optimize | not estimated (`estimate=false`), at the values of the fit |

The outliers are in neither problem and the excluded data is no part of the fit; the README of each problem lists them by name and names the other problem. A fit without validation data has the training problem only. PEtab v2 has no collection of problems in one YAML file, which PEtab v1 had (`problems`), so the two are problems with their own files.

The validation problem checks the fit on data it was not fitted to, so it estimates nothing: its nominal values are the values of the fit, which every PEtab tool simulates it with, e.g. for the log-likelihood of the validation data. A problem which estimated them would fit the validation data, i.e. be another training problem. The bounds are kept. The extension says what a problem is of its fit (`role`: `fit`, `training` or `validation`), and `sbmlsim` reads a validation problem as the parameters of the fit at these values with the validation data as the data of its objective, so the cost of the problem it reads is the cost of the validation data:

```py
import numpy as np

problem, settings = from_petab(
    Path("results") / "petab" / "validation" / "problem.yaml"
)
problem.initialize(settings)
x = np.asarray(problem.x0, dtype=float)
cost = problem.cost_least_square(problem.to_scale(x))
```

`PetabExporter(problem, role="training")` and `role="validation"` write one of them.

The run layer writes the two problems with the kind `petab` (`petab/training` and `petab/validation`, see [Run](run.md)), and the command `run_petab` of pkpdsim writes them for every adopted fit of a model.

## Mappings PEtab cannot express

A fit mapping which compares a value per simulation, e.g. a PK parameter, or values over a dimension of a scan with data, a mapping whose task is a scan, a timecourse over something else than the time, a timecourse of an observable of the experiment which reduces over the time (`max`, `min`, `mean`, `at`) or reads a `PK` or a `Custom` observable, and a mapping whose simulation sets a parameter of the fit, of a noise formula or one which a network of a hybrid model makes a row of the parameter table have no representation in PEtab (the gaps `scalar-observable`, `scan-task`, `x-observable`, `experiment-observable` and `condition-parameter`, `gaps.MAPPING_GAPS`). PEtab does not allow an id in both the parameter table and a condition, so the experiment of such a simulation cannot be written. An observable of the experiment which is a formula of selections and of other such formulas is written as its formula, converted into the unit it declares. By default the export raises and names them, so a caller of the library does not lose data without asking for it. With `unsupported="skip"` it writes the problem of the other mappings and names the left out ones by their gap in the log, in `skipped` of the extension and in the README:

```py
to_petab(problem, Path("results") / "petab", unsupported="skip")
```

The problem which is written is then the fit without these mappings. The kind `petab` of the run layer skips by default (`unsupported: skip`): the analysis of a model should not fail because a mapping of its fit is a PK parameter. A gap of the whole problem, e.g. a change which PEtab cannot assign, raises in either mode.

Selections need translating, because PEtab has none. In `sbmlsim`, `S1` is the amount of a species and `[S1]` its concentration. In PEtab math, the identifier of a species means its amount if `hasOnlySubstanceUnits=true` and its concentration otherwise. The exporter converts between the two, e.g. the concentration of an amount based species becomes `S1 / compartment`, and a formula value like `[S] + 5` is written as `S + 5`. A condition can only assign an identifier, so a change that sets the concentration of an amount based species (or the amount of a concentration based one) cannot be written and the export raises.

A parameter that is estimated separately for parts of the data (see [Parameter fitting](fitting.md)) is written as a condition that assigns the model entity the value of the estimated parameter. The python selector that chose the parts is not written; the problem stores which fit mappings it chose, and reading it back selects the same mappings by id.

## Reading a PEtab problem

`from_petab` reads a problem and returns an `OptimizationProblem` and the `FitSettings` to run it with:

```py
from pathlib import Path

from sbmlsim.fit.petab_v2 import from_petab
from sbmlsim.fit.runner import run_optimization

problem, settings = from_petab(Path("results") / "petab" / "problem.yaml")
opt_result = run_optimization(problem=problem, settings=settings, size=5, n_cores=4)
```

The reader builds a `SimulationExperiment` from the tables: the models of the problem are its models, each experiment is a timecourse simulation, and each observable is a fit mapping with its measurements as data. You get one `FitMappingCollection` per experiment. A fit mapping is named after its observable, or `<observable>_<experiment>` when the observable is measured in several experiments. `PetabReader` (with `PetabReader.from_yaml`) gives access to all parts.

Some things to know about reading:

- `sbmlsim` reads PEtab v2 only, a problem of PEtab v1 raises. Convert it first: `sbmlsim.fit.petab_v2.conversion.convert_v1(yaml_file, output_dir)` runs `petab.v2.petab1to2` and converts tables of reference simulations of PEtab v1 with it, which is how the [test suite](petab_testsuite.md) and the [benchmark collection](petab_benchmark.md) read their problems of PEtab v1.
- PEtab v2 has no scale of a parameter. A parameter without one in the `sbmlsim` extension is searched in `FitSettings.parameter_scale`, unless its lower bound is not positive: a parameter which the problem estimates as its logarithm, e.g. `log10_k_phos` with the bounds `-5` and `5`, is searched on the linear scale.

- A problem with the `sbmlsim` extension gets the settings it was written with. A problem without it gets the default `FitSettings`, except that a measurement at the time of a change is compared with the state after the change, as PEtab defines it (`data_at_change=DataAtChangeType.AFTER`, see [Data at the time of a change](fitting.md#data-at-the-time-of-a-change)).
- An observable that is the identifier of a model entity becomes the selection of that entity, with its unit. Any other observable is read as an `ObservableModel` (`sbmlsim.fit.objects`): the formula over the selections of the model, evaluated on the simulation at the measurements. `log` is the natural logarithm and a concentration based species is its concentration `[S]`. The `observableParameters` of a measurement fill the placeholders. The model itself is not changed.
- Models the reader generates, e.g. a model with neural networks, are written next to the source model. Pass `derived_dir=` to `from_petab` or `PetabReader.from_yaml` to write them to another directory, e.g. when the source directory is read-only.
- The experiment class the reader builds can be pickled, so a problem you read is pickled into the workers of a pool like any other.
- A fit written and read back comes back as one collection per simulation rather than the collections it was defined with. It is the same fit of the same data.
- When the `sbmlsim` extension carries a simulation, the reader keeps its units and output grid and compares it with the periods and conditions of the tables. If they disagree, it warns, names the experiment, the conditions and what differs, and uses the extension. After editing the tables by hand, update the extension too, or remove the `simulation` of that experiment from it.

## What PEtab does not express

An `sbmlsim` fit carries more than the PEtab tables: the units of everything, what the fit does with each part of the data, how residuals are weighted. Whatever the tables cannot hold goes into the `sbmlsim` extension, a block in the YAML file that other tools ignore. That is why a problem written and read again by `sbmlsim` is the fit it started from.

The extension is marked `required`, because its settings define the objective `sbmlsim` optimizes. A tool that does not know `sbmlsim` therefore rejects the problem instead of quietly fitting the same data with another objective. If you want other tools to fit the problem, write it with `to_petab(..., required_extension=False)`. They then optimize the objective PEtab defines, which is a different fit of the same data.

To see what a problem loses before you write it, list its gaps:

```py
from sbmlsim.console import console
from sbmlsim.fit.petab_v2 import gaps_of_problem, gaps_table

problem.initialize(settings)
console.print(gaps_table(gaps_of_problem(problem)))
```

The full catalogue is `sbmlsim.fit.petab_v2.gaps`. Each gap has one of three kinds:

- **extension**: PEtab has no place for it and the extension carries it, e.g. the units, the fit settings, the kind of every mapping, the output grid, the metadata of a curve and the integrator settings. This includes the scale the optimizer searches in: PEtab v2 removed the `parameterScale` column, so bounds and start values are written on the linear scale. Another example is `measurement-at-change`: by default `sbmlsim` compares a measurement at the time of a change with the state before the change, while other tools compare it with the state after. The export logs these measurements, and `gaps.measurements_at_changes` lists them per mapping.
- **lossy**: the information is transformed. A fit of weighted least squares, the default of a fit defined in python, does not use the noise model and the priors of PEtab, and an estimated noise parameter does not change its cost; a fit of `ObjectiveType.LIKELIHOOD` or `POSTERIOR` minimizes them as PEtab defines them, see [The objective](fitting.md#the-objective). The weights of `sbmlsim` are not the standard deviation PEtab uses. The reader builds one simulation experiment for the whole problem, so a task selects the observables of the whole problem (gap `selections`), which changes the cost of the HCTZ example by `7e-6` after a round trip.
- **unsupported**: the export raises and names the experiments and mappings, or, for a gap of a mapping and with `unsupported="skip"`, leaves the mappings out, see [Mappings PEtab cannot express](#mappings-petab-cannot-express). This covers an observable that is a python function, a mapping whose x is not the time (`x-observable`), a mapping that compares values per simulation or over a scan dimension (`scalar-observable`), and a task that is a scan (`scan-task`).

## The log-likelihood

PEtab defines the objective as the likelihood of the measurements under a noise model. A fit of `sbmlsim` minimizes it with `FitSettings(objective="likelihood")`, or the posterior with the priors with `"posterior"`, which a problem read without the `sbmlsim` extension does by default; the default of a fit defined in python is the weighted least squares, see [The objective](fitting.md#the-objective). `sbmlsim.fit.petab_v2` calculates the log-likelihood and related values so you can evaluate a problem and compare a parameter set with the results of other tools, whatever the objective of the fit.

```py
from dataclasses import replace
from pathlib import Path

from sbmlsim.fit.petab_v2 import (
    chi2,
    from_petab,
    gradient,
    log_likelihood,
    log_prior,
    unnorm_log_posterior,
)

problem, settings = from_petab(Path("results") / "petab" / "problem.yaml")
problem.initialize(settings)

llh = log_likelihood(problem)  # at the nominal values
llh_fit = log_likelihood(problem, parameters=opt_result.parameter_set())
chi2_fit = chi2(problem, parameters=opt_result.parameter_set())
priors = log_prior(problem)  # by parameter id
posterior = unnorm_log_posterior(problem)

# a gradient needs tight tolerances
problem.initialize(
    replace(
        settings,
        absolute_tolerance=1e-12,
        relative_tolerance=1e-10,
    )
)
grad = gradient(problem)
```

`log_likelihood` simulates the problem and sums the log density of every measurement of the training data. Validation data and outliers do not enter, and neither do the residual type, weights and loss function of the `FitSettings`. Without `parameters` it uses the nominal values, i.e. the start values of the parameters. For a problem that was read these are the `nominalValue` of the parameter table, except that a nominal value outside the bounds is clipped into them, with a warning. The reader's `nominal_parameters(problem)` gives the unclipped values, which is where PEtab evaluates a problem.

The simulation `y` is the median of the distribution of a measurement `m`, and the noise formula gives its scale `σ`, as PEtab v2 defines them:

| `noiseDistribution` | log density of a measurement |
| --- | --- |
| `normal` | `-0.5 log(2π σ²) - 0.5 ((m - y) / σ)²` |
| `log-normal` | `-0.5 log(2π σ² m²) - 0.5 ((log m - log y) / σ)²` |
| `laplace` | `-log(2σ) - abs(m - y) / σ` |
| `log-laplace` | `-log(2σ m) - abs(log m - log y) / σ` |

The logarithmic distributions need positive measurements and simulations. A problem whose residuals are relative to the baseline of a curve (`ABSOLUTE_TO_BASELINE`, `NORMALIZED_TO_BASELINE`) has no log-likelihood, and `log_likelihood` raises.

The reader keeps the noise formula and distribution of every observable as the `NoiseModel` of its fit mapping (`problem.noise_models` after `initialize`), and the export writes them back. The symbols of a noise formula take these values:

| symbol | value |
| --- | --- |
| a placeholder of `noisePlaceholders` | the `noiseParameters` of the measurement, a number or a formula |
| the id of the observable | the simulation at the measurement |
| a model entity, e.g. a parameter of the parameter table or a species | its value in the simulation at the measurement |
| a noise parameter the model does not have | the value of the parameter set if it has one, the nominal value otherwise |

A fit mapping without a noise model, which is every mapping of a problem defined in python, has normal noise whose standard deviation is the error of its data: the standard deviation of a point, or its standard error converted with the count of its row, `SE * sqrt(count)`. A point whose error is zero or missing gets the largest error of its curve. Data without any errors has the scale of its values as the standard deviation of every point, the mean of their absolute values (the largest absolute value where the mean overflows, `1.0` for data of zeros), so its weight does not depend on its unit and it counts as much as data with standard deviations of its size. The export writes these errors, so a problem and its PEtab version have the same log-likelihood. To give a mapping another noise model, pass a `NoiseModel` as the `noise` argument of `FitMapping`.

### Estimated error models

The noise of an [error model](fitting.md#estimated-error-models) is a noise model of every mapping it applies to, which the export writes like any other:

- the observable has the `noiseFormula` of its kind with the placeholder `sd_<observable>` of the known standard deviation (`noisePlaceholders`), e.g. `(sd_cod ^ 2 + sigma_s__Cve_cod ^ 2) ^ 0.5` with the `noiseDistribution` `log-normal`, or `(sd_cod ^ 2 + sigma_a__Cve_cod ^ 2 + (cod*sigma_b__Cve_cod) ^ 2) ^ 0.5`, `normal`, where the id of the observable, `cod`, stands for the simulation;
- a measurement has the known standard deviation of its row as its `noiseParameters`: the standard deviation of its logarithm for `log`, 0 for a row without an error;
- the parameter table has one row per parameter of a group, `estimate=true`, with its bounds and its start as the nominal value; their scale, log10, their group and role, the error model of the settings and the error model and error group of every mapping go to the extension. The extension names a group by its id, the one in the ids of its noise parameters, both as the `error_group` of a mapping and as the `group` of a parameter: `Cve_cod` of the observed quantity `[Cve_cod]`, `serum_B` of the `error_group` `serum (B)`, `g_1_plasma` of `1 plasma` (an id which starts with a digit gets `g_`).
- the rows which `ErrorModel(on_nonpositive="exclude")` or `ErrorModel(on_predose="exclude")` leaves out are no measurements of the export, as they are no rows of the problem; `on_nonpositive` and `on_predose` are part of the error models of the extension.

The exported problem has the log-likelihood of the problem, in sbmlsim-core and read back with `from_petab`, to `1e-9` at every parameter set (`tests/fit/test_error_model.py`). The problem read back has the error models of the export: a mapping of an error model is read with its error model and error group (the id of the group, see above), its standard deviations are the errors of its rows (the geometric ones of `log`), and `initialize` adds its noise parameters again as `NoiseFitParameter`s of their group and role, so `problem.noise_parameters` are the ones of the exported problem. A tool without the extension reads the noise formulas and the estimated parameters of the tables.

### Draws of distrib

The `draw_seed` of a problem of a model with [draws of distrib](fitting.md#draws-of-distrib) goes into the extension (`draw_seed`, the gap `draw-seed`), since PEtab has no seed. `from_petab` reads it back into the problem, and `read_problem`, `evaluate` and `log_likelihood` of the YAML file give it sbmlsim-core as the `seed` of the problem: the experiment `i`, in the order the measurements name them, draws from `child_seed(draw_seed, i)`, which is the simulation `i` of the fit. So the problem, its export in sbmlsim-core and the problem read back have the same log-likelihood to `1e-9` (`tests/fit/test_draw_seed.py`). A problem whose experiments are not the first simulations of the fit in their order, e.g. a training problem without the simulations of validation data that come before it, a simulation of several kinds written as several experiments or a left out mapping, draws other values than the fit and names the gap `draw-order`. A problem of a model with draws without a draw seed, e.g. read with `extension="ignore"` or written by another tool, fails every simulation with a message which names the draws.

The other functions:

- `chi2` is the sum of the squared residuals in units of the noise scale, `(m - y) / σ`, or `(log m - log y) / σ` for the logarithmic distributions.
- `log_prior` gives the log density of the prior of every parameter of the fit: the `Prior` of the `FitParameter`, truncated at its bounds, or a uniform prior over the bounds when there is none. The reader keeps `priorDistribution` and `priorParameters` as the prior, and the export writes them.
- `unnorm_log_posterior` is the log-likelihood plus the log priors.
- `gradient` is the central finite difference of the log-likelihood on the linear scale, with the step `step * max(|x|, 1)`, as a `pandas.Series` indexed by parameter id. It uses three points by default and five with `order=4`, whose error falls faster with the step. It never simulates outside the bounds: next to a bound the difference is one sided, and a warning names the parameters where it had to fall back to fewer points. Initialize the problem with tight tolerances first, as above: a group which keeps the output of its simulation reads its data on the steps of the integrator, which differ between two simulations, so the gradient is as noisy as the tolerances.

## A problem evaluated in sbmlsim-core

sbmlsim-core reads a PEtab v2 problem in Rust (`sbmlsim_core.petab`): it parses the tables and their math, compiles the observables, the noise formulas and the conditions into the model, simulates every experiment as one simulation of the engine and evaluates the likelihood of PEtab. `log_likelihood`, `chi2`, `log_prior` and `unnorm_log_posterior` take the YAML file of a problem and evaluate it there; `sbmlsim.fit.petab_v2.core.evaluate` gives all of it at once:

```py
from pathlib import Path

from sbmlsim.fit.petab_v2 import log_likelihood
from sbmlsim.fit.petab_v2.core import evaluate

yaml_file = Path("results") / "petab" / "problem.yaml"
llh = log_likelihood(yaml_file)  # at the nominal values of the parameter table
llh_fit = log_likelihood(yaml_file, parameters=opt_result.parameter_set())

evaluation = evaluate(yaml_file)
evaluation.llh, evaluation.chi2, evaluation.log_priors, evaluation.unnorm_log_posterior
evaluation.simulations  # the simulation table, a row per measurement
```

The parameters are the estimated parameters of the parameter table by their ids, in its units, which the parameter sets of a fit of the problem of `from_petab` are; a parameter that is not given keeps its nominal value. The problem is the one PEtab defines, with what the extension `sbmlsim` says about its simulation: the state a measurement at a change reads (`data_at_change`), the tolerances of the integrator and the kind of every observable, so only the training data enter the likelihood, and the validation data of a validation problem. The weighted least squares of a fit of `sbmlsim` are not the objective of PEtab and are not read. `evaluate(yaml_file, settings=...)` simulates with the tolerances and `data_at_change` of other `FitSettings`, and `read_problem` reads a problem once for many points.

The problem of `from_petab` stays a problem of `sbmlsim`, which is evaluated with `log_likelihood(problem)` on its engine and fitted with the objective of its settings, with the reports, profiles and the Fisher information of a fit. At the tolerances of the problem the two evaluations differ by the error of their integrators, at tight tolerances they agree: the log-likelihood of the HCTZ PK training and validation problems to `2e-11`, checked by `tests/fit/test_petab_v2_problems.py`.

The reader of the core is part of sbmlsim-core from 0.38.0 on, the floor of sbmlsim. The runner of the [PEtab Test Suite](petab_testsuite.md) evaluates every case in the core, the one of the [PEtab Benchmark Problems](petab_benchmark.md) every problem, a problem the core does not run yet (`CORE_GAPS`, empty) skipped with its gap.

## Extensions of other tools

A problem can carry extensions of any tool in the `extensions` block of its YAML, each marked as `required` or not. The reader knows the `sbmlsim` extension and, with the `sciml` extra installed, the `sciml` extension of [PEtab SciML](petab_sciml.md). An extension that is not required is ignored, with a message in the log. For a problem that requires an unknown extension, `from_petab` raises a `ValueError` naming it. A problem that requires `sciml` without the extra raises an `ImportError` that tells you to `pip install sbmlsim[sciml]`.

## The tutorial of PEtab v2

The [tutorial of PEtab v2](https://petab.readthedocs.io/en/latest/v2/tutorial/tutorial.html) builds the problem of Boehm et al. 2014, the dimerization of STAT5A and STAT5B after a stimulation with erythropoietin, table by table. `examples/petab/tutorial/experiment.py` defines the same problem in python and is the worked example of the export:

- the simulation `epo_stimulation` sets `Epo_concentration = 1.25e-7` before the initialization, which the export writes as the condition of the experiment at the time 0,
- every observable is an `ObservableModel`, a formula of the concentrations of the species, e.g. `100 * (2 * [pApA] + [pApB]) / (2 * [pApA] + [pApB] + [STAT5A])`, written as the `observableFormula` of PEtab,
- its noise is `NoiseModel(formula="pSTAT5A_rel_sigma", placeholders=("pSTAT5A_rel_sigma",), placeholder_values=(("sd_pSTAT5A_rel",),) * 16)`, normal noise whose placeholder every measurement gives the standard deviation of its observable,
- the standard deviations `sd_pSTAT5A_rel`, `sd_pSTAT5B_rel` and `sd_rSTAT5A_rel` are parameters of the model (`AbstractModel(parameters=...)`) and are estimated with the six kinetic parameters, all within `1e-5` and `1e5`, with `FitSettings(objective="likelihood")`.

```bash
python -m examples.petab.tutorial
python -m examples.petab.tutorial --runs=80 --cores=8
```

The script writes the problem, compares its tables with the ones of the tutorial (the ids of the experiment and of its condition are the ones of the export), reads it back, fits the maximum likelihood estimate and writes the report into `results/petab_tutorial`. The tutorial simplified its observables for illustration, they do not describe the data as the published problem does, whose observables weigh the species with `specC17`; the fit of the published problem is `python -m examples.petab.benchmark --problem=Boehm_JProteomeRes2014`, which reaches the log-likelihood of the benchmark collection, `-138.2`.

## The example

`examples/hctz_fitting/fitting/petab_problem.py` runs all of this on the HCTZ fit. It reports the gaps of the fit, writes it as PEtab, validates the files with `petab`, shows which collection every experiment came from, reads the problem back and compares the cost and the log-likelihood of the two:

```bash
python -m examples.hctz_fitting.fitting.petab_problem
python -m examples.hctz_fitting.fitting.petab_problem --subset=PK --portable
```

`--portable` writes the extension as not required, i.e. a problem for other tools. The problem is written into `results/petab/<subset>`.

## COMBINE archives

`sbmlsim.fit.petab_omex.create_petab_omex(omex_file, yaml_file)` packages a PEtab v2 problem as a COMBINE archive, with the YAML file as its master entry, its models and its tables.
