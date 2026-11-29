# Oracle fixtures of the fits, and the contract `fitproblem/1`

These files are the frozen record of what the python of sbmlsim 0.57 computes for a corpus of optimization problems: the document `fitproblem/1` every problem resolves to, the request `fit/1` the engine is given where it fits the problem, the residuals and the jacobian at two points, seeded optimizations of scipy and the analyses of a fit. They are the oracle every implementation of the fits in sbmlsim-core is tested against and are never written again. `scripts/fit_fixtures.py` writes the fixtures of the current code (`--out DIR`) and compares them with this record (`--check`); `tests/fit/test_fit_fixtures.py` does the same per case. The same files are in `testdata/fit` of sbmlsim-core.

The first part of this text is the contract `fitproblem/1`, the second one the layout of the files of the record.

## The contract `fitproblem/1`

`fitproblem/1` is the declarative description of an initialized optimization problem: what `OptimizationProblem.initialize` resolved from the definition of a fit, and only that. A host builds it from its own data model (sbmlsim with `sbmlsim.fit.problem_contract.fit_problem`), and sbmlsim-core builds everything else from it: the request `fit/1` (its conditions, curves, derived values, pins, curves over a dimension, reductions, weights, noise columns and the observables of the model of the fit), the residual vector and its layout, the optimizers and the analyses.

### JSON types

A document is one JSON object. A number is a double written as the shortest text which reads back as the same double, an integer is an integer, a NaN is `null` and an infinity is the string `"inf"` or `"-inf"` (where a number is expected). Every mapping keeps the order python built it in, and that order is semantic where it is said so below; a reader keeps it. A unit is a text of pint as sbmlsim writes it, e.g. `"1/hr"`, `"milligram / liter"` or `"mg"`, read with the registry of sbmlsim-core and the host units of the document (`units`). Every array of the data of a mapping has one entry per measurement of the mapping, in the order of the measurements.

### The document

| field | JSON type | meaning |
|---|---|---|
| `contract` | string | `"fitproblem/1"` |
| `id` | string | the id of the problem, `OptimizationProblem.opid` |
| `settings` | object | the `FitSettings` the problem was initialized with, `FitSettings.to_dict()`, see below |
| `models` | array of strings | the id of every model of the problem, in the order of their first mapping; the models themselves are no part of the document, the host gives them by these ids as it gives the models of a request `scan/1` |
| `parameters` | array of objects | the parameters of the fit, in the order of the parameter vector |
| `fixed_values` | object | the values the problem keeps fixed, entity id to a number in the unit of the model; they are folded into the pre-initialization of every group already (see `groups`) and are given for the record |
| `prior_correlation` | object or `null` | the correlation of the normal scores of the priors, `Covariance.to_dict()`: `targets` (the ids of the parameters), `matrix` (rows of numbers), `kind` (`"correlation"` or `"covariance"`), `scale` (`"linear"` or `"log"`), `units` (`null` or one unit per target) |
| `groups` | array of objects | the simulation groups, the mappings which share one simulation, in the order of `OptimizationProblem.mapping_groups` |
| `mappings` | array of objects | the fit mappings which are evaluated (training, validation and outlier data), in the order of the problem, which is the order of the residuals |
| `units` | object | present only when the document names units which sbmlsim defines in its registry and pint has not (`sbmlsim.units.host_units`): unit name to its definition, as in `scan/1` |

### `settings`

The fields of `FitSettings.to_dict()`: `residual` (`"ABSOLUTE"`, `"NORMALIZED"`, `"ABSOLUTE_TO_BASELINE"`, `"NORMALIZED_TO_BASELINE"`), `parameter_scale` (`"LINEAR"`, `"LOG"`, `"LOG10"`, the default scale of a parameter without one; the resolved scale of every parameter is its `scale`), `loss_function` (`"LINEAR"`, `"SOFT_L1"`, `"CAUCHY"`, `"ARCTAN"`), `weighting_curves` (array of `"MAPPING"`, `"POINTS"`), `weighting_points` (`"NO_WEIGHTING"`, `"ERROR_WEIGHTING"`), `variable_step_size` (boolean), `relative_tolerance` (number), `absolute_tolerance` (object of `amount`, `concentration`, `other`, `ids`, `relative`, `scales`, `AbsoluteTolerance.to_dict()`), `initial_time_step` (number, in the time unit of the model), `data_at_change` (`"before"` or `"after"`), `objective` (`"least_squares"`, `"likelihood"`, `"posterior"`). The integrator settings are also in the `settings` of the request `scan/1` of every group, as the engine reads them (the absolute tolerance there is one number per state of the model).

### `parameters[]`

| field | JSON type | meaning |
|---|---|---|
| `id` | string | the parameter id (`pid`), unique |
| `target` | string | the entity of the model the parameter writes (`target_id`) |
| `external` | boolean | whether the target is no entity of a model (`EXTERNAL_PREFIX`), which only derived changes read |
| `versioned` | boolean | whether the parameter applies to a part of the data only; the groups it reaches are `groups` |
| `unit` | string or `null` | the unit as the definition gives it, possibly with unit ids of the model; `null` is the unit of the model |
| `resolved_unit` | string or `null` | the same unit with the unit ids of the model resolved, a unit of pint |
| `lower`, `upper` | number | the bounds, in the unit of the parameter, possibly infinite |
| `start` | number | the value of the model as loaded (of the first model which has the target), in the unit of the parameter, and the `start_value` of an external parameter (`OptimizationProblem.xmodel`); the request `fit/1` starts there, clamped into the bounds |
| `start_value` | number or `null` | the start value of the definition, which the sampling of starts does not use |
| `scale` | string | the space the optimizer searches: `"lin"`, `"log"` (natural) or `"log10"` |
| `prior` | object or `null` | the prior of PEtab v2, `{"distribution": <name>, "parameters": [numbers]}` (`Prior.to_dict()`), in the unit of the parameter and truncated at the bounds; `null` is uniform over the bounds |
| `groups` | array of integers | the groups whose simulation the parameter writes, see `groups[].targets` |

The parameter vector of a residual call is in the space of `scale`, every value of it `scale.to_scale(value)` of the value in the unit of the parameter (`log10`, natural `log` of numpy).

### `groups[]`

| field | JSON type | meaning |
|---|---|---|
| `id` | string | `<experiment>|<mapping>` of the first mapping of the group |
| `experiment` | string | the simulation experiment |
| `model` | string | the id of the model of the group, one of `models` |
| `task_model` | string | the id of the model in its experiment (the key of the task), which `models` is made unique from |
| `simulation` | string | the id of the simulation (or scan) of the task |
| `mappings` | array of integers | the mappings of the group, positions in `mappings`, ascending |
| `points` | array of integers or `null` | for a scan, the points the mappings of the group read, flat indices of the scan in C order (the order of `scan.dimensions`), in the order of the group (the order the labels are selected in, which may be reversed); `null` for a simulation |
| `targets` | array of objects | what the parameters write in this group, in the order of the parameters: `{"parameter": <id>, "target": <entity>, "factor": <number>}`; the value of the entity in the unit of the model is the value of the parameter times `factor` |
| `scan` | object | the simulation of the group as a request `scan/1`, see below |

The request `scan/1` of a group is the one `sbmlsim.simulator.scan_core.scan_request` writes, without the field `changes`:

- `scan`: the simulation of the task with the changes of its model and the fixed values of the problem as the defaults of its pre-initialization (`Simulation.with_preinit_defaults`, defaults first, then the own pre-initialization of the simulation, a target the simulation sets itself is no default), as a scan without dimensions, or the scan of the task with that simulation and its dimensions (every dimension of a fit is one of values). The changes of the model are folded in this way, so the request has no `changes`.
- `observables`: the observables of the experiment which the observed `y` of the mappings of the group need, with the observables they read, in the order of the experiment (`to_dict()` of each: `Formula`, `PK`, `Custom`).
- `keep`: the sorted union of the `selections` of the mappings of the group and then every observed `y` in the order of the mappings, each once.
- `time` (`null`), `on_error` (`"raise"`), `points` (`null`), `settings` (the integrator of the engine core with the settings of the fit applied), `selections` (the selections of the model), `units` (only when needed), as in `scan/1`.

The plan of a group is the plan `scan/1` gives for the point (`scan` of the planner, `compile_plans`), from which everything a fit simulates is built: the output of the times of the data and its rows, the output of a group which keeps its output, the conditions of the points of a scan and their pins. How python builds them is `OptimizationProblem._compile_plans` and `OptimizationProblem.evaluated_plan`; the fixtures pin the result.

### `mappings[]`

| field | JSON type | meaning |
|---|---|---|
| `id` | string | `<experiment>.<mapping>` |
| `experiment`, `mapping` | string | the experiment and the key of the mapping in it |
| `group` | integer | its group, a position in `groups` |
| `kind` | string | `"training"` (enters the cost), `"validation"` or `"outlier"` (evaluated, never in the cost); excluded data is not resolved and has no mapping |
| `observation` | string | `"timecourse"` (over the time or another selection), `"scalar"` (a value per simulation, compared with every row of the data) or `"dimension"` (values over the one dimension of a scan its selection leaves) |
| `x` | object or `null` | `null` for a scalar; else `{"id", "unit", "dimension"}`: the time (`"time"`) or another selection of a timecourse with its unit in the model, or `<dimension>.<target>` of a mapping over a dimension with the unit of the target and the id of the dimension (`dimension` is `null` for a timecourse) |
| `y` | object | `{"id", "unit"}`: what the data is compared with, a selection, an observable output (an id of an observable or `<pk id>.<parameter>`) or the name of the observable model, with its unit in the model, which the data is converted into |
| `source` | string | where `y` comes from: `"selection"` (a column of the simulation), `"observable"` (an output of the observables of the request `scan/1` of the group) or `"formula"` (the `observable_model`) |
| `observable_model` | object or `null` | the formula of selections the observable is: `formula` (PEtab math over the selections of roadrunner, `[S]` a concentration, `S` an amount), `placeholders` (array of strings), `placeholder_values` (one array per measurement of a number or a formula per placeholder), `unit` |
| `selections` | array of strings | the selections the mapping alone reads, sorted |
| `data` | object | the resolved data, in the units of `x` and `y`, see below |
| `dimension_values` | array of numbers or `null` | for a mapping over a dimension, the values of its target at the points of the group in its order, in the unit of `x`; else `null` |
| `weights` | object | `points`: the weight of every measurement; `curve`: the weight of the curve; the weight of a measurement is `curve * points[i]` |
| `noise` | object | the noise model the likelihood evaluates, see below |
| `metadata` | object | the metadata of the mapping, field to text (`MappingMetaData.to_dict` as strings), for the reports; empty without |

`data`:

| field | JSON type | meaning |
|---|---|---|
| `x` | array of numbers or `null` | the x of every measurement (`null` for a scalar); a time `"inf"` is the steady state after the end; the x of a mapping over a dimension is clipped into the range of `dimension_values` (an end within the rounding of a unit, `END_RTOL`, is the end) |
| `y` | array of numbers | the measurements, the ones which are not NaN (a NaN measurement is removed with its error, count and placeholder values); for the residuals to a baseline the first measurement is subtracted from every one |
| `sd` | array of numbers or `null` | the standard deviation of every measurement: an SD, an SE times the square root of its count, or for geometric SDs the SD `y * sqrt(exp(log_sd^2) - 1)`; a zero or missing error is the largest error of the mapping; `null` without errors |
| `error` | string or `null` | `"SD"`, `"GSD"` or `null` |
| `log_sd` | array of numbers or `null` | for geometric SDs `log(gsd)` per measurement, else `null` |
| `count` | array of numbers or `null` | the number of subjects of every measurement, else `null` |
| `measured` | array of booleans or `null` | whether the data has the error of a measurement (`false` where it was filled with the largest one), `null` without errors |

`noise` (the declared noise model of the mapping, or for a mapping which declares none the default of its errors, `likelihood.default_noise_model`: a normal noise of the placeholder `sd` with the `sd` of every measurement, a log-normal one of `log_sd` for geometric SDs, or the fixed `1.0` without errors):

| field | JSON type | meaning |
|---|---|---|
| `declared` | boolean | whether the mapping declares the noise model |
| `formula` | string | the noise formula, PEtab math over the placeholders, the `observable`, selections and parameters |
| `distribution` | string | `"normal"`, `"log-normal"`, `"laplace"`, `"log-laplace"` |
| `observable` | string or `null` | the symbol of the formula which stands for the simulated value at the measurement |
| `placeholders` | array of strings | the symbols with a value per measurement |
| `placeholder_values` | array of arrays | per measurement a number or a formula (a text, e.g. an estimated parameter) per placeholder |
| `parameters` | array of objects | parameters of the formula which are no entity: `{"id", "value", "estimate", "lower", "upper"}` |
| `selections` | array of strings | the selections of the simulation the noise reads |

### The residuals

The residual vector of a problem at a point `x` (in the space of the scales) is, per training mapping in the order of `mappings`:

- least squares (`objective` `least_squares`): with `f` the simulated `y` at the data and `y` the data, `r = f - y` (for the residuals to a baseline `f - f[0]` against the shifted data); `NORMALIZED` and `NORMALIZED_TO_BASELINE` divide `r` by `numpy.mean(y)` (the pairwise summation of numpy); the weighted residual is `r * sqrt(curve * points[i])`, then the loss function (`apply_loss_function` of `sbmlsim.fit.optimization`: `soft_l1` `r * sqrt(2 / (hypot(1, r) + 1))`, `cauchy` `sign(r) sqrt(log1p(r^2))`, `arctan` `sign(r) sqrt(arctan(r^2))`). A mapping whose simulation or observable fails has `f - y` replaced by `5 * y` (by `5 * max|y|` where a measurement is zero, `5` where all are) before the normalization, the weights and the loss, and the cost of the evaluation is infinite. The cost is `0.5 * sum(r^2)`.
- likelihood and posterior: two residuals per measurement, first the data residuals of the mapping and then the residuals of the scale of its noise, `likelihood.likelihood_residuals` with the scale of `noise` evaluated at the parameters and the simulation; the constant `0.5 * sum(likelihood_offsets)` is subtracted from the cost. A posterior appends the residuals of the priors (`JointPrior.residuals`, correlated priors whitened as `L^-1 z` over `prior_correlation`) after every mapping, and their offset as well.

The rows of a request `fit/1` map onto this vector by `fit_core._residual_rows`, which every case without gaps records (`residual_rows`): per training mapping the rows of each of its curves, then for a likelihood curve which carries a `likelihood` the scale rows of the same points, and the prior rows last.

### What is in and what is out

In: everything `initialize` resolves which the residuals, the request `fit/1`, the starts and the analyses read: the settings, the parameters with their units, bounds, scales, priors and the groups they reach, the correlation of the priors, the simulation of every group as `scan/1`, the points of a scan, the resolved data, the weights, the noise models with their placeholders, the observable models, the kinds of the data and the metadata.

Out, deliberately: the SBML of the models (named by id, given by the host; the record names the files and their sha256), the definitions of the experiments, datasets, figures and tasks before they are resolved, the excluded data, the derived changes of a hybridization (`sbmlsim.fit.derived`, functions of python: `fit_problem` refuses a problem which has them), a problem of another engine than the engine core (whose integrator settings are no settings of `scan/1`: refused as well), and what python derives from the document when it compiles the plans (the output times and rows of a group, the times before a change, the end of a simulation at its last output time), which the record pins through the requests `fit/1` it gives.

## The record

### Files

- `<case>.json`: one case of the corpus, see below.
- `models/<stem>-<sha12>.xml`: the SBML the engine loads for a model (`SBMLModel.engine_sbml()`, a hierarchical model flattened, the added parameters of the experiment included), named by the stem of its source (`inline` for an SBML given as text) and the first 12 hex digits of its sha256.

The files end with a newline and carry no time and no absolute path: a text of a case which named the temporary directory it was built in names `{workdir}` instead. A double of a record is a plain JSON number as above, a NaN `null` and an infinity `"inf"`/`"-inf"`; the request `fit/1` is written the same way (an infinite noise of a weight of zero is `"inf"`, which the bindings take as the float).

### A case

| field | meaning |
|---|---|
| `format` | `"fit-fixtures/1"` |
| `case`, `description` | the name of the case (the stem of the file) and what it covers |
| `core_version` | the version of the bindings of sbmlsim-core which wrote it (not compared) |
| `models` | model id to `{"file", "sha256"}` |
| `problem` | the section of the problem, below |
| `fits` | the seeded optimizations, or `null` |
| `analyses` | the analyses at a recorded parameter set, or `null` |

`problem`:

- `problem`: the document `fitproblem/1`.
- `gaps`: `fit_core.gaps_of`, `[{"code", "message"}]`, empty for a problem the engine fits.
- `gaps_of_a_jacobian`: `fit_core.gaps_of_a_jacobian`.
- `gaps_of_a_fit`: by algorithm (`LEAST_SQUARE`, `DIFFERENTIAL_EVOLUTION`) the gaps and the settings of the engine of `fit_core.gaps_of_a_fit` for a fit of 2 runs without arguments.
- `gaps_of_the_profiles`: `fit_core.gaps_of_the_profiles` with the default `ProfileSettings` (`reoptimize`) and with `reoptimize=False` (`fixed`).
- `request`: the request `fit/1` of `fit_core.fit_request(problem)` (no starts, the default optimizer), `null` for a problem with gaps.
- `residual_rows`: `fit_core._residual_rows(problem)`, `null` for a problem with gaps.
- `points`: two points, each `x` (in the space of the scales), `residuals` (the whole residual vector of `OptimizationProblem.residuals`, the prior rows included), `cost` (`0.5 * sum(r^2)` minus the offset of a likelihood, `"inf"` for a failed evaluation), `failed`, `jacobian` (rows of the jacobian of the residuals of the data, without the prior rows, one column per parameter in the space of the scales), `jacobian_of` (`"sensitivities"`, the forward sensitivities of sbmlsim-core where the problem has no gap of its jacobian, else `"central_differences"` of python) and `step` (the relative step of the central differences, the cube root of the relative tolerance of the settings, `fisher.default_step`; `0` for the sensitivities). The first point is the start of the request (`xmodel` clamped into the bounds, in the space of the scales), the second one is the first plus `0.1` for a parameter on a logarithmic scale and times `1.1` on the linear one, clamped into the bounds.
- `evaluation`: the complete evaluation of every mapping (training, validation and outliers) at the first point, `OptimizationProblem.residuals(x, complete_data=True)`: per mapping `prediction` (the simulated `y` at the data), `residuals_weighted` and `cost`; or `{"error": {"type", "message"}}`.

`fits[]`: `name`, `algorithm`, `size` (runs), `seed` (`1234`), `settings` (the `FitSettings` of the fit, which differ from the ones of the case in their `loss_function` only) and `runs[]`: `start` (the start of a least squares run in the units of the parameters, drawn by `OptimizationProblem.start_values` with the log-uniform Latin hypercube of numpy, `null` for differential evolution), `seed` (the seed of the run of `run_seeds`, its `rng`), `arguments` (the arguments scipy got, `optimizer_arguments` with the defaults of the problem), `x` (the optimum in the units of the parameters), `cost`, `nfev`, `status`, `success`, `message`. The fits run in python: `scipy.optimize.least_squares` on the residuals (the loss of the settings applied to the residuals, scipy's `loss` and `f_scale` are refused by sbmlsim, so there is no `huber` and no `f_scale` to record) and `scipy.optimize.differential_evolution` with the least squares polish of the best member (`LEAST_SQUARES_POLISH`).

`analyses`: at the parameter set `parameter_set` (pid to value in the units of the parameters): `fisher` (`fisher_information(...).to_dict()`, its jacobian as in `points`), `posterior` (`posterior_laplace(..., fisher=fisher).to_dict()`), `metrics` (the tables `datapoints`, `mappings` and `summary` of `FitMetrics`, each `{"columns", "rows"}`), `profile` (`{"settings", "result"}`: the profile of one parameter in python, `profile_likelihood(..., pids=[pid], engine_profiles=False)` with `ProfileSettings(max_points=10)`, its `to_dict()` without the times of the wall clock).

### The corpus

| case | covers |
|---|---|
| `hctz_pk` | the HCTZ fit of the pharmacokinetics data of three studies (timecourses of plasma, urine and feces; training, validation and outlier data); the seeded fits and the analyses |
| `hctz_iv` | the HCTZ fit of the intravenous data of Beermann1976, whose data the parameters of the absorption do not move |
| `toy_decay` | the fit of the toy project, one parameter; seeded fits and analyses |
| `urine_shifted` | a simulation from a negative start with a reset of the urine and a time shift |
| `change_form`, `change_form_parameter` | a change of a linear formula of a state, and of one over a parameter of the fit (forms of the engine) |
| `zero_measurement`, `zero_mapping_weight` | a weight of zero of a measurement and of a mapping (an infinite noise of the request) |
| `two_models`, `models_under_one_key` | two models under two keys, and two experiments which read two models under one key (`m`, `m-1`) |
| `observables_pointwise` | timecourse observables which read each other and declare a unit (columns of the model of the fit) |
| `kept_reductions` | a group which keeps its output: PK parameters and the reductions `max`, `min`, `mean`, `at` of formulas |
| `scan_doses`, `scan_between`, `scan_pinned` | a scan group: a curve per point, data between the points (a curve over the dimension), and a scan which sets the target of a parameter read by a formula before the simulation (pins and derived values) |
| `likelihood_normal`, `likelihood_laplace`, `likelihood_noise_parameter`, `likelihood_formula` | likelihoods of PEtab problems: a fixed normal and Laplace noise, an estimated scale of the noise (a noise column) and an observable formula with noise placeholders of numbers per measurement |
| `posterior_prior`, `posterior_correlated` | posteriors: a normal prior, and two correlated normal priors with the analyses |
| `nan_data` | a missing measurement and a missing error under error weighting |
| `gap_*` | one problem per kind of gap of `gaps_of` which the bindings of sbmlsim-core 0.46 reach, with the residuals of python, see below |

The gaps of the corpus: `loss_function` (`gap_loss_function`), `residual` (`gap_residual`), `parameter` (`gap_parameter_bounds`, an infinite bound), `weights` (`gap_weights`, an infinite weight), `observable` (`gap_observable_x`, a timecourse over another selection in a group which keeps its output; `gap_observable_reduction`, a timecourse which reads a reduction; `gap_observable_custom`, a `Custom` observable), `change_value` (`gap_change_value`, a change of a formula which is no linear form), `parameter_value` (`gap_parameter_value_steady_state`, a steady state whose pre-initialization reads a parameter of the fit; `gap_parameter_value_change`, a parameter which a change of the plan sets), `objective` (`gap_objective_placeholder`, a noise placeholder which is one of two estimated parameters per measurement). Of `gaps_of_a_fit` the record has `runs` (a differential evolution of 2 runs) for every case, of `gaps_of_the_profiles` `parameters` (a fit of one parameter, `toy_decay`, `likelihood_noise_parameter`) and `reoptimize`. Not in the corpus: `models`, `bindings`, `data_at_change` and the bindings gate of `weights` (reached only with bindings older than the floor of sbmlsim), `engine` (a problem of another engine, which has no `fitproblem/1`), `derived` (derived changes, which have no `fitproblem/1`), `x` (a timecourse over another selection reaches `observable` first), `unsupported` and `request` (what the engine refuses when the request is built, which no problem of the tests reaches with 0.46), and `optimizer` (an argument of a fit which is no setting of the engine).

### The comparison by meaning

`compare` of `scripts/fit_fixtures.py` compares a record the current code writes with this one: the keys of every mapping in their order, the lengths of the arrays, the integers, the booleans and the texts as they are (with another C library than glibc a text is compared between its numbers and every number by the rule of its field), and every double by the rule of its field. With glibc: the document, the request, the points and the evaluation within 8 units in the last place (the inputs are computed with the transcendental functions numpy dispatches by the CPU, so two machines differ in the last bits; one machine writes the same bits again), a jacobian of central differences within `1e-6` of the largest magnitude of the jacobian, the analyses within `1e-9` of the largest magnitude of their field and the profile within `1e-3` of it, the optimum of a fit within `1e-3` relative and its cost within `1e-6` relative (the optimizers of another BLAS take other steps to the same optimum); the evaluations and the status of a fit are recorded and not compared. With another C library every other double is within the relative `1e-7` of `tests/native.py`, a jacobian of sensitivities within `1e-6` and one of central differences within `1e-3` of the largest magnitude of the jacobian, the analyses within `1e-5`. `core_version` is not compared.
