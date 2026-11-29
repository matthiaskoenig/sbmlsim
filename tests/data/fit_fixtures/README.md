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
| `own_scale` | boolean, optional | whether `scale` is the scale of the parameter's own and not the default `parameter_scale` of the settings, which a logarithmic sampling of the starts reads (`create_samples` draws a parameter on the linear scale of its own uniformly, one which follows the default log-uniformly); written only as `true` of a parameter on the linear scale of its own under a linear default, the one case `scale` does not tell (`problem_contract._own_scale`). Absent, a parameter on the linear scale is one of its own under a logarithmic default and one which follows the default under the linear one. The records `gap_objective_placeholder` and `likelihood_formula` were written before the field: their parameters are on the linear scale of their own under a linear default, and they have no fits and no starts, so `scripts/fit_fixtures.py` compares their documents without the `own_scale: true` the writer adds now (`OWN_SCALE_EXEMPT`) |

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
| `derived` | array of strings, absent without | the entities the derived changes of the simulation of the group set (the hybridizations of `sbmlsim.fit.derived`, functions of python of the parameters, e.g. neural networks), by hook in the order of the hybridizations and sorted within a hook; the host answers their values in the units of the model at the values of the parameters of every evaluation; the field is absent for a group without derived changes |
| `scan` | object | the simulation of the group as a request `scan/1`, see below |

The request `scan/1` of a group is the one `sbmlsim.simulator.scan_core.scan_request` writes, without the field `changes`:

- `scan`: the simulation of the task with the changes of its model and the fixed values of the problem as the defaults of its pre-initialization (`Simulation.with_preinit_defaults`, defaults first, then the own pre-initialization of the simulation, a target the simulation sets itself is no default), as a scan without dimensions, or the scan of the task with that simulation and its dimensions (every dimension of a fit is one of values). The changes of the model are folded in this way, so the request has no `changes`.
- `observables`: the observables of the experiment which the observed `y` of the mappings of the group need, with the observables they read, in the order of the experiment (`to_dict()` of each: `Formula`, `PK`, `Custom`).
- `keep`: the sorted union of the `selections` of the mappings of the group and then every observed `y` in the order of the mappings, each once; `time` is among them, which is an output of every simulation and no observable or selection to keep, so a planner of the scans reads `keep` without it.
- `time` (`null`), `on_error` (`"raise"`), `points` (`null`), `settings` (the integrator of the engine core with the settings of the fit applied), `selections` (the selections of the model), `units` (only when needed), as in `scan/1`.

The plan of a group is the plan `scan/1` gives for its simulation (and for a point of a scan the plan of that point), from which the conditions of the request are built, see "From the document to `fit/1`" below.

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

### From the document to `fit/1`

These are the rules by which the request `fit/1` of a problem without gaps follows from its document. The python of sbmlsim 0.57 which wrote the record applied them, and is named after each rule (in `sbmlsim.fit.optimization` and `sbmlsim.fit.fit_core` of 0.57 unless said otherwise; sbmlsim-core applies them since, `docs/fitproblem.md` of sbmlsim-core); the request of every case without gaps is in the record (`request`), so every rule is pinned by numbers. "The data" of a mapping is its `data`; `x` and `y` are its arrays; a time "in the time of the plan" is a time of the data minus `scan.simulation.time_shift`.

**Resolution of the time.** `tol = 1e-9 * max(|start|, |end|, end - start)` of the plan (`time_tolerance`, `TIME_RTOL`). Output times closer than `tol` (consecutive distances within it) are one time, the smallest of the cluster inside `[start, end]` (`merge_times`); a time is at a change when it differs from the time of a change after the start by at most `tol` (`Plan.at_change`, the changes in the order of `change_times`).

**What a group simulates.** A group *outputs the times of its data* when every mapping of it reads a selection (`source` `selection`) over the time, or when it is a group of one point, every mapping a timecourse over the time and every observable it reads a `Formula` timecourse without a reduction (`_pointwise_graph`). Every other group *keeps the output* of its simulation (the steps of the integrator or the `times`/`steps` of the simulation as they are; `_group_graph`).

**Output of a group which outputs the times of its data** (`_compile_plans`): the times of the data of all its mappings in the order of `mappings`, in the time of the plan, with the start appended, are merged; with `data_at_change` `before` a merged time at a change becomes the time of that change. A finite time outside `[start, end]` is an error. The output is the finite merged times in increasing order (`output.times` of `simulation/1`) and, when a time is `inf`, the steady state after the end (`steady_state_after`, with the steady state settings of `STEADY_STATE`). When there is no such steady state, the model has no events and `start < last time < end`, the simulation ends at its last output time (`Plan.until`, the `end` of the request: `toy_decay` simulates to `8.0` of a simulation which ends at `10`). The output has two rows at a change after the start, the state before and the state after it.

**The row a measurement reads.** The time of a point of a curve (`times`) is its merged output time (`_x_plan`). It reads the state before a change at its time, unless it is flagged `after_change` (`after_change_of`): with `data_at_change` `after` every point at a change is flagged; with `before` only the first points of the mapping, those within `tol` of its smallest time, and only when the mapping has a later time too (`_first_after`; a curve of a single time takes the state before). A curve without a flagged point carries no `after_change`.

**Conditions** (`_conditions_and_curves`): one per group which has a training mapping, in the order of `groups`; for a scan group one per point a curve reads, in the order of the points of the group. Its id is `<experiment>|<simulation>|<g>` with `g` the position of the group in `groups`, and `|<p>` appended for a point, `p` its position in `points`; it names its `model` only when the document has more than one. Its `request` is the request `simulation/1` of the plan of the group (`executor_core.request_of`), with the values of the parameters applied first (`targets`: the value of the target is `start * factor`), then the values of the point, so a dimension wins over a parameter (`evaluated_plan`), and then `Plan.until`.

**Selections of a condition.** A group which outputs the times of its data selects `["time", *graph.selections]` of its observables when it reads observables, else the sorted union of the `selections` of its training mappings; then, per training mapping and curve in order, its column (below) and its noise column, each once. `request_of` puts `time` first when it is missing, so a list which held `time` later holds it twice (`["time", "[A]", "time"]` of `toy_decay`). A group which keeps its output selects the columns of its reductions (`KeptGroup.columns`).

**Pins and derived values.** A dimension without `at` which sets the target of a parameter pins that parameter at the value of the point (`pinned: [{"parameter": index, "value": v}]`, `_pins_of`), and a formula before the simulation reads the pinned target as that number. A pre-initialization formula which is a linear form over the targets of the parameters (`linear_form`, the other symbols at their values in the model) is taken out of the plan and becomes `derived: [{"target", "constant", "terms": [{"parameter": index, "factor"}]}]` (`_derived_of`). The pre-initialization of a steady state is no derived value (its formula over a parameter is the gap `parameter_value`).

**Changes.** A change whose values are numbers is a change of the request. When every formula at a change of a plan is a linear form over the entities of the model (`executor_core.form_of`; a term of `time` is the constant at the time of the change), the request carries them as `forms`, which the engine evaluates at the change; otherwise every formula is folded into the number the engine gives by simulating the segment which ends at the change at the start values (`_Fold`). A formula over a parameter of the fit at a change of a plan which folds is the gap `parameter_value`, one which is no form and reads the state the gap `change_value`.

**Curves** (`_curve`, `_parts_of`): one per training mapping in the order of `mappings`, unless (a) the mapping is over a dimension and every x is a value of the dimension (within `END_RTOL` relative): one curve per run of consecutive measurements at one point, reading the condition of that point; (b) it is over a dimension with data between the points: one curve over the points around the data (`dimension: {"conditions", "values", "x"}`, `_over_points`: per measurement the last point whose value is at most its x and the next one, in increasing value; the residual interpolates as `numpy.interp`); (c) its observable model has placeholders with more than one row of values: one curve per run of consecutive measurements with the same row. A mapping of several curves names them `<key>[<first>:<last + 1>]` by the positions of their measurements, a mapping of one curve its key. A curve has `condition`, `column`, `times` (above), `values` (`y`; its logarithm for a log kind of a likelihood, whose column is then the logarithmic column), `noise` and the optional `likelihood`, `after_change`, `reduction`, `dimension`.

**Columns of the model of the fit** (`fit_core`, `sbmlsim.fit.observable_sbml`). A `selection` is its own column. An observable model of a mapping is the parameter `sbmlsim_observable__<key>` (every character of the key which is no letter, digit or `_` replaced by `_`), `__r<n>` appended per row of placeholder values when there is more than one, with an assignment rule of its formula; a `Formula` timecourse of a group which outputs the times of its data is `sbmlsim_observable__g<g>__<id>` (`to_sid(id)`, `_group_observable`), a formula argument of a reduction which is no selection `sbmlsim_observable__g<g>__<id>__reduced`, the logarithm of a column `sbmlsim_observable__log__<to_sid(column)>`, and the scale of a noise the fit moves `sbmlsim_observable__noise__<to_sid(key)>`. A formula is written as the MathML of SBML of its parse tree (`formula_mathml`); a symbol which is no SId of the model, an amount of a concentration species or a concentration of an amount species (`S * c`, `S / c` with the size `c` of its compartment), and a placeholder become helper parameters `sbmlsim_observable_helper__amount_<S>`, `..._conc_<S>` and `..._<name>_<placeholder>`. The factor of a declared unit of a `Formula` is one multiplication of its parameter (`FormulaNode.factor`).

**Reductions of a group which keeps its output** (`sbmlsim.fit.reductions.kept_group`): a value per simulation of a `Formula` of one reduction `max(c)`, `min(c)`, `mean(c)` or `at(c, t)` of a number `t` is the reduction `{"kind", "factor"}` (`mean` and `at` with the `time_shift`; `at` with `times` of `t` per measurement); a parameter `<pk>.<p>` of a `PK` observable is `{"kind": "pk", "parameter": p, "time_shift", "changes", "batch", "options"}` with the batch of `pkpdutils.nca.engine.batch_dict` (one sample, the doses the plan assigns to the target of the dose, its route, the time points of the probe of `simulator.pk` padded with NaN to the next power of two, `_padded`); a timecourse over the time is `{"kind": "at", "time_shift", "tolerance": tol, "changes": output change times}` at the times of its data (a time at a change the time of the change with `before`), with `before` flags where a point takes the state before a jump. What none of these reads is the gap `observable`.

**Noise of a curve** (`_noise_of`): least squares `mean(y) / sqrt(curve * points[i])` for `NORMALIZED`, `1 / sqrt(curve * points[i])` otherwise; a weight of zero gives `inf`. A likelihood whose scale the fit does not move: the scale of its noise model at the nominal values (`fixed_noise`); a normal or log-normal one of those carries no `likelihood`, a Laplace kind carries `likelihood: {"distribution"}`; a scale which follows the parameters or the simulation carries `likelihood: {"distribution", "noise_column"}` and no `noise`.

**Parameters, priors and the optimizer** (`_parameters`, `_priors_of`): per parameter `{"id": target, "start": clip(start * f, lower * f, upper * f), "lower": lower * f, "upper": upper * f, "scale"}` with `f` its factor; a posterior adds per independent prior `{"parameter", "kind", "parameters", "offset", "normalizer", "lower", "upper"}` (`normalizer` is the log mass of the prior between the bounds, the untruncated log density minus the truncated one at the median of the prior, or at the midpoint of the bounds when the median is outside) and for correlated priors `prior_correlation: {"parameters", "log", "location", "scale", "inverse", "offsets", "lower", "upper"}`. `optimizer` is `{"algorithm": "trust_region", "max_iterations": 100}` in the record.

### The residuals

The residual vector of a problem at a point `x` (in the space of the scales) is, per training mapping in the order of `mappings`:

- least squares (`objective` `least_squares`): with `f` the simulated `y` at the data and `y` the data, `r = f - y` (for the residuals to a baseline `f - f[0]` against the shifted data); `NORMALIZED` and `NORMALIZED_TO_BASELINE` divide `r` by `numpy.mean(y)` (the pairwise summation of numpy); the weighted residual is `r * sqrt(curve * points[i])`, then the loss function (`apply_loss_function` of `sbmlsim.fit.optimization`: `soft_l1` `r * sqrt(2 / (hypot(1, r) + 1))`, `cauchy` `sign(r) sqrt(log1p(r^2))`, `arctan` `sign(r) sqrt(arctan(r^2))`). A mapping whose simulation or observable fails has `f - y` replaced by `5 * y` (by `5 * max|y|` where a measurement is zero, `5` where all are) before the normalization, the weights and the loss, and the cost of the evaluation is infinite. The cost is `0.5 * sum(r^2)`.
- likelihood and posterior (`likelihood.likelihood_residuals`): per mapping first the residuals of its data, then the residuals of the scale of its noise, one each per measurement. With the measurement `m`, the simulation `f` and the scale `s` of `noise` at the parameters and the simulation, the normalized residual is `res = (f - m) / s`, for a log kind `(log f - log m) / s`. The data residual is `res` for `normal` and `log-normal` and `sign(res) * sqrt(2 |res|)` for the Laplace kinds. The scale residual is `sqrt(max(2 t + c, 0))` with `t = log s (+ log m for a log kind) + 0.5 log(2 pi)` for the normal kinds and `+ log 2` for the Laplace kinds, and the offset `c = 100 (+ max(0, -2 log m) for a log kind)` (`likelihood_offsets`, `LIKELIHOOD_OFFSET`). The cost is `0.5 sum(r^2) - 0.5 sum(c)`. A failed simulation gives the data residuals `1e3` (`LIKELIHOOD_FAILURE_RESIDUAL`) and the scale residuals `sqrt(c)`.
- posterior: the residuals of the priors follow every mapping (`JointPrior.residuals`): per parameter with an independent prior, in the order of the parameters, `sqrt(max(o - 2 log p, 0))` with `p` the density of the prior truncated at the bounds and its offset `o = 2 max(L, 0) + 1`, `L` the largest finite log density on the parameters of the prior, 2001 linear points of finite bounds and 2001 geometric points of positive ones (`priors._independent_term`, the `offset` of the request); then for the correlated priors the whitened scores `w_i = sum_j inverse[i][j] * z_j` (`i` outer, `j` inner, ascending, from `0.0`), `z = (v - mu) / sigma` of the value or, for a log-normal prior, its logarithm, and one row `sqrt(max(offset + 2 log v, 0))` per log-normal prior with `offset = max(-2 log lower, 0) + 1`. A row which is not finite is `1e3`. The constant `JointPrior.offset` (half the independent offsets, half the log-normal offsets minus the log normalization of the multivariate normal) is subtracted from the cost.

The rows of a request `fit/1` map onto this vector by `fit_core._residual_rows`, which every case without gaps records (`residual_rows`): per training mapping the rows of each of its curves, then for a likelihood curve which carries a `likelihood` the scale rows of the same points, and the prior rows last.

### What is in and what is out

In: everything `initialize` resolves which the residuals, the request `fit/1`, the starts and the analyses read: the settings, the parameters with their units, bounds, scales, priors and the groups they reach, the correlation of the priors, the simulation of every group as `scan/1`, the points of a scan, the resolved data, the weights, the noise models with their placeholders, the observable models, the kinds of the data and the metadata.

Out, deliberately: the SBML of the models (named by id, given by the host; the record names the files and their sha256), the definitions of the experiments, datasets, figures and tasks before they are resolved, the excluded data, the functions of the derived changes of a hybridization (`sbmlsim.fit.derived`, functions of python, whose targets a group names and whose values the host answers), a problem of another engine than the engine core (whose integrator settings are no settings of `scan/1`: refused as well), and what python derives from the document when it compiles the plans (the output times and rows of a group, the times before a change, the end of a simulation at its last output time), which the record pins through the requests `fit/1` it gives.

## The record

### Files

- `<case>.json`: one case of the corpus, see below.
- `analyses/` (in `testdata/fit` of sbmlsim-core): the analyses of cases beyond their `analyses`, written by sbmlsim's `scripts/analysis_oracles.py`: the Fisher information, the posterior and the metrics of cases of no `analyses` (`cases.json`), predictive checks (`predictive_check.json`) and the profiles of `hctz_pk` from its moved parameter set (`hctz_pk_profile_nudged.json`), compared by the rules below.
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

`problem` (of sbmlsim 0.57, whose functions are named; the current code writes the document and what sbmlsim-core answers for it, `scripts/fit_fixtures.py`):

- `problem`: the document `fitproblem/1`.
- `gaps`: `fit_core.gaps_of`, `[{"code", "message"}]`, empty for a problem the engine fits.
- `gaps_of_a_jacobian`: `fit_core.gaps_of_a_jacobian`.
- `gaps_of_a_fit`: by algorithm (`LEAST_SQUARE`, `DIFFERENTIAL_EVOLUTION`) the gaps and the settings of the engine of `fit_core.gaps_of_a_fit` for a fit of 2 runs without arguments.
- `gaps_of_the_profiles`: `fit_core.gaps_of_the_profiles` with the default `ProfileSettings` (`reoptimize`) and with `reoptimize=False` (`fixed`).
- `request`: the request `fit/1` of `fit_core.fit_request(problem)` (no starts, the default optimizer), `null` for a problem with gaps.
- `residual_rows`: `fit_core._residual_rows(problem)`, `null` for a problem with gaps.
- `points`: two points, each `x` (in the space of the scales), `residuals` (the whole residual vector of `OptimizationProblem.residuals`, the prior rows included), `cost` (`0.5 * sum(r^2)` minus the offset of a likelihood, `"inf"` for a failed evaluation), `failed`, `jacobian` (rows of the jacobian of the residuals of the data, without the prior rows, one column per parameter in the space of the scales), `jacobian_of` (`"sensitivities"`, the forward sensitivities of sbmlsim-core where the problem has no gap of its jacobian, else `"central_differences"` of python) and `step` (the relative step of the central differences, the cube root of the relative tolerance of the settings, `fisher.default_step`; `0` for the sensitivities). The first point is the start of the request (`xmodel` clamped into the bounds, in the space of the scales), the second one is the first plus `0.1` for a parameter on a logarithmic scale and times `1.1` on the linear one, clamped into the bounds.
- `evaluation`: the complete evaluation of every mapping (training, validation and outliers) at the first point, `OptimizationProblem.residuals(x, complete_data=True)`: per mapping `prediction` (the simulated `y` at the data), `residuals_weighted` and `cost`; or `{"error": {"type", "message"}}`.
- `plans`: per group, `{"plan", "end"}`: the plan the group simulates as `_compile_plans` derives it from the plan of its request `scan/1` (its output times and the steady state after the end; before the values of the parameters and of a point), in the fields of a plan of `plan/1` (`start`, `end`, `preinit`, `events`, `steady_state`, `output`, `times`, `time_shift`, `steady_state_output`; an assignment `{"target", "kind", "value"}` or `{"target", "kind", "formula"}`), and the time `end` a group which outputs the times of its data ends at (`Plan.until`), `null` for a group which simulates to the end of its plan.
- `fit_models`: by model id (`fit_core.model_ids`), what the model of the fit adds to the SBML of the model (`observable_sbml.Entities`, `_observable_entities`): `constants` (a constant helper parameter and its value), `rules` (a helper parameter and the MathML of its assignment rule) and `observables` (an observable and the MathML of its assignment rule), each in the order the parameters are added (constants, then rules, then observables); `null` for a problem with gaps. Every parameter is global, `value` its number for a constant and `0.0` otherwise, with the unit `dimensionless` in a document of level 3.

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
| `change_fold_constant` | a change of a formula of constants of the simulation which is no linear form (`10 * ka / (ka + 1)`), which the executor folds into its number |
| `validation_custom` | a PK cmax of training data and a `Custom` observable of validation data in one group: the validation data is evaluated in python and is no curve of a request |
| `zero_measurement`, `zero_mapping_weight` | a weight of zero of a measurement and of a mapping (an infinite noise of the request) |
| `two_models`, `models_under_one_key` | two models under two keys, and two experiments which read two models under one key (`m`, `m-1`) |
| `observables_pointwise` | timecourse observables which read each other and declare a unit (columns of the model of the fit) |
| `kept_reductions` | a group which keeps its output: PK parameters and the reductions `max`, `min`, `mean`, `at` of formulas |
| `scan_doses`, `scan_between`, `scan_pinned` | a scan group: a curve per point, data between the points (a curve over the dimension), and a scan which sets the target of a parameter read by a formula before the simulation (pins and derived values) |
| `likelihood_normal`, `likelihood_laplace`, `likelihood_noise_parameter`, `likelihood_formula` | likelihoods of PEtab problems: a fixed normal and Laplace noise, an estimated scale of the noise (a noise column) and an observable formula with noise placeholders of numbers per measurement |
| `posterior_prior`, `posterior_correlated` | posteriors: a normal prior, and two correlated normal priors with the analyses |
| `likelihood_gsd` | geometric means of groups of subjects (a count per point) with their geometric standard deviations under the likelihood of their log-normal noise of a fixed scale `log(gsd)` per measurement, which the curve reads as a logarithmic column; with the analyses |
| `nan_data` | a missing measurement and a missing error under error weighting |
| `own_linear_scale` | a parameter on the linear scale of its own under a linear default (`own_scale`), which a logarithmic sampling of the starts draws uniformly, next to one of the default scale, which it draws log-uniformly; with the seeded fits |
| `gap_derived` | a rate which a function of python derives from an external parameter of the fit, `k = theta ** 2 * k` of the model of the toy project (`tests.fit.hooks.Squared`), a hybridization without a network: the oracle of the host round of derived values |
| `gap_*` | one problem per kind of gap of `gaps_of` which the bindings of sbmlsim-core 0.46 reach, with the residuals of python, see below; the oracle of the gaps a planner closes |
| `gap_parameter_versions` | the HCTZ fit of the PK data with the dissolution rate in a version of the oral and one of the intravenous data (`FitParameter.mappings`), parameters which write their target in the simulations of a part of the data, recorded with 0.57 after the corpus |

The gaps of the corpus, by code and by what reaches it:

- `loss_function`: `gap_loss_function` (soft_l1).
- `residual`: `gap_residual` (residuals to the baseline).
- `parameter`: `gap_parameter_bounds` (an infinite bound), `gap_parameter_equal_bounds` (bounds which are not increasing), `gap_parameter_versions` (parameters of a part of the data).
- `weights`: `gap_weights` (an infinite weight), `gap_weights_nan` (a weight which is no number).
- `observable`: `gap_observable_x` (a timecourse over another selection in a group which keeps its output), `gap_observable_reduction` (a timecourse which reads a reduction), `gap_observable_custom` (a `Custom` observable), `gap_observable_custom_timecourse` (a `Custom` timecourse against the data of a timecourse), `gap_observable_two_reductions` (a formula of two reductions), `gap_observable_fitted_dose` (a `PK` observable whose dose the fit moves; its dose is set at a change, so the case has `parameter_value` as well), `gap_observable_fitted_dose_parameters` (the same with the parameters of the analysis which divide by the dose, `cl_f` and `cmax_dn`).
- `change_value`: `gap_change_value` (a change of a formula which is no linear form), `gap_change_value_parameter` (a formula of the state and of the parameter of the fit, `Aurine * ke`, which 0.57 reports as `parameter_value` as well).
- `parameter_value`: `gap_parameter_value_steady_state` (a steady state whose pre-initialization reads a parameter of the fit), `gap_parameter_value_steady_state_product` (one which is no linear form of it, `ke * ke`), `gap_parameter_value_change` (a parameter which a change of the plan sets), `gap_parameter_value_redose` (a parameter which two changes set, a repeated dose), `gap_parameter_value_fold` (a change of a formula of the parameter alone, `10 * ke / (ke + 1)`).
- `derived` and `parameter`: `gap_derived` (derived changes of a function of python, which read an external parameter, a target which is no entity of the model).
- `objective`: `gap_objective_placeholder` (a noise placeholder which is one of two estimated parameters per measurement), `gap_objective_prior_kind` (a gamma prior), `gap_objective_prior_cauchy`, `gap_objective_prior_chisquare`, `gap_objective_prior_exponential`, `gap_objective_prior_rayleigh` (the other kinds of PEtab v2 which 0.57 does not send), `gap_objective_prior_support` (a uniform prior narrower than the bounds), `gap_objective_prior_unit` (a prior of a parameter whose unit factor is not 1; its density at the recorded points, a score of 43.5, underflows in scipy, which python scores with the penalty `1e3`), `gap_objective_prior_unit_inside` and `gap_objective_prior_unit_chisquare` (the same at a density which does not underflow, a normal and a chi-squared prior), `gap_objective_log_measurement` (a measurement of zero under a log-normal noise, whose evaluation fails).

What becomes of a gap in sbmlsim-core (`docs/fitproblem.md`, section Gaps, of sbmlsim-core): a gap whose python residuals are meaningful is closed, its request built by rules beyond the ones above (the priors of every kind of PEtab and of a unit factor, a scale of a noise per run of placeholder values, the field `baseline` of a curve, the formulas at a change as expressions of the model of the fit, the changes of the target of a parameter as forms of a constant which holds its value, the linear forms of a steady state as derived values, a value before an initialization which is no linear form of the parameters as a derived value of an expression the engine evaluates, the reduction `formula`, also of a timecourse over another column interpolated over that column, the doses of a `PK` observable read from the simulation where the fit moves them, and a `Custom` observable as a curve of the host, whose values the host answers at every evaluation), and its residuals are the ones of the record within the rule of the residuals below; the versions of a parameter (`gap_parameter_versions`) are held by a constant of the models of the fit and set as derived values in the conditions of the groups they cover, and equal bounds (`gap_parameter_equal_bounds`) are evaluated at the value of the parameter, which an optimization refuses; a gap whose python result is degenerate or an error stays a refusal in the words of `gaps_of`, by the same codes and messages as the record (a gap 0.57 named once per group named once): `gap_weights`, `gap_weights_nan` and `gap_objective_log_measurement`. `gap_loss_function` and `gap_parameter_bounds` are refusals of the optimizer, whose residuals a planner builds with the refusal lifted (the loss applied to the residuals of the request). The jacobians python recorded for these cases are central differences: the jacobian of an engine agrees with them within their own error (their truncation estimated from a difference of half the step, the error of the integration over the step and, for a curve which reads the steps of the integrator, the noise of those steps, the difference of its residuals on the steps and on a uniform grid at both ends of the step).

Of `gaps_of_a_fit` the record has `runs` (a differential evolution of 2 runs) for every case, of `gaps_of_the_profiles` `parameters` (a fit of one parameter) and `reoptimize`.

Not in the corpus, and why:

- reached only with bindings older than the floor of sbmlsim: `models`, `bindings`, `data_at_change` and the bindings gate of a zero weight in `weights`;
- no `fitproblem/1` exists: `engine` (another engine);
- not reached by sbmlsim 0.57: `x` (a timecourse over another selection reaches `observable` first), a negative weight (refused by `initialize`), a lower bound of zero or below on a logarithmic scale and an infinite bound on one (refused by `initialize`), a zero mean of normalized residuals (refused by `initialize` for training data); the gap `scan` of earlier releases no longer exists (a formula before the simulation which reads a pinned target is a pin and a derived value, `scan_pinned`);
- reachable but without a case: `unsupported` and `request` (what the engine refuses when a request is built, no problem of the tests reaches them with 0.46), `optimizer` (an argument of a fit which is no setting of the engine; the record uses none), of `observable` the flags of a `PK` observable, a time of `at` which is no number, a dose pkpdutils does not analyse, an observable model of a group which keeps its output and a logarithmic or estimated noise of such a group, of `objective` a noise formula the model of the fit cannot carry and a noise observable with placeholder rows, of `parameter` a parameter which writes other targets or factors in two groups.

### The comparison by meaning

`compare` of `scripts/fit_fixtures.py` compares a record the current code writes with this one: the keys of every mapping in their order, the lengths of the arrays, the integers, the booleans and the texts as they are (with another C library than glibc a text is compared between its numbers and every number by the rule of its field), and every double by the rule of its field. A rule relative to "the field" is relative to the largest magnitude of the value of the innermost key the number is under (a whole matrix or array; a number of its own is relative to itself), and every column of a table of the metrics is a field of its own.

With glibc: the document `fitproblem/1`, the request `fit/1`, the residual rows and the gaps by their bits (the request folds integrated values, which are bits with glibc, `tests/native.py`); the residuals, the costs, the evaluation and a jacobian of sensitivities within 4 units in the last place; the points `x` (the `log10` of numpy of a value of the model), the starts and the arguments of a fit within 8; a jacobian of central differences within `1e-6` of its field, the analyses within `1e-9` of their field and the profile within `1e-3` of its field. With another C library the document by its bits, every other double within the relative `1e-7` of `tests/native.py`, a jacobian of sensitivities within `1e-6` and one of central differences within `1e-3` of its field, the analyses within `1e-5`. Disabling the CPU features of numpy above its baseline (`NPY_DISABLE_CPU_FEATURES=X86_V3`) gives the record within these rules on the machine which wrote it.

The seeded fits are compared by their cost within `1e-6` relative and their starts and arguments as above; the optimum `x` within `1e-3` relative only for the fits of `toy_decay`. The least squares fits of `hctz_pk` end on a ridge of the cost (`Ka_dis_hctz * GU__HCTZABS_k` is what the data constrains: the two runs of `lsq_linear` end at Ka 1.10 and 0.35 with the same product, the first with status 3), so where a run stops on it depends on the steps of the optimizer, and residuals which differ from the ones of 0.57 in their last bit (58 of the 186 residuals of its first point) end some runs in other minima; their rules (`_compare_ridge_fits`, `_compare_ridge_profile`): the starts, seeds and arguments as above; every run converged (or stopped where its recorded run stopped, at the `maxiter` of the arguments of `de_polish`) and ends no higher than the cost of its start; the best run of every fit within the tolerance of the ridge of the recorded best, twice the largest relative spread of the two recorded runs of a fit which both end on the ridge (below one percent; 1.97e-3); a run within that tolerance of its recorded run, or else within the costs of scipy's runs from its start moved by the relative offsets `NUDGES` of `scripts/optimizer_oracles.py` (`ridge/hctz_pk_second_start.json`, the second starts of `lsq_linear`, `lsq_soft_l1` and `lsq_arctan`) widened by that tolerance; and the profile of `KI__HCTZEX_k` (its `values`, `costs` and `paths`) point for point within the envelope of the 75 profiles from the parameter set moved by the offsets of `scripts/analysis_oracles.py` (`ridge/hctz_pk_profile_nudged.json`), widened by `1e-3` of the field, its other fields by the rule of a profile. `ridge/` holds copies of the two oracles of sbmlsim-core (`crates/fitproblem/tests/data/hctz_pk_second_start.json` and `testdata/fit/analyses/hctz_pk_profile_nudged.json`). The evaluations and the status of a fit are recorded and not compared. `core_version` is not compared.

Three exemptions, each limited to the records and fields it names (`scripts/fit_fixtures.py`):

- `own_scale` (`OWN_SCALE_EXEMPT`): the records written before the field `own_scale` of a parameter, whose documents carry it now; a fresh `own_scale: true` which the recorded parameter has not is dropped, nothing else.
- The synthetic values of the batch of a `PK` reduction (`.batch.values` of a request, `BATCH_ULPS`, 8 units in the last place): the probe timecourse of the batch, `exp(-ke t) - exp(-ka t)`, which the engine replaces with the values of every simulation, so no residual reads them. The record has the exponentials of numpy (verified bitwise against them on the machine which wrote it), sbmlsim-core the ones of the portable `libm` of Rust, the same bits on every target, wasm included, which differ from numpy's by up to 2 units in the last place in 15 of the 97 values of `kept_reductions`; the cause is the exponential of the math library, not the document or the request builder, and sbmlsim-core's tests have the same exemption.
- A prior row of `gap_objective_prior_unit` (`PRIOR_UNDERFLOW_EXEMPT`): the density of its normal prior (the mean 1.3, the standard deviation 0.2) at the recorded value 10, a score of 43.5, underflows in scipy, `exp(-946)`, which 0.57 scored with the penalty `1e3`; that row is compared with the closed form of the log density of the prior truncated at its bounds, `sqrt(c - 2 log p)` (`_normal_prior_row`), within `1e-12`, and the cost of the point with the recorded cost corrected by the row (`- 1e6 / 2 + row^2 / 2`) within `1e-12` relative; every other residual by its rule. `gap_objective_prior_unit_inside` covers the same prior at a density which does not underflow.
