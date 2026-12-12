# Identifiability

A fit always returns numbers. Whether your data actually determines those numbers is a separate question, and it decides whether you may interpret a fitted parameter, compare it between conditions or extrapolate with it. A parameter the data does not determine takes whatever value the optimizer happened to stop at.

`sbmlsim` has two analyses for this. Both start from a fitted parameter set:

| | [Profile likelihood](#profile-likelihood) | [Fisher information](#fisher-information) |
| --- | --- | --- |
| what it looks at | the cost along one parameter, with the others re-optimized | the curvature of the cost at the optimum |
| cost | one optimization per point, hundreds of simulations | one jacobian, `2k` simulations for `k` parameters |
| confidence intervals | can be asymmetric, unchanged by a transformation of the parameters | symmetric in the space the fit searches, exact only for a quadratic cost |
| finds | structural and practical non-identifiability | structural non-identifiability, sloppiness, correlated parameters |

The Fisher information is the fast local answer, the profile likelihood the slower and more reliable one. Where the two disagree, trust the profile.

## Quick start

The HCTZ example fits the model globally and then runs both analyses around the best parameter set:

```bash
python -m examples.hctz_fitting.fitting.identifiability --subset=PK --runs=2 --cores=4
```

It writes one report with the fit and a section **Identifiability** into `results/identifiability`. If you already have a fit, analyse its stored parameters without fitting again:

```bash
python -m examples.hctz_fitting.fitting.identifiability_report results/fit/<fit id>/parameters.json --cores=4
```

`<fit id>` is the directory a fit wrote its report into, e.g. `PK_20260908_144538__ea1ff`. The command reads the `optimization_result.json` next to the parameters, so the analyses run with the settings of the fit and the report shows how the fit was done. `--no-fisher` leaves out the Fisher information, and `--parameter` (repeatable) profiles only the named parameters. The tool is `identifiability_cli` of `sbmlsim.fit.cli`, which you can reuse for your own fit definitions like `fit_cli`.

In python, a `FitRun` returned by `run_fit` computes both analyses for its best parameter set and adds them to its report:

```py
from pathlib import Path

from sbmlsim.fit.cli import run_fit
from sbmlsim.fit.options import OptimizationAlgorithmType

runs = run_fit(
    definition,
    opid="PK",
    algorithm=OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION,
    size=2,
    n_cores=4,
)
run = runs["PK"]
identifiability = run.identifiability(n_cores=4)
fisher = run.fisher()
run.report(output_dir=Path("results"), identifiability=identifiability, fisher=fisher)
```

`definition` is the `FitDefinition` of [Parameter fitting](fitting.md). The fit and the analyses run on the threads of sbmlsim-core, `n_cores` of them.

## What you get

The report section **Identifiability** has a table of the parameters with their confidence intervals and classification, an overview of all profiles and one figure per parameter. With the Fisher information it also shows the standard errors and intervals, the eigenvalues and the correlation of the parameters. If the Fisher information is rank deficient, the report says that its errors cannot be read. Every value and figure in the report has a `?` that explains what to look for. The report directory also gets `identifiability.json`, `identifiability.tsv`, `fisher.json` and `fisher.tsv`.

Each parameter is classified from the shape of its profile (`Identifiability`):

| class | profile | meaning |
| --- | --- | --- |
| `IDENTIFIABLE` | crosses the threshold on both sides of the optimum | the confidence interval is finite |
| `NON_IDENTIFIABLE_LOWER`, `NON_IDENTIFIABLE_UPPER`, `NON_IDENTIFIABLE` | has a minimum, but stays below the threshold up to the lower bound, the upper bound or both | practically non-identifiable: the data does not determine the parameter towards small or large values |
| `STRUCTURAL` | flat over the scanned range | other parameters compensate for it, the data carries no information about it |
| `NOT_CONVERGED` (`not_converged`) | a profile of the fit found a cost below the cost of the fitted parameter set by the threshold or more | the fit did not converge: no parameter of it has a confidence interval |

If a profile finds a lower cost than the fitted parameter set, the fit did not converge, and the analysis says so. The threshold is then taken relative to the lowest cost found. A lower cost within the threshold (`IdentifiabilityResult.better_optimum`) leaves the fitted parameter set inside the confidence region, and the intervals and classes stay valid. A lower cost beyond the threshold (`IdentifiabilityResult.not_converged`, 1.92 below the cost of the fit at 95 %) puts the fitted parameter set above the threshold of the better optimum. Every profile would then cross the threshold at the fitted value, and its interval would collapse onto the value. The analysis instead classifies every parameter `NOT_CONVERGED`, without a confidence interval, and names the better optimum: the profile, the value and the cost where it was found. The summary of a run of the kind has `not_converged: true`, and the report, its tables and the text report say so. Such a fit is not adopted (see [Adopted fits](fitting.md#adopted-fits)); fit it again, e.g. starting from the better optimum, whose parameters are the path of the profile at that point.

## What to do about a non-identifiable parameter

You have four options: measure something else, fix the parameter to a literature value, reduce the model so that the parameter and the ones coupled to it become one, or report the parameter as undetermined and do not interpret it. The paths of the other parameters along a profile show which parameters are coupled to it, and so which reduction fits (Maiwald et al. 2016).

A poorly determined parameter is not by itself a reason to distrust a model. The question that often matters more is whether the *prediction* you care about is determined, even when some parameters are not (Simpson & Maclaren 2023).

## Profile likelihood

The profile likelihood (Raue et al. 2009) fixes one parameter at a series of values around the optimum and optimizes all other parameters again at every value. The best cost as a function of the fixed parameter is its profile, and it is compared with a threshold:

```
cost_threshold = cost_min + chi2.ppf(alpha, df) / 2
```

The cost of a fit is the cost of `scipy.optimize.least_squares`, `cost = 0.5 * Σ r²` with the weighted residuals `r`. When the residuals are divided by the errors of the data, `2 * cost` is the negative log-likelihood up to a constant, and this is the threshold of the likelihood ratio test. With the confidence level `alpha = 0.95` and `df = 1` (pointwise intervals of single parameters) it is `1.92` above the minimal cost; `df` equal to the number of parameters gives simultaneous intervals. Where the profile crosses the threshold are the bounds of the confidence interval. With another weighting of the residuals the threshold is a heuristic on the same scale.

```py
from pathlib import Path

from sbmlsim.fit.identifiability import (
    ProfileSettings,
    plot_profile,
    plot_profiles,
    profile_likelihood,
)

result = profile_likelihood(
    problem=problem,
    settings=settings,
    parameter_set=parameter_sets[0],
    profile_settings=ProfileSettings(alpha=0.95, max_points=30),
    n_cores=4,
)
print(result.summary_df())
result.to_json(Path("identifiability.json"))
chart = plot_profiles(result)
chart.save("profiles.svg")
```

`problem`, `settings` and `parameter_sets` are the `OptimizationProblem`, the `FitSettings` and the fitted `ParameterSets` of [Parameter fitting](fitting.md).

The result is an `IdentifiabilityResult`: `summary_df()` is the table of the parameters with their intervals and classification, `report()` the same as text, and `to_json`/`from_json` store and load it. It holds a `ParameterProfile` per parameter with the values, the costs, the paths of all other parameters and the confidence interval. `plot_profiles` draws all profiles, `plot_profile(result, pid)` one profile with the paths of the other parameters along it. `plot_profiles(result, page=2)` draws a page of the profiles, at most `PROFILE_ROWS` rows of `PROFILE_COLUMNS` profiles (5 of 3), `profile_pages(result)` gives the parameters of every page, and `plot_all(result, output_dir)` writes the pages as `profiles`, `profiles_2` and so on with the figure `profile_<pid>` of every profile, as the report of a fit shows them: a fit with the noise parameters of its error models easily has 30 to 40 parameters, and one figure of all of them would neither fit on a page of the report document nor stay within the pixels of a PNG. Both return a `sbmlsim.plot.Chart` of the renderer of sbmlsim-core and save it when you pass `path=` (`.svg` or `.png`), with its spec as `.json` next to it; a chart is saved later with `chart.save(path)` and shows itself in a notebook. The threshold is the dashed line, the confidence interval the band in the colour of the identifiability.

How the scans work:

- The scans run in the space the fit searches, i.e. the scale of every parameter (`FitParameter.scale` or `FitSettings.parameter_scale`), and the steps of `ProfileSettings` are in decades of the parameter.
- Every scan starts at the scale of its parameter. The cost around the optimum rises by `d² / (2 s²)` over a distance `d`, with `s` the standard error of the parameter in the space the scans run in, so the first step is `sqrt(2 max_rise) s` with the standard errors of the [Fisher information](#fisher-information) of the optimum, clamped to `[min_step, max_step]` (one jacobian before the scans). A parameter the data does not constrain has no standard error and starts at `initial_step`, and so does every parameter when the information cannot be computed at all.
- The step size adapts. A step that raises the cost by more than `max_cost_fraction` of the distance to the threshold is made smaller and repeated, a step that raises it only a little is made larger by `step_factor`. This resolves the profile where it changes. A step is made smaller by the curvature its own rise gives, not by a fixed factor: the profile is locally quadratic in the step, so the step whose rise is half of what the walk allows is `step * sqrt(max_rise / (2 rise))` and one correction reaches the scale of the profile, where halving needs several and discards the re-optimization which measured each of them (0.41.0, #647).
- Each point starts the optimization of the other parameters from the previous point, with the trust region of a fit (the arguments of `scipy.optimize.least_squares` in `optimizer_kwargs`), and their paths are stored.
- A scan stops when the profile crosses the threshold, at the bound of the parameter, or after `max_points` points.
- sbmlsim-core walks the whole analysis from the document of the problem (`DocumentProblem.analyses`): the first steps, the two scans of every parameter one after another, the optimizations of their points and the evaluations of those, which run on `n_cores` threads of the engine, and the intervals and classifications; the analysis reaches python once, as an answer, so it reports the progress of its profiles once they are there and calls `on_profile` for every profile then. The profiles do not depend on the number of threads, and the profile of a parameter alone is its profile in an analysis of several parameters, which is what the units of the run layer are. On the cases of the fit fixtures the profiles are the ones of the scans of sbmlsim 0.57 within `1e-3` of their field, most of them to the bit; on the ridge of the HCTZ PK fit, `Ka_dis_hctz * GU__HCTZABS_k`, where the fit of a point ends where the noise of its steps takes it, sbmlsim 0.57 itself moved `Ka_dis_hctz` by up to 6 % from parameter sets `1e-13` to `1e-9` apart, and the profile of the engine lies within the envelope of those profiles widened by `1e-3` of its field, the rule of a profile.
- A point whose evaluation fails has an infinite cost and did not converge, and a profile with such a point is not classified. Inside the optimization of the other parameters at a point, an evaluation which fails is the residual `1e3` of every row of the engine, where sbmlsim 0.57 gave the residuals of a failure of its python, so an optimization which passes a region where the model fails can take another path than it did in 0.57.
- The `timeout` of the settings gives up the scans which have not begun when it passed, counted from the start of the scans; their parameters have no profile and are named in `incomplete`, and the analysis returns the profiles it has. The settings have no time of a single scan: `scan_timeout` of sbmlsim 0.57 is no setting, and a record which has it is rewritten by `python -m sbmlsim.run migrate` (see [Records of an earlier version](fitting.md#records-of-an-earlier-version)), which leaves it out where it was no limit and refuses a limit.
- The profiles are walked in sbmlsim-core. Where they were walked is recorded with the analysis, `IdentifiabilityResult.profiles_of` (`engine`; `python` for a record of sbmlsim 0.57 or earlier whose scans ran in python, `mixed` for a result whose parts were not all walked in one place), which the summary of a run of the kind names. A record of an earlier version is migrated once with `python -m sbmlsim.run migrate` ([Fitting](fitting.md#records-of-an-earlier-version)).
- `pids` restricts the analysis to some of the parameters.
- `ProfileSettings(reoptimize=False)` keeps the other parameters at the optimum. That is a plain scan of the cost and a lower bound of the profile: fast and enough to find non-identifiable parameters, but its intervals are too narrow for coupled parameters.

A long analysis says that it runs: its profiles are the steps of the activity of the analysis, with the count, the elapsed time and the cores, the CPU and the memory of the run, which count once sbmlsim-core answered with all of them, see [Progress](run.md#progress-and-provenance).

## Fisher information

The Fisher information is the local alternative to the profile: the curvature of the cost at the optimum, computed from one jacobian. For a fit that minimizes `cost = 0.5 * Σ r²`, the Gauss-Newton approximation of the Hessian is the Fisher information matrix, and its inverse, scaled by the variance of the residuals, is the covariance of the parameters:

```
FIM = J' J,   cov = σ² (J' J)⁻¹,   σ² = 2 cost / (n - k)
```

A fit of the `likelihood` or the `posterior` has its residuals in units of the noise of the data, so its covariance is `(J' J)⁻¹` without `σ²` and its intervals are the ones of the normal distribution; the Fisher information is the one of the data, the priors of a fit of the posterior are no part of it (the [Laplace approximation of the posterior](uncertainty.md#the-posterior-of-a-fit) adds them).

Here `J = ∂r/∂θ` is the jacobian in the space the optimizer searches (`FitSettings.parameter_scale`), `n` the number of data points and `k` the number of parameters. sbmlsim-core computes the information from the document of the problem: the matrix, its decomposition and the statistics, see [Where the jacobian comes from](#where-the-jacobian-comes-from); an information of a parameter set whose evaluation fails is refused, naming it. A jacobian of central differences takes the relative step `step`, by default the cube root of `relative_tolerance` of the settings, `1e-2` for the default `1e-6`. The simulations are exact only to that tolerance, and a much smaller step divides this noise by a tiny number: on the HCTZ fit a step of `1e-6` gave standard errors up to 30 times too small.

```py
from sbmlsim.fit.fisher import fisher_information

fim = fisher_information(
    problem=problem, settings=settings, parameter_set=parameter_sets[0], n_cores=4
)
print(fim.summary_df)
print(fim.correlation)
print(fim.rank, fim.is_identifiable, fim.condition_number)
```

### Where the jacobian comes from

The jacobian is the one of sbmlsim-core, which evaluates every problem from its document (`OptimizationProblem.jacobian`): the forward sensitivities of its conditions where the problem has them, the derivatives of the residuals, integrated next to the states, one simulation per condition instead of two per parameter and condition, and the central differences of sbmlsim-core otherwise (`OptimizationProblem.refused_jacobian` says why a problem has no sensitivities, e.g. the derived values of a hybridization), of a step which balances the noise of the integrator against the truncation of the difference (`default_step`: `1e-2` of the parameter for the default tolerance `1e-6`, the cube root of the noise). `fisher_information` reports which of the two a matrix came from in `jacobian_of`, and the `fisher.json` of a record keeps it.

The sensitivities are not only cheaper, they are a different kind of answer: a difference quotient divides the noise of the integrator by its step, so its accuracy stops at the tolerance of the simulation however the step is chosen. At the default tolerance of `1e-6` the central differences of the iv fit of the HCTZ example are 1.5 % off the sensitivities and the single small entries of the jacobian of its PK fit are off by 100 %, where the sensitivities of that tolerance give the information of a tolerance of `1e-10` to a thousandth. The standard errors, the correlations and the rank of a sloppy model are read off the small entries of that matrix, which is why the information takes the sensitivities where the problem has them.

`require_sensitivities=True` requires the sensitivities and names why a problem has none, and a `step=` which is given asks for the central differences of that step. The command line has the switch as `--require-sensitivities`, the kinds `fisher`, `identifiability` and `fit` as the field `require_sensitivities` of their spec; where the jacobian comes from is recorded as `FisherInformation.jacobian_of` (`sensitivities` or `central_differences`) and is in the summary of a run of those kinds.

The jacobian is one batch of sbmlsim-core on the threads of the problem, the points of the differences as the conditions of the sensitivities, so it needs no workers, and the commands pass their `--cores` to the threads of the fit and of the analyses.

What the result tells you:

- `summary_df` lists each parameter with its standard error, coefficient of variation and confidence interval `θ ± t · SE`. The interval is computed in the scaled space and transformed back, so on a logarithmic scale it is not symmetric around the value. The column `scale` appears when the parameters are searched in different spaces.
- `correlation` is the correlation of the parameters. A pair near `±1` is determined only together: the fit trades one against the other.
- `eigenvalues` say what the data constrains. A small eigenvalue is a combination of parameters the data does not determine. `rank` counts the directions the data does determine, and `is_identifiable` is true when that is all of them.
- `condition_number`, the ratio of the largest to the smallest eigenvalue, measures how sloppy the problem is.

A parameter that no data informs has a zero column in the jacobian and gives a zero eigenvalue, so the Fisher information finds structural non-identifiability without any scan. For example, intravenous data of HCTZ determines the renal excretion but carries no information about the absorption of an oral dose, so a fit of the absorption on that data alone has a rank deficient Fisher information.

The two analyses disagree where the cost is not quadratic around the optimum, which is common for non-linear models. A parameter that the Fisher information calls determined and the profile calls non-identifiable has a cost that is curved at the optimum and flat further away. The loss rate `delta` of the infected cells in the `Perelson_Science1996` example of the [benchmark collection](petab_benchmark.md#fitting-a-problem-of-the-collection) is such a parameter.

## Background

A parameter is identifiable when no other value of it could have produced the data. Two kinds of failure are usually distinguished (Raue et al. 2014, Wieland et al. 2021):

- **Structural non-identifiability** is a property of the model and what is observed, not of the data. The parameter enters the observables only in combination with others, so no amount of data of that kind determines it, only a product, ratio or sum. A concentration `k * S` observed alone can never separate `k` from `S`. This is decided on the equations, with differential algebra or Lie derivatives (Bellman & Åström 1970, Chiş et al. 2011, Villaverde et al. 2016). `sbmlsim` does not do this analysis, but a structural non-identifiability shows up in both analyses above as a perfectly flat direction.
- **Practical non-identifiability** is a property of the model *and the data at hand*. The parameter is determined in principle, but the data is too sparse, too noisy or measured at the wrong times, so its confidence interval extends to infinity in one or both directions. More or better data fixes this. A structural non-identifiability needs a different model or different measurements.

Between the two, most models in systems biology are **sloppy**: a few combinations of parameters are well determined and many are poorly determined, with sensitivities spread over orders of magnitude (Gutenkunst et al. 2007, Transtrum et al. 2015). A sloppy model still predicts well along the directions the data constrains. The profile likelihood gives reliable intervals where the cost is not quadratic, which is where the intervals of the Fisher information fail (Raue et al. 2009, Wieland et al. 2021).

The publications are listed under [References](references.md#parameter-fitting).
