# Examples

Runnable examples for sbmlsim. They are **not** part of the package: they are not installed with `pip install sbmlsim`, they are read and run from a checkout of the repository.

Every example is a module of the `examples` package, so it is run from the root of the repository with

```bash
python -m examples.timecourse
python -m examples.scan
python -m examples.sensitivity.sensitivity_example
```

An example writes what it creates into the current working directory: figures are saved as `svg` next to it, simulation experiments write their results into `results/`. No example opens a window: a `Chart` of the renderer is saved to a file, never shown, so that the examples also run on a machine without a display. The models and data an example reads stay next to the example.

## What is where

| path | content |
| --- | --- |
| `examples/timecourse.py` | simulations of the repressilator: the steps of the integrator, changes before the initialization and a change at a time on an equidistant grid |
| `examples/scan.py` | parameter scans of dimension 0, 1 and 2, including a scan over a distribution of parameter values |
| `examples/observables.py` | observables of a scan: a formula of the mass concentration, the PK analysis of pkpdutils and a custom function of midazolam over three doses |
| `examples/experiment_scans.py` | scans and observables in a simulation experiment: the PK parameters of midazolam over three doses as labelled arrays, read by the labels of the doses, drawn as curves per dose, cmax over the dose with synthetic data and a band over Latin hypercube draws, and a short fit of the maximal velocity of the metabolism to the cmax over the doses |
| `examples/fit_sampling.py` | sampling of the start values of the PK fit of the HCTZ example by sbmlsim-core, uniform and logarithmic, with and without latin hypercube sampling |
| `examples/units.py` | units of a model and changes with pint quantities |
| `examples/model_sensitivity.py` | a local design and lognormal draws of all parameters of the repressilator, with their mean and range |
| `examples/uncertainty_midazolam.py` | the uncertainty of the pharmacokinetics of midazolam with and without an inhibitor of CYP3A4: an uncertain dose, body weight and height (correlated) and an uncertain clearance parameter, propagated with common random numbers and an adaptive number of draws, the summaries with their Monte Carlo errors, the contributions and the probability of an interaction |
| `examples/curve_types/` | a two reaction model (created with sbmlutils) and a simulation experiment showing the curve types of the plots |
| `examples/initial_assignment/` | a simulation experiment on a model with initial assignments and changes of the assigned parameters |
| `examples/glucose/` | dose response experiment of the hepatic glucose model with data from PK-DB, the hormones drawn as observables over the glucose dimension |
| `examples/interpolation/` | three interpolation methods, glucose uptake driven by measured plasma glucose, and an ATP/ADP dose response driven by glucose |
| `examples/demo/` | the demo model with scans and sensitivity simulations as a simulation experiment, with the initial values drawn as curves with a colour bar |
| `examples/repressilator/` | the repressilator as a simulation experiment, with post processing functions and scans |
| `examples/hctz_fitting/` | hydrochlorothiazide pharmacokinetics: a whole body model, simulation experiments against the data of Beermann 1976 and Patel 1984 (with the cmax and AUC of HCTZ over the dose) and the parameter fitting problems built on them (`examples/hctz_fitting/fitting/`) |
| `examples/panels/` | the interactive panels and the two page app of the HCTZ model, declared in python (`hctz.py`, `PROJECT`): the panel of the renal function with two knobs, two curves and the study data of Beermann 1976 under the urine curve, and the two panels of the dose, which `python -m sbmlsim.serve --model hctz=examples.panels.hctz:PROJECT` serves and the tests of the service and of sbmlsim-web run against; and the map panel, the drawing whose regions open knobs and the live figure of a toy lobule of 20 zones (`lobule.py`, `PROJECT`, its model `lobule.xml` written by `python -m examples.panels.lobule_model`), which `python -m sbmlsim.serve --model lobule=examples.panels.lobule:PROJECT` serves; and the protocols of medium changes of the toy lobule (`protocols.py`, `PROJECT`): changes of a formula over the state and a knob, a choice knob of the protocol, a map whose ATP is a converted readout in percent and the live figure of an experiment of medium changes, which `python -m sbmlsim.serve --model protocols=examples.panels.protocols:PROJECT` serves; and a drug on a marker in steady state (`equilibrium.py`, `PROJECT`, its model written into a temporary directory of the process): the experiment `Equilibrium`, whose simulations start from the steady state of their condition and shift their time, and whose scan of the renal function draws the amount excreted at the end, and the panel `equilibrium`, which equilibrates every point in the renal function a reader sets and shifts its time so the dose is at 0, and the four live figures of the experiment, of which `renal` is a curve of one point per simulation of the scan, which `python -m sbmlsim.serve --model equilibrium=examples.panels.equilibrium:PROJECT` serves |
| `examples/sensitivity/` | the local, Sobol, FAST and Morris analyses of a simple chain model, each a design of the sampler, a run of the scan core with observables and a dimension of conditions, and the indices on the result |
| `examples/petab/` | PEtab parameter estimation problems of the [benchmark collection](https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab). `benchmark.py` reads `Perelson_Science1996` or `Boehm_JProteomeRes2014` in PEtab v2, fits its maximum likelihood estimate with sbmlsim, analyses the identifiability and reports it. `tutorial/` is the problem of the PEtab v2 tutorial as a `SimulationExperiment`: `python -m examples.petab.tutorial` writes it as PEtab v2, compares the tables with the tutorial, reads it back and fits it with the standard deviations of the noise estimated. The PEtab v2 layer on the HCTZ problem is `examples/hctz_fitting/fitting/petab_problem.py` |
| `examples/sciml/` | hybrid problems of PEtab SciML: `lotka_volterra_fit.py` reads the case 001 of the test suite (`examples/sciml/lotka_volterra/`, a network in the right hand side), improves it with a short fit in one process, reports the fit and writes the fitted problem as PEtab SciML again; `neural_ode/` is a neural ODE defined in python, fitted once from the values of its network and in parallel from random starts, with validation data after the training data, written as PEtab SciML |
| `examples/comparison/` | comparison of simulation results between simulators. `diff_example.py` compares the engine core with [JWS Online](https://jjj.bio.vu.nl) on the repressilator with `sbmlsim.comparison.diff`; the comparison of the engine core with roadrunner, COPASI and AMICI is [sbmlsim-compare](https://github.com/matthiaskoenig/sbmlsim-compare)'s |

## Tests

`tests/examples/test_example_scripts.py` runs the examples which work offline and without tools which are no extra of sbmlsim as `python -m examples.<module>` in a temporary working directory, so an example which breaks fails the test suite.

A curve draws one line: the point of a scan it shows is selected with `Data(sel=...)`; `examples/demo`, `examples/glucose` and `examples/repressilator` run and are tested.

`examples/hctz_fitting` is the reference problem of the parameter fitting: `python -m examples.hctz_fitting.simulations` runs the simulation experiments, `python -m examples.hctz_fitting.fitting.fitting` the fit, and `python -m examples.hctz_fitting.fitting.run_report <parameters.json>` creates the report of a finished fit again, or of several fits at once, without optimizing. `python -m examples.hctz_fitting.fitting.identifiability` runs a global optimization followed by the profile likelihood of the best parameter set, and `python -m examples.hctz_fitting.fitting.identifiability_report <parameters.json>` computes the profiles of stored parameters. `python -m examples.hctz_fitting.fitting.petab_problem` writes the fit as a PEtab v2 problem, validates it with `petab` and reads it back, and reports what PEtab cannot express about the fit. These are the general tools of `sbmlsim.fit.cli` and `sbmlsim.fit.petab_v2` on the `FitDefinition` objects of `examples/hctz_fitting/fitting/fitting.py`, which is all the example has to provide (the fits `PK`, all pharmacokinetics data, and `IV`, the intravenous data of Beermann 1976). The tests in `tests/fit/` use it. `examples/hctz_fitting/project.py` is the `Project` of the example, see `sbmlsim.project`: its experiments, its fits, the scans `dose` and `sobol` (with Sobol indices) and the uncertainty analysis `cl`, the analyses the run layer resolves.
