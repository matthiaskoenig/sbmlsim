# Release notes for sbmlsim (unreleased)
![sbmlsim](https://github.com/matthiaskoenig/sbmlsim/raw/develop/docs/images/favicon/sbmlsim-100x100-300dpi.png)

The planning of simulations and scans moves into sbmlsim-core: the planner of sbmlsim-core compiles the plans of every engine and runs the scans of the engine core.

## Changes

- **The scans of the engine core run in sbmlsim-core.** `Simulator(engine="core").run` hands the scan with its observables to the planner of sbmlsim-core (`sbmlsim.simulator.scan_core`), which plans the requests of the engine, folds the formulas at the changes, evaluates the `Formula` and `PK` observables and interpolates onto the grid; a `Custom` observable is still a function of python, which the planner asks for. The result is the `ScanResult` of every engine (`sbmlsim.result.from_core`).
- **The plans of every engine come from sbmlsim-core.** roadrunner, COPASI, AMICI and the fit run the plans sbmlsim-core compiles (`sbmlsim.simulator.plans`), so the units and the kinds of the targets of a plan are the ones of the engine core for every engine.
- **Models sbmlsim-core refuses are refused by every engine.** Since the plans of every engine are compiled by sbmlsim-core, roadrunner, COPASI and AMICI refuse a model the compiler of sbmlsim-core refuses, e.g. a draw of a distribution of `distrib` in a math, a fast reaction or a package the model requires, with an `UnsupportedModelError` which names the engine, the model and the reason of the compiler. See the section Engines of [Simulations](https://matthiaskoenig.github.io/sbmlsim/simulation/#engines).
- **sbmlsim-core 0.45.0.** sbmlsim requires `sbmlsim-core>=0.45.0`, the release which carries the planner (`sbmlsim_core.scan`).
