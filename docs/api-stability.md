# Stable API

`sbmlsim` keeps a part of its public API stable, which other packages build on, e.g. [sbmlsim-compare](https://github.com/matthiaskoenig/sbmlsim-compare), which compares the engine core of `sbmlsim` with other simulators through it. The names on this page are the stable API.

## The rule

- A name on this page keeps its import path, its meaning and the parameters it takes within a minor release (`0.61.x`). A minor release may change it; its release notes say how.
- Every other name of `sbmlsim`, and every name with a leading underscore, may change in any release. A name which is not on this page is no promise, however public it looks.
- A name leaves the stable API in a minor release, which names it with its replacement in its release notes; there is no deprecation period, every library of sbmlsim runs on the latest releases.

`tests/test_api_stability.py` keeps the list below as data: every name must import without a deprecation warning, and the tables of this page must list exactly these names.

## Simulations, scans and observables

A simulation, a scan over it and the values computed from every simulation, see [Simulations](simulation.md), [Parameter scans](scans.md) and [Observables](observables.md).

| Module | Names |
|---|---|
| `sbmlsim.simulation` | `Simulation`, `Change`, `Clamp`, `SteadyState`, `Scan`, `Dimension`, `Observable`, `ObservableKind`, `Formula`, `PK`, `Custom` |
| `sbmlsim.simulation.Simulation` | `from_json` |
| `sbmlsim.simulation.Scan` | `of` |
| `sbmlsim.simulation.ObservableKind` | `SCALAR`, `TIMECOURSE` |
| `sbmlsim.simulation.scan` | `DimensionKind`, `RESERVED` |
| `sbmlsim.simulation.scan.DimensionKind` | `VALUES`, `SIMULATIONS`, `MODELS` |
| `sbmlsim.simulation.sampling` | `references` |

## The simulator, the planner and the plans

`Simulator` simulates a model; the planner of sbmlsim-core compiles a scan against a model into a plan per simulation and model (`compile_scan`, `simulation_plan`), a frozen `Plan` without units, which a simulator of another engine can execute with the semantics of `sbmlsim`.

| Module | Names |
|---|---|
| `sbmlsim.simulator` | `Simulator`, `PlanCache` |
| `sbmlsim.simulator.PlanCache` | `get`, `count` |
| `sbmlsim.simulator.Simulator` | `simulate`, `run` |
| `sbmlsim.simulator.plans` | `compile_scan`, `simulation_plan`, `planning_model`, `SBMLPlanned` |
| `sbmlsim.simulator.plan` | `Plan`, `PlanEvent`, `Assignment`, `SteadyStatePlan`, `OutputMode`, `TIME_RTOL`, `time_tolerance`, `preinit_targets`, `model_units` |
| `sbmlsim.simulator.plan.Plan` | `from_dict` |
| `sbmlsim.simulator.plan.OutputMode` | `INTEGRATOR`, `TIMES` |
| `sbmlsim.simulator.formula` | `compile_formula`, `CompiledFormula`, `reduce_formula`, `evaluate_reduced` |

## Results

The result of a scan, an `xarray.Dataset` with units, and of one simulation, with the names of its variables and dimensions and the one linear interpolation onto a grid, which treats the two rows at a change and at an event of the model alike everywhere.

| Module | Names |
|---|---|
| `sbmlsim.result` | `ScanResult`, `TimecourseResult` |
| `sbmlsim.result.ScanResult` | `from_netcdf`, `combine` |
| `sbmlsim.result.scan` | `TIME`, `POINT`, `INDEX`, `STATUS`, `FLAGS`, `CHANGES`, `BLOCK`, `MAX_ERRORS`, `LostErrors` |
| `sbmlsim.result.timecourse` | `grid_weights`, `apply_weights`, `interpolate`, `without_states_before` |

## Models

`SBMLModel` is the model of `sbmlsim`: its SBML, its symbols, its units and its selections, compiled by the engine core; `load_model` loads one. A loaded model has the attributes `sbml` (the flattened SBML of level 3, with the clamps of the model and before the added parameters), `hierarchical`, `symbols` (`ModelSymbols`), `uinfo` (`UnitsInformation`), `selections`, `selections_given`, `changes`, `parameters`, `clamps`, `sid`, `name`, `source` and `engine` (`"core"`). The symbols, the absolute tolerances of the states and the runtime of the engine are stable as well, see [Models](models.md).

| Module | Names |
|---|---|
| `sbmlsim.model` | `AbstractModel`, `SBMLModel`, `load_model` |
| `sbmlsim.model.AbstractModel` | `LanguageType` |
| `sbmlsim.model.AbstractModel.LanguageType` | `SBML` |
| `sbmlsim.model.SBMLModel` | `from_abstract_model`, `label`, `engine_sbml`, `sbml_ids`, `default_selections`, `set_selections`, `has_selection`, `state_ids`, `loaded_value`, `value`, `Q`, `set_integrator_settings`, `integrator_state`, `set_integrator_state`, `request_settings`, `tolerances`, `planning_model` |
| `sbmlsim.model.model_resources` | `Source` |
| `sbmlsim.model.model_resources.Source` | `from_source` |
| `sbmlsim.model.symbols` | `ModelSymbols`, `EventSymbols`, `TargetKind`, `EVENT_PREFIX`, `read_document`, `selection_math` |
| `sbmlsim.model.symbols.ModelSymbols` | `from_sbml` |
| `sbmlsim.model.symbols.TargetKind` | `COMPARTMENT`, `PARAMETER`, `SPECIES_AMOUNT`, `SPECIES_CONCENTRATION` |
| `sbmlsim.model.tolerances` | `AbsoluteTolerance`, `StateTolerance`, `state_tolerances` |
| `sbmlsim.model.tolerances.AbsoluteTolerance` | `of` |
| `sbmlsim.model.model_core` | `runtime`, `OPTIMIZE`, `JACOBIAN` |

## Units

One registry for the package and the units of a model, see [Units](units.md).

| Module | Names |
|---|---|
| `sbmlsim` | `Q`, `__version__` |
| `sbmlsim.units` | `ureg`, `Quantity`, `UnitRegistry`, `UnitsInformation` |
| `sbmlsim.units.ureg` | `Quantity`, `Unit` |
| `sbmlsim.units.UnitsInformation` | `from_sbml`, `from_sbml_doc` |

## Projects

A model package and its loading, see [Projects](project.md).

| Module | Names |
|---|---|
| `sbmlsim.project` | `Project`, `load_project` |
| `sbmlsim.project.Project` | `load_model`, `variant_path` |

## The engine, the math of SBML and the packaged models

| Module | Names |
|---|---|
| `sbmlsim.engine` | `UnsupportedModelError`, `import_core` |
| `sbmlsim.sbml_math` | `compile_math`, `math_formula` |
| `sbmlsim.uncertainty` | `Uncertain` |
| `sbmlsim.domains` | `DOMAIN`, `VALUE_SET_URL` |
| `sbmlsim.resources` | `REPRESSILATOR_SBML`, `DEMO_SBML`, `MIDAZOLAM_SBML`, `HCTZ_SBML` |

## Charts, pools and the output of scripts

The charts of the renderer of sbmlsim-core, the process pools of `sbmlsim` (a package which runs its own workers takes them from here, so one process has one set of pools with the start method and the rules of `sbmlsim`), the CPUs of the quota of the process, the events of a run and the output of a script.

| Module | Names |
|---|---|
| `sbmlsim.plot.chart` | `Chart`, `ChartAxis` |
| `sbmlsim.parallel` | `pool`, `stop`, `shutdown`, `resolve_workers`, `check_workers`, `in_worker`, `worker_cache`, `POOL_THRESHOLD` |
| `sbmlsim.cgroup` | `available_cpus` |
| `sbmlsim.events` | `emit`, `recording` |
| `sbmlsim.log` | `enable_rich_logging` |
| `sbmlsim.console` | `console` |
