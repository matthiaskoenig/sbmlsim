# Simulations

A `Simulation` says what to simulate: how long the model runs, which values you change before the start and during the run, and at which time points you want the results. You run it with `Simulator.run`. Simulation experiments, scans, parameter fits and PEtab problems all use the same `Simulation`, so what you learn on this page applies everywhere. The rules follow [PEtab v2](https://petab.readthedocs.io); [The semantics](#the-semantics) at the end lists them in full.

The examples use the HCTZ model of the [Tutorial](tutorial.md), a whole-body model of the diuretic hydrochlorothiazide that ships with `sbmlsim`.

## A simulation

Load the model with a `Simulator` and give the simulation an end time. `time_unit` is the unit of the times you write, here hours. The `Change` at time 0 gives a 25 mg tablet:

```python
from sbmlsim import Q
from sbmlsim.plot import Chart, ChartAxis
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import Change, Simulation
from sbmlsim.simulator import Simulator

simulator = Simulator()
model = simulator.load(HCTZ_SBML)

tablet = Change(0, {"PODOSE_hctz": Q(25, "mg")})
res = simulator.run(model, Simulation(time_unit="hr", end=24, changes=[tablet]))
print(res)
print("time unit of the result:", res.units["time"])
```

```text title="Output"
ScanResult(_point: 841; na, na_loop, na_urine, cl, cl_loop, cl_urine, Cki_plasma_hctz, Cli_plasma_hctz, ... (190 variables))
time unit of the result: min
```

You read a variable by its selection: `S` is the amount of a species and `[S]` its concentration. `[Cve_hctz]` is the HCTZ concentration in the venous plasma. The result is in the units of the model, so the time is in minutes even though the simulation was written in hours, and the concentration is in mmol/l. `res.q[...]` gives a variable as a quantity, its values with their unit, and `.to(...)` converts it. A `Chart` takes quantities directly and labels each axis with its name and unit:

```python
chart = Chart(width=560, height=280)
plot = chart.plot(
    x=ChartAxis(label="time", unit="hr"),
    y=ChartAxis(label="HCTZ plasma", unit="µM"),
)
plot.curve(res.q["time"], res.q["[Cve_hctz]"])
```

![Output figure](images/outputs/simulation-02.svg)

Without further settings you get the steps the integrator took. They are dense where the curve changes fast and sparse where it is flat, and every change and event of the model is in the output at its exact time. This is the recommended output. Every simulation has its own number of steps, so the result has the dimension `_point` instead of `time`, and `time` is a variable.

### Output times

Set output times only when you need them, e.g. the sampling times of a study. `times` gives exactly the time points you list, and `steps=n` gives `n + 1` evenly spaced points. A coarse grid can miss a fast peak, and the curve between two output times is a straight line:

```python
res = simulator.run(
    model,
    Simulation(time_unit="hr", end=24, times=[0, 1, 2, 4, 8, 24], changes=[tablet]),
)
print(f"{res.q['time'].to('hr'):~}")
print(f"{res.q['[Cve_hctz]'].to('µM').round(3):~}")

res = simulator.run(
    model, Simulation(time_unit="hr", end=24, steps=48, changes=[tablet])
)
print(res["time"].size)
```

```text title="Output"
[0.0 1.0 2.0 4.0 8.0 24.0] h
[0.0 0.342 0.452 0.363 0.194 0.034] μM
49
```

Output times closer together than the resolution of the time are simulated once, at the smaller time. Digitized data often has times such as `3.99999999999999` and `4.0`, which become one output time. The resolution is `1e-9` times the largest of the absolute start, the absolute end and the length of the simulation. A parameter fit merges the times of its data the same way, so every data point has its output time.

## Units and times

A value is either a plain number in the unit of its target in the model, or a quantity `Q(value, unit)`, which `sbmlsim` converts into the unit of the model (see [Units](units.md)). The same holds for times: a number is in the `time_unit` of the simulation (the time unit of the model if you give none), and a quantity is converted. A simulation can start at a negative time, e.g. a dosing protocol whose data counts the time from the last dose:

```python
doses = Change(range(-120, 1, 12), {"PODOSE_hctz": Q(25, "mg")})
res = simulator.run(
    model,
    Simulation(time_unit="hr", start=-120, end=Q(1, "day"), changes=[doses]),
)
print(f"{res.q['time'][[0, -1]].to('hr'):~}")
```

```text title="Output"
[-120.0 24.0] h
```

This gives eleven doses 12 hours apart, the last one at time 0. The end is a quantity, one day.

## Changes before the initialization

`preinit_changes` set values before the model is initialized. Use them for the properties of a patient or a condition, e.g. body weight or kidney function. The initial assignments of the model are evaluated afterwards, so everything whose initial value depends on a changed parameter follows the change. In the HCTZ model the extracellular fluid `ECF` starts at a value computed from the body weight `BW`:

```python
for bw in [75, 100]:
    res = simulator.run(
        model, Simulation(end=10, times=[0], preinit_changes={"BW": bw})
    )
    print(f"BW {bw} kg: ECF {res.q['ECF'][0]:~.2f}")
```

```text title="Output"
BW 75 kg: ECF 13.61 l
BW 100 kg: ECF 18.15 l
```

A target you set keeps your value: its own initial assignment is skipped. A pre-initialization change is a number or a quantity, not a formula.

## Changes during the simulation

A `Change` sets values at a time. With a list of times it is the same change at each of them, which is how you write multiple dosing. Here the drug runs as an infusion: `Ri_hctz` is the infusion rate, which starts at time 0 and stops after one hour. The second simulation repeats a tablet every 8 hours:

```python
infusion = Simulation(
    time_unit="hr",
    end=12,
    changes=[Change(0, {"Ri_hctz": Q(25, "mg/hr")}), Change(1, {"Ri_hctz": 0})],
)
every_8h = Simulation(
    time_unit="hr",
    end=24,
    changes=[Change([0, 8, 16], {"PODOSE_hctz": Q(25, "mg")})],
)

chart = Chart(width=720, height=280, columns=2)
hours = ChartAxis(label="time", unit="hr")
plasma = ChartAxis(label="HCTZ plasma", unit="µM")
left = chart.plot(0, 0, title="1 hour infusion", x=hours, y=plasma)
res = simulator.run(model, infusion)
cp = res.q["[Cve_hctz]"].to("µM")
left.band(
    Q([0, 1], "hr"),
    Q([0, 0], "µM"),
    cp.max() * [1, 1],
    color="#f58518",
    label="infusion",
)
left.curve(res.q["time"], cp, color="#4c78a8")
right = chart.plot(0, 1, title="a tablet every 8 hours", x=hours, y=plasma)
res = simulator.run(model, every_8h)
for t in Q([0, 8, 16], "hr"):
    right.rule(t, orientation="vertical", line="dotted", color="#888888")
right.curve(res.q["time"], res.q["[Cve_hctz]"], color="#4c78a8")
```

![Output figure](images/outputs/simulation-06.svg)

The plasma concentration rises while the infusion runs and falls as soon as it stops. With a tablet every 8 hours (dotted lines) the drug accumulates a little from dose to dose.

An infusion which holds a concentration on a target instead, with the infusion rate as the result, is a clamp, see [Clamps](clamp.md).

### Values which depend on the state

A value can also be a formula, a string in the math of PEtab over the symbols of the model. It is evaluated with the state just before the change and in the units of the model. `S` is the amount of a species, `[S]` its concentration and `time` the time of the change. This step-up infusion raises the rate by 5 mg/hr every hour, up to 20 mg/hr:

```python
step_up = Simulation(
    time_unit="hr",
    end=8,
    changes=[
        Change([0, 1, 2, 3], {"Ri_hctz": "Ri_hctz + 5/60"}),  # 5 mg/hr in mg/min
        Change(4, {"Ri_hctz": 0}),
    ],
)
res = simulator.run(model, step_up)

chart = Chart(width=560, height=280)
plot = chart.plot(
    x=ChartAxis(label="time", unit="hr"),
    y=ChartAxis(label="infusion rate", unit="mg/hr"),
)
plot.curve(res.q["time"], res.q["Ri_hctz"])
```

![Output figure](images/outputs/simulation-07.svg)

The rate of the model is in `mg/min`, so the formula adds 5 mg/hr as `5/60` mg/min.

### Two rows at a change

At the time of a change after the start the model has two states, the one before the change and the one after it. The output has both, as two rows with the same time. This keeps the jump in the data, and a plot draws it as a vertical line. Here the infusion stops at 1 hour, which is 60 minutes:

```python
res = simulator.run(
    model,
    Simulation(
        time_unit="hr", end=4, times=[0, 0.5, 1, 2, 4], changes=infusion.changes
    ),
)
print(res.ds[["Ri_hctz"]].to_dataframe().round(3))
```

```text title="Output"
       Ri_hctz
time
0.0      0.417
30.0     0.417
60.0     0.417
60.0     0.000
120.0    0.000
240.0    0.000
```

`Ri_hctz` is in mg/min in the model, so the 25 mg/hr are 0.417. The first row at 60 minutes is the state before the stop, the second the state after it. A change at the start, like the infusion start at 0, is the initial condition and gives one row. The change at the end does give two rows. A change between two output times leaves no trace in the output, but the simulation still applies it. The steps of the integrator contain every change.

Since a time can appear twice, xarray methods which need unique times, such as `res.ds.interp(time=...)`, raise. Use `res.interpolate(times)` instead, see [Parameter scans](scans.md#the-output-and-the-run).

## Pre-equilibration

`presimulation=SteadyState()` runs the model until nothing changes any more before the simulation starts. This is useful when the pre-initialization changes push the model out of balance. A patient with 30 % kidney function keeps more fluid. Without a pre-equilibration the fluid builds up during the simulation, with it the patient starts in balance:

```python
from sbmlsim.simulation import SteadyState

chart = Chart(width=560, height=280)
plot = chart.plot(
    x=ChartAxis(label="time", unit="hr"), y=ChartAxis(label="extracellular fluid")
)
cases = {"no pre-equilibration": None, "SteadyState()": SteadyState()}
for label, presimulation in cases.items():
    res = simulator.run(
        model,
        Simulation(
            time_unit="hr",
            end=48,
            preinit_changes={"f_renal_function": 0.3},
            presimulation=presimulation,
        ),
    )
    plot.curve(res.q["time"], res.q["ECF"], label=label)
```

![Output figure](images/outputs/simulation-09.svg)

The model is initialized once, with the `preinit_changes` of the simulation and of the `SteadyState` together, and a target may be in only one of them. A value that should differ after the steady state is a `Change` at the start. The steady state is reached when every rate of change is small, `|dx/dt| <= absolute_tolerance + relative_tolerance * |x|`, with the tolerances of the `SteadyState`. A model which does not get there within `SteadyState(max_time=...)` raises a `SteadyStateError`.

Every state takes part in the test, also one that only grows, such as the urine volume `Vurine` in this model. Such a state passes the relative test only once it is large, so it starts the simulation at a large value.

## Draws of distrib

A model can draw a value of the SBML package [distrib](https://sbml.org/documents/specifications/level-3/version-1/distrib/) in an initial assignment, e.g. `k = normal(1, 0.1)`: sbmlsim-core draws it when it initializes the model. It draws `uniform`, `normal`, `lognormal` and `exponential`, the last three also truncated, see [Draws of distrib](https://matthiaskoenig.github.io/sbmlsim-core/simulating/#draws-of-distrib) of sbmlsim-core. The draws come from the `seed` of the simulation, an integer in `[0, 2^64)`:

```py
res = simulator.run(model, Simulation(end=24, seed=7))
```

- The same seed gives the same draws, on every platform, and another seed gives other draws.
- A model with draws refuses a simulation without a seed with a `ValueError` which names its draws (`model.draws`). sbmlsim never chooses a seed, and a seed changes nothing of a model without draws.
- A scan draws from the seed of its simulation, `Scan.seed`: the point of the flat index `i` in C order draws from `child_seed(seed, i)` of sbmlsim-core and the point 0 from the seed itself, so every point draws its own values and a block of points (`points=`) draws what the whole scan draws. A simulation of a dimension of simulations has no seed other than the one of the scan.
- The seed is part of the simulation, `Simulation.to_dict` keeps it, so a simulation experiment and the provenance of a result record it.
- What the draws move, e.g. `k` and a value which follows it, has no value as loaded: `model.value("k")` raises. The absolute tolerances of the states take the values of the model at the medians of its draws.
- A fit draws from the `draw_seed` of its problem, see [Draws of distrib](fitting.md#draws-of-distrib) of the fitting.
- A panel of the service draws from its seed, `PanelSimulation(seed=...)`, its static bundle and the web app of the model by the same child seeds, and a live figure from the seed of its point of the experiment (see [the panels](serve.md)), and the credibility battery from the setting `seed` of the project (see [Credibility](credibility.md)), every simulation from the child seed of its index.
- `sbmlsim.simulation.definition.child_seed(seed, i)` is `child_seed` of sbmlsim-core in python, the seed of the simulation `i` of a run of many.

## Selections and integrator settings

By default a simulation records all species (amounts and concentrations), parameters, reactions and compartments. A compartment without a size, e.g. a membrane whose area the model never uses, is left out. Recording fewer variables makes the simulation faster:

```python
model.set_selections(["time", "[Cve_hctz]", "Aurine_hctz", "Ri_hctz"])
res = simulator.run(model, infusion)
print(res.variables)
```

```text title="Output"
['[Cve_hctz]', 'Aurine_hctz', 'Ri_hctz']
```

The integrator settings go to the `Simulator`, or you set them later. Every setting is passed on to the integrator, and a name it does not know is an error. The settings apply to every model the simulator runs. [The engine](#the-engine) lists the settings it takes. Its request carries the tolerance of every state of the table below:

```python
simulator = Simulator(absolute_tolerance=1e-10, relative_tolerance=1e-10)
simulator.set_integrator_settings(stiff=True)
```

### Absolute tolerances

The absolute tolerance is one value per state, which `sbmlsim` sets from the kind of the state:

- `amount`: a species with `hasOnlySubstanceUnits=true`.
- `concentration`: any other species. When the integrator stores its amount, the tolerance is the concentration tolerance times the reference volume of its compartment. A species stored as a concentration uses the concentration tolerance directly. A volume that is zero, negative or not finite is replaced by `1e-6` times the largest initial volume, with a log message.
- `other`: a parameter or compartment with a rate rule.

A float gives every kind the same tolerance. An `AbsoluteTolerance` gives one per kind and overrides single states by their id. Species overrides and relative scales are given in amount units. For a concentration-stored species the integrator divides the resulting amount tolerance by the reference volume. The default is `1e-10` for every kind. `tolerances()` of a model lists the result:

```python
from sbmlsim.model.tolerances import AbsoluteTolerance

simulator.set_integrator_settings(
    absolute_tolerance=AbsoluteTolerance(
        amount=1e-10, concentration=1e-10, other=1e-10, ids={"ECF": 1e-8}
    )
)
tolerances = simulator.load(model).tolerances()
print(tolerances[tolerances["sid"].isin(["ECF", "Cve_hctz", "Aurine_hctz"])])
```

```text title="Output"
            sid           kind compartment  volume  absolute_tolerance  scale
0           ECF          other         NaN     NaN        1.000000e-08    NaN
19     Cve_hctz  concentration         Vve  2.9321        2.932100e-10    NaN
25  Aurine_hctz         amount      Vurine     NaN        1.000000e-10    NaN
```

The reference volumes come from the model as loaded. The solver uses a fixed tolerance vector. A pre-initialization change or a change in volume during integration leaves this reference volume unchanged.

#### Tolerances relative to the scale of a state

The tolerance of a kind is the same for a small state as for a large one. A drug in nM next to sodium in mM is then integrated with the relative accuracy `atol / |x|` of the drug, about `1e-4` at the defaults, instead of the relative tolerance; the curves look the same, but the finite differences of a fit, the Fisher information and the profiles see the error. With `relative`, the tolerance of every state is `relative` times its scale, its typical magnitude, so every state has the relative accuracy `relative`; set it to the relative tolerance of the integrator. The scale of a state is its initial value in the model as loaded (the amount of a species). A state which starts at 0, like a drug before its dose, keeps the tolerance of its kind unless `scales` gives its typical magnitude. `typical_scales` takes the largest magnitude of every state of the engine core (its `state_ids`) in test simulations, here the tablet:

```python
from sbmlsim.simulator.scales import typical_scales

scales = typical_scales(
    simulator, HCTZ_SBML, Simulation(time_unit="hr", end=48, changes=[tablet])
)
scaled = Simulator(
    absolute_tolerance=AbsoluteTolerance(relative=1e-10, scales=scales),
    relative_tolerance=1e-10,
)
tolerances = scaled.load(HCTZ_SBML).tolerances()
print(
    tolerances[tolerances["sid"].isin(["na", "Cve_hctz", "Aurine_hctz", "IVDOSE_hctz"])]
)
```

```text title="Output"
            sid           kind compartment   volume  absolute_tolerance        scale
3   IVDOSE_hctz          other         NaN      NaN        1.000000e-10          NaN
7            na  concentration         ECF  13.6125        1.905750e-07  1905.750000
19     Cve_hctz  concentration         Vve   2.9321        1.325560e-13     0.001326
25  Aurine_hctz         amount      Vurine      NaN        5.101054e-12     0.051011
```

A scale is the largest magnitude over the steps of the integrator, not over a dense grid, so it misses the true peak of a state by the distance of the nearest step: on the HCTZ model `Cve_hctz` is short of its peak by `1.6e-5` relative. A scale is a typical magnitude, so that is no error of the tolerance it gives.

Changing the units of a model, e.g. the drug in nmol, changes the integration only through these tolerances, so scaled tolerances replace a rescaled model, see [#435](https://github.com/matthiaskoenig/sbmlsim/issues/435). Compute the scales once, e.g. from the standard doses of a model, and store them with it, e.g. as the JSON of `AbsoluteTolerance.to_dict` in the settings of the simulator of its project: a simulation must not derive its tolerances from its own scenario. Scales of a standard dose keep the drug accurate to about `1e-7` from a hundredth to a hundred times the dose.

### The first step after a change

The integrator estimates its first step at the start and after every change. Most models do not read the time in their math, and `sbmlsim` integrates them in local time: every piece between two changes starts at time 0 internally, and the output is shifted back. A model that reads `time` or `delay`, or has an event with a delay, is integrated in absolute time. Late in such a simulation the first step after a change can be smaller than the resolution of the time, and the integrator warns "t + h = t on the next step". A small positive `initial_time_step`, in the time unit of the model, avoids the estimate:

```python
simulator.set_integrator_settings(initial_time_step=1e-10)
```

A step that is too large fails the error test of the integrator, so keep it small.

## Results

`Simulator.run` returns a `ScanResult`, a wrapper of an `xarray.Dataset` (`res.ds`) that keeps the unit of every variable. `res.q[key]` is a variable or coordinate as a pint quantity, the same as `res.quantity(key)`, and `res[key]` the `xarray.DataArray` in the units of the model. A single simulation is a scan without dimensions; [Parameter scans](scans.md#working-with-scan-results) shows how to work with the result. You can turn it into a pandas table or store it as netCDF with its units:

```python
from pathlib import Path

print(f"{res.q['Aurine_hctz'][-1].to('µmol'):~.2f} excreted after 12 hours")

df = res.ds.to_dataframe()
print(df.tail(3))

res.to_netcdf(Path("hctz.nc"))
```

```text title="Output"
68.65 μmol excreted after 12 hours
              time  [Cve_hctz]  Aurine_hctz  Ri_hctz
_point
698     695.657589    0.000128     0.068032      0.0
699     708.570763    0.000126     0.068365      0.0
700     720.000000    0.000123     0.068654      0.0
```

With the steps of the integrator the table has the index `_point` and the time as a column. `simulator.simulate(model, simulation)` gives the raw solution of one simulation as a `TimecourseResult`, the array of the engine with its column names.

## Serialization

A `Simulation` converts to JSON with its units and back. Simulation experiments store their simulations this way:

```python
json_str = infusion.to_json()
print(Simulation.from_json(json_str))
```

```text title="Output"
Simulation([0.0, 12] hr, preinit=0, changes=2, integrator)
```

## The engine

`sbmlsim` simulates every model with [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core), an implementation of SBML in Rust, whose python bindings are a dependency of `sbmlsim`, see [Installation](installation.md). Every simulation is compiled into one plan by the planner of sbmlsim-core, the segments between its changes with the output of each, and the engine simulates that plan as one request: the pre-initialization, the changes and the events a change fires, the two rows at a change and an event of the model as two rows in the steps of the integrator, as [The semantics](#the-semantics) lists them.

`sbmlsim` simulates SBML of every level and version as it is: the reader of sbmlsim-core reads a document of level 1 or 2 into the model of level 3 which libsbml's conversion writes (the built in units as unit definitions, a `stoichiometryMath` as an assignment rule of its species reference, the denominator of level 1 as an initial assignment), without writing it again, and flattens a hierarchical model (`comp`). The load of a model reads no document of libsbml: its units, symbols, selections and ids are the ones sbmlsim-core reads of its text (`sbmlsim_core.model_info`), in Rust, next to the compile of its module. A fast reaction is refused at every level.

The engine compiles a model into a WebAssembly module with a description of its states, parameters and selections, which the runtime of the engine loads. Both are kept per SBML and per process: the HCTZ model compiles in 3 milliseconds and its module loads in 4, while the runtime, which compiles the engine itself, is created once per process and takes about 50 milliseconds.

The engine integrates with CVODE of SUNDIALS, and a model with algebraic rules with IDA. Its absolute tolerance is one tolerance per state, see [Absolute tolerances](#absolute-tolerances). It takes the settings its request has a field for (`REQUEST_SETTINGS` of `sbmlsim.model.model_core`: `relative_tolerance`, `absolute_tolerance`, `maximum_num_steps`, `maximum_time_step`, `initial_time_step`, `stiff`, `maximum_bdf_order`, `maximum_adams_order` and `minimum_time_step`); every other name is an error, also the settings of roadrunner it has no field for, e.g. `variable_step_size` (the output is stated by a simulation) or `linear_solver` and `jacobian` (chosen by the engine). A parameter fit evaluates with the tolerances and the initial time step of the `FitSettings` it is initialized with.

The engine is stateless: a simulation is one request which carries the values before the initialization, the changes, the output and the settings of the integrator, and the engine answers with the table of the selections, so a model holds nothing of the simulations which ran. A scan hands the requests of a chunk to the engine as one batch, which runs its points on threads of the engine inside one python process: a scan starts no worker processes at all, and `n_workers` is the number of those threads.

The engine integrates the derivatives of a simulation in its parameters along with its states (forward sensitivities, CVODES): `Simulator.sensitivities(model, simulation, parameters)` answers the simulation and that table, and `sensitivity.forward` reads it as the local sensitivities of the simulation, one simulation of `k` parameters instead of the `2 k + 1` of a design and with no step to choose, see [Exact local sensitivities](sensitivity.md#exact-local-sensitivities).

The engine is part of the provenance: a `ScanResult` has it in `res.ds.attrs["engine"]`, the JSON of a simulation experiment and of a fit problem stores it, and the report of a fit names sbmlsim-core with its integrator.

A simulation has no wall clock deadline: the result of a simulation does not depend on the load of the machine, and with a deadline whether it completes would. The work of an integration is bounded by `maximum_num_steps`, which ends an integration which does not converge whatever the clock does. A caller which simulates models it does not control and wants a deadline anyway, e.g. a service, sets `SBMLSIM_CORE_TIMEOUT_MS` to the milliseconds it allows, before the first simulation of its process; one runtime holds the compiled models of a process, so the deadline belongs to the process and is no setting of a `Simulator`. A deadline which fires raises a `RuntimeError` which names it and what it was. A fit and its analyses run on the same runtime: the problems of a fit are built with it (`sbmlsim.fit.core_problem.build`), so a fit has no deadline either, where sbmlsim up to 0.59.7 let the bindings load the models of a fit into a runtime of their own, whose 30 s interrupted a long evaluation of a fit with `wasm trap: interrupt` and failed its run. A deadline of `SBMLSIM_CORE_TIMEOUT_MS` which fires in a fit names itself in the same words, as the error of the call or the message of the failed run, and so does a point of a scan. A problem of PEtab which `sbmlsim.fit.petab_v2.core` reads, simulates and evaluates in sbmlsim-core, the PEtab test suite and the benchmark collection included, runs on that runtime as well (sbmlsim-core 0.54.1, [sbmlsim-core#229](https://github.com/matthiaskoenig/sbmlsim-core/issues/229)), and a deadline which fires there names itself in the message of the failed simulation.

The engine refuses, with an `UnsupportedModelError` (a `ValueError`) that names the feature:

- A model the compiler refuses, e.g. one with a fast reaction, a package it requires, a cycle of assignment rules or a draw of a distribution of `distrib` outside of an initial assignment (see [Draws of distrib](#draws-of-distrib)), and a model the engine cannot load.
- A value before the initialization which a plan sets by a formula, unless the formula can be evaluated without the model: a request carries numbers, and a formula of a parameter whose symbols are the values of the model as loaded or the numbers the same pre-initialization sets is folded into one.
- A formula at a change which reads a symbol that is no output of the engine, i.e. neither a parameter, a compartment nor the amount `S` or the concentration `[S]` of a species.

A steady state after the end of a simulation, the output at the time `inf`, continues from the state the timecourse ended in, with the triggers of its events as the timecourse left them, so an event which fired during the timecourse does not fire again, and the row of the steady state is the last of the output. The integration to it starts at the end of the timecourse for a model whose math reads the time or whose events have a delay, and at 0 for every other one.

A formula at a change is folded with the state of the model at the time of the change, which the engine answers with a request of the segment which ends there, so a relative dose (`PODOSE_x: PODOSE_x + 2.0`, a change which adds to the dose state instead of setting it) runs. That request stops before the events of that time, so the change is applied before the events of its time fire. Where a segment which resumes from the state of the one before it continues exactly as the simulation from the start does, it resumes, so the simulation is integrated once over all its changes: a model of no event, no delay, no algebraic rule and no driven species, whose state the engine can set with a change, and an output which the segments give as the simulation from the start does. Every other simulation folds every segment from the start and costs one pass per change, so a formula reads the state of the simulation itself (sbmlsim-core#258): a model of events or delays, whose segment which resumed lost an event at the time of the change before it (which fires after that change), a pending execution of a delayed event or the history of a delay; a model of an algebraic rule, whose segment which resumed failed; and an output of times with a time within the resolution before a formula or a formula after its last time, whose segment which resumed ended a few units in the last place off. Measured on the HCTZ model with a dose a day and 200 output times, 3, 30 and 100 doses take 8.8, 88 and 290 ms, against 4.7, 35 and 116 ms for the same protocol with the doses as numbers. The folds of the points of a scan are batched over its points, so a chunk pays as many rounds of the threads as its longest protocol has changes which read the model. The state a change is folded with is the one of a request which stops at the change while the simulation integrates past it, so the step of a relative change is exact within the error of the integration.

Three cases at the edges of the integrator: a change which sets a state exactly to the threshold of a strict comparison of a trigger fires that event right after the change; a change of an entity named `time` sets that entity; and events which accumulate, e.g. a bouncing ball at its accumulation point, and the roots of a condition which chatters share the budget of `maximum_num_steps` steps towards one output time, so such a model can end with `CV_TOO_MUCH_WORK`.

How the engine compares with other simulators, libroadrunner, COPASI and AMICI, on the same plans, the SBML Test Suite, BioModels and the PEtab suites, and what it costs next to them, is measured and published by [sbmlsim-compare](https://github.com/matthiaskoenig/sbmlsim-compare). `sbmlsim.comparison.diff.DataSetsComparison` compares two results of your own, e.g. at two tolerances.

## The semantics

This is what happens in one simulation, in order. The rules are the ones of PEtab v2.

1. Pre-initialization: The `preinit_changes` are set on the model.
2. Initialization: The model starts from its state as loaded, every time, so a simulation never depends on the one before it on the same model. Then the initial assignments are evaluated, except the ones of the targets you set. Then the events at the start fire: an event whose trigger is false before time 0 (`initialValue="false"`) and true in the initialized model, e.g. a dose `dose > 0` with `preinit_changes={"dose": 10}`, fires with the values of the pre-initialization, and the output at the start has the state after it. A pre-initialization which makes such a trigger false, e.g. one which moves the first dose of `time >= tnext`, keeps the event from firing at the start.
3. Steady state: With a `SteadyState`, the model runs until the rates of change are within its tolerances.
4. Integration: The simulation runs from `start` to `end`, split at the times of the changes. Every piece ends in its state at its end, and the change at that time is applied to it.
5. A change: All values of a change are evaluated with the state just before it, then set at once.
6. Events of the model: an event fires at its time during the integration. An event whose trigger becomes true through a change fires right after the change. Several such events fire one at a time, in the order of their priorities. An event at the time of a change fires after the change, also at the end. Simultaneous events of the same priority fire in random order, see [SBML Test Suite](testsuite.md).

Species and compartments:

- When you change a compartment, a species whose initial value is a concentration, or which you set as `[S]`, keeps its concentration. Every other species keeps its amount. The same holds before the initialization for a compartment whose size is an assignment rule, e.g. a volume of the body weight: a species starts at its initial concentration in the new volume.
- A species defined by an assignment rule always follows its rule.

Output:

- An output time at a change after the start appears twice: the state before the change, then the state after it. This includes a change at the end. A change at the start gives one row.
- The steps of the integrator include every change. An event of the model is also two rows at its time, before and after it, also at the end. An output time at the end sees the state after such an event.
- With the steps of the integrator, an event with a delay fires at the end of the integrator step after its time, i.e. a little late.
- Output times closer than the resolution of the time (`1e-9` times the largest of the absolute start, the absolute end and the length) are one output time, at the smallest of them.

Interpolation onto a grid (`time=` of `Simulator.run`, `ScanResult.interpolate`):

- A time before a change is interpolated toward the state before it.
- A time at a change sees the state after it.
- A time that appears twice in the grid sees the state before the change first, then the state after it.
- An event of the model is a jump as well. A time at it sees the state after it, and so does a time at most the resolution before it, since the integrator finds an event a little after its time.
- Jumps closer together than the resolution, e.g. a change and an event it triggers, count as one, and a time at or inside them sees the state after the last one.

A parameter fit compares data at the time of a change with the state before it by default, see [Parameter fitting](fitting.md#data-at-the-time-of-a-change).

Some events cannot fire right after a change: an event with a delay, and an event whose math has no value at a single time, i.e. uses `rateOf` or `delay`. They are reported with a warning that names the event. During the integration the engine fires them as usual.

## Reusing plans in another executor

`Simulator.simulate` reuses compiled plans automatically. An executor for another engine can keep a `PlanCache` of its own. Pass the same loaded model to the cache on each call.

```python
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import PlanCache, Simulator

model = Simulator().load(str(REPRESSILATOR_SBML))
cache = PlanCache()
plan = cache.get(model, Simulation(end=10, steps=100))
assert cache.get(model, Simulation(end=10, steps=100)) is plan
```

Changing the simulation or the defaults in `model.changes` selects a new plan. Reload the model if its symbols or units change. The cache keeps up to 32 plans per model and releases them when that model is discarded. Inputs that cannot be keyed go through compilation on every call. Each call to the executor still runs the integration.
