# Models

`sbmlsim` simulates models written in the [Systems Biology Markup Language](https://sbml.org) (SBML). Its [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) engine uses native Rust/PyO3 integration with SUNDIALS and native compiled model callbacks. It reads the units of the model and keeps values to change before every simulation, variables to record and integrator settings. This page uses the HCTZ model of the [Tutorial](tutorial.md), a whole body model of the diuretic hydrochlorothiazide.

## Loading a model

A `Simulator` loads a model from the path of an SBML file or from the SBML itself as a string:

```python
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulator import Simulator

simulator = Simulator()
model = simulator.load(HCTZ_SBML)
print(type(model).__name__)
print(model.label)
```

```text title="Output"
SBMLModel
hctz_body
```

The model is an `SBMLModel`, compiled by the engine core. `load_model(source)` of `sbmlsim.model` loads a model without a simulator, and `Project.load_model(variant)` loads a variant of a [project](project.md) with the integrator settings of the project. A hierarchical model (SBML `comp`) is flattened when it is loaded.

Python simulations evaluate the model natively, in the Rust/PyO3 engine of sbmlsim-core, with one of three backends which give the same results to the last bit:

| backend | the model code |
| --- | --- |
| `native-jit` (the default) | compiled in the process with Cranelift, in milliseconds and without a C compiler. A model which reads its history (delays) takes the C target. |
| `native-c` | compiled with the C compiler of the machine, which must be installed. It runs large models 10 to 20 % faster than the JIT, and takes seconds to a minute to compile them. |
| `native-tiered` | starts on the JIT and switches to the C library once it is built in the background, for long fits of large models. |

```python
native_simulator = Simulator(backend="native-c")
native_model = native_simulator.load(HCTZ_SBML)
assert native_model.loaded.backend == "native-c"
```

A model the engine cannot compile raises `UnsupportedModelError`; sbmlsim never retries it with another backend. `SBMLModel(source)` and `load_model(source)` use the same native path, with the JIT unless `backend` names another. WebAssembly execution is confined to the JavaScript/browser part.

Loaded models keep their backend when passed to a simulator without an explicit backend. A simulator with an explicit backend rejects a loaded model of another backend. Parameter derivatives are loaded lazily for forward sensitivities; `parameter_jacobian=True` on the simulator or model loads them eagerly.

`sbmlsim.resources` ships four models, which the documentation, the examples and the tests use:

| name | model |
| --- | --- |
| `REPRESSILATOR_SBML` | the repressilator of Elowitz and Leibler, a genetic oscillator |
| `DEMO_SBML` | a small demo model with three compartments and units |
| `MIDAZOLAM_SBML` | a whole body pharmacokinetics model of midazolam |
| `HCTZ_SBML` | a whole body pharmacokinetics and pharmacodynamics model of hydrochlorothiazide |

## Models in other formats

`sbmlsim` simulates SBML only. A model in another format is converted to SBML first and then loaded like any other model. These converters write SBML:

| format | converter | installation |
| --- | --- | --- |
| [CellML](https://www.cellml.org) | `cellml2sbml` of [sbml2cellml](https://matthiaskoenig.github.io/sbml2cellml/), CellML 2.0 to SBML Level 3 Version 2 | `pip install sbml2cellml` |
| [XPP](https://sites.pitt.edu/~phase/bard/bardware/xpp/xpp.html) (`.ode`) | `xpp2sbml` of [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) | installed with `sbmlsim` |
| [Heta](https://hetalang.github.io/) | the [Heta compiler](https://hetalang.github.io/hetacompiler/), `heta build --export=SBML` | `npm i -g heta-compiler` or a standalone binary |

`sbmlsim` reads the units of a model from its SBML, so check the units of a converted model: a model whose format has no units, e.g. XPP, is dimensionless.

### CellML

sbml2cellml converts between SBML and CellML 2.0 in both directions. `cellml2sbml` converts a CellML model and the models it imports into SBML. Every variable of CellML becomes a parameter with a rule, the units are converted and a reset of CellML becomes an event. sbml2cellml supports python 3.13 and 3.14 on linux and macOS, not on windows:

```bash
pip install sbml2cellml
cellml2sbml model.cellml -o model.xml
```

In python, `convert_cellml2sbml(Path("model.cellml"), sbml_path=Path("model.xml"))` of `sbml2cellml.cellml2sbml` does the same and returns the `libsbml.SBMLDocument`. The [documentation of sbml2cellml](https://matthiaskoenig.github.io/sbml2cellml/) lists what is not converted yet.

### XPP

sbmlutils, a dependency of `sbmlsim`, converts the `.ode` files of XPP with `xpp2sbml`: the parameters, initial values, differential equations, auxiliary quantities, functions and global flags, which become events. It does not convert tables, `sum`, `shift`, `set`, boundary conditions, random numbers and arrays. A decay model as an `.ode` file, converted and simulated:

```python
from pathlib import Path

from sbmlutils.converters.xpp import xpp2sbml

from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

Path("decay.ode").write_text(
    "# first order decay\npar k=0.5\ninit x=10\ndx/dt=-k*x\ndone\n", encoding="utf-8"
)
xpp2sbml(xpp_file=Path("decay.ode"), sbml_file=Path("decay.xml"))

res = Simulator().run("decay.xml", Simulation(end=10, times=[0, 5, 10]))
print(res.q["x"].round(4))
```

```text title="Output"
XPP decay.ode to SBML decay.xml
valid ./decay.xml
[10.0 0.8208 0.0674] dimensionless
```

### Heta

[Heta](https://hetalang.github.io/) is a domain-specific language for structured, modular and convertible models. The Heta compiler, a program of Node.js, builds a modeling platform, a directory of Heta modules, into SBML and other formats. It installs with npm (Node.js 18 or newer) or as a standalone binary for linux, macOS on Apple silicon and windows, see its [installation](https://hetalang.github.io/hetacompiler/installation.html). In the directory of the platform, with the model in `index.heta`:

```bash
npm i -g heta-compiler
heta build --export=SBML
```

The compiler writes the SBML into the directory `dist` of the platform.

## Looking inside a model

`loaded_value` gives the value of a parameter, compartment or species as the model was loaded, and `model.uinfo` its unit:

```python
import pandas as pd

sids = ["BW", "PODOSE_hctz", "Mr_hctz", "Cve_hctz", "Aurine_hctz"]
values = [(sid, model.loaded_value(sid), model.uinfo[sid]) for sid in sids]
print(pd.DataFrame(values, columns=["sid", "value", "unit"]).to_string(index=False))
```

```text title="Output"
        sid  value  unit
         BW   75.0    kg
PODOSE_hctz    0.0    mg
    Mr_hctz  297.7 g/mol
   Cve_hctz    0.0  mmol
Aurine_hctz    0.0  mmol
```

`model.uinfo` has the units of the model written for [pint](https://pint.readthedocs.io), which `sbmlsim` uses for every conversion (see [Units](units.md)). The id of a species is its amount, the id in brackets its concentration:

```python
for sid in ["BW", "Ka_dis_hctz", "Cve_hctz", "[Cve_hctz]", "time"]:
    print(f"{sid:12} {model.uinfo[sid]}")
```

```text title="Output"
BW           kg
Ka_dis_hctz  1/hr
Cve_hctz     mmol
[Cve_hctz]   mmol/litre
time         min
```

The engine core is stateless, so a simulation changes no value of the model: `loaded_value` gives the value as the model was loaded, whatever ran on it since:

```python
print(model.loaded_value("BW"), model.loaded_value("[Cve_hctz]"))
```

```text title="Output"
75.0 0.0
```

`model.sbml_ids()` gives the ids of the constant parameters and of the species, e.g. to build a sensitivity design over every parameter (see [Sampling](sampling.md)).

## Changes for every simulation

`changes` set values of the model before every simulation of it. They are applied before the model is initialized, so initial assignments that depend on them follow. Here the patient weighs 100 kg instead of the 75 kg of the model, and both get the same 25 mg tablet:

```python
from sbmlsim import Q
from sbmlsim.plot import Chart, ChartAxis
from sbmlsim.model import SBMLModel
from sbmlsim.simulation import Change, Simulation

heavy = SBMLModel(source=HCTZ_SBML, changes={"BW": Q(100, "kg")})

dose = Simulation(
    time_unit="hr", end=24, changes=[Change(0, {"PODOSE_hctz": Q(25, "mg")})]
)
chart = Chart(width=560, height=280)
plot = chart.plot(
    x=ChartAxis(label="time", unit="hr"),
    y=ChartAxis(label="HCTZ plasma", unit="µM"),
)
for m, label in [(model, "75 kg"), (heavy, "100 kg")]:
    res = simulator.run(m, dose)
    plot.curve(res.q["time"], res.q["[Cve_hctz]"], label=f"body weight {label}")
```

![Output figure](images/outputs/models-07.svg)

The heavier patient has a larger body, so the same dose gives a lower concentration in the plasma.

A change is a quantity, which is converted into the unit of the model, or a plain number, which is taken in the unit of the model (`sbmlsim` logs a warning for it). A simulation which sets the same target wins over the change of the model, see [Simulations](simulation.md).

## Choosing what is recorded

By default a simulation records every species (amount and concentration), parameter, reaction and compartment of the model. `selections` records only what you need, which makes large models and scans faster and their results smaller:

```python
small = SBMLModel(source=HCTZ_SBML, selections=["time", "[Cve_hctz]", "Aurine_hctz"])
print(simulator.run(small, dose))
```

```text title="Output"
ScanResult(_point: 841; [Cve_hctz], Aurine_hctz)
```

`model.set_selections([...])` changes the selections of a loaded model.

## Integrator settings

The integrator of the engine core (CVODE) is configured on the simulator, e.g. `Simulator(relative_tolerance=1e-8)`, and the simulator sets its settings on every model it runs. A model takes settings of its own with `model.set_integrator_settings(...)`; a setting which the simulator does not set, e.g. `maximum_num_steps`, stays with the model. The absolute tolerance is set per state from the kind of the state, `model.tolerances()` lists it. [Simulations](simulation.md#selections-and-integrator-settings) explains the settings and the tolerances.

## Models in an experiment

A [simulation experiment](experiments.md) describes its models without loading them, as an `AbstractModel` with the source and the changes. The `ExperimentRunner` loads them when it runs the experiment, and a simulator loads one with `load`:

```python
from sbmlsim.model import AbstractModel

description = AbstractModel(source=HCTZ_SBML, changes={"BW": Q(100, "kg")})
loaded = simulator.load(description)
print(type(loaded).__name__, loaded.changes)
```

```text title="Output"
SBMLModel {'BW': Quantity(100, "kilogram")}
```

The source of a model is a path, absolute or relative to the `base_path` of the experiment, or the SBML itself. `sbmlsim` never downloads a model: a source which is neither an existing file nor SBML raises an `OSError`.

## The models of a package

A model package which has several variants of its model, a factory which builds them and the analyses which use them describes them once in a [project](project.md), which the [run layer](run.md), the [release](release.md) and the [credibility](credibility.md) assessment read. The [licenses](licenses.md) of the models travel with them in their COMBINE archive.
