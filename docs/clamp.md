# Clamps

In a clamp experiment a quantity is held on a target by an infusion which is adjusted as needed, and the infusion rate is what is measured. The hyperinsulinemic euglycemic clamp holds the plasma glucose at its fasting value while insulin is infused, and the glucose infusion rate tells how much glucose the body takes up; the hyperglycemic clamp holds the glucose at a raised value. A `Clamp` is the protocol of such an experiment. It is part of the simulation and not of the model: the model needs no controller, no gain and no target of its own.

The clamp is ideal: the species is exactly on its target at every time, and the infusion is the one which that takes. [How it works](#how-it-works) at the end says what is added to the model and why this is exact.

The examples use the HCTZ model of the [Tutorial](tutorial.md), whose intravenous infusion enters the venous plasma.

## A clamp

A clamp has two sides. The model is loaded with the species a simulation can clamp, `clamps=["[Cve_hctz]"]`, the concentration of HCTZ in the venous plasma. The simulation gets the changes of a `Clamp`, here at 1 µM from time 0 to the end:

```python
from sbmlsim import Q
from sbmlsim.model import AbstractModel
from sbmlsim.plot import Chart, ChartAxis
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import Change, Clamp, Simulation
from sbmlsim.simulator import Simulator

simulator = Simulator()
model = simulator.load(AbstractModel(HCTZ_SBML, clamps=["[Cve_hctz]"]))

clamp = Clamp("[Cve_hctz]", 0, Q(1, "µM"))
res = simulator.run(model, Simulation(time_unit="hr", end=48, changes=clamp.changes()))
print("infusion:", clamp.rate, "in", res.units[clamp.rate])
print(f"plasma at the end: {res.q['[Cve_hctz]'][-1].to('µM'):.3f~}")
print(f"infusion at the end: {res.q[clamp.rate][-1].to('umol/h'):.3f~}")
```

```text title="Output"
infusion: Cve_hctz__clamp_rate in mmol/min
plasma at the end: 1.000 μM
infusion at the end: 12.183 μmol / h
```

`clamp.rate` is the selection of the infusion, `Cve_hctz__clamp_rate`, in the unit of the reactions of the model. It starts high, while the blood and the tissues fill, and falls to what the body eliminates at the target (a logarithmic axis, since the first minutes take much more):

```python
chart = Chart(width=560, height=280)
plot = chart.plot(
    x=ChartAxis(label="time", unit="hr"),
    y=ChartAxis(label="HCTZ infusion", unit="umol/h", scale="log"),
)
plot.curve(res.q["time"], res.q[clamp.rate])
```

![Output figure](images/outputs/clamp-02.svg)

A target is `[S]`, the concentration of a species, or `S`, its amount, and the model and the clamp name it the same way. A model can have several clamps, e.g. `clamps=["[Cve_glc]", "[Cve_ins]"]` for the glucose and the insulin of a glucose model, and each is used by the simulations which need it: while a clamp is off the model simulates as the model without it.

## The times and the target

The times of a clamp are quantities or numbers: numbers in the `time_unit` of the clamp, or without one in the `time_unit` of the simulation, as the times of a `Change`. A clamp of one time is never released. With several times the last one releases the clamp, and the model is left to itself:

```python
clamp = Clamp("[Cve_hctz]", Q([0, 12], "hr"), Q(1, "µM"))
res = simulator.run(
    model,
    Simulation(
        time_unit="hr", end=24, times=[0, 6, 12, 18, 24], changes=clamp.changes()
    ),
)
print(f"{res.q['[Cve_hctz]'].to('µM').round(3):~}")
print(f"{res.q[clamp.rate].to('umol/h').round(3):~}")
```

```text title="Output"
[1.0 1.0 1.0 1.0 0.291 0.161] μM
[417.96 15.975 13.212 0.0 0.0 0.0] μmol / h
```

The output has the time of a change twice, with the state before and after it, see [Simulations](simulation.md): at 12 hours the infusion is there and then zero.

The target is one value, or one value per time: a time course which is linear between its times, e.g. the measured concentration of a study, so the simulation follows the data and the infusion is the result. A time which is given twice is a jump of the target. Without a value the species is held at the value it has when the clamp starts, e.g. the fasting glucose of a euglycemic clamp:

```python
tablet = Change(0, {"PODOSE_hctz": Q(25, "mg")})
ramp = Clamp(
    "[Cve_hctz]",
    Q([2, 4, 12], "hr"),
    [Q(0.4, "µM"), Q(1, "µM"), Q(1, "µM")],
)
hold = Clamp("[Cve_hctz]", Q([2, 12], "hr"))
for clamp in (ramp, hold):
    res = simulator.run(
        model,
        Simulation(
            time_unit="hr",
            end=12,
            times=[0, 3, 4, 8, 11.99],
            changes=[tablet, *clamp.changes()],
        ),
    )
    print(f"{res.q['[Cve_hctz]'].to('µM').round(3):~}")
    print(f"{res.q[clamp.rate].to('umol/h').round(3):~}")
```

```text title="Output"
[0.0 0.7 1.0 1.0 1.0 1.0] μM
[0.0 9.441 17.659 16.78 14.605 13.467] μmol / h
[0.0 0.452 0.452 0.452 0.452] μM
[0.0 1.119 2.538 5.271 5.672] μmol / h
```

The clamp gives what the other inputs of the species leave open. After the tablet the absorption delivers HCTZ too, so the infusion is smaller than without it. An infusion is negative where the clamp has to remove what the model delivers beyond the target.

The slope of a time course is the difference of two values over the difference of their times. Give both with units, as above, or both as numbers in the units of the model; a number as a time with a quantity as a value needs the `time_unit` of the clamp.

## Scans, observables and fits

The changes of a clamp are changes like any other, so everything which works with a simulation works with a clamp. A dimension of a scan replaces the target (see [Parameter scans](scans.md)), and an observable reads the infusion, here the mean infusion of the last 12 hours per body weight (see [Observables](observables.md)):

```python
from sbmlsim.simulation import Dimension, Formula, Scan

clamp = Clamp("[Cve_hctz]", 0, Q(1, "µM"))
scan = Scan(
    Simulation(time_unit="hr", end=48, steps=48, changes=clamp.changes()),
    [Dimension("target", values={"[Cve_hctz]": Q([0.5, 1, 2], "µM")})],
)
rate = Formula("rate_bw", f"{clamp.rate} / BW")
res = simulator.run(model, scan, [rate], time=Q([36, 48], "hr"))
print(f"{res.q['rate_bw'].mean(axis=-1):.3e~}")
```

```text title="Output"
[1.354e-06 2.708e-06 5.416e-06] mmol / kg / min
```

A fit maps the infusion to the measured infusion rate of a clamp study like any other selection.

## What can be clamped

A clamp holds a species which the reactions of the model change. The model is refused, with a message which names the species, for a target which is no species, a boundary or constant species (set it with a `Change`, there is nothing to clamp), a species of a rule, and a concentration in a compartment whose size changes in time, where the amount `S` can be clamped. The model must be SBML Level 3. A simulation with a clamp of a model which was loaded without it is refused as well: the switch of the clamp is no target of that model.

The species which is clamped must be the one the infusion enters. A physiologically based model fulfills this for the clamps of the venous plasma, since its intravenous infusion enters the venous plasma. A quantity which the infusion reaches only through the model, e.g. an arterial or a tissue concentration held by a venous infusion, is no ideal clamp: its infusion is not determined by the rates of the model at that time alone. For such a target write the controller of the experiment with a `Change` whose value is a formula, which adjusts the infusion of the model from the measured value at the times the experiment adjusts it:

```python
import numpy as np

plain = simulator.load(HCTZ_SBML)
adjust = Change(
    Q(np.arange(0, 48, 0.25), "hr"),
    {"Ri_hctz": "max(0, Ri_hctz + 0.002 * (0.001 - [Car_hctz]) / 0.001)"},
)
res = simulator.run(plain, Simulation(time_unit="hr", end=48, changes=[adjust]))
print(f"arterial plasma at the end: {res.q['[Car_hctz]'][-1].to('µM'):.3f~}")
print(f"infusion at the end: {res.q['Ri_hctz'][-1].to('mg/hr'):.3f~}")
```

```text title="Output"
arterial plasma at the end: 1.019 μM
infusion at the end: 3.636 mg / h
```

A formula is in the units of the model (here mg/min and mmol/l). Such a controller has a gain and an interval which have to be chosen, and it only approaches its target; prefer the clamp wherever it applies.

## How it works

For a clamped species `S` the model gets three entities, added to its SBML when it is loaded (`sbmlsim_core.sbml.clamp`); they are part of `model.sbml`, so a report, an export or another simulator gets the same model:

| id | what it is |
|---|---|
| `S__clamp` | the switch of the clamp, a parameter: 0 off, 1 on |
| `S__clamp_slope` | the rate of change of the target, a parameter: of the concentration for `[S]`, of the amount for `S` |
| `S__clamp_rate` | the infusion, a reaction which produces `S` with the rate `S__clamp * (slope - net)` |

`net` is the rate the other reactions of the model change `S` with. While the switch is 1 the rate of `S` is therefore the slope of the target whatever the model does: `S` stays where the clamp put it or moves along its time course, and the rate of the reaction is the infusion which is needed. `Clamp.changes()` writes the changes which do this: the first sets the species to its target and the switch to 1, every time of a time course sets the slope to the next time, the last time sets the switch to 0.

Mathematically the clamp is the constraint `S = target` with the infusion as its unknown. Because the infusion enters `S` itself, differentiating the constraint once gives the infusion in closed form, and what is left is an ordinary differential equation: no algebraic equation is solved, no gain is tuned, and the integrator, the sensitivities, the scans and the fits see a model like any other. A controller in the model, an infusion proportional to the difference to the target, approaches this clamp only as its gain goes to infinity, with a difference to the target which is the infusion over the gain.
