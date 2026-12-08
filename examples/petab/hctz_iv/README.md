# PEtab v2 problem `IV`

The fit problem `IV` with the data of the kinds `training`, `validation`, `outlier`, as a problem of [PEtab v2](https://petab.readthedocs.io), written by `sbmlsim.fit.petab_v2` of [sbmlsim](https://github.com/matthiaskoenig/sbmlsim) 0.71.1. This file describes the problem, the data it holds and does not hold and what PEtab does not express about the fit; it is no part of the problem.

## The fit problem

|  |  |
| --- | --- |
| fit | `IV` |
| problem | fit |
| parameter values | the start values of the fit problem `IV`, no fit |
| objective | weighted least squares (`least_squares`) |
| residual | `NORMALIZED` |
| loss function | `LINEAR` |
| weighting of the curves | `MAPPING, POINTS` |
| weighting of the points | `ERROR_WEIGHTING` |
| weight of a count per row | `row` |
| data at a change | `before` |
| parameter scale | `LOG10` |
| experiments | 2 PEtab experiments of 1 collection of fit mappings |
| observables | 4 of 4 fit mappings |
| measurements | 11 |
| parameters | 3 of the fit, 3 estimated |
| extension `sbmlsim` | required |

The settings of the fit are `settings` of the extension `sbmlsim`. The parameters of the fit with their bounds and the values the problem starts from, the `nominalValue` of `parameters.tsv`, in the units of the model:

| parameter | target | unit | lower bound | upper bound | value | estimated |
| --- | --- | --- | --- | --- | --- | --- |
| `Ka_dis_hctz` | `Ka_dis_hctz` | 1/hr | 0.0001 | 10 | 1 | yes |
| `GU__HCTZABS_k` | `GU__HCTZABS_k` | 1/min | 0.0001 | 10 | 0.02 | yes |
| `KI__HCTZEX_k` | `KI__HCTZEX_k` | 1/ml | 1e-10 | 1 | 1e-06 | yes |

## Files

| file | content |
| --- | --- |
| `problem.yaml` | the problem: its files and the extension `sbmlsim` |
| `hctz_body_flat.xml` | the model `model` (SBML) |
| `conditions.tsv` | the conditions, the changes of the periods of the experiments |
| `experiments.tsv` | the experiments, a period per start and change of a simulation |
| `observables.tsv` | the observables, one per fit mapping, named `<experiment>.<mapping>`, with the noise model |
| `measurements.tsv` | the data of the fit mappings in the units of the model |
| `parameters.tsv` | the parameters with their bounds and nominal values |
| `README.md` | this description |

## Data

The problem has the data of 4 fit mappings with 11 measurements, by what the fit does with them:

| kind | fit mappings | measurements | the fit |
| --- | --- | --- | --- |
| training | 4 | 11 | fitted |

The collections of fit mappings of the fit, each one PEtab experiment per simulation of its mappings:

| collection | simulation experiment | kind | PEtab experiments | fit mappings | measurements |
| --- | --- | --- | --- | --- | --- |
| `Beermann1976_training` | `Beermann1976` | training | 2 | 4 | 11 |

## Data which is not written

The fit excludes the data of 14 fit mappings (kind `excluded`), which the model does not describe; it is no part of the fit and of the problem:

- `Beermann1976`: `fm_hctz_po5_1_feces`, `fm_hctz_po5_2_feces`, `fm_hctz_po5_3_feces`, `fm_hctz_po5_4_feces`, `fm_hctz_po50_I_urine`, `fm_hctz_po50_II_urine`, `fm_hctz_po50_III_urine`, `fm_hctz_po5_1_urine`, `fm_hctz_po5_2_urine`, `fm_hctz_po5_3_urine`, `fm_hctz_po5_4_urine`, `fm_hctz5po_4`, `fm_excretion_hctz5po_4`, `fm_hctz75po_6`

## What PEtab does not express

The gaps of this problem from the catalogue of the differences between a fit of `sbmlsim` and PEtab v2, `sbmlsim.fit.petab_v2.gaps`. Their kind says what they mean for a tool other than `sbmlsim`:

- extension: PEtab has no place for it and the extension `sbmlsim` of `problem.yaml` carries it: `sbmlsim` reads it back exactly, a tool which does not know the extension does not see it.
- lossy: the export transforms it: what another tool reads differs from the fit, and for some of them, as the gap says, also what `sbmlsim` reads back.
- unsupported: PEtab has no representation for it: the fit mappings are left out of the problem, see [Data which is not written](#data-which-is-not-written).

| gap | kind |
| --- | --- |
| [`units`](#units) | extension |
| [`fit-settings`](#fit-settings) | extension |
| [`weights`](#weights) | lossy |
| [`output-times`](#output-times) | lossy |

### units

Kind `extension`: PEtab has no place for it and the extension `sbmlsim` of `problem.yaml` carries it: `sbmlsim` reads it back exactly, a tool which does not know the extension does not see it.

- sbmlsim: pint units on the parameters, the observables and the data
- PEtab v2: -
- what the export does: the data is converted to the units of the model, which is what the objective uses, and the units are written to the extension. A tool which reads the problem without the extension gets the numbers in model units, which is what PEtab assumes anyway

### fit-settings

Kind `extension`: PEtab has no place for it and the extension `sbmlsim` of `problem.yaml` carries it: `sbmlsim` reads it back exactly, a tool which does not know the extension does not see it.

- sbmlsim: `FitSettings`, i.e. the residual type, the parameter scale the optimizer searches in, the loss function, the weighting of curves and points and the tolerances of the integrator
- PEtab v2: `noiseDistribution` per observable, the objective is the negative log likelihood. The `parameterScale` column of v1 is gone in v2, which says the scale is a property of the optimization and not of the problem
- what the export does: the settings go to the extension, which is required because of them: a tool which reads the problem without the settings optimizes a different objective on the same data. The bounds and the start values are written on the linear scale, i.e. in the units of the model, which is what they are in `sbmlsim` as well

### weights

Kind `lossy`: the export transforms it: what another tool reads differs from the fit, and for some of them, as the gap says, also what `sbmlsim` reads back.

- sbmlsim: a weight per curve and a weight per point, `ERROR_WEIGHTING` weights a point with `|y/sd|`, i.e. the inverse coefficient of variation, and a count which differs per row weights a point with the count of its row (`count_weighting`)
- PEtab v2: `noiseParameters` per measurement, i.e. the standard deviation
- what the export does: the standard deviation of the data is written as the noise parameter, which is the closest PEtab has. The weights of `sbmlsim` are not a standard deviation, so the objective of a tool which reads the problem differs from the objective of the fit; the weights themselves are in the extension, the count of every measurement of a mapping weighted by the counts of its rows included

### output-times

Kind `lossy`: the export transforms it: what another tool reads differs from the fit, and for some of them, as the gap says, also what `sbmlsim` reads back.

- sbmlsim: the output of a `Simulation`, i.e. the steps of the integrator, exact `times` or a grid of `steps`
- PEtab v2: the simulation is evaluated at the times of the measurements
- what the export does: the grid goes to the extension so that `sbmlsim` simulates as before; another tool simulates the measurement times, which is the same fit with fewer output points

## Measurements at the time of a change

No measurement of the problem is at the time of a change after the start of its simulation, so the fit and PEtab compare every measurement with the same state.

## Reading the problem

`sbmlsim` reads the problem with `from_petab`, which returns the optimization problem and the settings of its fit, and evaluates the cost of the data of the problem at the values the problem starts from:

```python
from pathlib import Path

import numpy as np

from sbmlsim.fit.petab_v2 import from_petab, log_likelihood

problem, settings = from_petab(Path("problem.yaml"))
problem.initialize(settings)
x = np.asarray(problem.x0, dtype=float)
cost = problem.cost_least_square(problem.to_scale(x))
llh = log_likelihood(problem)  # the log-likelihood of PEtab
# the same problem read and evaluated in sbmlsim-core
llh_core = log_likelihood(Path("problem.yaml"))
```

It reads the tables and the extension `sbmlsim`, so the problem it reads is the problem which was written, with the settings, the units and the kind of every fit mapping. The cost is the one `sbmlsim` computes for the fit, up to what the lossy gaps [`weights`](#weights), [`output-times`](#output-times) say. A problem which is read comes back as one collection of fit mappings per PEtab experiment.

The extension `sbmlsim` is marked as required (`required: true` in `problem.yaml`, `required_extension=True` of `to_petab`): its settings are the objective of the fit, so a PEtab tool which does not know the extension rejects the problem instead of using the same data with another objective. Written with `required_extension=False` (the field `required_extension` of the kind `petab` of `sbmlsim.run`) the problem is one for other tools: they read the tables, ignore the extension and optimize the objective of PEtab, the negative log-likelihood of the noise model of every observable, which is another fit of the same data.
