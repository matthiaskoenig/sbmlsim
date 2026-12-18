# PEtab SciML

[PEtab SciML](https://github.com/PEtab-dev/petab_sciml) adds neural networks to [PEtab v2](petab.md) models. [Fit a small example in your browser](https://petab.de/?example=sciml_decay) or use the same Rust engine from Python. The example learns a weight and a bias from 16 measurements. On the Results page, choose **Weights** to download the fitted HDF5 file.

## Choose an installation

| Task | Install | Entry point |
| --- | --- | --- |
| Fit saved problems or evaluate a network with the fewest packages | `pip install "sbmlsim-core>=0.94.0"` | `from sbmlsim_core.petab import Problem` |
| Use the same engine within sbmlsim | `pip install "sbmlsim>=0.83.0"` | `from sbmlsim.sciml import Problem` |
| Edit Python network objects and export PEtab files | `pip install "sbmlsim[sciml-authoring]>=0.83.0"` | `from sbmlsim.fit.petab_v2 import from_petab, to_petab` |

The core wheel requires only NumPy for its Python array interface. Rust reads the NN YAML, hybridization tables and HDF5 files, evaluates the network, solves the model and fits the parameters. This workflow does not import SymPy, h5py, PyTorch or the Python PEtab packages. The full sbmlsim distribution installs other libraries for units, reports, model editing and result files.

In sbmlsim 0.83, the `sciml` extra adds no dependencies. If you previously used it to construct a `Network` or edit a `Hybridization`, switch to `sciml-authoring`.

## Fit a problem on disk

Run this example from the root of the [sbmlsim repository](https://github.com/matthiaskoenig/sbmlsim/tree/develop/examples/sciml/lotka_volterra), or point `folder` at a PEtab SciML problem of your own. The bundled Lotka-Volterra model replaces the predator interaction term with a 51-parameter neural network.

```python
from pathlib import Path
from sbmlsim_core.petab import Problem

folder = Path("examples/sciml/lotka_volterra")
problem = Problem.from_yaml(folder / "problem.yaml", parameter_jacobian=True)
print(problem.networks[0]["parameters"])
print(round(problem.llh(), 4))  # about 33.0291 at the supplied parameters

fit = problem.fit({"algorithm": "lbfgsb", "max_iterations": 50})
print(fit["status"], round(fit["objective"], 4))
written = Path("fitted.hdf5").write_bytes(problem.network_arrays(fit["x"]))
```

```text title="Output"
51
33.0291
RelativeCostTolerance -34.2691
```

`sbmlsim.sciml.Problem` is the same class. Reuse the loaded problem across evaluations to avoid recompiling the model. For the shared sbmlsim runtime, `FitSettings` or a draw seed in the `sbmlsim` extension, use `sbmlsim.fit.petab_v2.read_problem(path, parameter_jacobian=True)`.

The example has 20 measurements and 54 estimated parameters. It uses L-BFGS-B to improve the objective from the supplied start. Check the optimizer status before using the fitted values. The exported HDF5 contains fitted and frozen network arrays. To replay a fit, work in a copy of the problem. Point the weight entries in `extensions.sciml.array_files` at `fitted.hdf5` and keep the input datasets. Set network groups to `array` in the nominal value column, since a number overrides the file. Update any fitted model parameters in the TSV using `problem.parameters` and `fit["x"]`.

For a custom optimizer, `problem.fit_problem(jacobian="sensitivities")` provides residuals and a Jacobian including supported prior terms. Inspect `fallbacks` on each evaluation for simulations that needed finite differences.

## Evaluate a network on its own

To check a prediction independently of the SBML model, pass the NN YAML and weights as bytes. Inputs follow the order of the placeholders. The output is a tuple with one array per network output.

```python
from pathlib import Path
from sbmlsim_core.sciml import predict

folder = Path("examples/sciml/lotka_volterra")
(prediction,) = predict(
    (folder / "net1.yaml").read_bytes(),
    [[1.0, 1.0]],
    (folder / "net1_ps.hdf5").read_bytes(),
)
print(round(float(prediction[0]), 6))  # about 0.261352
```

```text title="Output"
0.261352
```

With sbmlsim installed, `from sbmlsim.sciml import predict` provides the same function. Dropout is disabled for inference.

## Networks and where they sit

| Pattern | When the network runs | What it changes |
| --- | --- | --- |
| `pre_initialization` | Once before each simulation | Model parameters or initial values |
| `rhs` | During integration | Rates that depend on the current state |
| `observable` | When evaluating an observable | The prediction compared with a measurement |

The native PEtab reader supports one SBML model and PEtab SciML 0.1.0. It can compile dense layers, ReLU, tanh, concatenation, simple Conv2d and flatten operations into a hybrid problem. It also evaluates network priors in the [PEtab SciML test suite](sciml_testsuite.md).

## The layers

Standalone prediction supports a wider set of layers than hybrid fitting. These include Linear, Bilinear, Flatten, convolution and transposed convolution, pooling, batch, instance and layer normalization, dropout in evaluation mode, concatenation and activation functions such as GELU, sigmoid and softmax. A successful standalone prediction does not guarantee that the network can be compiled into an SBML rate equation.

## The size of a network

For small models, the [dashboard](https://petab.de/) runs WebAssembly locally in a browser worker and uses finite differences for fitting. Native CPU fits can use forward sensitivities. For larger dense networks a native build of sbmlsim-core with the `burn` or `cuda` feature provides batched forward passes, reverse-mode derivatives and fixed-step RK4 neural ODEs. The standard PyPI wheels provide the portable CPU implementation.

`sbmlsim_core.sciml.PetabObjective` differentiates a sequential dense pre-initialization network on CPU or CUDA. The mechanistic solver and its sensitivities stay on the CPU. This objective requires scalar table inputs, no condition changes and constant noise. It excludes priors.

### Measure local performance

Run `uv run python scripts/sciml_benchmark.py` from a checkout. It uses synthetic weights with the bundled model and needs no external test data. These timings are medians on an Intel Core i7-12700 with sbmlsim-core 0.94.0. Each row covers three loads and twenty likelihood calls on the loaded problem, with both solver tolerances set to `1e-10` and parameter Jacobians off.

| Hidden width | Network parameters | Read and compile | One log-likelihood |
| ---: | ---: | ---: | ---: |
| 5 | 51 | 8.04 ms | 0.38 ms |
| 20 | 501 | 68.68 ms | 0.96 ms |
| 50 | 2,751 | 648.57 ms | 1.99 ms |

## Author a model in Python

Install `sbmlsim[sciml-authoring]` to edit networks or write PEtab files. `Network.forward` uses Rust kernels. The optional Python compiler uses SymPy to write assignment rules when embedding a network in SBML. A layer without a MathML representation cannot be embedded this way.

### Try it

Run these examples from the repository root. Both write to `results/` in the working directory.

```bash
python -m examples.sciml.lotka_volterra_fit
python -m examples.sciml.neural_ode.fitting --runs=2 --cores=2
```

The first example reads and re-exports a hybrid problem. The second builds a neural ODE with 57 parameters, trains it on four seconds of data and validates it on the next two seconds.

## Fitting a hybrid problem

To edit the problem as Python objects, read it with `from_petab`, which gives a problem you simulate, evaluate and fit like any other (see [Reading a PEtab problem](petab.md#reading-a-petab-problem)). The reader writes the model with the compiled networks as `<stem>_sciml.xml` next to the model; `derived_dir` of `from_petab` or `PetabReader.from_yaml` puts it elsewhere.

How the reader translates a problem:

- Every element of a network that is not frozen is estimated and becomes a parameter of the fit, on the linear scale.
- A network before the simulation needs every element to come from a parameter of the fit. A parameter of the fit must not write a frozen element or a network output.
- The inputs of a network are those of the first period of an experiment. The reader refuses a network input that a later period sets, which includes the main period after a pre-equilibration.
- The scale of a parameter is read from the `sbmlsim` block of the problem. PEtab SciML problems still carry the `parameterScale` column of PEtab v1, which is used when the block has no scale.
- Networks are read from the NN YAML and the array files without `torch`.

You can also define a hybrid fit in Python with the same objects. `Hybridization.fit_parameters(estimate, bounds)` returns one `FitParameter` per estimated element, starting from the value the network carries, and the hybridization with every other element frozen. Pass the hybridizations to `OptimizationProblem(..., hybridizations=[...])`. `network_fit_parameters(network, estimate, bounds, external=...)` is the same for a network without a hybridization, and freezes nothing. `nominal_parameters` sets the values for a whole network, a layer or an array, and `dataclasses.replace(network, parameters=...)` gives them to the network.

## Writing a hybrid problem

`to_petab` writes a problem with hybridizations as PEtab SciML: the model the problem was defined with, the `sciml` block of the YAML, the hybridization table, the mapping table rows for the inputs, outputs and arrays of every network, the parameter table rows that say which arrays are estimated with which bounds, the NN YAML `<net>.yaml` and the array file `<net>_arrays.hdf5`. The values of the network go into the array file. With `to_petab(..., parameter_set=...)` the values of the parameter set are written instead.

The exporter checks the following constraints.

- A model with compiled networks or formula observables records what was added to it (`sbmlsim.model.provenance`), and the exporter writes the original model. A derived model that was changed by hand afterwards is refused.
- An input whose formula holds for every condition becomes a row of the hybridization table. An input with a formula per condition becomes a change of the conditions.
- A condition and an input before the simulation may only use parameters of the parameter table. A model parameter the fit does not estimate is written as a parameter that is not estimated; any other model entity, e.g. a compartment, is refused (gap `sciml-input-formula`).
- PEtab does not allow an id in both the parameter table and the conditions, so a simulation that changes a parameter of the fit is refused, with the parameter, experiment and simulation named.
- A row of PEtab SciML describes a whole array. A fit that estimates only some elements of an array, or bounds them differently, is refused with the name of the array (gap `sciml-partial-array`). Every estimated element must start from the value of its network, on the linear scale.

The round trip is exact: every case of the test suite that is read, and every problem defined in Python in the tests, reads back to the same parameters, hybridizations, data and log-likelihood.

## The report of a hybrid fit

The console output and the report do not list the elements of a network one by one. The overview names every network with its pattern, layers and targets, and shows one row per array: the number of elements, how many are estimated, the bounds when the elements share them, and the minimum, maximum and norm of the values of every parameter set. The parameter table keeps the model parameters, and `report.txt` has one line per array and set. The stored parameter sets (`parameters.json`) and runs (`optimization_result.tsv`, `optimization_result.json`) keep every element.

Warnings and analyses summarize arrays too: a warning about parameters at a bound counts the elements of an array (`3 of the 25 elements of 'net1.layer2.weight' within 5% of a bound`), the Fisher information shows an array as one row with the norm of its values and the range of the standard errors of its elements, and the correlation matrix leaves the elements out. `profile_likelihood` and `identifiability_cli` profile only the parameters that are not network elements, unless `pids` or `--parameter` name an element: one scan per element is impractical for hundreds of elements, while the Fisher information covers them with one jacobian (see [Identifiability](identifiability.md)).

## What is not supported

These limits apply to the Python authoring and export path (`from_petab`, `to_petab`). The native reader above also evaluates network priors in the [PEtab SciML Test Suite](sciml_testsuite.md).

- `priors`: the prior of a model parameter is its `FitParameter.prior`, which `log_prior` evaluates and the optimizer does not use (issue #190).
- `sciml-priors`: priors on the parameters of a network are not supported; the reader raises. The cases with such priors state a log-posterior, which the log-likelihood is not (issue #190).
- `sciml-model-format`: networks in the formats `pytorch`, `equinox` or `lux.jl` are not read, only the NN YAML.
- `sciml-layer-sbml`: a layer without MathML cannot sit in the right hand side or in an observable.
- `sciml-training-mode`: dropout and the normalization layers are evaluated in evaluation mode, while the reference values of the suite for dropout are built in training mode.
- `parameter-scale`: the scale of a single parameter has no place in PEtab v2 and goes to the `sbmlsim` extension.
- `sciml-partial-array`: a fit that estimates only some elements of an array, or bounds them differently, cannot be written; the export raises and names the array.
- `sciml-input-formula`: an input of a network before the simulation, or with a formula per condition, may only use parameters of the parameter table. Any other model entity, e.g. a compartment, makes the export raise and name the network, the input and the entity.
