# PEtab SciML

![PEtab SciML](images/petab-sciml/logo_light.png#only-light){ width="228" height="84" }
![PEtab SciML](images/petab-sciml/logo_dark.png#only-dark){ width="228" height="84" }

[PEtab SciML](https://github.com/PEtab-dev/petab_sciml) adds neural networks to [PEtab v2](petab.md) models. [Fit a small example in your browser](https://petab.de/?example=sciml_decay) or use the same Rust engine from Python. The example learns a weight and a bias from 16 measurements. On the Results page, choose **Weights** to download the fitted HDF5 file.

## Support status

| Workflow | Supported features |
| --- | --- |
| [Hybrid models](#networks-and-where-they-sit) | Networks can set initial values or parameters, change reaction rates and predict observables. |
| [CPU fitting](#fit-a-problem-on-disk) | Evaluate likelihoods and posteriors, fit with forward sensitivities and export weights to HDF5. |
| [Weights and priors](#priors-and-individual-weights) | Set values, bounds, scales and priors. Freeze or estimate entire layers or individual weights. |
| [Prediction](#evaluate-a-network-on-its-own) | Run a network independently of SBML, including convolution, pooling and normalization. |
| [Python authoring](#add-priors-and-export-a-problem) | Edit and export PEtab tables, network definitions and fitted or fixed arrays. |
| [Browser fitting](https://petab.de/?example=sciml_decay) | Fit small models on PEtab.de with WebAssembly and finite differences. Download HDF5 weights. |
| [Burn on CPU or CUDA](#the-size-of-a-network) | Compute likelihood and posterior gradients for dense initialization networks. Integrate batched neural ODEs. |

See the [supported layers](#the-layers), [limitations](#what-is-not-supported) and [test suite results](sciml_testsuite.md). The [sbmlsim-core guide](https://matthiaskoenig.github.io/sbmlsim-core/petab_sciml/) includes JavaScript examples and build instructions for Burn and CUDA.

## Choose an installation

The Python examples were tested with sbmlsim 0.84.0 and sbmlsim-core 0.96.0. The standard wheels run on the CPU. Burn and CUDA require a native source build.

**Fit a saved problem or evaluate a network.** Both examples below run with the core wheel alone.

```bash
pip install "sbmlsim-core>=0.96.0"
```

NumPy is the wheel's only dependency and provides the Python array interface. Rust reads the NN YAML, hybridization tables and HDF5 files, evaluates the network, solves the model and fits the parameters. This workflow does not import SymPy, h5py, PyTorch or the Python PEtab packages.

**Use the engine within sbmlsim.** The full package adds units, reports, model editing and result files. Import the same problem class with `from sbmlsim.sciml import Problem`.

```bash
pip install "sbmlsim>=0.84.0"
```

**Edit networks in Python.** Install the authoring tools to use `from_petab` and `to_petab` with hybrid models.

```bash
pip install "sbmlsim[sciml-authoring]>=0.84.0"
```

The `sciml-authoring` extra provides the dependencies for constructing a `Network` or editing a `Hybridization`.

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

The native reader supports one SBML model and PEtab SciML 0.1.0. Use NN YAML and HDF5 arrays in PyTorch layout.

## Priors and individual weights

With priors, the native CPU fitter minimizes the negative log posterior. A group prior applies independently to each estimated element. Fixed elements contribute no prior term. You can also evaluate the likelihood separately.

Use `problem.evaluate()` to inspect `llh`, `log_priors` by parameter, their sum `log_prior` and `unnorm_log_posterior`. PEtab assigns a uniform prior to a parameter without an explicit distribution. On an unbounded interval that density cannot be normalized. In the bundled example both prior and posterior logs are therefore `-inf`. Fitting omits this constant. Supply finite bounds or a proper prior for every unbounded weight to obtain a finite posterior at a point within the support.

The [PEtab SciML tests](sciml_testsuite.md) check posterior values and gradients for cases 032 to 034. Priors are normalized over the parameter bounds. Search scales affect optimization coordinates. Specify the prior on the physical parameter.

The Rust reader and the Python editor resolve the most specific row for each element. A row for a whole network can be overridden by one for a layer, then an array, then a single element. The selected row supplies the nominal value, estimation flag, bounds and prior together. `array` reads the original HDF5 value even when a broader row gives a number.

For example, these two rows in the mapping table select a network and the first weight of its `fc` layer. [PEtab SciML indices](https://petab-sciml.readthedocs.io/latest/format.html#parameters) start at zero for NN YAML.

- Map `weights` to `net.parameters`.
- Map `w00` to `net.parameters[fc].weight[0,0]`.

In the parameter table, set the following fields on the two rows. This freezes the first weight at its file value and estimates the rest with independent standard normal priors.

| Field | `weights` | `w00` |
| --- | --- | --- |
| nominalValue | `array` | `array` |
| estimate | `true` | `false` |
| lowerBound | `-inf` | `-inf` |
| upperBound | `inf` | `inf` |
| priorDistribution | `normal` | Leave empty |
| priorParameters | `0;1` | Leave empty |

The optional editor reads and writes priors on model parameters, network inputs and estimated weights. Without explicit fit settings, `from_petab` selects `ObjectiveType.POSTERIOR` for problems with estimated parameters carrying priors and `ObjectiveType.LIKELIHOOD` otherwise. A saved objective in the `sbmlsim` extension takes precedence. Choose `LIKELIHOOD` to fit the data alone.

## The layers

The hybrid compiler supports the following layers and operations.

- **Network operations** include Linear, simple Conv2d, flatten, concatenation and inference-mode dropout.
- **Activations** include ReLU, tanh, sigmoid, leaky ReLU, ReLU6, hardtanh, tanhshrink, softsign, SiLU, hardsigmoid and hardswish.
- **Batch normalization** uses stored running statistics. BatchNorm1d accepts a feature vector and BatchNorm2d a channel-first image.
- **Average pooling** supports AvgPool2d with unpadded windows, floor rounding and no divisor override.

For a pre-initialization network with fixed array inputs and frozen weights, the compiler can evaluate additional graphs once and use the result as an initial value. This covers, for example, a Conv1d followed by LayerNorm, MaxPool1d and Flatten. The input must be the same across conditions.

Standalone prediction supports a wider set of layers than hybrid fitting. These include Linear, Bilinear, Flatten, convolution and transposed convolution, pooling, batch, instance and layer normalization, dropout in evaluation mode, concatenation and activation functions such as GELU, sigmoid and softmax. A successful standalone prediction does not guarantee that the network can be compiled into an SBML rate equation.

## The size of a network

For small models, the [dashboard](https://petab.de/) runs WebAssembly locally in a browser worker and uses finite differences for fitting. Native CPU fits can use forward sensitivities. For larger dense networks a native build of sbmlsim-core with the `burn` or `cuda` feature provides batched forward passes, reverse-mode derivatives and fixed-step RK4 neural ODEs. The standard PyPI wheels provide the portable CPU implementation.

`sbmlsim_core.sciml.PetabObjective` differentiates a sequential dense pre-initialization network on CPU or CUDA. The mechanistic solver and its sensitivities stay on the CPU. This objective requires scalar table inputs, no condition changes and constant noise. `value_and_grad(x)` includes priors and their derivatives when `has_priors` is true. Use `bounds` for that fit. For likelihood alone, use `value_and_grad(x, include_priors=False)` and `likelihood_bounds`. Inputs and gradients use physical units.

### Measure local performance

Run `uv run python scripts/sciml_benchmark.py` from a checkout. It uses synthetic weights with the bundled model and needs no external test data. The table reports median times on an Intel Core i7-12700 with sbmlsim-core 0.96.0 and Python 3.14.10. Each row covers three loads and twenty likelihood calls on the loaded problem, with both solver tolerances set to `1e-10` and parameter Jacobians off.

| Hidden width | Network parameters | Read and compile | One log-likelihood |
| ---: | ---: | ---: | ---: |
| 5 | 51 | 5.28 ms | 0.31 ms |
| 20 | 501 | 21.71 ms | 0.33 ms |
| 50 | 2,751 | 114.56 ms | 1.01 ms |

## Author a model in Python

Install `sbmlsim[sciml-authoring]` to edit networks or write PEtab files. `Network.forward` uses Rust kernels. The optional Python compiler uses SymPy to write assignment rules when embedding a network in SBML. A layer without a MathML representation cannot be embedded this way.

### Try it

Run these examples from the repository root. Both write to `results/` in the working directory.

```bash
python -m examples.sciml.lotka_volterra_fit
python -m examples.sciml.neural_ode.fitting --runs=2 --cores=2
```

The first example reads and re-exports a hybrid problem. The second builds a neural ODE with 57 parameters, trains it on four seconds of data and validates it on the next two seconds.

## Add priors and export a problem

Run this example from the repository root with the `sciml-authoring` extra installed. It assigns an independent standard normal prior to each of the 51 network weights and biases in the Lotka-Volterra example. It then exports a new problem and checks the posterior with the Rust reader. The original problem stays unchanged.

```python
from dataclasses import replace
from pathlib import Path

from sbmlsim.fit.objects import Prior, PriorDistribution
from sbmlsim.fit.options import ObjectiveType
from sbmlsim.fit.petab_v2 import from_petab, to_petab
from sbmlsim_core.petab import Problem

source = Path("examples/sciml/lotka_volterra/problem.yaml")
model, settings = from_petab(source, derived_dir=Path("results/derived"))
for parameter in model.parameters:
    if parameter.pid.startswith("net1__"):
        parameter.prior = Prior(PriorDistribution.NORMAL, (0.0, 1.0))

model.initialize(replace(settings, objective=ObjectiveType.POSTERIOR))
saved = to_petab(model, Path("results/with_priors"))
checked = Problem.from_yaml(
    saved, relative_tolerance=1e-8, absolute_tolerance=1e-12
).evaluate()
print(round(checked["llh"], 4))
print(round(checked["log_prior"], 4))
print(round(checked["unnorm_log_posterior"], 4))
```

```text title="Output"
33.0291
-144.8165
-111.7874
```

The example sets the objective explicitly because the original file had no priors. For this problem the exported parameter table needs just one network row. Its prior applies independently to each element. The three model parameters keep their bounded uniform priors.

## Fitting a hybrid problem

Use [`from_petab`](petab.md#reading-a-petab-problem) to edit the problem. Set `derived_dir` to choose where to write any compiled `<stem>_sciml.xml` file. Each estimated element becomes a `FitParameter`. Parameters cannot write frozen elements or network outputs.

To build a hybrid fit, `Hybridization.fit_parameters(estimate, bounds)` returns one `FitParameter` per estimated element and a hybridization with the other elements frozen. Pass the hybridizations to `OptimizationProblem(..., hybridizations=[...])`.

## Writing a hybrid problem

`to_petab` writes the original model, extension, tables, NN YAML and HDF5 arrays. Use `to_petab(..., parameter_set=...)` to export fitted values. The exporter groups elements with shared settings and writes indexed exceptions for different bounds, priors, scales or estimation flags. Set each estimated element’s starting value on the network before exporting.

- A formula shared by all conditions goes into the hybridization table. A different formula for each condition goes into the condition table.
- For pre-initialization and condition formulas, the writer adds unestimated model parameters as fixed rows. It substitutes a compartment’s numeric size only when the size is demonstrably constant across simulations.
- The writer rejects a manually changed derived model and a simulation that changes a fit parameter through the condition table.

The tests reopen all 39 exported hybrid problems with both the editor and Rust. They compare parameter settings, predictions, likelihoods and priors.

## The report of a hybrid fit

The console output and the report do not list the elements of a network one by one. The overview names every network with its pattern, layers and targets, and shows one row per array: the number of elements, how many are estimated, the bounds when the elements share them, and the minimum, maximum and norm of the values of every parameter set. The parameter table keeps the model parameters, and `report.txt` has one line per array and set. The stored parameter sets (`parameters.json`) and runs (`optimization_result.tsv`, `optimization_result.json`) keep every element.

Warnings and analyses summarize arrays too: a warning about parameters at a bound counts the elements of an array (`3 of the 25 elements of 'net1.layer2.weight' within 5% of a bound`), the Fisher information shows an array as one row with the norm of its values and the range of the standard errors of its elements, and the correlation matrix leaves the elements out. `profile_likelihood` and `identifiability_cli` profile only the parameters that are not network elements, unless `pids` or `--parameter` name an element: one scan per element is impractical for hundreds of elements, while the Fisher information covers them with one jacobian (see [Identifiability](identifiability.md)).

## What is not supported

- **Model formats.** Use NN YAML. The reader does not load PyTorch, Equinox or Lux.jl program files. Use one SBML model per hybrid problem.
- **Dynamic networks.** The right-hand side and observable paths require [layers supported by the hybrid compiler](#the-layers). For example, transposed convolution and layer normalization can run standalone but cannot be trained inside a rate equation. The optional Python SBML writer has its own smaller set of MathML translations.
- **Training mode.** Fits use deterministic inference. Dropout is disabled. `predict(..., dropout_mean=True)` reproduces layer means for reference comparisons. It does not sample masks or update normalization statistics.
- **Condition changes.** The Python editor takes inputs from the first period. A condition or pre-initialization formula must resolve to table parameters and numbers. An input that needs a changing compartment or a state value at this stage cannot be exported. A dynamic input can depend on species during integration.
- **Portability.** PEtab v2 has no standard per-parameter search scale or correlated prior. Scales are stored in the `sbmlsim` extension. The reader also accepts the legacy `parameterScale` column. Other tools may ignore the extension and treat priors as independent.
- **GPU scope.** The accelerated PEtab objective supports a single sequential dense pre-initialization network with scalar table inputs, constant noise and no condition changes. The SBML solver stays on the CPU. Browser fits use WebAssembly.
