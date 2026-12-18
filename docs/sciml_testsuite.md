# PEtab SciML Test Suite

The [PEtab SciML test suite](https://github.com/PEtab-dev/petab_sciml_testsuite) is the conformance suite of [PEtab SciML](petab_sciml.md), the PEtab extension for hybrid problems that combine a model with neural networks. It checks two things: that `sbmlsim.sciml` evaluates a network the way PyTorch does, and that a hybrid problem gives the same log-likelihood, simulations and gradient as the reference tools.

All 96 cases of the pinned commit pass with the [native SciML reader](petab_sciml.md#fit-a-problem-on-disk). They cover 54 standalone networks, 3 initialization problems and 39 hybrid problems.

## Run it

The suite needs the `sciml-authoring` extra (`pip install sbmlsim[sciml-authoring]`, included in `dev`).

```bash
uv run python scripts/sciml_testsuite.py download    # download the pinned commit
uv run python scripts/sciml_testsuite.py run         # run every case, compare with the baseline
uv run python scripts/sciml_testsuite.py baseline    # refresh the baseline after a change
pytest -m sciml_testsuite tests/sciml                # one test per case, after the download
tox r -e sciml                                       # download, then run the tests
```

The suite has no releases, so it is pinned by a commit (`SCIML_SUITE_COMMIT` in `sbmlsim.sciml.testsuite`). The cases are cached in `~/.cache/sbmlsim/petab-sciml-testsuite/<commit>/`. To use a checkout somewhere else, point `SBMLSIM_SCIML_SUITE_PATH` at its `test_cases` directory.

`tests/sciml/test_testsuite.py` has one test per case and group (`test_model_import`, `test_initialization`, `test_problem_import` and `test_problem_round_trip`), so a failure names the case. A normal `pytest` skips them because they need the download. They run before every release in the `sciml` job of the CI.

## What is run

The suite has three groups of cases. Each case is a directory named by its number, with a `solutions.yaml` that holds the reference values and their tolerances. `sbmlsim.sciml.testsuite` runs all three:

| group | case class | compared |
| --- | --- | --- |
| `ml_model_import` | `ModelImportCase` | the output of a forward pass of a network |
| `initialization` | `InitializationCase` | the nominal values of the arrays of a network |
| `sciml_problem_import` | `ProblemImportCase` | the log-likelihood or unnormalized log-posterior, predictions at measurements and the gradient |

A problem is simulated with integrator tolerances of `1e-13`. The reference values were simulated with `1e-12`, and any simulation error enters the gradient amplified by the sensitivities of the log-likelihood. The native fit uses forward sensitivities. The gradient of the log objective is `-J.T @ residuals`, with prior residuals included for cases 032 to 034.

For dropout reference data the runner uses the expected output of each dropout layer in training mode. Case 020 compares the AlphaDropout mean to the sampled reference with absolute tolerance `0.02`, as in the upstream `create_testdata/net.py`. Ordinary inference uses evaluation mode. The expected output of a layer does not in general give the mean after subsequent nonlinear layers.

For each hybrid problem a second test combines its network parameters into a single HDF5 file and checks that reopening it preserves the parameters, network descriptions and likelihood. The Python authoring API also round trips all 39 problems through `to_petab`, comparing prior distributions and parameters as well as predictions.

The outcome of a case that does not pass is `tolerance` (the values are wrong), `shape` (the arrays do not have the shape of the reference), `unsupported` (the case needs something `sbmlsim` does not support, see [What is not supported](petab_sciml.md#what-is-not-supported)) or `error`.

## Baseline

`tests/data/sciml_baseline.json` records the suite commit and any known failures. A new failure or a previously failing case that passes requires reviewing the result and regenerating the baseline.
