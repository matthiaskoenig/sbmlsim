# SBML Test Suite

The [SBML Test Suite](https://github.com/sbmlteam/sbml-test-suite) is the conformance suite of SBML. Each semantic case is a small model, a settings file that says how to simulate it, and a CSV file with the results a correct simulator produces. The tags of a case say which parts of SBML it uses. Running the suite tells you which parts of SBML `sbmlsim` simulates correctly with its engine, sbmlsim-core.

[The report of the current run](testsuite/report/index.html) is built with the documentation from the `develop` branch; you can filter it by outcome and by tag.

## Run it

```bash
# download the pinned commit into the cache
uv run python scripts/testsuite.py download

# run every case and print how many pass
uv run python scripts/testsuite.py run

# run every case and write the interactive report
uv run python scripts/testsuite.py report --output site/testsuite/report
```

The cases run in parallel, one process per core. `--workers` sets the number of processes, and `--workers 1` runs everything in one process. `--commit latest` runs the head of the branch `develop` of the suite instead of the pinned commit.

The cases run on sbmlsim-core, the engine of `sbmlsim`. Other simulators, libroadrunner, COPASI and AMICI, are run on the suite and compared with sbmlsim-core by [sbmlsim-compare](https://github.com/matthiaskoenig/sbmlsim-compare).

The cases are cached in `~/.cache/sbmlsim/test-suite/<commit>/` (or under `XDG_CACHE_HOME` when it is set). If you keep the cases somewhere else, for example on a machine without network access, point `SBMLSIM_TEST_SUITE_PATH` at that directory.

## What is run

The cases come from the branch `develop` of the suite, pinned to a commit (`SUITE_COMMIT` in `sbmlsim.testsuite.cases`), and not from a release: the releases of the suite are rare, and a case fixed upstream would wait for the next one. Case 01511, whose output grid stepped across the window of its trigger in release 3.5.0, was fixed in [d6dcd2c](https://github.com/sbmlteam/sbml-test-suite/commit/d6dcd2cc6408d5eb881638ac6ce7a05fd7d2e4d1) and passes since. The pinned commit has 1789 timecourse cases, and **1754 of them pass on sbmlsim-core**. The 35 that do not are the 35 cases of a fast reaction, which the compiler of the engine does not support and refuses when the model is read (see [cases which are refused or cannot be integrated](#cases-which-are-refused-or-cannot-be-integrated)). There is no case the engine reads and then simulates outside the tolerances of the suite.

Only the timecourse cases run, each in SBML level 3, which is the only level `sbmlsim` simulates:

- The stochastic cases need many replicates and a comparison of distributions, and the flux balance cases are no timecourses (they have no duration). Neither is run.
- The older encodings of a case (SBML L1V2 up to L3V2) contain the same model, so only one is simulated: the newest encoding the case ships, as it ships it (`l3v2`, `l3v1` for 46 cases, and a level 2 encoding for the cases without a level 3 one): sbmlsim-core reads every level and version of SBML. Every encoding of every case gives the same result as the newest one (a run of all 9554 encodings, sbmlsim 0.69), and the 13 cases of an algebraic rule of level 1 version 2 which libsbml's conversion could not translate pass.
- A case is simulated from its `NNNNN-settings.txt` file, which has the start, the duration, the number of steps, the variables and the tolerances. The SED-ML file that also ships with a case is not used.

A case passes when every point of every compared variable is within the tolerances of the case:

```
|c - u| <= abs_tol + rel_tol * |c|
```

Here `c` is the expected value and `u` the simulated one. The integrator runs with tolerances of `1e-12`, an order of magnitude tighter than the tightest tolerance a case compares with. A simulator that integrates only as accurately as the comparison demands can pass cases by luck.

## The outcome of a case

A case that does not pass gets one of six outcomes. The report shows them separately, because they mean different things:

| outcome | meaning |
| --- | --- |
| `tolerance` | the case was simulated and the results are wrong |
| `not_read` | the model could not be loaded, e.g. because it has a fast reaction |
| `simulation_error` | the model was loaded and the integration failed |
| `missing_variable` | the simulation ran but did not produce a variable the case compares |
| `repeat` | the results are right, but simulating the case again after a shorter simulation gives different results |

`repeat` comes from an extra check. `sbmlsim` simulates a loaded model many times, for example once for every point of a scan, so each simulation must be independent of the ones before it. sbmlsim-core is stateless: a simulation is one request that carries everything it needs, and the model keeps nothing of the simulations before it. The check holds it to that and to its determinism: after a case passes, a simulation of half its duration runs on the loaded model and then the case again, and that run must match the first one exactly, bit for bit. sbmlsim-core orders simultaneous events of the same priority itself and draws no random numbers, so this holds for the cases tagged `RandomEventExecution` as well. Every case that passes also passes this check.

## Cases which are refused or cannot be integrated

The 35 cases with a fast reaction are refused when the model is read (`not_read`), also the cases 01397 and 01572, whose only encodings are SBML level 2 (before sbmlsim 0.69 libsbml's conversion to level 3 version 2 refused them, `not_converted`, since that level has no `fast` attribute).

The cases 01435, 01437, 01439, 01441 and 01443 are level 2 models with a `stoichiometryMath`, which level 3 does not have. The reader of sbmlsim-core reads it as libsbml converts it, an assignment rule of the species reference (of its id, else `generatedId_<n>`), and all five pass.

## Part of the tests of sbmlsim

`tests/testsuite/test_semantic.py` has one test per case, so a failure names the case. The tests carry the marker `testsuite`, and a normal `pytest` skips them: they mostly test the engine sbmlsim-core, which a change to `sbmlsim` rarely affects, and they take longer than all other tests together. Run them with

```bash
pytest -m testsuite          # the cases must be downloaded first
tox r -e testsuite           # downloads them, then runs the tests
```

Without a download the tests are skipped, so a normal test run never needs the network.

`tests/data/testsuite_baseline.json` lists every case that does not pass, with its outcome. The tests fail when a listed case passes and when an unlisted case fails. After a change that fixes or breaks cases, refresh the list with

```bash
uv run python scripts/testsuite.py baseline
```

and the diff of the file shows what changed.

## Which commit is run

The tests, the documentation and the release run against the pinned commit, so a change upstream cannot break the build by itself. A scheduled workflow (`.github/workflows/testsuite-pin.yml`) checks every week whether the semantic cases of the branch `develop` changed since the pinned commit and, if they did, opens a pull request that bumps the pin to the head of the branch and refreshes the baseline. A commit that changes only the test runner of the suite is no reason for a pull request. That pull request is where the results of new or changed cases show up first.

The release workflow runs the tests of the suite before every release of `sbmlsim`.

## Submission

The results of a run can be submitted to the SBML Test Suite Database:

```bash
uv run python scripts/testsuite.py submission --output dist
```

This writes a zip archive with one CSV file per case that could be simulated, named after the case, and a `manifest.json` with the engine (`core`), the versions of `sbmlsim`, sbmlsim-core and sbmlutils and the commit of the suite. A case that cannot be read or integrated has no CSV file, which is how a submission says it is not supported. The release workflow builds this archive against the pinned commit and attaches it to the GitHub release. Uploading it to the database is done by hand.
