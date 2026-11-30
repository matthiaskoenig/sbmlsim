# Records of roadrunner before the switch to the engine core

Extracts of the records of sbmlsim in the repository [sbmlsim-compare](https://github.com/matthiaskoenig/sbmlsim-compare), commit `6e6aee6132732437fa03bca90c393022a7957262`, directory `records/before-switch/sbmlsim/`. The records were taken by `scripts/record_sbmlsim.py` of sbmlsim-compare in a checkout of sbmlsim 0.59.0 (`721f32dc`) with sbmlsim-core 0.49.0 and libroadrunner 2.12.0.dev714 on Linux x86_64 (glibc), each result of roadrunner next to the same computation on the engine core in the same environment (`core`, the reference of the core). They are never recorded again.

`tests/test_before_switch.py` reads them with the rule of `tests/before_switch.py`; the tests never read the checkout of sbmlsim-compare.

Every file is `{"source": ..., "data": ...}`: `source` names the record it was copied from with the SHA-256 of that file, the commit of sbmlsim it was recorded at, the versions of the environment, and the `after` and `rule` of its manifest; `data` is the part of the record the tests read, every number the double of the record.

| File | Copied from the record | Guards |
| --- | --- | --- |
| `models.json` | `models.json`: per packaged model and variant of `tests/project_toy` the values as loaded, the states and the tolerances of roadrunner, and of the core the same with the default selections; the values of `Project.load_roadrunner` of the toy variants | `load_model` without an engine and `Project.load_model` |
| `parameters.json` | `parameters.json`, whole | `sensitivity.parameters.parameters_from_sbml` |
| `scales.json` | `scales.json`, whole | `simulator.scales.typical_scales` |
| `panels.json` | `panels.json` without `roadrunner_settings` | the tolerances of `serve.export.build_bundle` |
| `verify.json` | `verify.json`, whole | the dumps of `verify dump` |
| `battery.json` | `battery.json`, whole: the battery of `tests/project_toy` and of `tests/credibility_toy` with its adopted fit, every check with its numbers, the sections of the hook, the settings and per variant the simulations of roadrunner at `O0` and of the core on the grid of the battery | `credibility.battery.run_battery` and `BatteryRun` on the engine core, `cross_simulator` retired |
| `battery_comp.json` | not of sbmlsim-compare: recorded with the battery of commit `37f964fb` of this repository (roadrunner, as in sbmlsim 0.59) on the hierarchical variant `battery_comp.xml`, the compartments, global parameters and floating species of the flattened model and the result of the check plausibility; its `source` names the commit, the versions and the rule | `credibility.battery.BatteryRun` on a hierarchical variant |

The rule: the result of the engine core equals the reference of the core within the native rule of sbmlsim (`tests/native.py`) as long as the installed sbmlsim-core is the recorded version; otherwise every value lies within `max(2 x |roadrunner - core|, 2.7e-7 x m)` of the value of roadrunner, `m` the largest magnitude of its quantity in roadrunner (of the value itself for a single number). A value beyond the rule is a finding to be explained, never a new record. A quantity which involves no integration (a value of the SBML or of an initial assignment, a tolerance, a parameter of the battery) is compared with the reference of the core by the native rule whatever the version of sbmlsim-core (`EXACT` of `tests/test_before_switch.py`), since its manifest asks for the same doubles. The largest deviations of the checks of the battery and the sections of its hook, for which the record has no reference of the core, lie within `2.7e-7` of their own magnitude of roadrunner.
