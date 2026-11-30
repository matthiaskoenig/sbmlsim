# Records of sbmlsim 0.59

Files written by sbmlsim at commit `7ad7c2c8` (branch `archive/engine-removal-records` of matthiaskoenig/sbmlsim), the commit before the engines roadrunner, COPASI and AMICI left sbmlsim, whose version is 0.59.1 and whose `run/`, `fit/` and `SimulatorSettings` are the ones of the release 0.59.1, with libroadrunner 2.12.0.dev714 and sbmlsim-core 0.49.1, which `tests/test_sbmlsim_0_59.py` reads with the current sbmlsim: the deprecated settings `engine` and `jit_optimization` and the records which name roadrunner read. They are never written again; only the host name and the root of the checkout were replaced (`host`, `/project`).

| File | Written by |
| --- | --- |
| `simulator_settings.json` | `SimulatorSettings(engine="core", relative_tolerance=1e-8, jit_optimization="O0").model_dump(mode="json")`, the settings of a project naming the engine and the optimization level |
| `run_dummy/`, `run_dummy_spec.json` | `python -m sbmlsim.run tests.run.kinds_dummy:DUMMY run_dummy_spec.json --out run_dummy` with `SBMLSIM_JIT_OPTIMIZATION=O0`, whose `run.json` records the variable and libroadrunner |
| `fit/` | `optimization_result.json` and `parameters.json` of `python -m sbmlsim.run fit` of the subset `DECAY` of `tests/project_toy` (2 repeats, seed 1, no Fisher information), whose provenance names libroadrunner |
