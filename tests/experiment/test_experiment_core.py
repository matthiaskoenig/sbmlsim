"""Simulation experiments run on the engine core.

The results of the repressilator experiment are compared with the ones of
roadrunner, recorded before the switch to the engine core
(`tests/data/before_switch/test_experiment_engines.json`, `tests.recorded`).
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
import pytest

from examples.demo.demo import DemoExperiment
from examples.repressilator.repressilator import RepressilatorExperiment
from sbmlsim import parallel
from sbmlsim.experiment import ExperimentRunner, SimulationExperiment
from sbmlsim.experiment.runner import _run_job, model_key, run_experiments
from sbmlsim.model import AbstractModel
from sbmlsim.model.model_core import CoreSBMLModel
from sbmlsim.resources import DEMO_SBML, REPRESSILATOR_SBML
from sbmlsim.result.scan import ScanResult
from sbmlsim.simulator import Simulator
from tests.recorded import recorded

SID = "RepressilatorExperiment"

#: the record of the results of roadrunner, and the test they were recorded
#: under, the one of the engine core of the test of every engine
RECORD = "test_experiment_engines"
RECORDED_TEST = (
    "tests/experiment/test_experiment_engines.py::"
    "test_repressilator_experiment_runs_with_the_engine[core]"
)

#: the options of `SimulationExperiment.run` of a run of the runner
OPTIONS = {
    "show_figures": False,
    "save_results": False,
    "reduced_selections": True,
    "keep_results": False,
    "figure_settings": None,
}


def _runner(simulator: bool = True) -> ExperimentRunner:
    return ExperimentRunner(
        RepressilatorExperiment,
        simulator=Simulator(n_workers=1) if simulator else None,
        on_error="raise",
    )


def test_repressilator_experiment_runs_on_the_engine_core(tmp_path: Path) -> None:
    """The results are the ones of roadrunner within the integration."""
    runner = _runner()
    experiment = runner.experiments[SID]
    experiment.run(runner.simulator, output_path=tmp_path)
    results = experiment.results
    roadrunner = {key: recorded(RECORD, RECORDED_TEST) for key in results}
    for key, r in roadrunner.items():
        e = results[key]
        assert r.ds.attrs["engine"] == "roadrunner"
        assert e.ds.attrs["engine"] == "core"
        assert set(e.ds.data_vars) == set(r.ds.data_vars)
        assert e.ds.sizes == r.ds.sizes
        np.testing.assert_array_equal(e.ds["time"].values, r.ds["time"].values)
        for name in r.ds.data_vars:
            np.testing.assert_allclose(
                e.ds[name].values,
                r.ds[name].values,
                rtol=1e-6,
                atol=1e-10,
                err_msg=f"{key}: {name}",
            )
    # the JSON of the experiment records the engine which ran its tasks
    written = json.loads((tmp_path / f"{SID}.json").read_text(encoding="utf-8"))
    assert written["engine"] == "core"


def test_the_runner_loads_its_models_in_the_engine_core() -> None:
    for runner in (_runner(simulator=False), _runner()):
        assert runner.engine == "core"
        assert len(runner.models) == 2
        assert all(isinstance(m, CoreSBMLModel) for m in runner.models.values())
        # the changes of a model are kept
        assert runner.experiments[SID]._models["model2"].changes


def test_the_model_key_is_the_description_of_the_model() -> None:
    model = AbstractModel(REPRESSILATOR_SBML)
    assert model_key(model) == model_key(AbstractModel(REPRESSILATOR_SBML))
    assert model_key(model) != model_key(
        AbstractModel(REPRESSILATOR_SBML, changes={"n": 2.0})
    )


def test_set_simulator_keeps_the_models() -> None:
    runner = _runner()
    experiment = runner.experiments[SID]
    loaded = dict(runner.models)
    runner.set_simulator(Simulator(n_workers=1, relative_tolerance=1e-8))
    assert all(runner.models[k] is m for k, m in loaded.items())
    # the experiment simulates the models of the runner
    assert {id(m) for m in experiment._models.values()} == {
        id(m) for m in runner.models.values()
    }
    assert experiment.simulator is runner.simulator


def test_a_worker_loads_the_models_in_the_engine_core(tmp_path: Path) -> None:
    runner = _runner()
    job = runner._jobs(tmp_path, ["svg"], None, OPTIONS)[SID]

    outcome = _run_job(job)

    assert outcome.error is None
    models = parallel.worker_cache("experiment models", dict)
    assert models
    assert all(isinstance(m, CoreSBMLModel) for m in models.values())
    written = json.loads((tmp_path / SID / f"{SID}.json").read_text(encoding="utf-8"))
    assert written["engine"] == "core"


def test_run_experiments_in_a_pool(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    classes: list[type[SimulationExperiment]] = [
        RepressilatorExperiment,
        DemoExperiment,
    ]
    with caplog.at_level(logging.DEBUG, logger="sbmlsim.experiment.runner"):
        results = run_experiments(
            classes,
            output_path=tmp_path,
            simulator=Simulator(n_workers=1),
            n_workers=2,
            progress=False,
        )

    assert [r.error for r in results] == [None, None]
    assert [r.failed_figures for r in results] == [{}, {}]
    for cls in classes:
        sid = cls.__name__
        # the experiment ran in a worker
        assert any(
            r.getMessage() == f"Initialize SimulationExperiment: {sid}"
            and r.process != os.getpid()
            for r in caplog.records
        )
        written = json.loads(
            (tmp_path / sid / f"{sid}.json").read_text(encoding="utf-8")
        )
        assert written["engine"] == "core"
        assert (tmp_path / sid / f"{sid}_fig1.svg").exists()


def test_the_worker_simulates_with_the_settings_of_the_run(tmp_path: Path) -> None:
    """A worker builds its simulator with the settings of the run."""
    runner = ExperimentRunner(
        [RepressilatorExperiment, DemoExperiment],
        simulator=Simulator(n_workers=1, relative_tolerance=1e-8),
    )
    results = runner.run_experiments(
        output_path=tmp_path, save_results=True, n_workers=2, progress=False
    )

    assert [r.error for r in results] == [None, None]
    files = sorted(tmp_path.glob("*/*.nc"))
    assert {f.parent.name for f in files} == {
        "RepressilatorExperiment",
        "DemoExperiment",
    }
    for path in files:
        attrs = ScanResult.from_netcdf(path).ds.attrs
        assert attrs["engine"] == "core"
        assert attrs["integrator_settings"]["relative_tolerance"] == 1e-8


def test_a_model_the_experiment_loaded_is_loaded_again_by_its_description() -> None:
    """The runner loads it with its own registry, the default selections."""
    runner = ExperimentRunner(
        DemoExperiment, simulator=Simulator(n_workers=1), on_error="raise"
    )
    model = runner.experiments["DemoExperiment"]._models["model"]
    assert model.engine == "core"
    # the experiment gives no selections: the model has the defaults
    assert model.selections_given is False
    assert model.source.path == DEMO_SBML.resolve()
