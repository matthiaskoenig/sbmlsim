"""The engine of sbmlsim, sbmlsim-core, and the refusal of the names of the other engines."""

import importlib
import logging
import subprocess
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from sbmlsim.engine import import_core
from sbmlsim.resources import REPRESSILATOR_SBML

#: the seconds a process of python which imports sbmlsim may take: about 1.5 s
#: on an idle machine, more than 60 s next to other work (a load of 450 on 20
#: logical CPUs); the tests check what a process imports, not how fast
TIMEOUT = 300


def test_import_core_names_the_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing bindings name the package to install, which is a dependency."""
    monkeypatch.setitem(sys.modules, "sbmlsim_core", None)
    with pytest.raises(ImportError, match=r"pip install sbmlsim-core") as info:
        import_core()
    assert "dependency of sbmlsim" in str(info.value)


def test_a_core_simulator_without_the_bindings_names_the_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The simulator imports the engine when it is created, not at the first run."""
    from sbmlsim.simulator import Simulator

    monkeypatch.setitem(sys.modules, "sbmlsim_core", None)
    with pytest.raises(ImportError, match=r"pip install sbmlsim-core"):
        Simulator()


def test_sbmlsim_does_not_import_core() -> None:
    """Importing the package does not import the bindings of sbmlsim-core."""
    code = "import sys, sbmlsim, sbmlsim.simulator; assert 'sbmlsim_core' not in sys.modules"
    subprocess.run([sys.executable, "-I", "-c", code], check=True, timeout=TIMEOUT)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("sbmlsim.engine", "Engine"),
        ("sbmlsim.engine", "DEFAULT_ENGINE"),
        ("sbmlsim.engine", "resolve_engine"),
        ("sbmlsim.engine", "JitOptimization"),
        ("sbmlsim.engine", "import_copasi"),
        ("sbmlsim.engine", "import_amici"),
        ("sbmlsim.engine", "check_roadrunner"),
        ("sbmlsim.engine", "check_engine"),
        ("sbmlsim.engine", "check_jit_optimization"),
        ("sbmlsim.engine", "DEPRECATION"),
        ("sbmlsim.simulator", "Engine"),
        ("sbmlsim.simulator", "import_copasi"),
        ("sbmlsim.model", "JitOptimization"),
        ("sbmlsim.model", "RoadrunnerSBMLModel"),
        ("sbmlsim.model.model_core", "CoreSBMLModel"),
    ],
)
def test_the_names_of_the_removed_engines_are_gone(module: str, name: str) -> None:
    """The names which named the engines of sbmlsim 0.60 or earlier are no names."""
    with pytest.raises(AttributeError):
        getattr(importlib.import_module(module), name)


def test_the_project_has_no_load_of_roadrunner() -> None:
    from sbmlsim.project import Project

    assert not hasattr(Project, "load_roadrunner")


def test_a_simulator_refuses_an_engine() -> None:
    """`engine` is no setting of the integrator, the simulator names it."""
    from sbmlsim.simulator import Simulator

    with pytest.raises(ValueError, match=r"no settings \['engine'\]"):
        Simulator(n_workers=1, engine="core")
    with pytest.raises(ValueError, match=r"no settings \['jit_optimization'\]"):
        Simulator(n_workers=1, jit_optimization="O0")


def test_a_load_refuses_an_engine_and_an_optimization_level() -> None:
    from sbmlsim.model import load_model

    with pytest.raises(TypeError, match="positional argument"):
        load_model(REPRESSILATOR_SBML, "core")  # ty: ignore[too-many-positional-arguments]
    with pytest.raises(TypeError, match="engine"):
        load_model(REPRESSILATOR_SBML, engine="core")  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError, match="jit_optimization"):
        load_model(REPRESSILATOR_SBML, jit_optimization="O0")  # ty: ignore[unknown-argument]


@pytest.mark.parametrize(
    "settings",
    [
        {"engine": "core"},
        {"jit_optimization": "O0"},
        {"integrator": {"engine": "core"}},
        {"integrator": {"n_workers": 4}},
    ],
)
def test_the_settings_of_a_project_refuse_an_engine(settings: dict) -> None:
    """A setting of sbmlsim 0.60 or earlier is refused, no warning period."""
    from sbmlsim.project import SimulatorSettings

    with pytest.raises(ValidationError):
        SimulatorSettings.model_validate(settings)


def test_the_battery_refuses_the_settings_of_the_retired_check() -> None:
    from sbmlsim.credibility.battery import BatteryCase, BatterySettings

    for name, value in (
        ("cross_simulator", True),
        ("engines", ("amici",)),
        ("compile_timeout", 1.0),
    ):
        with pytest.raises(TypeError, match=name):
            BatterySettings(**{name: value})  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="cross_simulator"):
        BatteryCase(name="dose", changes={}, cross_simulator=False)  # ty: ignore[unknown-argument]


def test_the_variable_of_the_optimization_level_is_ignored(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`SBMLSIM_JIT_OPTIMIZATION` is read by nothing, it is no setting any more."""
    from sbmlsim.model import load_model

    monkeypatch.setenv("SBMLSIM_JIT_OPTIMIZATION", "O0")
    with caplog.at_level(logging.DEBUG, logger="sbmlsim"):
        load_model(REPRESSILATOR_SBML)
    assert not [r for r in caplog.records if "JIT_OPTIMIZATION" in r.getMessage()]


@pytest.mark.parametrize("name", ["engine", "jit_optimization"])
def test_the_settings_of_experiments_refuse_an_engine(name: str) -> None:
    """The open settings of an experiment and of a runner name a removed one."""
    from examples.hctz_fitting import DATA_PATH, HCTZ_PATH
    from examples.hctz_fitting.experiments.studies import Beermann1976
    from sbmlsim.experiment import ExperimentRunner

    settings: dict[str, Any] = {name: "core"}
    with pytest.raises(TypeError, match=rf"ExperimentRunner takes no '{name}'"):
        ExperimentRunner(
            [Beermann1976], base_path=HCTZ_PATH, data_path=DATA_PATH, **settings
        )
    with pytest.raises(TypeError, match=rf"Beermann1976 takes no '{name}'"):
        Beermann1976(base_path=HCTZ_PATH, data_path=DATA_PATH, **settings)


@pytest.mark.parametrize(
    "name", ["engine", "jit_optimization", "engine_fit", "engine_profiles"]
)
def test_the_arguments_of_an_optimizer_refuse_a_removed_switch(name: str) -> None:
    """A removed switch is no argument of scipy, it is named as removed."""
    from sbmlsim.fit.optimization import OptimizationProblem
    from sbmlsim.fit.options import OptimizationAlgorithmType

    with pytest.raises(TypeError, match=rf"takes no '{name}'.*removed after"):
        OptimizationProblem.check_optimizer_arguments(
            OptimizationAlgorithmType.LEAST_SQUARE, {name: "core"}
        )
