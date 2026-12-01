"""The engine of sbmlsim, sbmlsim-core, and the deprecations of the other engines."""

import importlib
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sbmlsim import engine
from sbmlsim.engine import COMPARE, import_core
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


@pytest.mark.parametrize("module", ["sbmlsim.engine", "sbmlsim.simulator"])
@pytest.mark.parametrize("name", ["Engine", "DEFAULT_ENGINE", "resolve_engine"])
def test_the_names_of_the_engines_are_deprecated(module: str, name: str) -> None:
    """The names of the engines warn where they are read, in the code reading them."""
    package = importlib.import_module(module)
    with pytest.warns(FutureWarning, match="sbmlsim-compare") as record:
        value = getattr(package, name)
    assert record[0].filename == __file__
    if name == "resolve_engine":
        assert value("core") == "core"
    else:
        assert getattr(value, "CORE", value) == "core"


def test_the_optimization_level_of_the_model_package_warns_in_the_reader() -> None:
    """`sbmlsim.model.JitOptimization` names the code which reads it."""
    import sbmlsim.model

    with pytest.warns(FutureWarning, match="sbmlsim.model.JitOptimization") as record:
        levels = sbmlsim.model.JitOptimization
    assert record[0].filename == __file__
    assert levels.O2 == "O2"


@pytest.mark.parametrize("name", ["ROADRUNNER", "COPASI", "AMICI"])
def test_a_member_of_a_removed_engine_names_sbmlsim_compare(name: str) -> None:
    """`Engine.ROADRUNNER` and `Engine("copasi")` say where the engine went."""
    with pytest.warns(FutureWarning):
        engines = engine.Engine
    with pytest.raises(AttributeError, match="sbmlsim-compare"):
        getattr(engines, name)
    with pytest.raises(ValueError, match="sbmlsim-compare"):
        engines(name.lower())
    with pytest.warns(FutureWarning):
        resolve = engine.resolve_engine
    with pytest.raises(ValueError, match="sbmlsim-compare"):
        resolve(name.lower())
    with pytest.raises(ValueError, match="no engine"):
        engines("cvode")
    with pytest.raises(AttributeError, match="no attribute 'CVODE'"):
        engines.CVODE  # noqa: B018
    assert COMPARE in engine._removed_engine("amici")


def test_the_variable_of_the_optimization_level_is_reported_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`SBMLSIM_JIT_OPTIMIZATION` is ignored and reported at the first load."""
    from sbmlsim.model import load_model

    monkeypatch.setattr(engine, "_JIT_VARIABLE_REPORTED", [False])
    monkeypatch.setenv(engine.JIT_OPTIMIZATION_VARIABLE, "O0")
    with caplog.at_level(logging.WARNING, logger="sbmlsim.engine"):
        load_model(REPRESSILATOR_SBML)
        load_model(REPRESSILATOR_SBML)
    messages = [r.getMessage() for r in caplog.records if r.name == "sbmlsim.engine"]
    assert len(messages) == 1
    assert "SBMLSIM_JIT_OPTIMIZATION=O0 is ignored" in messages[0]


def test_without_the_variable_nothing_is_reported(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A process without the variable reports nothing."""
    monkeypatch.setattr(engine, "_JIT_VARIABLE_REPORTED", [False])
    monkeypatch.delenv(engine.JIT_OPTIMIZATION_VARIABLE, raising=False)
    with caplog.at_level(logging.WARNING, logger="sbmlsim.engine"):
        engine.check_jit_variable()
    assert not [r for r in caplog.records if r.name == "sbmlsim.engine"]


#: a module of a user which takes the deprecated settings, imported by a script,
#: so no warning is attributed to `__main__`
DEPRECATED_SETTINGS = """
from sbmlsim.credibility.battery import BatteryCase, BatterySettings
from sbmlsim.project import SimulatorSettings
from sbmlsim.simulator import Simulator

SimulatorSettings.model_validate({"engine": "core", "jit_optimization": "O0"})
Simulator(n_workers=1, engine="core")
BatterySettings(engines=("amici",))
BatteryCase(name="dose", changes={}, cross_simulator=False)
"""


def test_a_deprecated_setting_warns_outside_of_pytest(tmp_path: Path) -> None:
    """The warnings of the deprecations are shown by default, whoever triggers them.

    A `DeprecationWarning` is shown only when it is attributed to `__main__`,
    so a setting of a project module or of a stored file would warn nobody; the
    deprecations warn with a `FutureWarning`, which python shows by default.
    """
    (tmp_path / "settings_of_a_user.py").write_text(
        DEPRECATED_SETTINGS, encoding="utf-8"
    )
    (tmp_path / "main.py").write_text("import settings_of_a_user\n", encoding="utf-8")
    environment = {k: v for k, v in os.environ.items() if k not in {"PYTHONWARNINGS"}}
    done = subprocess.run(
        [sys.executable, "main.py"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=TIMEOUT,
    )
    warned = [line for line in done.stderr.splitlines() if "FutureWarning" in line]
    assert any("`engine` is deprecated" in line for line in warned), done.stderr
    assert any("`jit_optimization` is deprecated" in line for line in warned)
    assert any("BatterySettings" in line for line in warned)
    assert any("BatteryCase" in line for line in warned)


@pytest.mark.parametrize("name", ["import_copasi", "import_amici", "check_roadrunner"])
def test_a_removed_function_names_its_migration(name: str) -> None:
    """The functions of the engines which left raise naming sbmlsim-compare."""
    with pytest.raises(ImportError, match="sbmlsim-compare"):
        getattr(engine, name)()
    if name != "check_roadrunner":
        import sbmlsim.simulator

        with pytest.raises(ImportError, match=r"removed in sbmlsim 0\.61\.0"):
            getattr(sbmlsim.simulator, name)()
