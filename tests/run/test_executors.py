"""The executors of the run layer and the settings of the Slurm executor."""

import json
from pathlib import Path

import pytest

from sbmlsim import run
from sbmlsim.run import ConfigurationError
from sbmlsim.run.executors import LocalExecutor, resolve_executor
from sbmlsim.run.slurm_settings import SlurmSettings, load_slurm_settings

DUMMY = "tests.run.kinds_dummy:DUMMY"


def test_execute_runs_locally_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SBMLSIM_EXECUTOR", raising=False)
    summary = run.execute(DUMMY, {"n": 3, "seed": 1}, tmp_path / "out")
    assert summary["total"] == 1 + 4 + 9
    assert (
        json.loads((tmp_path / "out" / "total.json").read_text(encoding="utf-8")) == 14
    )


def test_the_local_executor_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SBMLSIM_EXECUTOR", raising=False)
    assert isinstance(resolve_executor(None), LocalExecutor)
    monkeypatch.setenv("SBMLSIM_EXECUTOR", "local")
    assert isinstance(resolve_executor(None), LocalExecutor)


def test_an_unknown_executor_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SBMLSIM_EXECUTOR", "nope")
    with pytest.raises(ConfigurationError, match="nope"):
        resolve_executor(None)


def test_a_given_executor_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SBMLSIM_EXECUTOR", "nope")
    executor = LocalExecutor()
    assert resolve_executor(executor) is executor


def test_slurm_settings_read_a_toml_file(tmp_path: Path) -> None:
    path = tmp_path / "slurm.toml"
    path.write_text(
        'partition = "standard"\n'
        'driver_partition = "longrun"\n'
        "[merge_cpus]\n"
        "uncertainty = 4\n",
        encoding="utf-8",
    )
    settings = load_slurm_settings(path)
    assert settings.partition == "standard"
    assert settings.driver_partition == "longrun"
    assert settings.merge_cpus == {"uncertainty": 4}
    assert settings.unit_cpus == 1


def test_slurm_settings_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "slurm.toml"
    path.write_text('account = "lab"\n', encoding="utf-8")
    monkeypatch.setenv("SBMLSIM_SLURM_CONFIG", str(path))
    assert load_slurm_settings().account == "lab"


def test_slurm_settings_without_a_file_are_the_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SBMLSIM_SLURM_CONFIG", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert load_slurm_settings() == SlurmSettings()


def test_slurm_settings_refuse_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "slurm.toml"
    path.write_text('partitoin = "standard"\n', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="partitoin"):
        load_slurm_settings(path)
