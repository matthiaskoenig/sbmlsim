"""The kinds of the run layer as task types of simrun, see `sbmlsim.simrun`.

A fit is computed and merged through `simrun.unit_serve`, the bridge through which
simrun's harness runs a python task type (the operations of the unit ABI), and the
report of it runs as the command of an unsplit task, both into the directories of
a task of a run store in `tmp_path`. simrun is not installed on Windows (the
extra `simrun`), where the tests are skipped.
"""

import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("simrun")

from simrun.manifest import manifest_of
from simrun.plugins import ENTRY_POINT_GROUP, TaskPaths, load_task_types, resolve
from simrun.unit_serve import answer

from sbmlsim import run
from sbmlsim import simrun as plugin
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.run.fit_kinds import FitSpec
from sbmlsim.run.kinds import get_kind

PROJECT = "examples.hctz_fitting.project:PROJECT"
ROOT = Path(__file__).parents[2]
KINDS = (
    "simulate",
    "fit",
    "identifiability",
    "fisher",
    "report",
    "petab",
    "scan",
    "sensitivity",
    "uncertainty",
    "adopt",
    "action",
    "factory",
    "credibility",
    "release",
)

#: a fit of three repeats which stop after a few steps
FIT: dict[str, Any] = {
    "project": PROJECT,
    "subset": "IV",
    "repeats": 3,
    "optimizer": {"max_nfev": 3},
}

RUN_ID = "20261106-120000-abc123"


@pytest.fixture(autouse=True)
def _no_simrun_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run of the tests is no task of simrun, whatever the environment."""
    for name in list(os.environ):
        if name.startswith("SIMRUN_"):
            monkeypatch.delenv(name)


def _task_paths(store: Path, task: str, inputs: dict[str, Path]) -> TaskPaths:
    """Get the paths of a task in the run store `store`, as simrun has them."""
    run_dir = store / "runs" / RUN_ID
    task_dir = run_dir / "tasks" / task
    return TaskPaths(
        store=store,
        run_dir=run_dir,
        task_dir=task_dir,
        out=task_dir / "out",
        inputs=inputs,
        scratch=store / "scratch",
    )


def _result(out: Path) -> OptimizationResult:
    return OptimizationResult.from_json(out / "IV" / "optimization_result.json")


def _ok(request: dict[str, Any]) -> Any:
    """Get the answer of the fit to a request of the unit ABI, which succeeded."""
    response = answer(plugin.FIT, request)
    assert "ok" in response, response
    return response["ok"]


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get a run store in which the fit was computed and merged as simrun does.

    simrun's harness counts the units, sets up an instance and computes the units
    in it, then merges, each an operation of `simrun.unit_serve`.
    """
    root = tmp_path_factory.mktemp("store")
    settings = plugin.fit_plan(FitSpec.model_validate(FIT)).model_dump(mode="json")
    paths = _task_paths(root, "fit", {})
    for directory in (paths.out, paths.scratch):
        directory.mkdir(parents=True)
    message = {
        "task": str(paths.task_dir),
        "out": str(paths.out),
        "inputs": {},
        "scratch": str(paths.scratch),
    }
    units = _ok({"op": "count_units", "settings": settings})
    if plugin.FIT.setup is not None:
        _ok({"op": "setup", "settings": settings, "paths": message})
    for index in range(units):
        _ok({"op": "unit", "settings": settings, "index": index, "paths": message})
    _ok({"op": "merge", "settings": settings, "paths": message})
    return root


def test_entry_points_register_every_kind() -> None:
    types = load_task_types()
    for name in KINDS:
        task_type = types[f"sbmlsim.{name}"]
        kind = get_kind(name)
        assert task_type is plugin.TASK_TYPES[name]
        assert task_type.settings is kind.spec
        assert task_type.splittable == kind.splittable, name
        assert task_type.inputs == kind.inputs
        assert task_type.uses_cores == kind.uses_cores
        assert task_type.cost_setting == kind.cost_setting
        # the palette of the Editor of simrun shows it
        assert task_type.description == kind.description != "", name
        assert task_type.checkpoints
        assert task_type.plan == f"sbmlsim.simrun:{name}_plan"
        assert (task_type.command is None) == kind.splittable


def test_the_resources_of_simulations_with_and_without_draws_are_learned_apart() -> (
    None
):
    """simrun learns the resources of a type per value of its cost setting.

    The key is the setting as the settings model dumps it with its defaults, so a
    simulation without draws (`null`) and one with them are learned apart.
    """
    assert manifest_of(plugin.SIMULATE)["cost_setting"] == "uncertainty"
    plain = {"project": "m:PROJECT"}
    draws = {**plain, "uncertainty": {"draws": 100, "seed": 1}}
    dumped = plugin.SIMULATE.settings.model_validate(draws).model_dump(mode="json")
    assert dumped["uncertainty"] == {
        "draws": 100,
        "seed": 1,
        "quantiles": [0.05, 0.95],
        "on_error": "flag",
        "prediction": True,
    }
    other = plugin.SIMULATE.settings.model_validate(plain).model_dump(mode="json")
    assert other["uncertainty"] is None


def test_the_entry_points_are_named_as_their_task_types() -> None:
    entries = [
        entry
        for entry in entry_points(group=ENTRY_POINT_GROUP)
        if entry.name.startswith("sbmlsim.")
    ]
    assert len(entries) == len(KINDS)
    for entry in entries:
        assert entry.name == entry.load().name


def test_the_functions_of_the_task_types_resolve() -> None:
    for task_type in plugin.TASK_TYPES.values():
        refs = (
            task_type.plan,
            task_type.count_units,
            task_type.compute_unit,
            task_type.merge,
        )
        for ref in refs:
            if ref is not None:
                assert callable(resolve(ref)), ref


def test_fit_through_the_unit_abi_equals_execute(store: Path, tmp_path: Path) -> None:
    paths = _task_paths(store, "fit", {})
    out = paths.out / plugin.OUTPUT
    # the plan drew a seed, which the units share
    planned = FitSpec.model_validate_json(
        (out / "spec.json").read_text(encoding="utf-8")
    )
    assert planned.seed is not None
    whole = tmp_path / "whole"
    summary = run.execute("fit", planned, whole, workers=1)

    split, reference = _result(out), _result(whole)
    np.testing.assert_array_equal(
        split.df_fits.cost.to_numpy(), reference.df_fits.cost.to_numpy()
    )
    np.testing.assert_array_equal(
        np.stack(split.df_fits.x), np.stack(reference.df_fits.x)
    )
    # the summary of the task, which `simrun compare` reads, is the one of the run
    stored = json.loads((paths.out / "summary.json").read_text(encoding="utf-8"))
    assert stored == summary
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == summary
    assert (out / "run.json").exists()


def test_plan_hook_fills_units() -> None:
    planned = plugin.fit_plan(FitSpec(project=PROJECT, subset="IV", repeats=130))
    assert isinstance(planned, FitSpec)
    assert planned.units == 44
    assert planned.seed is not None
    assert plugin.fit_count_units(planned) == 44
    # simrun submits the fields which were given or which the plan set
    submitted = planned.model_dump(mode="json", exclude_unset=True)
    assert {"units", "seed", "opid"} <= submitted.keys()
    assert FitSpec.model_validate(submitted) == planned


def test_plan_tasks_of_a_planned_workflow_keeps_its_settings() -> None:
    """simrun's client plans a planned task again into the same settings.

    The client plans a task of a python type through `simrun.unit_serve`, whose
    `plan` answers the fields given and set.
    """
    once = _ok({"op": "plan", "settings": FIT})
    twice = _ok({"op": "plan", "settings": once})
    assert once["seed"] is not None
    assert once["units"] == 3
    assert twice == once


def _argv(
    command: str, settings: Path, out: Path, inputs: dict[str, Path]
) -> list[str]:
    """Get the argv of the command of an unsplit task as simrun's harness runs it.

    `{settings}` is the settings file, `{out}` the output directory, and a part with
    `{input}` is repeated once per input port, sorted by port, with `<port>=<path>`.
    """
    argv = []
    for part in command.split():
        part = part.replace("{settings}", str(settings)).replace("{out}", str(out))
        if "{input}" in part:
            argv += [
                part.replace("{input}", f"{port}={inputs[port]}")
                for port in sorted(inputs)
            ]
        else:
            argv.append(part)
    return argv


def test_command_of_report_has_input_placeholder(store: Path) -> None:
    command = plugin.REPORT.command
    assert command is not None
    assert "--input={input}" in command.split()
    settings = {"project": PROJECT, "subset": "IV", "mapping_figures": False}
    task_dir = store / "runs" / RUN_ID / "tasks" / "report"
    fit_out = store / "runs" / RUN_ID / "tasks" / "fit" / "out" / plugin.OUTPUT
    out = task_dir / "out"
    argv = _argv(command, task_dir / "settings.json", out, {"fit": fit_out})
    assert argv[:3] == ["python", "-m", "sbmlsim.run"]
    assert f"--input=fit={fit_out}" in argv
    assert "--resume" in argv
    assert argv[argv.index("--summary") + 1] == f"{out}/summary.json"

    # the command of the pod, run here: the report of the fit of the worker
    task_dir.mkdir(parents=True)
    (task_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    env = {
        name: value
        for name, value in os.environ.items()
        if name != "OMP_NUM_THREADS" and not name.startswith("SIMRUN_")
    }
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, *argv[1:]],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert (out / plugin.OUTPUT / "report" / "index.html").exists()
    # the summary of the task, which `simrun compare` reads, is the one of the run
    summary = (out / "summary.json").read_bytes()
    assert summary == (out / plugin.OUTPUT / "summary.json").read_bytes()


def test_release_is_an_unsplit_task_type_and_verify_has_none() -> None:
    command = plugin.RELEASE.command
    assert command is not None
    assert command.startswith("python -m sbmlsim.run release {settings} ")
    assert "--resume" in command.split()
    assert plugin.RELEASE.outputs == (plugin.OUTPUT,)
    assert "verify" not in plugin.TASK_TYPES


def test_the_plan_of_release_is_the_plan_of_its_kind() -> None:
    from sbmlsim.run.release_kinds import ReleaseSpec

    spec = ReleaseSpec(project="tests.project_toy:PROJECT", version="1.0.0")
    assert plugin.RELEASE.plan == "sbmlsim.simrun:release_plan"
    assert resolve(plugin.RELEASE.plan) is plugin.release_plan
    assert isinstance(spec, ReleaseSpec)
