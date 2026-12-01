"""The wall clock deadline of the runtime of a fit in sbmlsim-core (sbmlsim 0.59.8).

sbmlsim built the problem of a fit without a runtime, so the bindings loaded
the models of the fit into a `Runtime()` of their own, whose deadline is 30 s:
a fit of a large model ran 23 min, its single run failed with the trap
`wasm trap: interrupt` and an infinite cost, and the command exited 0. The
simulations of sbmlsim have no deadline (#581), and neither has a fit now: it
runs on the runtime of the simulations of the process
(`sbmlsim.model.model_core.runtime`), whose deadline is the one of
`SBMLSIM_CORE_TIMEOUT_MS` alone. A deadline which fires in a fit names itself,
and a fit none of whose runs reached a finite cost fails loudly.

The 30 s of the bindings are the `DEADLINE_MS` of the runtime they default to
here (`default_deadline`), which the evaluations of the oscillator of
`tests.fit.deadline_fit` exceed away from its start.
"""

import json
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from sbmlsim.engine import core_module, import_core
from sbmlsim.fit.cli import EXIT_FIT_FAILED, RESULT_FILE, FitDefinition, fit_cli
from sbmlsim.fit.fisher import fisher_information
from sbmlsim.fit.objects import FitParameter
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.parameters import ParameterSet
from sbmlsim.fit.result import FAILED_RUNS, OptimizationResult
from sbmlsim.fit.runner import report_failures, run_optimization
from sbmlsim.model import AbstractModel, model_core
from sbmlsim.model.model_core import INTERRUPT, TIMEOUT_VARIABLE
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.simulator import ScanError
from tests.engines import require_core_fit
from tests.fit.deadline_fit import FIT_DEFINITIONS, OSCILLATOR
from tests.simulator.models import sbml

#: the deadline of a runtime in this module [ms]: an evaluation of the
#: oscillator away from its start takes about a second, at its start a few
#: milliseconds
DEADLINE_MS = 100

#: the root of the repository, the working directory of the run layer
ROOT = Path(__file__).parents[2]


@pytest.fixture
def definition() -> FitDefinition:
    """Get the fit of the oscillator."""
    require_core_fit()
    return FIT_DEFINITIONS["OSC"]


@pytest.fixture
def problem(definition: FitDefinition) -> OptimizationProblem:
    """Get the initialized problem of the oscillator."""
    problem = definition.problem(opid="OSC")
    problem.initialize(definition.settings)
    return problem


@pytest.fixture
def default_deadline(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Give the runtime the bindings make for a caller without one `DEADLINE_MS`.

    Returns:
        A list which gets an entry for every such runtime which was made.
    """
    fitproblem = core_module("fitproblem")
    runtime = import_core().Runtime
    made: list[int] = []

    def defaulted(*args: Any, **kwargs: Any) -> Any:
        made.append(DEADLINE_MS)
        return runtime(*args, **{**kwargs, "timeout_ms": DEADLINE_MS})

    monkeypatch.setattr(fitproblem, "Runtime", defaulted)
    return made


@pytest.fixture
def process_deadline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give the runtime of the process the deadline `DEADLINE_MS`.

    The runtime is created once per process with the deadline of
    `TIMEOUT_VARIABLE`, and the models it loaded keep it, so both are made
    again for the test and the ones of the process are restored after it.
    """
    compiled = dict(model_core.COMPILED)
    monkeypatch.setenv(TIMEOUT_VARIABLE, str(DEADLINE_MS))
    model_core.runtime.cache_clear()
    model_core.COMPILED.clear()
    yield
    model_core.runtime.cache_clear()
    model_core.COMPILED.clear()
    model_core.COMPILED.update(compiled)


def test_a_fit_runs_on_the_runtime_of_the_simulations(
    definition: FitDefinition, default_deadline: list[int]
) -> None:
    """The runs of a fit whose evaluations take a second are not interrupted.

    On the runtime of the bindings the first evaluation of every run exceeded
    its deadline: the run failed with the trap of the engine and an infinite
    cost. The runs stop at their `timeout` instead, with a finite cost.
    """
    problem = definition.problem(opid="OSC")
    result = run_optimization(
        problem, definition.settings, size=2, seed=1, timeout=0.5, show_progress=False
    )
    assert result.failed_runs == []
    assert all(np.isfinite(fit.cost) for fit in result.fits)
    assert not any(INTERRUPT in str(fit.message) for fit in result.fits)
    assert default_deadline == [], "no runtime of the bindings was made"


def test_an_analysis_runs_on_the_runtime_of_the_simulations(
    definition: FitDefinition,
    problem: OptimizationProblem,
    default_deadline: list[int],
) -> None:
    """The analyses of a fit run on the problems of the fit, built alike."""
    fisher = fisher_information(
        problem=problem,
        settings=definition.settings,
        parameter_set=ParameterSet(sid="start", values={"w": 0.5}),
        engine_jacobian=None,
    )
    assert fisher.matrix.shape == (1, 1)
    assert default_deadline == [], "no runtime of the bindings was made"


def test_a_deadline_which_fires_in_a_fit_names_itself(
    definition: FitDefinition,
    process_deadline: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The deadline of `SBMLSIM_CORE_TIMEOUT_MS` reaches the fit and names itself."""
    problem = definition.problem(opid="OSC")
    with caplog.at_level(logging.WARNING):
        result = run_optimization(
            problem, definition.settings, size=2, seed=1, show_progress=False
        )
    assert result.failed
    assert len(result.failed_runs) == 2
    for _, message in result.failed_runs:
        assert "wall clock deadline" in message
        assert f"{DEADLINE_MS} ms of {TIMEOUT_VARIABLE}" in message
        assert "Raise the deadline or unset it" in message
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any(
        "the fit failed, every one of its 2 runs failed" in m
        and "wall clock deadline" in m
        for m in errors
    ), errors


def test_a_deadline_which_fires_in_a_point_of_a_scan_names_itself(
    process_deadline: None,
) -> None:
    pytest.importorskip("sbmlsim_core")
    simulator = Simulator(engine="core")
    model = simulator.load(AbstractModel(source=sbml(OSCILLATOR)))
    scan = Scan(
        Simulation(end=200.0, times=list(np.linspace(0.0, 200.0, 2001))),
        [Dimension("frequency", values={"w": [0.9]})],
    )
    with pytest.raises(ScanError, match="wall clock deadline") as caught:
        simulator.run(model, scan, on_error="raise")
    assert TIMEOUT_VARIABLE in str(caught.value)


def test_fit_cli_exits_with_the_code_of_a_failed_analysis(
    definition: FitDefinition, process_deadline: None, tmp_path: Path
) -> None:
    """A fit none of whose runs reached a finite cost writes its result and exits 3."""
    with pytest.raises(SystemExit) as caught:
        fit_cli(
            {"OSC": definition},
            args=["-x", "OSC", "-r", "2", "-s", "1", "-o", str(tmp_path)],
        )
    assert caught.value.code == EXIT_FIT_FAILED == 3
    (path,) = tmp_path.glob(f"*/{RESULT_FILE}")
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert [entry["run"] for entry in stored[FAILED_RUNS]] == [0, 1]
    assert all("wall clock deadline" in e["message"] for e in stored[FAILED_RUNS])
    assert len(list((path.parent / "runs").glob("*.json"))) == 2


def test_the_run_layer_fails_a_fit_whose_every_run_failed(
    tmp_path: Path,
) -> None:
    """The run layer writes the records of the failed fit and exits 3.

    End to end as the command of the reported fit, `python -m sbmlsim.run
    fit`, with the deadline of `SBMLSIM_CORE_TIMEOUT_MS`.
    """
    require_core_fit()
    spec = tmp_path / "fit.json"
    spec.write_text(
        json.dumps(
            {
                "project": "tests.fit.deadline_fit:PROJECT",
                "subset": "OSC",
                "repeats": 2,
                "seed": 1,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    env = {**os.environ, TIMEOUT_VARIABLE: str(DEADLINE_MS)}
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT), env.get("PYTHONPATH", "")) if p
    )
    completed = subprocess.run(
        [sys.executable, "-m", "sbmlsim.run", "fit", str(spec), "--out", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 3, completed.stderr[-3000:]
    assert "the fit failed, every one of its 2 runs failed" in completed.stderr
    assert "wall clock deadline" in completed.stderr
    stored = json.loads((out / "OSC" / RESULT_FILE).read_text(encoding="utf-8"))
    assert len(stored[FAILED_RUNS]) == 2
    assert (out / "OSC" / "fits.tsv").exists()
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "failed"
    assert not (out / "summary.json").exists()


# ----------------------------------------------------------------------------
# the failed runs of a result
# ----------------------------------------------------------------------------
def _result(*costs: float) -> OptimizationResult:
    """Get a result of runs of the given costs, an infinite one a failed run."""
    fits = [
        OptimizeResult(
            x=np.array([0.5]),
            x0=np.array([0.5]),
            cost=cost,
            success=bool(np.isfinite(cost)),
            status="SolverConverged" if np.isfinite(cost) else "Failed",
            message="SolverConverged" if np.isfinite(cost) else f"Failed: trap {k}",
            duration=1.0,
        )
        for k, cost in enumerate(costs)
    ]
    return OptimizationResult(
        parameters=[
            FitParameter(
                pid="w", lower_bound=0.1, upper_bound=1.0, unit="dimensionless"
            )
        ],
        fits=fits,
        trajectories=[[] for _ in fits],
        opid="OSC",
    )


def test_a_fit_some_of_whose_runs_failed_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = _result(1.0, np.inf, np.inf)
    assert not result.failed
    assert result.failed_runs == [(1, "Failed: trap 1"), (2, "Failed: trap 2")]
    with caplog.at_level(logging.WARNING):
        report_failures(result)
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "2 of the 3 runs of the fit failed" in record.getMessage()
    assert "run 1: Failed: trap 1" in record.getMessage()


def test_a_fit_without_failed_runs_reports_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = _result(1.0, 2.0)
    with caplog.at_level(logging.WARNING):
        report_failures(result)
    assert caplog.records == []
    assert FAILED_RUNS not in result.to_dict()


def test_the_failed_runs_are_written_and_read_back_from_the_runs() -> None:
    result = _result(np.inf, np.inf)
    assert result.failed
    stored = json.loads(str(result.to_json()))
    assert stored[FAILED_RUNS] == [
        {"run": 0, "message": "Failed: trap 0"},
        {"run": 1, "message": "Failed: trap 1"},
    ]
    read = OptimizationResult.from_json(str(result.to_json()))
    assert read.failed_runs == result.failed_runs
