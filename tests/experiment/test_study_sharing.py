"""One study solve for the standalone report and its composite figures."""

import os
from pathlib import Path
from typing import Any, override
from unittest.mock import DEFAULT, patch

import pytest
import xarray as xr

from sbmlsim.data import Data
from sbmlsim.experiment import ExperimentResult, ExperimentRunner
from sbmlsim.model import AbstractModel
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulator import OnError, ScanError, Simulator
from tests.experiment.test_runner_errors import _Base


class Study(_Base):
    """Report two outputs over three draws and record the actual simulations."""

    @override
    def simulations(self) -> dict:
        return {
            "sim": Scan(
                Simulation(end=20, steps=20),
                [Dimension("draw", values={"KM": [40.0, 50.0, 60.0]})],
            )
        }

    @override
    def data(self) -> dict:
        return {**super().data(), "Y": Data(index="[Y]", task="task")}

    @override
    def figures(self) -> dict:
        return {}

    @override
    def run(self, *args: Any, **kwargs: Any) -> ExperimentResult:
        sim = kwargs["simulator"]
        with patch.object(sim, "run", wraps=sim.run) as called:
            result = super().run(*args, **kwargs)
        (kwargs["output_path"] / "calls").write_text(
            f"{os.getpid()} {called.call_count}", encoding="utf-8"
        )
        return result


class Figure(Study):
    """Include just the first response of the study."""

    @override
    def data(self) -> dict:
        return _Base.data(self)

    @override
    def simulation_sources(self) -> dict:
        return {"sim": ("Study", "sim")}


class AnotherFigure(Figure):
    """Another consumer of the same study."""


class Reordered(Figure):
    """The draws of the study in a different order."""

    @override
    def simulations(self) -> dict:
        return {
            "sim": Scan(
                Simulation(end=20, steps=20),
                [Dimension("draw", values={"KM": [60.0, 50.0, 40.0]})],
            )
        }


class DifferentModel(Figure):
    """A different model default."""

    @override
    def models(self) -> dict:
        return {"m": AbstractModel(source=REPRESSILATOR_SBML, changes={"KM": 12.0})}


def _runner(*classes: type[Study]) -> ExperimentRunner:
    return ExperimentRunner(
        list(classes), simulator=Simulator(n_workers=1), on_error="raise"
    )


@pytest.mark.parametrize("workers", [1, 2])
def test_one_solve_for_multiple_figures_and_a_study(
    tmp_path: Path, workers: int
) -> None:
    """Worker handoffs do not change output order or survive a second run."""
    runner = _runner(Figure, Study, AnotherFigure, Reordered, DifferentModel)
    results = runner.run_experiments(tmp_path, n_workers=workers, raise_on_failure=True)
    names = [result.experiment.sid for result in results]
    assert names == ["Figure", "Study", "AnotherFigure", "Reordered", "DifferentModel"]
    calls = [
        (tmp_path / name / "calls").read_text(encoding="utf-8").split()
        for name in names
    ]
    assert [n for _, n in calls] == ["0", "1", "0", "1", "1"]
    assert calls[0][0] == calls[1][0] == calls[2][0]
    assert (int(calls[0][0]) == os.getpid()) == (workers == 1)
    assert all(e._transfers is None for e in runner.experiments.values())


def test_projection_matches_an_independent_run(tmp_path: Path) -> None:
    """Both the values and the metadata are independent of the study."""
    runner = _runner(Study, Figure, AnotherFigure)
    runner.run_experiments(
        tmp_path / "shared", keep_results=True, raise_on_failure=True
    )
    study = runner.experiments["Study"].results["task"]
    figure = runner.experiments["Figure"].results["task"]
    assert "[Y]" in study and "[Y]" not in figure
    study.ds["[X]"].values[...] = 123
    solo = _runner(Figure)
    solo.run_experiments(tmp_path / "solo", keep_results=True, raise_on_failure=True)
    xr.testing.assert_identical(
        figure.ds, solo.experiments["Figure"].results["task"].ds
    )
    figure.ds["[X]"].values[...] = 456
    xr.testing.assert_identical(
        runner.experiments["AnotherFigure"].results["task"].ds,
        solo.experiments["Figure"].results["task"].ds,
    )
    assert (
        (tmp_path / "solo" / "Figure" / "calls")
        .read_text(encoding="utf-8")
        .endswith(" 1")
    )


def test_changed_requests_fall_back_to_independent_solves() -> None:
    """A matching name never overrides seed, unit, error policy or time bounds."""
    from sbmlsim.experiment.sharing import Transfers, batches

    runner = _runner(Study, Figure)
    simulator = runner.simulator
    assert simulator is not None
    (batch,) = batches(runner.experiments, True)
    source = runner.experiments["Study"]
    model = source._models["m"]
    model.set_selections(["time", "[X]"])
    baseline = Simulation(end=10, steps=10, seed=3, time_unit="min")
    cases: list[tuple[Simulation, OnError, tuple[float, str] | None]] = [
        (Simulation(end=10, steps=10, seed=4, time_unit="min"), "raise", None),
        (Simulation(end=10, steps=10, seed=3, time_unit="s"), "raise", None),
        (baseline, "flag", None),
        (baseline, "raise", (0.0, "min")),
    ]
    for other, policy, start in cases:
        handoff = Transfers(batch)
        with patch.object(simulator, "run", wraps=simulator.run) as called:
            handoff.run(
                ("Study", "task"),
                simulator,
                model,
                baseline,
                on_error="raise",
                retain_from=None,
                progress=False,
            )
            handoff.run(
                ("Figure", "task"),
                simulator,
                model,
                other,
                on_error=policy,
                retain_from=start,
                progress=False,
            )
            assert called.call_count == 2
            assert not handoff.pending


def test_a_failed_study_does_not_prevent_the_figure_running(tmp_path: Path) -> None:
    """If the producer did not finish its task, the consumer still runs."""
    runner = _runner(Study, Figure)
    simulator = runner.simulator
    assert simulator is not None
    with patch.object(
        simulator,
        "run",
        wraps=simulator.run,
        side_effect=[RuntimeError("study failed"), DEFAULT],
    ) as called:
        results = runner.run_experiments(tmp_path, n_workers=1)
    assert called.call_count == 2
    assert results[0].failed and not results[1].failed


def test_study_separator_preserves_nested_simulation_ids() -> None:
    """Only explicit prefixes participate. Own simulations have no source."""

    class Composite(Study):
        study_separator = "__"

    composite = Composite()
    composite._simulations = {
        "Study__arm__24": Simulation(end=10),
        "dose": Simulation(end=10),
    }
    assert composite.simulation_sources() == {"Study__arm__24": ("Study", "arm__24")}
    study = Study()
    study._simulations = composite._simulations
    assert study.simulation_sources() == {}


@pytest.mark.parametrize("fail_union", [False, True])
def test_union_of_selections_returns_only_each_consumers_outputs(
    tmp_path: Path,
    fail_union: bool,
) -> None:
    """One native solve includes the additional curve read by the figure."""

    class Extra(Figure):
        @override
        def data(self) -> dict:
            return {"Z": Data(index="[Z]", task="task")}

    runner = _runner(Extra, Study)
    simulator = runner.simulator
    assert simulator is not None
    with patch.object(
        simulator,
        "run",
        wraps=simulator.run,
        side_effect=[ScanError("extra failed"), DEFAULT, DEFAULT]
        if fail_union
        else None,
    ):
        runner.run_experiments(tmp_path, keep_results=True, raise_on_failure=True)
    assert (
        (tmp_path / "Extra" / "calls")
        .read_text(encoding="utf-8")
        .endswith(" 1" if fail_union else " 0")
    )
    assert (
        (tmp_path / "Study" / "calls")
        .read_text(encoding="utf-8")
        .endswith(" 2" if fail_union else " 1")
    )
    for cls in (Extra, Study):
        solo = _runner(cls)
        solo.run_experiments(
            tmp_path / "solo", keep_results=True, raise_on_failure=True
        )
        shared = runner.experiments[cls.__name__].results["task"]
        single = solo.experiments[cls.__name__].results["task"]
        xr.testing.assert_identical(shared.ds, single.ds)
