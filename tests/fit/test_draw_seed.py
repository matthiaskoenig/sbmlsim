"""A fit of a model with draws of distrib draws them from its `draw_seed`."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.core_problem import CoreProblemError
from sbmlsim.fit.objects import FitData, FitMapping, FitMappingCollection, FitParameter
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import FitSettings, ParameterScaleType
from sbmlsim.fit.runner import run_optimization
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.task import Task
from tests.simulator.models import DRAWS, sbml

#: the file of the model with a draw, written by the fixture
MODEL_PATH: dict[str, Path] = {}

#: the times and the data of the decay of `x`
TIMES = [0.0, 0.5, 1.0]
DATA = [2.0, 1.2, 0.75]

SETTINGS = FitSettings(parameter_scale=ParameterScaleType.LINEAR)


class DrawsExperiment(SimulationExperiment):
    """The decay of `x` at the drawn rate `k`, without a seed of its own."""

    def models(self) -> dict[str, AbstractModel | Path]:
        return {"m": AbstractModel(source=MODEL_PATH["path"])}

    def datasets(self) -> dict[str, DataSet]:
        df = pd.DataFrame(
            {"time": TIMES, "time_unit": "s", "x": DATA, "x_unit": "dimensionless"}
        )
        return {"d": DataSet.from_df(df, ureg=self.ureg)}

    def simulations(self) -> dict[str, Simulation]:
        return {"s": Simulation(end=1.0)}

    def tasks(self) -> dict[str, Task]:
        return {"t": Task(model="m", simulation="s")}

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm": FitMapping(
                self,
                reference=FitData(self, dataset="d", xid="time", yid="x"),
                observable=FitData(self, task="t", xid="time", yid="x"),
            )
        }


@pytest.fixture(autouse=True)
def model_path(tmp_path: Path) -> Path:
    """Write the model with the draw of `k`."""
    MODEL_PATH["path"] = tmp_path / "draws.xml"
    MODEL_PATH["path"].write_text(sbml(DRAWS), encoding="utf-8")
    return MODEL_PATH["path"]


def _problem(tmp_path: Path, draw_seed: int | None) -> OptimizationProblem:
    """Get the problem which fits `x0` of the model with a draw."""
    return OptimizationProblem(
        opid="draws",
        mapping_collections=[
            FitMappingCollection(experiment=DrawsExperiment, mappings=["fm"])
        ],
        fit_parameters=[
            FitParameter(
                pid="x0",
                lower_bound=0.1,
                upper_bound=10.0,
                start_value=1.0,
                unit="dimensionless",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
        draw_seed=draw_seed,
    )


def _residuals(problem: OptimizationProblem, x0: float) -> np.ndarray:
    """Get the residuals of the problem at a value of `x0`."""
    return np.asarray(problem.residuals(np.array([x0])), dtype=float)


def test_a_fit_with_a_draw_seed_is_reproducible(tmp_path: Path) -> None:
    """The same draw seed gives the same residuals and the same fit."""
    fits = []
    for _ in range(2):
        problem = _problem(tmp_path, 7)
        problem.initialize(SETTINGS)
        result = run_optimization(
            problem, settings=SETTINGS, size=2, seed=1, show_progress=False
        )
        fits.append((_residuals(problem, 2.0), result.xopt, result.df_fits.cost))
    np.testing.assert_array_equal(fits[0][0], fits[1][0])
    np.testing.assert_array_equal(fits[0][1], fits[1][1])
    np.testing.assert_array_equal(fits[0][2], fits[1][2])


def test_the_draws_of_a_fit_are_the_ones_of_its_draw_seed(tmp_path: Path) -> None:
    """The condition 0 draws from the draw seed itself, as a simulation of the seed."""
    problem = _problem(tmp_path, 7)
    problem.initialize(SETTINGS)
    other = _problem(tmp_path, 8)
    other.initialize(SETTINGS)
    assert not np.array_equal(_residuals(problem, 2.0), _residuals(other, 2.0))

    def residuals_of(seed: int) -> np.ndarray:
        """Get the residuals of a simulation of the seed, of other tolerances."""
        simulated = Simulator().simulate(
            MODEL_PATH["path"],
            Simulation(end=1.0, times=TIMES, preinit_changes={"x0": 2.0}, seed=seed),
        )
        return np.abs(simulated.values[:, simulated.columns.index("x")] - DATA)

    # the tolerances of the fit are not the ones of the simulator, a draw of
    # another seed moves the residuals by a hundred times more
    fitted = np.abs(_residuals(problem, 2.0))
    np.testing.assert_allclose(fitted, residuals_of(7), rtol=1e-4, atol=1e-12)
    assert np.max(np.abs(fitted - residuals_of(8))) > 1e-2


def test_the_draw_seed_is_pickled_with_the_problem(tmp_path: Path) -> None:
    """A problem in a worker draws what the problem draws."""
    problem = _problem(tmp_path, 2**63 + 5)
    assert pickle.loads(pickle.dumps(problem)).draw_seed == 2**63 + 5


def test_without_a_draw_seed_the_fit_is_refused(tmp_path: Path) -> None:
    """A problem of a model with draws names the draws and the draw seed to give."""
    problem = _problem(tmp_path, None)
    with pytest.raises(CoreProblemError, match=r"k__0.*draw_seed"):
        problem.initialize(SETTINGS)


def test_a_draw_seed_is_an_integer_of_64_bits(tmp_path: Path) -> None:
    """A draw seed is checked as the seed of a simulation."""
    with pytest.raises(ValueError, match=r"\[0, 2\^64\)"):
        _problem(tmp_path, -1)


class TwoSimulationsExperiment(DrawsExperiment):
    """Two simulations of the data, the first with a seed of its own."""

    def simulations(self) -> dict[str, Simulation]:
        return {"s1": Simulation(end=1.0, seed=99), "s2": Simulation(end=1.0)}

    def tasks(self) -> dict[str, Task]:
        return {
            "t1": Task(model="m", simulation="s1"),
            "t2": Task(model="m", simulation="s2"),
        }

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            f"fm{i}": FitMapping(
                self,
                reference=FitData(self, dataset="d", xid="time", yid="x"),
                observable=FitData(self, task=f"t{i}", xid="time", yid="x"),
            )
            for i in (1, 2)
        }


def test_every_simulation_of_a_fit_draws_from_its_child_seed(tmp_path: Path) -> None:
    """Simulation `i` draws from `child_seed(draw_seed, i)`, not from a seed of its own."""
    from tests.simulator.test_draws import child_seed

    problem = _problem(tmp_path, 7)
    problem.mapping_collections = [
        FitMappingCollection(
            experiment=TwoSimulationsExperiment, mappings=["fm1", "fm2"]
        )
    ]
    problem.initialize(SETTINGS)
    fitted = np.abs(_residuals(problem, 2.0)).reshape(2, len(TIMES))

    def residuals_of(seed: int) -> np.ndarray:
        simulated = Simulator().simulate(
            MODEL_PATH["path"],
            Simulation(end=1.0, times=TIMES, preinit_changes={"x0": 2.0}, seed=seed),
        )
        return np.abs(simulated.values[:, simulated.columns.index("x")] - DATA)

    np.testing.assert_allclose(fitted[0], residuals_of(7), rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(
        fitted[1], residuals_of(child_seed(7, 1)), rtol=1e-4, atol=1e-12
    )
    assert np.max(np.abs(fitted[0] - residuals_of(99))) > 1e-2


def test_the_draw_seed_is_recorded_with_the_fit() -> None:
    """The provenance of a fit keeps its draw seed."""
    from sbmlsim.fit.provenance import FitProvenance, create_provenance

    provenance = create_provenance(
        arguments={},
        seed=1,
        run_seeds=[None],
        base_path=Path(),
        files=[],
        start_values={},
        sources=[],
        draw_seed=2**64 - 1,
    )
    assert FitProvenance.from_dict(provenance.to_dict()).draw_seed == 2**64 - 1
