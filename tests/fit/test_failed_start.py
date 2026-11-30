"""A fit whose start values do not integrate.

The growth `x' = k x^2` from `x(0) = 1`, `x(t) = 1 / (1 - k t)`, has no solution
beyond `t = 1 / k`: a simulation to `t = 5` fails for `k >= 0.2`. The fit starts
at the value of the model, `k = 0.5`, where its condition does not integrate. sbmlsim 0.58 did not
simulate the start values before a fit, its runs start at their own starts, and
the evaluation at a point which does not integrate is a failed one: the fit is
built, its start is a failed evaluation and its runs go on.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.objects import FitData, FitMapping, FitMappingCollection, FitParameter
from sbmlsim.fit.optimization import LIKELIHOOD_FAILURE_RESIDUAL, OptimizationProblem
from sbmlsim.fit.options import FitSettings, ParameterScaleType
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Simulation
from sbmlsim.task import Task
from tests.engines import require_core_fit
from tests.simulator.models import sbml

GROWTH = """
model growth
  k = 0.5
  x = 1
  x' = k * x^2
end
"""

TIMES = np.array([0.0, 1.0, 2.0, 4.0, 5.0])

#: the value of `k` of the data
K = 0.1

#: the file of the model, written by the fixture
MODEL_PATH: dict[str, Path] = {}


class GrowthExperiment(SimulationExperiment):
    """The growth up to `t = 5`, the data of `k = 0.1`."""

    def models(self) -> dict[str, AbstractModel | Path]:
        return {"m": AbstractModel(source=MODEL_PATH["path"])}

    def datasets(self) -> dict[str, DataSet]:
        data = {
            "time": TIMES,
            "time_unit": "s",
            "x": 1.0 / (1.0 - K * TIMES),
            "x_unit": "dimensionless",
        }
        return {"d": DataSet.from_df(pd.DataFrame(data), ureg=self.ureg)}

    def simulations(self) -> dict[str, Simulation]:
        return {"s": Simulation(end=5)}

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


@pytest.fixture
def problem(tmp_path: Path) -> OptimizationProblem:
    """Get the initialized problem which fits `k` from `k = 0.5`."""
    require_core_fit()
    MODEL_PATH["path"] = tmp_path / "growth.xml"
    MODEL_PATH["path"].write_text(sbml(GROWTH), encoding="utf-8")
    problem = OptimizationProblem(
        opid="growth",
        mapping_collections=[
            FitMappingCollection(experiment=GrowthExperiment, mappings=["fm"])
        ],
        fit_parameters=[
            FitParameter(
                pid="k",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.5,
                unit="dimensionless",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
    )
    problem.initialize(FitSettings(parameter_scale=ParameterScaleType.LINEAR))
    return problem


def test_the_start_which_does_not_integrate_is_a_failed_evaluation(
    problem: OptimizationProblem,
) -> None:
    residuals = problem.residuals(np.array([0.5]))
    assert isinstance(residuals, np.ndarray)
    assert residuals.tolist() == [LIKELIHOOD_FAILURE_RESIDUAL] * len(TIMES)
    assert problem.cost_least_square(np.array([0.5])) == np.inf


def test_a_point_which_integrates_has_the_residuals_of_its_simulation(
    problem: OptimizationProblem,
) -> None:
    k = 0.05
    residuals = problem.residuals(np.array([k]))
    assert isinstance(residuals, np.ndarray)
    expected = 1.0 / (1.0 - k * TIMES) - 1.0 / (1.0 - K * TIMES)
    np.testing.assert_allclose(residuals, expected, rtol=1e-4, atol=1e-8)
    assert problem.residuals(np.array([K])) == pytest.approx(0.0, abs=1e-4)


def test_the_runs_of_a_fit_which_starts_where_it_does_not_integrate_go_on(
    problem: OptimizationProblem,
) -> None:
    fits, _ = problem.optimize(size=4, seed=1)
    finite = [fit for fit in fits if np.isfinite(fit.cost)]
    assert finite
    best = min(finite, key=lambda fit: fit.cost)
    assert best.x[0] == pytest.approx(K, rel=1e-3)
