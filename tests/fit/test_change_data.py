"""A fit of the change of a quantity from its baseline, data of a negative mean.

The fall of a blood pressure from its baseline, `dP' = -k (dP + 10)` in the
millimetre of mercury the model defines again (`133.32239 N/m^2`, as the
models of pkdb_models do), against data which falls from 0, with the errors
weighting the points: the first point has the weight `|0 / sd| = 0`. The
residuals of `NORMALIZED` divide by the mean of the data, which is negative;
sbmlsim 0.58 computed the residual `(f - y) / mean * sqrt(w)`, whose square
the sign of the mean does not change, and a point of the weight 0 has the
residual 0.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.metrics import FitMetrics
from sbmlsim.fit.objects import FitData, FitMapping, FitMappingCollection, FitParameter
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import (
    FitSettings,
    ParameterScaleType,
    ResidualType,
    WeightingPointsType,
)
from sbmlsim.fit.parameters import ParameterSet
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Simulation
from sbmlsim.task import Task
from tests.simulator.models import sbml

PRESSURE = """
model pressure
  unit mmHg = 133.32239 kilogram / (metre * second^2)
  k = 0.5
  dP = 0 mmHg; dP has mmHg
  dP' = -k * (dP + 10)
end
"""

TIMES = np.array([0.0, 1.0, 2.0, 4.0])

#: the change of the pressure, the first one 0
CHANGE = np.array([0.0, -3.8, -6.5, -8.5])

#: the file of the model, written by the fixture
MODEL_PATH: dict[str, Path] = {}

#: the cost sbmlsim 0.58 computed for this problem at a value of `k`
COSTS_058 = {
    0.3: 1.394924958377486,
    0.5: 0.012704314144917305,
    0.9: 1.5088374788793324,
}

#: the residuals sbmlsim 0.58 computed for this problem at a value of `k`, its
#: `residuals` and the `residuals_weighted` of its complete data alike; the
#: residual of the point of the weight 0 was `-0.0`, which is `0.0` now
RESIDUALS_058 = {
    0.3: [0.0, -0.5989298023893244, -1.2057372561359787, -0.9886003630034426],
    0.5: [0.0, 0.06677322620142838, -0.10842367233566831, 0.09588676566521118],
    0.9: [0.0, 1.0580467306225172, 1.1201715727382215, 0.8021394649353978],
}

#: the `IWRES` of the data points sbmlsim 0.58 computed, `-residuals_weighted`
IWRES_058 = {
    0.3: [0.0, 0.5989298023893244, 1.2057372561359787, 0.9886003630034426],
    0.5: [0.0, -0.06677322620142838, 0.10842367233566831, -0.09588676566521118],
    0.9: [0.0, -1.0580467306225172, -1.1201715727382215, -0.8021394649353978],
}


class FallExperiment(SimulationExperiment):
    """The change of a pressure from its baseline, with its standard deviation."""

    def models(self) -> dict[str, AbstractModel | Path]:
        return {"m": AbstractModel(source=MODEL_PATH["path"])}

    def datasets(self) -> dict[str, DataSet]:
        data = {
            "time": TIMES,
            "time_unit": "s",
            "dP": CHANGE,
            "dP_sd": [0.5, 0.7, 0.8, 0.9],
            "dP_unit": "mmHg",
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
                reference=FitData(
                    self, dataset="d", xid="time", yid="dP", yid_sd="dP_sd"
                ),
                observable=FitData(self, task="t", xid="time", yid="dP"),
            )
        }


@pytest.fixture
def problem(tmp_path: Path) -> OptimizationProblem:
    """Get the initialized problem of normalized residuals which fits `k`."""
    MODEL_PATH["path"] = tmp_path / "pressure.xml"
    MODEL_PATH["path"].write_text(sbml(PRESSURE), encoding="utf-8")
    problem = OptimizationProblem(
        opid="fall",
        mapping_collections=[
            FitMappingCollection(experiment=FallExperiment, mappings=["fm"])
        ],
        fit_parameters=[
            FitParameter(
                pid="k",
                lower_bound=0.01,
                upper_bound=2.0,
                start_value=0.5,
                unit="dimensionless",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
    )
    problem.initialize(
        FitSettings(
            residual=ResidualType.NORMALIZED,
            weighting_points=WeightingPointsType.ERROR_WEIGHTING,
            parameter_scale=ParameterScaleType.LINEAR,
        )
    )
    return problem


@pytest.mark.parametrize("k", [0.3, 0.5, 0.9])
def test_the_residuals_of_a_negative_mean_are_the_ones_of_sbmlsim_058(
    problem: OptimizationProblem, k: float
) -> None:
    x = np.array([k])
    residuals = problem.residuals(x)
    data = problem.residuals(x, complete_data=True)
    assert isinstance(residuals, np.ndarray)
    assert isinstance(data, dict)
    predictions = np.asarray(data["y_obsip"][0], dtype=float)
    reference = np.asarray(problem.y_references[0], dtype=float)
    assert reference.tolist() == CHANGE.tolist()
    # the weights of the errors, the first point the weight 0
    weights = problem.weights_curves[0] * np.asarray(problem.weights_points[0])
    assert weights[0] == 0.0
    # the residuals of sbmlsim 0.58: divided by the mean, which is negative
    expected = (predictions - reference) / np.mean(reference) * np.sqrt(weights)
    np.testing.assert_allclose(residuals, expected, rtol=1e-12, atol=1e-15)
    # The first CVODES step changed in 0.94.0. Test each integration
    # against the exact pressure curve. Subtraction can make the residual
    # much smaller than the integration error relative to the pressure.
    exact = 10 * np.expm1(-k * TIMES)
    np.testing.assert_allclose(predictions, exact, rtol=5e-6)
    exact_residuals = (exact - reference) / np.mean(reference) * np.sqrt(weights)
    error = 5e-6 * np.abs(exact / np.mean(reference)) * np.sqrt(weights)
    assert np.all(np.abs(RESIDUALS_058[k] - exact_residuals) <= error)
    # the point of the weight 0 carries no information: `0.0`, never `-0.0`
    assert residuals[0] == 0.0
    assert np.copysign(1.0, residuals[0]) == 1.0
    cost = 0.5 * float(np.sum(np.square(expected)))
    assert problem.cost_least_square(x) == pytest.approx(cost, rel=1e-12)
    # Propagate the trajectory error through the sum of squares.
    bound = np.dot(error, np.abs(residuals) + np.abs(RESIDUALS_058[k]))
    assert cost == pytest.approx(COSTS_058[k], abs=bound)
    # the residuals of the complete data are the residuals, with their sign
    np.testing.assert_array_equal(data["residuals_weighted"][0], residuals)
    assert data["cost"][0] == pytest.approx(cost, rel=1e-12)
    # the jacobian of the residuals has their sign: the first row is zero, the
    # others the derivative of `(f - y) / mean * sqrt(w)` in `k`
    jacobian = np.asarray(problem.jacobian(x)[0], dtype=float)
    h = 1e-6
    ahead = np.asarray(problem.residuals(np.array([k + h])), dtype=float)
    behind = np.asarray(problem.residuals(np.array([k - h])), dtype=float)
    np.testing.assert_allclose(
        jacobian[:, 0], (ahead - behind) / (2 * h), rtol=1e-3, atol=1e-6
    )
    # the IWRES of the metrics, sbmlsim 0.58's `-residuals_weighted`
    iwres = (
        FitMetrics(problem, ParameterSet(sid="k", values={"k": k}))
        .datapoints_df()["IWRES"]
        .to_numpy()
    )
    np.testing.assert_allclose(iwres, -residuals, rtol=1e-12, atol=1e-15)
    assert np.all(np.abs(iwres - IWRES_058[k]) <= 2 * error)
    assert np.copysign(1.0, iwres[0]) == 1.0


def test_a_fit_of_a_negative_mean_runs(problem: OptimizationProblem) -> None:
    fits, _ = problem.optimize(size=1, seed=1, max_nfev=20)
    assert np.isfinite(fits[0].cost)
    assert 0.3 < fits[0].x[0] < 0.7
