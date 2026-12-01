"""The warning of a count which is not unique (sbmlsim 0.59.8).

A count column whose rows differ, e.g. the number of subjects of every point of
a flow rate, is the count of every point in the report and the document of the
problem, while the weight of a mapping without one is the smallest count. The
count of a `FitData` warned whenever it was not unique, also for a mapping with
a weight of its own and for a fit whose weighting never reads the weight of a
mapping, and the only way to silence it was a fixed count, which dropped the
count of every row. It warns now where the smallest count is the weight of a
mapping: `use_mapping_weights` of its collection, the curve weighting `MAPPING`
and no `weight` of the mapping. The results are the ones of sbmlsim 0.59.7.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.objects import FitData, FitMapping, FitMappingCollection, FitParameter
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import FitSettings, ParameterScaleType, WeightingCurvesType
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Simulation
from sbmlsim.task import Task
from tests.engines import require_core_fit
from tests.simulator.models import sbml

DECAY = """
model decay
  k = 0.2
  A = 10
  A' = -k * A
end
"""

TIMES = np.array([0.0, 1.0, 2.0, 4.0])

#: the number of subjects of every point, which differs per row
COUNTS = [6, 8, 8, 10]

#: what the warning says
NOT_UNIQUE = "is not unique"


class CountExperiment(SimulationExperiment):
    """The decay with a count per row; `WEIGHT` is the weight of the mapping."""

    WEIGHT: float | None = None

    def datasets(self) -> dict[str, DataSet]:
        data = {
            "time": TIMES,
            "time_unit": "s",
            "A": 10.0 * np.exp(-0.2 * TIMES),
            "A_sd": 0.5 * np.ones_like(TIMES),
            "A_unit": "dimensionless",
            "count": COUNTS,
        }
        return {"d": DataSet.from_df(pd.DataFrame(data), ureg=self.ureg)}

    def models(self) -> dict[str, AbstractModel | Path]:
        return {"m": AbstractModel(source=sbml(DECAY))}

    def simulations(self) -> dict[str, Simulation]:
        return {"s": Simulation(end=4)}

    def tasks(self) -> dict[str, Task]:
        return {"t": Task(model="m", simulation="s")}

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm": FitMapping(
                self,
                reference=FitData(
                    self, dataset="d", xid="time", yid="A", yid_sd="A_sd", count="count"
                ),
                observable=FitData(self, task="t", xid="time", yid="A"),
                weight=self.WEIGHT,
            )
        }


class WeightedCountExperiment(CountExperiment):
    """The decay with a count per row and a weight of the mapping."""

    WEIGHT = 2.0


def _problem(
    experiment: type[CountExperiment],
    use_mapping_weights: bool,
    weighting: tuple[WeightingCurvesType, ...],
) -> OptimizationProblem:
    """Get the initialized problem of the decay."""
    require_core_fit()
    problem = OptimizationProblem(
        opid="count",
        mapping_collections=[
            FitMappingCollection(
                experiment=experiment,
                mappings=["fm"],
                use_mapping_weights=use_mapping_weights,
            )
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
    )
    problem.initialize(
        FitSettings(
            parameter_scale=ParameterScaleType.LINEAR, weighting_curves=weighting
        )
    )
    return problem


def _warned(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if NOT_UNIQUE in r.getMessage()]


@pytest.mark.parametrize(
    ("experiment", "use_mapping_weights", "weighting", "weight"),
    [
        # the mapping has a weight of its own
        (WeightedCountExperiment, True, (WeightingCurvesType.MAPPING,), 2.0),
        # the weighting reads no weight of a mapping
        (CountExperiment, False, (), 1.0),
        (CountExperiment, True, (), 1.0),
        # the weights of the collection, 1.0 without
        (CountExperiment, False, (WeightingCurvesType.MAPPING,), 1.0),
    ],
)
def test_a_count_which_is_no_weight_is_not_warned_of(
    caplog: pytest.LogCaptureFixture,
    experiment: type[CountExperiment],
    use_mapping_weights: bool,
    weighting: tuple[WeightingCurvesType, ...],
    weight: float,
) -> None:
    with caplog.at_level(logging.WARNING):
        problem = _problem(experiment, use_mapping_weights, weighting)
    assert _warned(caplog) == []
    assert problem.weights_curves == [weight]
    # the count of every row is the count of its point
    counts = problem.y_counts[0]
    assert counts is not None
    assert counts.tolist() == COUNTS


def test_the_smallest_count_as_the_weight_of_a_mapping_is_warned_of(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        problem = _problem(CountExperiment, True, (WeightingCurvesType.MAPPING,))
    (warning,) = _warned(caplog)
    assert "[6, 8, 10]" in warning
    assert "its smallest count, 6" in warning
    assert "'weight'" in warning
    # the weight of sbmlsim 0.59.7, the smallest count, and the count of
    # every row for its point
    assert problem.weights_curves == [6.0]
    counts = problem.y_counts[0]
    assert counts is not None
    assert counts.tolist() == COUNTS
