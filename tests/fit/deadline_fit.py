"""A fit whose evaluations take a second away from its start, for the deadline of a runtime.

The oscillator `x'' = -W^2 x` from `x(0) = 1`, `x(t) = cos(W t)`, over 200 s
with 2001 data points. Its frequency `W = 1 + 1000 min(20 |w - 0.5|, 1)` is 1
at the start value of the fitted `w`, 0.5, where a simulation takes a few
milliseconds, and 1001 a twentieth away from it, where a simulation takes
about a second of steps of the integrator, short of `maximum_num_steps`. The
starts of the runs of a fit are drawn from the bounds `[0.1, 1]`, so the first
evaluation of every run takes a second while the start of the fit, where
sbmlsim-core simulates the problem when it is built, takes milliseconds: a
wall clock deadline of a tenth of a second interrupts every run and none of
the problem, as the 30 s of the runtime the bindings default to interrupted the
runs of the fit of a large model (sbmlsim 0.59.8).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.cli import FitDefinition
from sbmlsim.fit.objects import FitData, FitMapping, FitMappingCollection, FitParameter
from sbmlsim.fit.options import FitSettings, ParameterScaleType
from sbmlsim.model import AbstractModel
from sbmlsim.project import Project
from sbmlsim.simulation import Simulation
from sbmlsim.task import Task
from tests.simulator.models import sbml

OSCILLATOR = """
model oscillator
  w = 0.5
  W := 1 + 1000 * min(20 * abs(w - 0.5), 1)
  x = 1
  y = 0
  x' = y
  y' = -W * W * x
end
"""

#: the end of the simulation and the times of the data [s]
END = 200.0
TIMES = np.linspace(0.0, END, 2001)

ROOT = Path(__file__).parent


class OscillatorExperiment(SimulationExperiment):
    """The oscillator over 200 s, the data of `w = 0.5`."""

    def datasets(self) -> dict[str, DataSet]:
        data = {
            "time": TIMES,
            "time_unit": "s",
            "x": np.cos(TIMES),
            "x_unit": "dimensionless",
        }
        return {"d": DataSet.from_df(pd.DataFrame(data), ureg=self.ureg)}

    def models(self) -> dict[str, AbstractModel | Path]:
        return {"m": AbstractModel(source=sbml(OSCILLATOR))}

    def simulations(self) -> dict[str, Simulation]:
        return {"s": Simulation(end=END)}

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


def collections() -> dict[str, list[FitMappingCollection]]:
    """Get the fit mappings of the oscillator."""
    return {
        "oscillator": [
            FitMappingCollection(experiment=OscillatorExperiment, mappings=["fm"])
        ]
    }


FIT_DEFINITIONS: dict[str, FitDefinition] = {
    "OSC": FitDefinition(
        mapping_collections=collections,
        parameters=[
            FitParameter(
                pid="w",
                lower_bound=0.1,
                upper_bound=1.0,
                start_value=0.5,
                unit="dimensionless",
            )
        ],
        base_path=ROOT,
        data_path=ROOT,
        settings=FitSettings(parameter_scale=ParameterScaleType.LINEAR),
        description="the frequency of the oscillator",
    )
}

#: the project of the fit, for the run layer
PROJECT = Project(
    name="fit_deadline",
    root=ROOT,
    package=__name__,
    fits=FIT_DEFINITIONS,
)
