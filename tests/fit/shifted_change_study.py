"""Studies of groups which keep the output of their simulation, oracles of the fits.

The urine of `tests.fit.test_data_at_change`:

- collected from `-24 h` on a grid of output times which has no row at the reset
  of the urine at `1/3 h`, a time which does not come back from the time of the
  plan shifted by 24 h, the oracle of the rows a value per simulation skips at a
  time shift (`gap_kept_shifted_change`);
- an observable model of two rows of placeholders in a group which keeps its
  output for the maximum of the urine (`gap_kept_placeholder_rows`).
"""

from pathlib import Path
from typing import override

from sbmlsim import Q
from sbmlsim.fit import FitData, FitMapping
from sbmlsim.fit.objects import FitMappingCollection, FitParameter, ObservableModel
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import FitSettings, ParameterScaleType
from sbmlsim.simulation import Change, Simulation
from sbmlsim.simulation.observables import Formula, Observable
from sbmlsim.task import Task
from tests.fit.test_data_at_change import MODEL_FILE, UrineStudy, sbml_pk

#: the time of the reset of the urine, which no output time of the grid has
RESET_TIME = 1.0 / 3.0


class ShiftedChangeStudy(UrineStudy):
    """The urine from a negative start on a grid without the time of its reset."""

    @override
    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "shifted_coarse": Simulation(
                start=-24,
                end=24,
                steps=6,
                changes=[
                    Change(-24, {"PODOSE": Q(100, "mg")}),
                    Change(RESET_TIME, {"Aurine": Q(0, "mg")}),
                ],
                time_shift=24,
            ),
        }

    @override
    def observables(self) -> dict[str, Observable]:
        return {
            **super().observables(),
            "urine_mean": Formula("urine_mean", "mean(Aurine)"),
        }

    @override
    def tasks(self) -> dict[str, Task]:
        return {
            **super().tasks(),
            "task_shifted_coarse": Task(model="m", simulation="shifted_coarse"),
        }

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        def scalar(observable: str) -> FitMapping:
            return FitMapping(
                self,
                reference=FitData(self, dataset="values", xid=None, yid="urine_max"),
                observable=FitData(
                    self, task="task_shifted_coarse", xid=None, yid=observable
                ),
            )

        return {
            **super().fit_mappings(),
            "fm_shifted_coarse": FitMapping(
                self,
                reference=FitData(self, dataset="urine", xid="time", yid="Aurine"),
                observable=FitData(
                    self, task="task_shifted_coarse", xid="time", yid="Aurine"
                ),
            ),
            "fm_shifted_coarse_max": scalar("urine_max"),
            "fm_shifted_coarse_mean": scalar("urine_mean"),
        }


def shifted_change_problem(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """Get the problem of the shifted grid, its timecourse and values per simulation."""
    (path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    problem = OptimizationProblem(
        "urine_shifted",
        [
            FitMappingCollection(
                experiment=ShiftedChangeStudy,
                mappings=[
                    "fm_shifted_coarse",
                    "fm_shifted_coarse_max",
                    "fm_shifted_coarse_mean",
                ],
            )
        ],
        [
            FitParameter(
                pid="ke",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.5,
                unit="1/hr",
            )
        ],
        base_path=path,
        data_path=path,
    )
    settings = FitSettings(parameter_scale=ParameterScaleType.LINEAR)
    problem.initialize(settings)
    return problem, problem.settings_initialized


class PlaceholderStudy(UrineStudy):
    """The urine of an observable model of two rows of placeholders, kept for its maximum."""

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            **super().fit_mappings(),
            "fm_model_rows": FitMapping(
                self,
                reference=FitData(self, dataset="urine", xid="time", yid="Aurine"),
                observable=FitData(
                    self, task="task_collected", xid="time", yid="urine_model"
                ),
                observable_model=ObservableModel(
                    "scale * Aurine",
                    placeholders=("scale",),
                    placeholder_values=((1.0,), (1.0,), (2.0,), (2.0,)),
                    unit="mg",
                ),
            ),
        }


def placeholder_problem(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """Get the problem of the observable model of two rows in a group which keeps its output."""
    (path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    problem = OptimizationProblem(
        "urine_rows",
        [
            FitMappingCollection(
                experiment=PlaceholderStudy, mappings=["fm_model_rows", "fm_urine_max"]
            )
        ],
        [
            FitParameter(
                pid="ke",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.5,
                unit="1/hr",
            )
        ],
        base_path=path,
        data_path=path,
    )
    settings = FitSettings(parameter_scale=ParameterScaleType.LINEAR)
    problem.initialize(settings)
    return problem, problem.settings_initialized
