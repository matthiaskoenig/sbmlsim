"""The problems of the corpus of the oracle fixtures of the fits and of their tests.

The studies of the urine of `tests.fit.test_data_at_change` with changes of
formulas, folds and forms, zero measurements and weights, two models, timecourse
observables and reductions, and the problems of them, which
`scripts/fit_fixtures.py` builds the cases of the record with and the tests of
the fits evaluate, see `tests/data/fit_fixtures/README.md`.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import override

import numpy as np
import pandas as pd

from sbmlsim import Q
from sbmlsim.data import DataSet
from sbmlsim.engine import Engine
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit import (
    FitData,
    FitMapping,
    FitMappingCollection,
    FitParameter,
    FitSettings,
)
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import (
    ParameterScaleType,
    WeightingCurvesType,
    WeightingPointsType,
)
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Change, Formula, Observable, Simulation, SteadyState
from sbmlsim.simulator import Simulator
from sbmlsim.task import Task
from tests.engines import require_core_fit
from tests.fit.test_data_at_change import (
    MODEL_FILE,
    TIMES,
    TRUTH,
    UrineStudy,
)
from tests.simulator.models import sbml_pk

__all__ = ["UrineStudy"]


def on_core(problem: OptimizationProblem, settings: FitSettings) -> OptimizationProblem:
    """Initialize a problem on sbmlsim-core, the engine which fits itself."""
    require_core_fit()
    problem.initialize(settings)
    problem.set_simulator(Simulator(n_workers=1, engine=Engine.CORE))
    assert problem.engine is Engine.CORE
    return problem


def planned_request(problem: OptimizationProblem) -> dict:
    """Get the request of the cost sbmlsim-core plans from the document of a problem."""
    from sbmlsim.engine import core_module
    from sbmlsim.fit.core_problem import model_sources

    fitproblem = core_module("fitproblem")
    return fitproblem.build(problem.document, model_sources(problem))["cost"]["request"]


def shifted_problem(
    tmp_path: Path,
    mapping: str = "fm_shifted",
    experiment: type[SimulationExperiment] = UrineStudy,
) -> OptimizationProblem:
    """Get the problem of one urine mapping of `UrineStudy`.

    `fm_shifted` reads the simulation whose protocol runs from the start `-24`
    with the collection reset at `0`, shifted by `24` so that the times of its
    data are the ones of the collection (`tests.fit.test_data_at_change`).
    """
    (tmp_path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    return OptimizationProblem(
        "shifted",
        [FitMappingCollection(experiment=experiment, mappings=[mapping])],
        [
            FitParameter(
                pid="ke",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.5,
                unit="1/hr",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
        engine=Engine.CORE,
    )


class FoldedChangeStudy(UrineStudy):
    """`UrineStudy` whose collection is halved at 24 h instead of emptied.

    The executor folds a formula at a change by simulating the segment before
    it, so the number it folds `0.5 * Aurine` into is the one of the point the
    request was built at, see `_gaps_of_the_values`.
    """

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "0.5 * Aurine"}),
                ],
            ),
        }

    def tasks(self) -> dict[str, Task]:
        return {
            **super().tasks(),
            "task_folded": Task(model="m", simulation="folded"),
        }

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm_folded": FitMapping(
                self,
                reference=FitData(self, dataset="urine", xid="time", yid="Aurine"),
                observable=FitData(self, task="task_folded", xid="time", yid="Aurine"),
            )
        }


class TimeFoldStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change reads the time, `0.5 * Aurine + 0.1 * time`.

    The time at a change is known where the request is built, so the form
    carries it as its constant and the formula keeps the fit in the engine
    (#650).
    """

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "0.5 * Aurine + 0.1 * time"}),
                ],
            ),
        }


class TimeOnlyFoldStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change is the time alone, `2 * time`."""

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "2 * time"}),
                ],
            ),
        }


class TimeInAFoldingPlanStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` with a change of the time in a plan which folds."""

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(12, {"Aurine": "Aurine * Aurine"}),
                    Change(24, {"Aurine": "2 * time"}),
                ],
            ),
        }


class ParameterChangeStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change reads `ke`, the parameter of the fit.

    The engine sets the parameters of a request on the model before the
    simulation and evaluates a form from its own state at the change, so the
    term of `ke` is the value the optimizer is at (#650).
    """

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "0.5 * Aurine + 10 * ke"}),
                ],
            ),
        }


class SteadyStateParameterStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose steady state sets `ka` by a formula over `ke`.

    The pre-initialization of a steady state is no change and no
    pre-initialization of the plan: the condition carries no derived value
    for it and a request carries no form, so the executor folds it into the
    number of the point the request was built at.
    """

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                presimulation=SteadyState(preinit_changes={"ka": "2 * ke"}),
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "0.5 * Aurine"}),
                ],
            ),
        }


class ParameterMixedStudy(ParameterChangeStudy):
    """`ParameterChangeStudy` with a change which is no form before the one of `ke`."""

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(12, {"Aurine": "Aurine * Aurine"}),
                    Change(24, {"Aurine": "0.5 * Aurine + 10 * ke"}),
                ],
            ),
        }


class NoFormFoldStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change is no linear form, `Aurine * Aurine`."""

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "Aurine * Aurine"}),
                ],
            ),
        }


class ConstantProductStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change is no form but reads a constant, `ka * ka`."""

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "ka * ka"}),
                ],
            ),
        }


class MixedFoldStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` with a form after a change of constants which is no form."""

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(12, {"Aurine": "ka * ka"}),
                    Change(24, {"Aurine": "0.5 * Aurine"}),
                ],
            ),
        }


class PreinitFoldStudy(NoFormFoldStudy):
    """`FoldedChangeStudy` whose pre-initialization sets the state the change reads.

    The pre-initialization sets `Aurine` to a number, which the executor
    resolves a formula *before the initialization* with, but the simulation
    moves it before the change at 24 h, so the number of the request is still
    the one of the point it was built at.
    """

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                preinit_changes={"Aurine": Q(0, "mg")},
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "Aurine * Aurine"}),
                ],
            ),
        }


class DerivedFoldStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose pre-initialization sets `ka` by a formula over `ke`.

    A derived value of the condition moves `ka` with the search, so the number
    the executor folds the change `ka * ka` into is the one of the point the
    request was built at.
    """

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                preinit_changes={"ka": "2 * ke"},
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "ka * ka"}),
                ],
            ),
        }


class ConstantFoldStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change reads a constant parameter of the model.

    `ka` is the variable of no rule and of no initial assignment and no change
    of the plan sets it, so the number the executor folds `0.1 * ka` into is
    the same at every point of the search.
    """

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "0.1 * ka"}),
                ],
            ),
        }


class RepeatedFoldStudy(NoFormFoldStudy):
    """`NoFormFoldStudy` which squares the collection at 12 h and at 24 h."""

    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(12, {"Aurine": "Aurine * Aurine"}),
                    Change(24, {"Aurine": "Aurine * Aurine"}),
                ],
            ),
        }


def dose_problem(
    tmp_path: Path, experiment: type[SimulationExperiment] = UrineStudy
) -> OptimizationProblem:
    """Get the problem whose parameter is the dose a change of its plan sets.

    The simulation `shifted` of `UrineStudy` doses by the plain numeric change
    `Change(-24, {"PODOSE": ...})`, so `Plan.with_values` writes the fitted
    dose into that change (`tests.fit.test_data_at_change`).
    """
    (tmp_path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    return OptimizationProblem(
        "dose",
        [FitMappingCollection(experiment=experiment, mappings=["fm_shifted"])],
        [
            FitParameter(
                pid="PODOSE",
                lower_bound=10.0,
                upper_bound=1000.0,
                start_value=100.0,
                unit="mg",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
        engine=Engine.CORE,
    )


#: the standard deviation of the measurements of `ZeroBaselineStudy`, in mg
ZERO_SD = 0.1


#: the units of the urine data with its errors
ZERO_UNITS = {"time": "hr", "Aurine": "mg", "Aurine_sd": "mg"}


class ZeroBaselineStudy(UrineStudy):
    """The urine of `UrineStudy` with the errors of a study on its data.

    `fm_zero` measures nothing in the urine at the first time, a zero
    baseline: `error_weighting` gives that point the weight `|y / sd| = 0.0`,
    which `_noise_of` turns into a positive infinity, the standard deviation
    of a measurement which carries no information. An error of exactly zero
    is no second source of it, since the problem reads such an error as a
    missing one and replaces it with the largest error of the mapping, so the
    other end, an infinite weight whose noise is `0.0`, is the weight of a
    mapping (`test_an_infinite_weight_is_still_a_gap`).
    """

    @override
    def datasets(self) -> dict[str, DataSet]:
        datasets = super().datasets()
        amounts = list(TRUTH["urine"])
        datasets["zero"] = DataSet.from_df(
            pd.DataFrame(
                {
                    "time": TIMES,
                    "Aurine": [0.0, *amounts[1:]],
                    "Aurine_sd": [ZERO_SD] * len(TIMES),
                }
            ),
            udict=ZERO_UNITS,
            ureg=self.ureg,
        )
        return datasets

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        mappings = super().fit_mappings()
        mappings["fm_zero"] = FitMapping(
            self,
            reference=FitData(
                self,
                dataset="zero",
                xid="time",
                yid="Aurine",
                yid_sd="Aurine_sd",
            ),
            observable=FitData(self, task="task_collected", xid="time", yid="Aurine"),
        )
        return mappings


class TwoModelStudy(UrineStudy):
    """The study of the urine with a second model of its own changes.

    The mappings of the study read both models, which no request of `fit/1`
    carries: a request has one model and a condition per simulation.
    """

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        source = Path(self.base_path or ".") / MODEL_FILE
        return {
            "m": AbstractModel(source=source),
            # another model of the same file, loaded with a change of its own
            "m2": AbstractModel(source=source, changes={"ke": 0.4}),
        }

    @override
    def tasks(self) -> dict[str, Task]:
        tasks = super().tasks()
        tasks["task_second"] = Task(model="m2", simulation="collected")
        return tasks

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        mappings = super().fit_mappings()
        mappings["fm_second"] = FitMapping(
            self,
            reference=FitData(self, dataset="urine", xid="time", yid="Aurine"),
            observable=FitData(self, task="task_second", xid="time", yid="Aurine"),
        )
        return mappings


def zero_problem(
    tmp_path: Path, mapping: str, weights: float | None = None
) -> OptimizationProblem:
    """Get the problem of one mapping of `ZeroBaselineStudy`."""
    (tmp_path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    collection = FitMappingCollection(
        experiment=ZeroBaselineStudy, mappings=[mapping], weights=weights
    )
    return OptimizationProblem(
        "zero",
        [collection],
        [
            FitParameter(
                pid="ke",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.5,
                unit="1/hr",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
        engine=Engine.CORE,
    )


def error_weighting() -> FitSettings:
    """Get the settings which weight a point by its coefficient of variation."""
    return FitSettings(
        parameter_scale=ParameterScaleType.LINEAR,
        weighting_points=WeightingPointsType.ERROR_WEIGHTING,
    )


def mapping_weighting() -> FitSettings:
    """Get the settings which weight a curve by the weight of its mapping."""
    return FitSettings(
        parameter_scale=ParameterScaleType.LINEAR,
        weighting_curves=(WeightingCurvesType.MAPPING,),
    )


def two_model_problem(tmp_path: Path) -> OptimizationProblem:
    """Get the initialized problem of the two models of `TwoModelStudy`."""
    (tmp_path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    problem = OptimizationProblem(
        "two",
        [
            FitMappingCollection(
                experiment=TwoModelStudy, mappings=["fm_urine", "fm_second"]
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
        base_path=tmp_path,
        data_path=tmp_path,
        engine=Engine.CORE,
    )
    problem.initialize(FitSettings(parameter_scale=ParameterScaleType.LINEAR))
    return problem


class PointwiseStudy(UrineStudy):
    """`UrineStudy` with observables which read each other and a declared unit.

    `urine_four` reads the observable `urine_twice` before it, which the
    model of the fit must carry as the parameter of that observable and not
    as a symbol it has not, and `urine_grams` declares a unit the derived one
    converts into, whose factor the column of the fit carries.
    """

    @override
    def observables(self) -> dict[str, Observable]:
        observables = super().observables()
        observables["urine_four"] = Formula("urine_four", "2 * urine_twice")
        observables["urine_grams"] = Formula("urine_grams", "2 * Aurine", unit="g")
        return observables

    @override
    def datasets(self) -> dict[str, DataSet]:
        datasets = super().datasets()
        datasets["four"] = DataSet.from_df(
            pd.DataFrame({"time": TIMES, "Aurine": 4.0 * np.asarray(TRUTH["urine"])}),
            udict={"time": "hr", "Aurine": "mg"},
            ureg=self.ureg,
        )
        datasets["grams"] = DataSet.from_df(
            pd.DataFrame({"time": TIMES, "Aurine": 2e-3 * np.asarray(TRUTH["urine"])}),
            udict={"time": "hr", "Aurine": "g"},
            ureg=self.ureg,
        )
        return datasets

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        mappings = super().fit_mappings()
        for key, dataset, observable in (
            ("fm_four", "four", "urine_four"),
            ("fm_grams", "grams", "urine_grams"),
        ):
            mappings[key] = FitMapping(
                self,
                reference=FitData(self, dataset=dataset, xid="time", yid="Aurine"),
                observable=FitData(
                    self, task="task_collected", xid="time", yid=observable
                ),
            )
        return mappings


class ThriceStudy(UrineStudy):
    """`UrineStudy` whose observable `urine_twice` is three times the urine.

    Two experiments of one fit may define an observable of the same id with
    different formulas, which the parameters of the model of the fit must
    keep apart.
    """

    @override
    def observables(self) -> dict[str, Observable]:
        observables = super().observables()
        observables["urine_twice"] = Formula("urine_twice", "3 * Aurine")
        return observables

    @override
    def datasets(self) -> dict[str, DataSet]:
        datasets = super().datasets()
        datasets["twice"] = DataSet.from_df(
            pd.DataFrame({"time": TIMES, "Aurine": 3.0 * np.asarray(TRUTH["urine"])}),
            udict={"time": "hr", "Aurine": "mg"},
            ureg=self.ureg,
        )
        return datasets


def observable_problem(
    tmp_path: Path,
    mappings: Sequence[str],
    experiment: type[SimulationExperiment] = UrineStudy,
    second: type[SimulationExperiment] | None = None,
) -> OptimizationProblem:
    """Get the problem of the mappings of one or of two urine experiments."""
    (tmp_path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    collections = [FitMappingCollection(experiment=experiment, mappings=list(mappings))]
    if second is not None:
        collections.append(
            FitMappingCollection(experiment=second, mappings=list(mappings))
        )
    return OptimizationProblem(
        "observables",
        collections,
        [
            FitParameter(
                pid="ke",
                lower_bound=0.01,
                upper_bound=1.0,
                start_value=0.5,
                unit="1/hr",
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
        engine=Engine.CORE,
    )


def linear_settings() -> FitSettings:
    """Get the settings of a fit on the linear scale of its parameters."""
    return FitSettings(parameter_scale=ParameterScaleType.LINEAR)


class ReductionStudy(UrineStudy):
    """`UrineStudy` with a value per simulation of every reduction.

    `urine_mean` and `urine_at` read the time of the output, `urine_max_g`
    declares a unit the derived one converts into, which python applies after
    the reduction, and `twice_max` reduces a formula, which the model of the
    fit carries as a column of its own.
    """

    @override
    def observables(self) -> dict[str, Observable]:
        observables = super().observables()
        observables["urine_min"] = Formula("urine_min", "min(Aurine)")
        observables["urine_mean"] = Formula("urine_mean", "mean(Aurine)")
        observables["urine_at"] = Formula("urine_at", "at(Aurine, 30)")
        observables["urine_max_g"] = Formula("urine_max_g", "max(Aurine)", unit="g")
        observables["twice_max"] = Formula("twice_max", "max(2 * Aurine)")
        return observables

    @override
    def datasets(self) -> dict[str, DataSet]:
        datasets = super().datasets()
        urine = float(TRUTH["urine_max"])
        datasets["reduced"] = DataSet.from_df(
            pd.DataFrame(
                {
                    # two measurements of one value, as two studies report it
                    "low": [0.1 * urine, 0.2 * urine],
                    "mean": [0.6 * urine, 0.5 * urine],
                    "at": [0.8 * urine, 0.9 * urine],
                    "grams": [1e-3 * urine, 1.1e-3 * urine],
                    "twice": [2.0 * urine, 1.9 * urine],
                }
            ),
            udict={
                "low": "mg",
                "mean": "mg",
                "at": "mg",
                "grams": "g",
                "twice": "mg",
            },
            ureg=self.ureg,
        )
        return datasets

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        mappings = super().fit_mappings()
        for key, yid, observable in (
            ("fm_min", "low", "urine_min"),
            ("fm_mean", "mean", "urine_mean"),
            ("fm_at", "at", "urine_at"),
            ("fm_grams_max", "grams", "urine_max_g"),
            ("fm_twice_max", "twice", "twice_max"),
        ):
            mappings[key] = FitMapping(
                self,
                reference=FitData(self, dataset="reduced", xid=None, yid=yid),
                observable=FitData(
                    self, task="task_collected", xid=None, yid=observable
                ),
            )
        return mappings


#: the mappings of a group which keeps its output, and the reductions of their curves
REDUCED = {
    "fm_urine_max": ["max"],
    "fm_min": ["min"],
    "fm_mean": ["mean"],
    "fm_at": ["at"],
    "fm_grams_max": ["max"],
    "fm_twice_max": ["max"],
    "fm_cmax": ["pk"],
    "fm_auc": ["pk"],
    "fm_end_cmax": ["pk"],
    "fm_coarse_max": ["max"],
    "fm_shifted_max": ["max"],
    # a timecourse of a group which keeps its output is interpolated
    "fm_urine,fm_cmax": ["at", "pk"],
    "fm_twice,fm_urine_max": ["at", "max"],
}
