"""The fit of a problem whose simulation groups are scans in the engine (#624).

A group of a scan is a condition of sbmlsim-core per point of the scan, the
plan of the point with the values of the parameters applied first, and a
mapping over a dimension of the scan is a curve per point its data is at, or
one curve over the points of the dimension for data between them. A point
whose dimension sets the target of a parameter of the fit pins it. The
studies are the ones of the scans of the fixtures of the fits
(`scripts/fit_fixtures.py`); the engine and python fit them to one optimum,
and the forward sensitivities of their conditions are the derivatives of
their residuals.
"""

import functools
from pathlib import Path
from typing import ClassVar, override

import numpy as np
import pandas as pd
import pytest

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
from sbmlsim.fit.options import RUN_IN_PYTHON, RUN_IN_THE_ENGINE
from sbmlsim.fit.runner import run_optimization
from sbmlsim.simulation import Dimension, Formula, Observable, Scan, Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.task import Task
from tests.fit.core_studies import linear_settings, on_core
from tests.fit.scalar_experiment import (
    CMAX_UNIT,
    CONC,
    DOSES,
    OBSERVABLES,
    TIME,
    TRUE_V,
    DoseStudy,
    dosed,
)
from tests.fit.test_scalar_mappings import (
    RateStudy,
)
from tests.simulator.models import sbml_pk

#: the doses of a dimension with a time, a second dose at `LATE`
LATE = 24.0


class ScanStudy(DoseStudy):
    """The scan over the doses with reductions and a dimension with a time.

    `c_at` and `c_max` are values per simulation of a formula of one
    reduction over the dimension of the doses; `second` scans a second dose
    at 24 hr, a change of every point, whose timecourse reads the state
    before and after it at the time of the change.
    """

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        second = Dimension("second", values={"PODOSE": Q([50.0, 100.0], "mg")}, at=LATE)
        return {**super().simulations(), "second": Scan(dosed(), [second])}

    @override
    def observables(self) -> dict[str, Observable]:
        return {
            **super().observables(),
            "c_at": Formula("c_at", "at([C], 6)", unit="mg/l"),
            "c_max": Formula("c_max", "max([C])", unit="mg/l"),
        }

    @override
    def datasets(self) -> dict[str, DataSet]:
        datasets = super().datasets()
        doses = np.asarray(DOSES)
        datasets["reduced"] = DataSet.from_df(
            pd.DataFrame({"dose": doses, "at": 0.004 * doses, "max": 0.006 * doses}),
            udict={"dose": "mg", "at": "mg/l", "max": "mg/l"},
            ureg=self.ureg,
        )
        datasets["tc"] = DataSet.from_df(
            pd.DataFrame({"time": TIME[::40], "C": CONC[::40]}),
            udict={"time": "hr", "C": "mg/l"},
            ureg=self.ureg,
        )
        # from the second dose on, whose first point reads the state after it
        datasets["tc_late"] = DataSet.from_df(
            pd.DataFrame({"time": TIME[240::40], "C": CONC[240::40]}),
            udict={"time": "hr", "C": "mg/l"},
            ureg=self.ureg,
        )
        return datasets

    @override
    def tasks(self) -> dict[str, Task]:
        return {**super().tasks(), "task_second": Task(model="m", simulation="second")}

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        mappings = super().fit_mappings()
        for key, yid, observable in (
            ("fm_dose_at", "at", "c_at"),
            ("fm_dose_max", "max", "c_max"),
        ):
            mappings[key] = FitMapping(
                self,
                reference=FitData(self, dataset="reduced", xid="dose", yid=yid),
                observable=FitData(
                    self, task="task_doses", xid="dose.PODOSE", yid=observable
                ),
            )
        for key, dataset in (("fm_second_tc", "tc"), ("fm_second_late", "tc_late")):
            mappings[key] = FitMapping(
                self,
                reference=FitData(self, dataset=dataset, xid="time", yid="C"),
                observable=FitData(
                    self, task="task_second", xid="time", yid="[C]", sel={"second": 1}
                ),
            )
        return mappings


class BetweenStudy(DoseStudy):
    """A dose of 75 mg, between the points of 50 and 100 mg of the scan."""

    REF_DOSES: ClassVar[list[float]] = [50.0, 75.0, 200.0]


class BetweenAtStudy(ScanStudy):
    """`at` and `max` formulas over the doses, measured between the points.

    The reduction of a formula is the one of every point, where the batch of a
    `PK` analysis carries the dose of its point.
    """

    @override
    def datasets(self) -> dict[str, DataSet]:
        datasets = super().datasets()
        doses = np.array([60.0, 100.0, 150.0, 199.0])
        datasets["reduced"] = DataSet.from_df(
            pd.DataFrame({"dose": doses, "at": 0.004 * doses, "max": 0.006 * doses}),
            udict={"dose": "mg", "at": "mg/l", "max": "mg/l"},
            ureg=self.ureg,
        )
        return datasets


class RateBetweenStudy(RateStudy):
    """The cmax at elimination rates between the points of the scan of the rate."""

    @override
    def datasets(self) -> dict[str, DataSet]:
        rates = [0.15, 0.2, 0.3]
        df = pd.DataFrame({"ke": rates, "cmax": [3.0, 2.5, 2.0]})
        units = {"ke": "1/hr", "cmax": "mg/l"}
        return {"tab_rates": DataSet.from_df(df, udict=units, ureg=self.ureg)}


class RateAtStudy(RateStudy):
    """The scan of the elimination from 12 hr on, a change of every point."""

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        rates = Dimension("rate", values={"ke": Q(self.RATES, "1/hr")}, at=12.0)
        return {"single": dosed(), "doses": Scan(dosed(), [rates])}


def preinit_scan(volume: str) -> Scan:
    """Get the scan of the elimination rate whose volume a formula sets first."""
    rates = Dimension("rate", values={"ke": Q(RateStudy.RATES, "1/hr")})
    preinit = Simulation(
        end=48, steps=480, changes=dosed().changes, preinit_changes={"V": volume}
    )
    return Scan(preinit, [rates])


class RatePreinitStudy(RateStudy):
    """The scan of the elimination with a volume which a formula of the rate sets.

    The formula is evaluated before the simulation, after the rate of the
    point, which it reads.
    """

    #: the formula of the volume
    VOLUME: ClassVar[str] = "100 * ke"

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        return {"single": dosed(), "doses": preinit_scan(self.VOLUME)}


class RateSumPreinitStudy(RatePreinitStudy):
    """A volume of the rate of the point and of the absorption, a parameter of the fit."""

    VOLUME: ClassVar[str] = "50 * ke + 5 * ka"


class RateProductPreinitStudy(RatePreinitStudy):
    """A volume of the product of the rate and the absorption.

    No linear form over the parameters of the fit, but one over the
    absorption at every point, where the rate is the number of the point.
    """

    VOLUME: ClassVar[str] = "100 * ke * ka"


@functools.cache
def _product_cmax() -> list[float]:
    """Get the cmax of `RateProductPreinitStudy` at every rate, at the absorption 1/hr.

    The integrator settings are the ones of a fit with the default settings,
    so a fit of the absorption to these values has the residuals 0 at 1/hr.
    """
    settings = FitSettings()
    simulator = Simulator(
        absolute_tolerance=settings.absolute_tolerance,
        relative_tolerance=settings.relative_tolerance,
        variable_step_size=settings.variable_step_size,
        initial_time_step=settings.initial_time_step,
    )
    res = simulator.run(
        sbml_pk(),
        preinit_scan(RateProductPreinitStudy.VOLUME),
        list(OBSERVABLES.values()),
        keep=["pk.cmax"],
    )
    return [float(value) for value in res["pk.cmax"].values]


class RateProductFitStudy(RateProductPreinitStudy):
    """The cmax of the product of the rate and the absorption at 1/hr.

    The data the model has at the absorption 1/hr, so a fit of the absorption
    ends at 1/hr with the residuals 0: the optimum of a least squares fit
    does not depend on the precision of the jacobian an optimizer reads.
    """

    @override
    def datasets(self) -> dict[str, DataSet]:
        df = pd.DataFrame({"ke": self.RATES, "cmax": _product_cmax()})
        units = {"ke": "1/hr", "cmax": CMAX_UNIT}
        return {"tab_rates": DataSet.from_df(df, udict=units, ureg=self.ureg)}


class TwiceStudy(BetweenStudy):
    """The scan over the doses with 50 mg twice."""

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        doses = Dimension("dose", values={"PODOSE": Q([50.0, 50.0, 100.0], "mg")})
        return {"single": dosed(), "doses": Scan(dosed(), [doses])}


#: the elimination rate, a parameter of the fit whose target a scan sets
KE = FitParameter(
    pid="ke", lower_bound=0.01, upper_bound=1.0, start_value=0.3, unit="1/hr"
)

#: the absorption rate, a parameter of the fit no scan sets
KA = FitParameter(
    pid="ka", lower_bound=0.1, upper_bound=10.0, start_value=1.5, unit="1/hr"
)


def scan_problem(
    path: Path,
    experiment: type[SimulationExperiment],
    mappings: list[str],
    parameter: FitParameter | list[FitParameter] | None = None,
) -> OptimizationProblem:
    """Get the problem of mappings of a study of the scans over the doses."""
    if parameter is None:
        parameter = FitParameter(
            pid="V", lower_bound=1.0, upper_bound=100.0, start_value=30.0, unit="l"
        )
    problem = OptimizationProblem(
        "scans",
        [FitMappingCollection(experiment=experiment, mappings=mappings)],
        parameter if isinstance(parameter, list) else [parameter],
        base_path=path,
        data_path=path,
        engine=Engine.CORE,
    )
    return on_core(problem, linear_settings())


#: the studies of a formula before the simulation which reads a pinned target,
#: and the constant and the factor of the absorption of the derived volume of
#: the condition of every rate of the scan, none for a formula of the rate alone
PREINIT_CASES: dict[
    str,
    tuple[type[RatePreinitStudy], list[FitParameter], list[tuple[float, float]] | None],
] = {
    # the volume of the rate alone is the number of the point
    "pin": (RatePreinitStudy, [KE], None),
    "pin_and_absorption": (RatePreinitStudy, [KE, KA], None),
    # a linear form over the absorption whose constant is the term of the rate
    "sum": (
        RateSumPreinitStudy,
        [KE, KA],
        [(50.0 * rate, 5.0) for rate in RateStudy.RATES],
    ),
    # the product is a linear form over the absorption at every point, whose
    # factor is the rate of the point
    "product": (
        RateProductPreinitStudy,
        [KE, KA],
        [(0.0, 100.0 * rate) for rate in RateStudy.RATES],
    ),
}


@pytest.mark.parametrize("case", ["sum", "product"])
def test_the_jacobian_of_a_formula_of_a_pinned_target_is_its_derivative(
    tmp_path: Path, case: str
) -> None:
    """The volume follows the absorption and not the rate, whose column is zero.

    The column of the absorption is the forward sensitivities of the engine:
    the sensitivity of the absorption itself and the one of the derived volume
    times the factor of its term, the chain rule over the terms of the derived
    value (sbmlsim-core#136), so it is the derivative of the residuals as the
    column of a condition without a derived value is. The rate moves no
    residual of a condition which pins it, so its column is exactly zero.
    """
    experiment, parameters, _ = PREINIT_CASES[case]
    problem = scan_problem(tmp_path, experiment, ["fm_rate"], parameters)
    x = problem.to_scale(problem.xmodel)

    sensitivities, _, _ = problem.jacobian(x, of="sensitivities")

    differences, _, _ = problem.jacobian(x, step=1e-4, of="central_differences")
    assert sensitivities.shape == differences.shape == (len(RateStudy.RATES), 2)
    np.testing.assert_allclose(sensitivities, differences, rtol=1e-3, atol=1e-6)
    assert np.all(sensitivities[:, 0] == 0.0)
    assert np.all(sensitivities[:, 1] != 0.0)


def test_a_fit_of_a_formula_of_a_pinned_target_finds_the_optimum_of_python(
    tmp_path: Path,
) -> None:
    """The engine and python fit the absorption of the product to one optimum."""
    results = {}
    for engine_fit in (True, False):
        (tmp_path / str(engine_fit)).mkdir()
        problem = scan_problem(
            tmp_path / str(engine_fit), RateProductFitStudy, ["fm_rate"], [KE, KA]
        )
        results[engine_fit] = run_optimization(
            problem,
            problem.settings_initialized,
            size=1,
            seed=1234,
            show_progress=False,
            engine_fit=engine_fit,
        )

    assert results[True].optimizer_of == RUN_IN_THE_ENGINE
    assert results[False].optimizer_of == RUN_IN_PYTHON
    engine, python = results[True].fits[0], results[False].fits[0]
    np.testing.assert_allclose(engine.x, python.x, rtol=1e-6)
    assert engine.cost == pytest.approx(python.cost, rel=1e-8, abs=1e-12)
    # the absorption of the data; the rate moves no residual and stays at the
    # start of the run, which is the same in both
    assert engine.x[1] == pytest.approx(1.0, rel=1e-4)


def test_a_dimension_with_a_value_twice_is_refused(tmp_path: Path) -> None:
    """50 mg twice is no order `numpy.interp` and a curve over a dimension share.

    The problem refuses a mapping over such a dimension, so data between the
    points of a scan is always a curve over its dimension and never a gap.
    """
    with pytest.raises(ValueError, match="not strictly monotonic"):
        scan_problem(tmp_path, TwiceStudy, ["fm_dose"])


def test_the_jacobian_of_a_scan_is_the_derivative_of_its_residuals(
    tmp_path: Path,
) -> None:
    """The forward sensitivities of the conditions of the points of a scan."""
    problem = scan_problem(tmp_path, ScanStudy, ["fm_dose_at", "fm_second_tc"])
    x = problem.to_scale(problem.xmodel)

    sensitivities, _, _ = problem.jacobian(x, of="sensitivities")

    differences, _, _ = problem.jacobian(x, step=1e-4, of="central_differences")
    assert sensitivities.shape == differences.shape
    np.testing.assert_allclose(sensitivities, differences, rtol=1e-3, atol=1e-6)
    assert np.linalg.norm(sensitivities) > 0.0


def test_a_fit_of_a_scan_in_the_engine_finds_the_optimum_of_python(
    tmp_path: Path,
) -> None:
    """The engine and python fit the cmax over the doses to the same optimum."""
    results = {}
    for engine_fit in (True, False):
        (tmp_path / str(engine_fit)).mkdir()
        problem = scan_problem(tmp_path / str(engine_fit), DoseStudy, ["fm_dose"])
        results[engine_fit] = run_optimization(
            problem,
            problem.settings_initialized,
            size=1,
            seed=1234,
            show_progress=False,
            engine_fit=engine_fit,
        )

    assert results[True].optimizer_of == RUN_IN_THE_ENGINE
    assert results[False].optimizer_of == RUN_IN_PYTHON
    engine, python = results[True].fits[0], results[False].fits[0]
    np.testing.assert_allclose(engine.x, python.x, rtol=1e-6)
    assert engine.cost == pytest.approx(python.cost, rel=1e-8, abs=1e-12)
    np.testing.assert_allclose(engine.x, [TRUE_V], rtol=1e-3)


#: the cases of the fields of `fit/1` a scan needs beyond a curve of a point:
#: the study, the mappings, the parameter and the points every curve over a
#: dimension reads, in the order of the curves
FIELD_CASES: dict[
    str,
    tuple[type[SimulationExperiment], list[str], FitParameter | None, list],
] = {
    # the cmax of a PK observable at a dose between two points, the batch of
    # the analysis of every point with its own dose
    "between_pk": (BetweenStudy, ["fm_dose"], None, [[0, 1, 2]]),
    # formulas of one reduction over the doses, the same at every point
    "between_reductions": (
        BetweenAtStudy,
        ["fm_dose_at", "fm_dose_max"],
        None,
        [[0, 1, 2]] * 2,
    ),
    # a dimension which sets the target of the parameter of the fit before
    # the simulation, which every point pins
    "pinned": (RateStudy, ["fm_rate"], KE, [None] * 3),
    # both: the rates of the data between the points, which pin the rate
    "pinned_between": (
        RateBetweenStudy,
        ["fm_rate"],
        KE,
        [[0, 1, 2]],
    ),
}


def test_the_jacobian_of_a_curve_over_a_dimension_is_the_derivative_of_its_residuals(
    tmp_path: Path,
) -> None:
    """The interpolation of the forward sensitivities of the points."""
    problem = scan_problem(tmp_path, BetweenAtStudy, ["fm_dose_at", "fm_dose_max"])
    x = problem.to_scale(problem.xmodel)

    sensitivities, _, _ = problem.jacobian(x, of="sensitivities")

    differences, _, _ = problem.jacobian(x, step=1e-4, of="central_differences")
    assert sensitivities.shape == differences.shape
    np.testing.assert_allclose(sensitivities, differences, rtol=1e-3, atol=1e-6)
    assert np.linalg.norm(sensitivities) > 0.0


def test_a_fit_between_the_points_in_the_engine_finds_the_optimum_of_python(
    tmp_path: Path,
) -> None:
    """The engine and python fit the cmax between the doses to the same optimum."""
    results = {}
    for engine_fit in (True, False):
        (tmp_path / str(engine_fit)).mkdir()
        problem = scan_problem(tmp_path / str(engine_fit), BetweenStudy, ["fm_dose"])
        results[engine_fit] = run_optimization(
            problem,
            problem.settings_initialized,
            size=1,
            seed=1234,
            show_progress=False,
            engine_fit=engine_fit,
        )

    assert results[True].optimizer_of == RUN_IN_THE_ENGINE
    assert results[False].optimizer_of == RUN_IN_PYTHON
    engine, python = results[True].fits[0], results[False].fits[0]
    np.testing.assert_allclose(engine.x, python.x, rtol=1e-6)
    assert engine.cost == pytest.approx(python.cost, rel=1e-8, abs=1e-12)


def test_the_column_of_a_pinned_parameter_is_zero(tmp_path: Path) -> None:
    """Every point holds the rate at its own value, so `ke` moves no residual."""
    problem = scan_problem(tmp_path, RateStudy, ["fm_rate"], KE)
    x = problem.to_scale(problem.xmodel)

    sensitivities, _, _ = problem.jacobian(x, of="sensitivities")

    assert sensitivities.shape == (len(RateStudy.RATES), 1)
    assert np.all(sensitivities == 0.0)
