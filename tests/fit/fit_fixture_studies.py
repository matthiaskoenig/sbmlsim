"""The studies of the oracle fixtures of the fits which no test defines.

`scripts/fit_fixtures.py` builds the problems of its corpus from the studies
of the tests; these are the variants it needs besides them.
"""

from pathlib import Path
from typing import Any, ClassVar, override

import numpy as np
import pandas as pd

from sbmlsim import Q
from sbmlsim.data import DataSet
from sbmlsim.fit import FitData, FitMapping
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import (
    Change,
    Custom,
    Formula,
    Observable,
    ObservableKind,
    Simulation,
    SteadyState,
)
from tests.fit.scalar_experiment import ScalarStudy
from tests.fit.test_data_at_change import MODEL_FILE, TIMES, TRUTH, UrineStudy
from tests.fit.test_fit_core import FoldedChangeStudy, ReductionStudy
from tests.fit.test_geometric_sd import GmeanStudy
from tests.fit.test_scalar_mappings import CustomStudy


class OtherKeyStudy(UrineStudy):
    """`UrineStudy` whose model of the key `m` has a change of its own.

    Two experiments read two models under one key, which the conditions of a
    request name `m` and `m-1`.
    """

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        source = Path(self.base_path or ".") / MODEL_FILE
        return {"m": AbstractModel(source=source, changes={"ke": 0.3})}


class NanStudy(UrineStudy):
    """The urine with a missing measurement and a missing error."""

    @override
    def datasets(self) -> dict[str, DataSet]:
        urine = [*TRUTH["urine"][:2], np.nan, TRUTH["urine"][3]]
        df = pd.DataFrame(
            {"time": TIMES, "Aurine": urine, "Aurine_sd": [0.5, np.nan, 0.5, 1.0]}
        )
        return {
            **super().datasets(),
            "nan": DataSet.from_df(
                df,
                udict={"time": "hr", "Aurine": "mg", "Aurine_sd": "mg"},
                ureg=self.ureg,
            ),
        }

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            **super().fit_mappings(),
            "fm_nan": FitMapping(
                self,
                reference=FitData(
                    self, dataset="nan", xid="time", yid="Aurine", yid_sd="Aurine_sd"
                ),
                observable=FitData(
                    self, task="task_collected", xid="time", yid="Aurine"
                ),
            ),
        }


class TwoReductionsStudy(ReductionStudy):
    """`ReductionStudy` with a value per simulation of a formula of two reductions."""

    @override
    def observables(self) -> dict[str, Observable]:
        observables = super().observables()
        observables["urine_range"] = Formula("urine_range", "max(Aurine) - min(Aurine)")
        return observables

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            **super().fit_mappings(),
            "fm_range": FitMapping(
                self,
                reference=FitData(self, dataset="values", xid=None, yid="urine_max"),
                observable=FitData(
                    self, task="task_collected", xid=None, yid="urine_range"
                ),
            ),
        }


class ConstantFoldStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change is no linear form of constants of the simulation.

    `10 * ka / (ka + 1)` reads the constant parameter `ka` alone, which is the
    same number at every point of the search, so the executor folds it into
    that number and the engine fits the problem.
    """

    @override
    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "10 * ka / (ka + 1)"}),
                ],
            ),
        }


class CustomValidationStudy(CustomStudy):
    """The cmax of a PK observable and a `Custom` observable of the same simulation.

    The cmax is the training data; the `Custom` observable is no curve of a
    request and is the validation data, which a fit evaluates in python.
    """

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        return {**ScalarStudy.fit_mappings(self), **super().fit_mappings()}


class ParameterExpressionStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change reads the state and the parameter of the fit.

    `Aurine * ke` is no linear form of the entities of the model and reads
    `ke`, which the fit moves.
    """

    @override
    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "Aurine * ke"}),
                ],
            ),
        }


class ParameterFoldStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose change is no linear form of the parameter of the fit.

    `10 * ke / (ke + 1)` reads `ke` alone, which the fit moves, so its value
    is no number of the start.
    """

    @override
    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "10 * ke / (ke + 1)"}),
                ],
            ),
        }


class SteadyStateProductStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` whose steady state sets `ka` to `ke * ke`, no linear form."""

    @override
    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                presimulation=SteadyState(preinit_changes={"ka": "ke * ke"}),
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"Aurine": "0.5 * Aurine"}),
                ],
            ),
        }


class RedoseStudy(FoldedChangeStudy):
    """`FoldedChangeStudy` dosed twice, at 0 h and at 24 h, by the fitted dose."""

    @override
    def simulations(self) -> dict[str, Simulation]:
        return {
            **super().simulations(),
            "folded": Simulation(
                end=48,
                changes=[
                    Change(0, {"PODOSE": Q(100, "mg")}),
                    Change(24, {"PODOSE": Q(100, "mg"), "Aurine": "0.5 * Aurine"}),
                ],
            ),
        }


class FittedDoseStudy(UrineStudy):
    """`UrineStudy` with the parameters of its PK observable which read the dose.

    The apparent clearance `cl_f` and the dose normalized `cmax_dn` divide by
    the dose, which a fit of the dose moves with the simulation.
    """

    @override
    def datasets(self) -> dict[str, DataSet]:
        return {
            **super().datasets(),
            "dosed": DataSet.from_df(
                pd.DataFrame({"cl_f": [1.5], "cmax_dn": [0.06]}),
                udict={"cl_f": "l/hr", "cmax_dn": "1/l"},
                ureg=self.ureg,
            ),
        }

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            key: FitMapping(
                self,
                reference=FitData(self, dataset="dosed", xid=None, yid=yid),
                observable=FitData(
                    self, task="task_collected", xid=None, yid=f"pk.{yid}"
                ),
            )
            for key, yid in (("fm_cl_f", "cl_f"), ("fm_cmax_dn", "cmax_dn"))
        }


def twice_concentration(time: np.ndarray, values: dict[str, Any]) -> np.ndarray:
    """Twice the concentration `[C]` at every time point, a `Custom` timecourse."""
    return 2.0 * np.asarray(values["[C]"], dtype=float)


class CustomTimecourseStudy(ScalarStudy):
    """A `Custom` timecourse against the data of a timecourse, of a group which keeps its
    output, which the fit interpolates at the times of the data."""

    @override
    def datasets(self) -> dict[str, DataSet]:
        df = pd.DataFrame(
            {"time": [1.0, 2.0, 4.0, 8.0, 24.0], "C": [8.0, 11.0, 10.0, 7.0, 1.5]}
        )
        return {
            **super().datasets(),
            "timecourse": DataSet.from_df(
                df, udict={"time": "hr", "C": "mg/l"}, ureg=self.ureg
            ),
        }

    @override
    def observables(self) -> dict[str, Observable]:
        twice = Custom(
            "twice",
            twice_concentration,
            "mg/l",
            symbols=["[C]"],
            kind=ObservableKind.TIMECOURSE,
        )
        return {**super().observables(), "twice": twice}

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm_twice": FitMapping(
                self,
                reference=FitData(self, dataset="timecourse", xid="time", yid="C"),
                observable=FitData(self, task="task_single", xid="time", yid="twice"),
            )
        }


class GmeanCountStudy(GmeanStudy):
    """`GmeanStudy` of groups of subjects: geometric means of a count each, and a GSD at every point.

    The likelihood of the data is a log-normal noise of a fixed scale `log(gsd)` per
    measurement, the default noise of geometric standard deviations, and a predictive check
    compares a point with the geometric means of virtual groups of its count.
    """

    gsd: ClassVar[list[float]] = [1.2, 1.5, 1.4, 2.0, 1.3, 1.1]
    counts: ClassVar[list[int]] = [6, 12, 1, 20, 8, 3]
    scale: ClassVar[float] = 1.05

    @override
    def datasets(self) -> dict[str, DataSet]:
        datasets = super().datasets()
        df = pd.DataFrame(datasets["tc"])
        # the subjects of a point, a column `count` is a number of no unit
        df["count"] = self.counts[: len(df)]
        return {
            "tc": DataSet.from_df(
                df.drop(columns=[c for c in df.columns if c.endswith("_unit")]),
                udict={"time": "hr", "C": "g/l"},
                ureg=self.ureg,
            )
        }

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm_gmean": FitMapping(
                self,
                reference=FitData(
                    self,
                    dataset="tc",
                    xid="time",
                    yid="C",
                    yid_gsd="C_gsd",
                    count="count",
                ),
                observable=FitData(self, task="task_single", xid="time", yid="[C]"),
            )
        }
