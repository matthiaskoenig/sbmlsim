"""The estimated error models of the log-likelihood (#921).

The SD of the data is the known part of the noise, an estimated part per group
of observables covers what the SD does not. `ErrorModel` builds the noise model
of every mapping without its own, and its noise parameters are parameters of
the fit, after the parameters of the model, searched on the log10 scale.
"""

import json
import logging
import pickle
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from sbmlsim import Q
from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit import (
    ErrorModel,
    FitData,
    FitMapping,
    FitMappingCollection,
    FitMetrics,
    FitParameter,
    FitSettings,
    NoiseDistribution,
    NoiseModel,
    ParameterSet,
    ParameterSets,
    core_problem,
    optimization,
)
from sbmlsim.fit.error_model import ErrorGroup, ObservationNoise
from sbmlsim.fit.identifiability import profile_likelihood
from sbmlsim.fit.migration import migrate_settings
from sbmlsim.fit.objects import FitDataInitialized, MappingKind, NoiseFitParameter
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import ObjectiveType, ParameterScaleType
from sbmlsim.fit.petab_v2 import from_petab, to_petab
from sbmlsim.fit.petab_v2.likelihood import (
    log_likelihood,
    noise_model_of,
    nominal_parameters,
)
from sbmlsim.fit.report import FitReport
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.fit.runner import run_optimization
from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Change, Scan, Simulation
from sbmlsim.task import Task
from tests.fit.core_studies import on_core
from tests.fit.scalar_experiment import CONC, DOSES, TIME, PKStudy
from tests.simulator.models import sbml, sbml_pk

DECAY = """
model decay
  k = 0.2
  A = 10
  A' = -k * A
  B := 2 * A
end
"""

#: the file of the model in the base path, which a PEtab export writes
MODEL_FILE = "decay.xml"
RATE = 0.2
TIMES = np.arange(0.5, 10.01, 0.5)
#: the count of the rows of the standard errors
COUNT = 4

LIKELIHOOD = FitSettings(objective=ObjectiveType.LIKELIHOOD)


def _f(times: np.ndarray, quantity: str = "A") -> np.ndarray:
    return (2.0 if quantity == "B" else 1.0) * 10.0 * np.exp(-RATE * times)


def _data(
    kind: str, error: str, truth: dict[str, float], seed: int, quantity: str = "A"
) -> pd.DataFrame:
    """Synthetic data of the decay with the noise of an error model and a known SD.

    `error` is the error of the rows: `sd`, `se` (with the count `COUNT`), `gsd`
    or `none`. The noise of a row is the one of the error model with the SD of
    the row as its known part.
    """
    rng = np.random.default_rng(seed)
    f = _f(TIMES, quantity)
    # standardized draws, so the noise of the data is the one of the error model
    # and not the one of a sample of 20 draws
    z = rng.standard_normal(TIMES.size)
    z = (z - z.mean()) / z.std()
    data: dict[str, Any] = {"time": TIMES, "time_unit": "s"}
    if kind == "log":
        sd_log = {"sd": np.sqrt(np.log1p(0.1**2)), "se": np.sqrt(np.log1p(0.1**2))}
        sd_log["gsd"] = 0.1
        sd_log["none"] = 0.0
        sigma = np.sqrt(sd_log[error] ** 2 + truth["s"] ** 2)
        y = f * np.exp(sigma * z)
        sd = 0.1 * y
        gsd = np.full(TIMES.size, np.exp(0.1))
    else:
        known = 0.0 if error == "none" else 0.2
        a = truth.get("a", 0.0)
        b = truth.get("b", 0.0)
        y = f + np.sqrt(known**2 + a**2 + (b * f) ** 2) * z
        sd = np.full(TIMES.size, 0.2)
        gsd = np.full(TIMES.size, np.nan)
    data[quantity] = y
    data[f"{quantity}_unit"] = "dimensionless"
    if error == "sd":
        data[f"{quantity}_sd"] = sd
    elif error == "se":
        data[f"{quantity}_se"] = sd / np.sqrt(COUNT)
        data["count"] = COUNT
    elif error == "gsd":
        data[f"{quantity}_gsd"] = gsd
    return pd.DataFrame(data)


def _reference(
    experiment: SimulationExperiment, dataset: str, error: str, quantity: str
) -> FitData:
    return FitData(
        experiment,
        dataset=dataset,
        xid="time",
        yid=quantity,
        yid_sd=f"{quantity}_sd" if error == "sd" else None,
        yid_se=f"{quantity}_se" if error == "se" else None,
        yid_gsd=f"{quantity}_gsd" if error == "gsd" else None,
        count="count" if error == "se" else None,
    )


class ErrorExperiment(SimulationExperiment):
    """The decay of A with one curve of synthetic data per error of its rows.

    The class attributes choose the error model the data is drawn with, the
    errors of the curves and what a mapping declares.
    """

    KIND: ClassVar[str] = "log"
    TRUTH: ClassVar[dict[str, float]] = {"s": 0.25}
    ERRORS: ClassVar[tuple[str, ...]] = ("sd", "se", "none", "gsd")
    #: the quantity of every curve, `A` or `B`
    QUANTITIES: ClassVar[dict[str, str]] = {}
    #: the arguments of the fit mapping of a curve, by its error
    MAPPING: ClassVar[dict[str, dict[str, Any]]] = {}

    def datasets(self) -> dict[str, DataSet]:
        return {
            f"d_{error}": DataSet.from_df(
                _data(
                    self.KIND,
                    error,
                    self.TRUTH,
                    seed=k,
                    quantity=self.QUANTITIES.get(error, "A"),
                ),
                ureg=self.ureg,
            )
            for k, error in enumerate(self.ERRORS)
        }

    def models(self) -> dict[str, AbstractModel | Path]:
        path = Path(self.base_path or ".") / MODEL_FILE
        return {"m": AbstractModel(source=path if path.exists() else sbml(DECAY))}

    def simulations(self) -> dict[str, Simulation]:
        return {"s": Simulation(end=10.0, steps=40)}

    def tasks(self) -> dict[str, Task]:
        return {"t": Task(model="m", simulation="s")}

    def fit_mappings(self) -> dict[str, FitMapping]:
        mappings = {}
        for error in self.ERRORS:
            quantity = self.QUANTITIES.get(error, "A")
            mappings[f"fm_{error}"] = FitMapping(
                self,
                reference=_reference(self, f"d_{error}", error, quantity),
                observable=FitData(self, task="t", xid="time", yid=quantity),
                **self.MAPPING.get(error, {}),
            )
        return mappings


def _problem(
    experiment: type[ErrorExperiment],
    settings: FitSettings,
    base_path: Path,
) -> OptimizationProblem:
    """The initialized problem of the rate of the decay of an experiment."""
    (base_path / MODEL_FILE).write_text(sbml(DECAY), encoding="utf-8")
    problem = OptimizationProblem(
        opid="error_model",
        mapping_collections=[FitMappingCollection(experiment=experiment)],
        fit_parameters=[
            FitParameter(
                pid="k", lower_bound=0.01, upper_bound=1.0, unit="dimensionless"
            )
        ],
        base_path=base_path,
        data_path=base_path,
    )
    return _initialized(problem, settings)


def _initialized(
    problem: OptimizationProblem, settings: FitSettings
) -> OptimizationProblem:
    """Initialize a problem, whose noise parameters are the ones `noise_pids` resolves."""
    resolved = problem.noise_pids(settings)
    problem.initialize(settings)
    assert resolved == [p.pid for p in problem.noise_parameters]
    return problem


# --- the error model and its settings ---


def test_an_error_model_has_the_parameters_of_its_kind() -> None:
    assert ErrorModel().kind == "log"
    assert ErrorModel(kind="additive").roles == ("a",)
    assert ErrorModel(kind="proportional").roles == ("b",)
    assert ErrorModel(kind="combined").roles == ("a", "b")
    assert ErrorModel(kind="log").roles == ("s",)
    with pytest.raises(ValueError, match="'kind' is one of"):
        ErrorModel(kind="exponential")
    # bounds and starts of the parameters of the kind
    model = ErrorModel(kind="combined", bounds={"b": (0.01, 1.0)}, start={"a": 0.5})
    assert model.bounds["b"] == (0.01, 1.0)
    with pytest.raises(ValueError, match="'s'"):
        ErrorModel(kind="combined", bounds={"s": (0.01, 1.0)})
    with pytest.raises(ValueError, match="positive"):
        ErrorModel(bounds={"s": (0.0, 1.0)})
    with pytest.raises(ValueError, match="outside"):
        ErrorModel(bounds={"s": (0.01, 1.0)}, start={"s": 2.0})
    # hashable and equal by value, as the settings it is part of
    assert hash(ErrorModel(bounds={"s": (0.1, 1.0)})) == hash(
        ErrorModel(bounds={"s": (0.1, 1.0)})
    )


def test_the_settings_store_their_error_model() -> None:
    settings = replace(LIKELIHOOD, error_model=ErrorModel(kind="combined"))
    assert FitSettings.from_dict(settings.to_dict()) == settings
    assert FitSettings.from_dict(LIKELIHOOD.to_dict()).error_model is None
    # settings stored before the error model are migrated without one
    stored = LIKELIHOOD.to_dict()
    del stored["error_model"]
    with pytest.raises(ValueError, match=r"lack \['error_model'\]"):
        FitSettings.from_dict(stored)
    assert FitSettings.from_dict(migrate_settings(stored)).error_model is None


def test_an_error_model_of_least_squares_is_refused() -> None:
    with pytest.raises(ValueError, match="least_squares"):
        FitSettings(error_model=ErrorModel())


def test_a_mapping_with_its_own_noise_has_no_error_model() -> None:
    with pytest.raises(ValueError, match="noise"):
        FitMapping(
            object(),
            reference=FitData(object(), dataset="d", xid="time", yid="A"),
            observable=FitData(object(), task="t", xid="time", yid="A"),
            noise=NoiseModel("0.1"),
            error_model=ErrorModel(),
        )


# --- the noise models and the parameters of a problem ---


def test_the_noise_parameter_of_a_quantity_is_shared_by_its_mappings(
    tmp_path: Path,
) -> None:
    settings = replace(LIKELIHOOD, error_model=ErrorModel(kind="log"))
    problem = _problem(ErrorExperiment, settings, tmp_path)
    assert problem.pids == ["k", "sigma_s__A"]
    noise = problem.parameters[1]
    assert isinstance(noise, NoiseFitParameter)
    assert (noise.lower_bound, noise.upper_bound) == (1e-3, 10.0)
    assert noise.start_value == pytest.approx(0.1)
    assert noise.scale is ParameterScaleType.LOG10
    assert problem.scales_initialized[1] is ParameterScaleType.LOG10
    # the core estimates the one noise parameter of the four mappings
    assert problem.core.parameters == problem.pids
    for k, error in enumerate(ErrorExperiment.ERRORS):
        model = noise_model_of(problem, k)
        assert model.distribution is NoiseDistribution.LOG_NORMAL
        assert model.formula == "sqrt(sd^2 + sigma_s__A^2)"
        (parameter,) = model.parameters
        assert parameter.pid == "sigma_s__A" and parameter.estimate
        sd = np.array([values[0] for values in model.placeholder_values])
        y = np.asarray(problem.y_references[k])
        expected = {
            "sd": np.sqrt(np.log1p(0.1**2)),
            "se": np.sqrt(np.log1p(0.1**2)),
            "gsd": 0.1,
            "none": 0.0,
        }[error]
        np.testing.assert_allclose(sd, np.full(y.size, expected), rtol=1e-9, atol=0)


def test_the_noise_of_a_row_without_an_error_is_the_estimated_part_alone(
    tmp_path: Path,
) -> None:
    """A row whose error is missing has the SD zero, not the largest of its curve."""

    class GapExperiment(ErrorExperiment):
        ERRORS = ("sd",)

        def datasets(self) -> dict[str, DataSet]:
            df = _data("log", "sd", self.TRUTH, seed=0)
            df.loc[3, "A_sd"] = np.nan
            return {"d_sd": DataSet.from_df(df, ureg=self.ureg)}

    settings = replace(LIKELIHOOD, error_model=ErrorModel(kind="additive"))
    problem = _problem(GapExperiment, settings, tmp_path)
    sd = [values[0] for values in noise_model_of(problem, 0).placeholder_values]
    assert sd[3] == 0.0
    assert sd[2] == pytest.approx(0.1 * problem.y_references[0][2])
    assert noise_model_of(problem, 0).formula == "sqrt(sd^2 + sigma_a__A^2)"
    # the bounds of an additive parameter follow the data of its group
    mean = np.mean(np.abs(problem.y_references[0]))
    parameter = problem.parameters[1]
    assert (parameter.lower_bound, parameter.upper_bound) == pytest.approx(
        (1e-3 * mean, 10.0 * mean)
    )
    assert parameter.start_value == pytest.approx(np.sqrt(1e-2) * mean)


@pytest.mark.parametrize(
    ("kind", "formula", "distribution"),
    [
        ("additive", "sqrt(sd^2 + sigma_a__A^2)", NoiseDistribution.NORMAL),
        ("proportional", "sqrt(sd^2 + (sigma_b__A*f)^2)", NoiseDistribution.NORMAL),
        (
            "combined",
            "sqrt(sd^2 + sigma_a__A^2 + (sigma_b__A*f)^2)",
            NoiseDistribution.NORMAL,
        ),
        ("log", "sqrt(sd^2 + sigma_s__A^2)", NoiseDistribution.LOG_NORMAL),
    ],
)
def test_the_noise_model_of_every_kind(
    tmp_path: Path, kind: str, formula: str, distribution: NoiseDistribution
) -> None:
    class OneExperiment(ErrorExperiment):
        ERRORS = ("sd",)

    settings = replace(LIKELIHOOD, error_model=ErrorModel(kind=kind))
    problem = _problem(OneExperiment, settings, tmp_path)
    model = noise_model_of(problem, 0)
    assert model.formula == formula
    assert model.distribution is distribution
    assert model.observable == ("f" if "f" in formula else None)
    roles = ErrorModel(kind=kind).roles
    assert problem.pids == ["k", *(f"sigma_{role}__A" for role in roles)]


def test_an_error_group_merges_two_quantities(tmp_path: Path) -> None:
    class TwoQuantities(ErrorExperiment):
        ERRORS = ("sd", "none")
        QUANTITIES: ClassVar[dict[str, str]] = {"none": "B"}

    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    problem = _problem(TwoQuantities, settings, tmp_path)
    assert problem.pids == ["k", "sigma_s__A", "sigma_s__B"]

    class Merged(TwoQuantities):
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
            "sd": {"error_group": "plasma"},
            "none": {"error_group": "plasma"},
        }

    problem = _problem(Merged, settings, tmp_path)
    assert problem.pids == ["k", "sigma_s__plasma"]


def test_a_mapping_with_its_own_noise_keeps_it(tmp_path: Path) -> None:
    own = NoiseModel("0.5")

    class OwnNoise(ErrorExperiment):
        ERRORS = ("sd", "none")
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {"none": {"noise": own}}

    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    problem = _problem(OwnNoise, settings, tmp_path)
    assert noise_model_of(problem, 1) == own
    assert problem.pids == ["k", "sigma_s__A"]


def test_an_estimated_parameter_of_a_noise_of_its_own_is_kept_at_its_value(
    tmp_path: Path,
) -> None:
    """The document estimates the noise parameters of the error models only.

    A noise model of a mapping keeps the flag `estimate` it was read with, so
    that the problem is written as it was read; sbmlsim-core, which estimates
    a noise parameter of `estimate: true`, is given it as fixed.
    """
    from sbmlsim.fit.objects import NoiseParameter
    from sbmlsim.fit.problem_contract import fit_problem

    own = NoiseModel(
        "sigma_own",
        parameters=(NoiseParameter("sigma_own", 0.5, True, 0.1, 2.0),),
    )

    class OwnNoise(ErrorExperiment):
        ERRORS = ("sd", "none")
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {"none": {"noise": own}}

    problem = _problem(
        OwnNoise, replace(LIKELIHOOD, error_model=ErrorModel()), tmp_path
    )
    document = fit_problem(problem)
    flags = {
        parameter["id"]: parameter["estimate"]
        for mapping in document["mappings"]
        for parameter in mapping["noise"]["parameters"]
    }
    assert flags == {"sigma_own": False, "sigma_s__A": True}
    assert problem.core.parameters == ["k", "sigma_s__A"]


def test_a_mapping_chooses_its_own_kind(tmp_path: Path) -> None:
    class OwnKind(ErrorExperiment):
        ERRORS = ("sd", "none")
        QUANTITIES: ClassVar[dict[str, str]] = {"none": "B"}
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
            "none": {"error_model": ErrorModel(kind="additive")}
        }

    # a mapping's error model applies without one of the settings, too
    for settings in [replace(LIKELIHOOD, error_model=ErrorModel()), LIKELIHOOD]:
        problem = _problem(OwnKind, settings, tmp_path)
        assert problem.pids[-1] == "sigma_a__B"
    assert problem.pids == ["k", "sigma_a__B"]


def test_two_kinds_in_one_group_are_refused(tmp_path: Path) -> None:
    class Mixed(ErrorExperiment):
        ERRORS = ("sd", "none")
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
            "none": {"error_model": ErrorModel(kind="additive")}
        }

    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    with pytest.raises(ValueError, match=r"group 'A'.*'log'.*'additive'"):
        _problem(Mixed, settings, tmp_path)


def test_log_noise_of_data_which_is_not_positive_is_refused(tmp_path: Path) -> None:
    class BelowZero(ErrorExperiment):
        ERRORS = ("sd",)

        def datasets(self) -> dict[str, DataSet]:
            df = _data("log", "sd", self.TRUTH, seed=0)
            df.loc[4, "A"] = 0.0
            return {"d_sd": DataSet.from_df(df, ureg=self.ureg)}

    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    with pytest.raises(ValueError, match=r"BelowZero\.fm_sd.*row 4.*0\.0"):
        _problem(BelowZero, settings, tmp_path)


def test_an_error_model_excludes_only_under_log_noise() -> None:
    assert not ErrorModel().excludes_nonpositive
    model = ErrorModel(on_nonpositive="exclude")
    assert model.excludes_nonpositive
    assert str(model) == "log, excludes values <= 0"
    assert ErrorModel.from_dict(model.to_dict()) == model
    assert hash(model) != hash(ErrorModel())
    with pytest.raises(ValueError, match="'on_nonpositive' is one of"):
        ErrorModel(on_nonpositive="drop")
    with pytest.raises(ValueError, match="only 'log' excludes"):
        ErrorModel(kind="proportional", on_nonpositive="exclude")


def test_log_noise_which_excludes_leaves_out_the_rows_which_are_not_positive(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The rows of training and validation data are left out, with a log line."""

    class BelowZero(ErrorExperiment):
        ERRORS = ("sd",)

        def datasets(self) -> dict[str, DataSet]:
            df = _data("log", "sd", self.TRUTH, seed=0)
            df.loc[0, "A"] = 0.0
            df.loc[4, "A"] = -1.0
            return {"d_sd": DataSet.from_df(df, ureg=self.ureg)}

    class Validated(BelowZero):
        pass

    settings = replace(LIKELIHOOD, error_model=ErrorModel(on_nonpositive="exclude"))
    with caplog.at_level(logging.INFO, logger="sbmlsim.fit.optimization"):
        problem = _collections_problem(
            [
                FitMappingCollection(experiment=BelowZero),
                FitMappingCollection(experiment=Validated, kind=MappingKind.VALIDATION),
            ],
            settings,
            tmp_path,
        )
    # the line of every mapping, the evaluated one as well
    for name in ["BelowZero", "Validated"]:
        assert f"'{name}.fm_sd': the rows [0, 4] of the values [0.0, -1.0]" in (
            caplog.text
        )
    for k in range(2):
        assert problem.y_references[k].size == TIMES.size - 2
        assert np.all(problem.y_references[k] > 0.0)
        assert problem.x_references[k][0] == TIMES[1]
        # the validation mapping shares the noise of the group
        assert "sigma_s__A" in noise_model_of(problem, k).formula
    assert problem.pids == ["k", "sigma_s__A"]
    # a fit of least squares fits every row
    problem.initialize(FitSettings())
    assert problem.y_references[0].size == TIMES.size


def test_log_noise_which_excludes_every_row_refuses_the_training_mapping(
    tmp_path: Path,
) -> None:
    """Training data of no positive value, e.g. a placebo arm, is refused by name."""

    class AllZero(ErrorExperiment):
        ERRORS = ("sd",)

        def datasets(self) -> dict[str, DataSet]:
            df = _data("log", "sd", self.TRUTH, seed=0)
            df["A"] = 0.0
            return {"d_sd": DataSet.from_df(df, ureg=self.ureg)}

    settings = replace(LIKELIHOOD, error_model=ErrorModel(on_nonpositive="exclude"))
    with pytest.raises(
        ValueError, match=r"'AllZero\.fm_sd': the error model leaves out all"
    ):
        _problem(AllZero, settings, tmp_path)


def test_evaluated_data_of_no_positive_value_keeps_its_rows(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A validation mapping of zeros keeps its rows and the noise of its errors."""

    class AllZero(ErrorExperiment):
        ERRORS = ("sd",)

        def datasets(self) -> dict[str, DataSet]:
            df = _data("log", "sd", self.TRUTH, seed=0)
            df["A"] = 0.0
            return {"d_sd": DataSet.from_df(df, ureg=self.ureg)}

    settings = replace(LIKELIHOOD, error_model=ErrorModel(on_nonpositive="exclude"))
    with caplog.at_level(logging.INFO, logger="sbmlsim.fit.optimization"):
        problem = _collections_problem(
            [
                FitMappingCollection(experiment=ErrorExperiment),
                FitMappingCollection(experiment=AllZero, kind=MappingKind.VALIDATION),
            ],
            settings,
            tmp_path,
        )
    assert (
        "'AllZero.fm_sd': the error model would leave out every row, the values "
        "which are not positive, the validation data keeps"
    ) in caplog.text
    (k,) = problem.validation_indices
    assert problem.y_references[k].size == TIMES.size


@pytest.mark.parametrize("error", ["sd", "se", "gsd"])
def test_the_errors_of_the_left_out_rows_are_not_used(
    error: str, tmp_path: Path
) -> None:
    """A left out row neither is refused for its error nor fills missing errors.

    The `0` at the start has an error which is refused with its value (a GSD of
    a value <= 0) or without its count (an SE), or which would be the largest
    error of the mapping; the other rows have no error.
    """

    class StartsAtZero(ErrorExperiment):
        ERRORS = (error,)

        def datasets(self) -> dict[str, DataSet]:
            df = _data("log", error, self.TRUTH, seed=0)
            df.loc[0, "A"] = 0.0
            column = f"A_{error}"
            df.loc[1:, column] = np.nan
            df.loc[0, column] = 1e3 if error != "gsd" else np.exp(0.1)
            if error == "se":
                df["count"] = df["count"].astype(float)
                df.loc[0, "count"] = np.nan
            return {f"d_{error}": DataSet.from_df(df, ureg=self.ureg)}

    settings = replace(LIKELIHOOD, error_model=ErrorModel(on_nonpositive="exclude"))
    problem = _problem(StartsAtZero, settings, tmp_path)
    assert problem.y_references[0].size == TIMES.size - 1
    # the mapping has no error, the noise is the estimated one alone
    assert problem.y_errors[0] is None
    assert problem.y_errors_measured[0] is None


def _with_zeros(
    error: str, rows: dict[int, float], seed: int = 0, quantity: str = "A"
) -> pd.DataFrame:
    """The synthetic data of `_data` of the log noise with values set in rows."""
    df = _data("log", error, ErrorExperiment.TRUTH, seed=seed, quantity=quantity)
    for row, value in rows.items():
        df.loc[row, quantity] = value
    return df


#: the rows which are not positive of every curve of `ZeroRows`
ZERO_ROWS: dict[str, dict[int, float]] = {
    "sd": {0: 0.0, 4: -1.0},
    "se": {0: 0.0},
    "none": {0: 0.0, 7: 0.0},
    "gsd": {0: 0.0},
}


class ZeroRows(ErrorExperiment):
    """Every curve of `ErrorExperiment` with the rows of `ZERO_ROWS` not positive."""

    QUANTITIES: ClassVar[dict[str, str]] = {"none": "B"}

    def datasets(self) -> dict[str, DataSet]:
        return {
            f"d_{error}": DataSet.from_df(
                _with_zeros(
                    error,
                    ZERO_ROWS[error],
                    seed=k,
                    quantity=self.QUANTITIES.get(error, "A"),
                ),
                ureg=self.ureg,
            )
            for k, error in enumerate(self.ERRORS)
        }


EXCLUDE = replace(LIKELIHOOD, error_model=ErrorModel(on_nonpositive="exclude"))


def test_the_settings_store_an_error_model_which_excludes() -> None:
    stored = EXCLUDE.to_dict()
    assert stored["error_model"]["on_nonpositive"] == "exclude"
    read = FitSettings.from_dict(json.loads(json.dumps(stored)))
    assert read == EXCLUDE
    assert read.error_model is not None and read.error_model.excludes_nonpositive


def test_the_petab_export_of_an_error_model_which_excludes_has_no_left_out_rows(
    tmp_path: Path,
) -> None:
    """The left out rows are no measurements, the log-likelihood is the problem's."""
    problem = _problem(ZeroRows, EXCLUDE, tmp_path)
    left_out = sum(len(rows) for rows in ZERO_ROWS.values())
    n_rows = TIMES.size * len(ZERO_ROWS) - left_out
    assert sum(y.size for y in problem.y_references) == n_rows
    yaml_file = to_petab(problem, tmp_path / "petab", settings=EXCLUDE)

    measurements = pd.read_csv(tmp_path / "petab" / "measurements.tsv", sep="\t")
    assert len(measurements) == n_rows
    assert (measurements["measurement"] > 0.0).all()

    read, read_settings = from_petab(yaml_file, opid="read")
    assert read_settings.error_model == EXCLUDE.error_model
    read.initialize(read_settings)
    assert read.pids == problem.pids
    assert [y.size for y in read.y_references] == [y.size for y in problem.y_references]
    nominal = nominal_parameters(problem)
    shifted = ParameterSet(
        sid="shifted",
        values={pid: 1.3 * value for pid, value in nominal.values.items()},
    )
    for pset in [nominal, shifted]:
        expected = log_likelihood(problem, pset)
        assert log_likelihood(yaml_file, pset) == pytest.approx(expected, rel=1e-9)
        assert log_likelihood(read, pset) == pytest.approx(expected, rel=1e-9)


def test_the_error_model_of_a_mapping_excludes_for_that_mapping_only(
    tmp_path: Path,
) -> None:
    """A mapping's `exclude` under settings which refuse leaves the other refusing."""

    class OwnExclude(ZeroRows):
        ERRORS = ("sd", "none")
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
            "sd": {"error_model": ErrorModel(on_nonpositive="exclude")}
        }

    refusing = replace(LIKELIHOOD, error_model=ErrorModel())
    with pytest.raises(ValueError, match=r"'OwnExclude\.fm_none'.*row 0.*0\.0"):
        _problem(OwnExclude, refusing, tmp_path)

    class PositiveB(OwnExclude):
        def datasets(self) -> dict[str, DataSet]:
            return {
                "d_sd": DataSet.from_df(
                    _with_zeros("sd", ZERO_ROWS["sd"]), ureg=self.ureg
                ),
                "d_none": DataSet.from_df(
                    _with_zeros("none", {}, seed=1, quantity="B"), ureg=self.ureg
                ),
            }

    problem = _problem(PositiveB, refusing, tmp_path)
    assert problem.y_references[0].size == TIMES.size - len(ZERO_ROWS["sd"])
    assert problem.y_references[1].size == TIMES.size
    assert problem.pids == ["k", "sigma_s__A", "sigma_s__B"]


def test_a_mapping_with_its_own_noise_keeps_its_rows_under_exclude(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The exclusion is one of the error model, which a noise of its own replaces."""
    own = NoiseModel("0.5")

    class OwnNoise(ZeroRows):
        ERRORS = ("sd", "none")
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {"none": {"noise": own}}

    with caplog.at_level(logging.INFO, logger="sbmlsim.fit.optimization"):
        problem = _problem(OwnNoise, EXCLUDE, tmp_path)
    assert problem.y_references[0].size == TIMES.size - len(ZERO_ROWS["sd"])
    assert problem.y_references[1].size == TIMES.size
    assert np.count_nonzero(problem.y_references[1] <= 0.0) == len(ZERO_ROWS["none"])
    assert noise_model_of(problem, 1) == own
    assert "'OwnNoise.fm_sd': the rows [0, 4]" in caplog.text
    assert "OwnNoise.fm_none" not in caplog.text


#: the points of the scan over the doses of `ZeroPoints` and the rows of the
#: data of each which are not positive: the predose `0` of both, a value of
#: the curve of 200 mg
ZERO_POINTS: dict[int, dict[int, float]] = {0: {0: 0.0}, 2: {0: 0.0, 5: -0.1}}


class ZeroPoints(PKStudy):
    """The concentration of two points of the scan over the doses with their predose 0.

    `LEFT_OUT` drops the rows which are not positive from the data, as the
    exclusion of the error model does.
    """

    LEFT_OUT: ClassVar[bool] = False

    def datasets(self) -> dict[str, DataSet]:
        datasets = {}
        for point, rows in ZERO_POINTS.items():
            factor = DOSES[point] / 100.0
            noise = np.random.default_rng(point).lognormal(0.0, 0.1, TIME[::40].size)
            df = pd.DataFrame({"time": TIME[::40], "C": factor * CONC[::40] * noise})
            for row, value in rows.items():
                df.loc[row, "C"] = value
            if self.LEFT_OUT:
                df = df.drop(index=list(rows)).reset_index(drop=True)
            datasets[f"tc{point}"] = DataSet.from_df(
                df, udict={"time": "hr", "C": "mg/l"}, ureg=self.ureg
            )
        return datasets

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            f"fm_tc{point}": FitMapping(
                self,
                reference=FitData(self, dataset=f"tc{point}", xid="time", yid="C"),
                observable=FitData(
                    self, task="task_doses", xid="time", yid="[C]", sel={"dose": point}
                ),
            )
            for point in ZERO_POINTS
        }


class LeftOutPoints(ZeroPoints):
    LEFT_OUT = True


def test_a_scan_leaves_out_the_rows_of_every_point_which_are_not_positive(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The curves of several points of one scan, each with its own rows left out.

    The problem is the one of the data without the left out rows.
    """
    volume = FitParameter(
        pid="V", lower_bound=1.0, upper_bound=100.0, start_value=30.0, unit="l"
    )

    def problem_of(
        experiment: type[SimulationExperiment], settings: FitSettings
    ) -> OptimizationProblem:
        problem = OptimizationProblem(
            "scans",
            [FitMappingCollection(experiment=experiment)],
            [volume],
            base_path=tmp_path,
            data_path=tmp_path,
        )
        return on_core(problem, settings)

    with caplog.at_level(logging.INFO, logger="sbmlsim.fit.optimization"):
        excluded = problem_of(ZeroPoints, EXCLUDE)
    assert "'ZeroPoints.fm_tc0': the rows [0] of the values [0.0]" in caplog.text
    assert "'ZeroPoints.fm_tc2': the rows [0, 5] of the values [0.0, -0.1]" in (
        caplog.text
    )
    reference = problem_of(LeftOutPoints, replace(LIKELIHOOD, error_model=ErrorModel()))
    # the curves of two points of the task of the scan
    assert [excluded.scans[k] is not None for k in range(2)] == [True, True]
    assert excluded.pids == reference.pids == ["V", "sigma_s__C"]
    times = TIME[::40]
    for k, rows in enumerate(ZERO_POINTS.values()):
        np.testing.assert_array_equal(excluded.x_left_out[k], times[list(rows)])
        np.testing.assert_array_equal(
            excluded.x_references[k], reference.x_references[k]
        )
        np.testing.assert_array_equal(
            excluded.y_references[k], reference.y_references[k]
        )
        assert excluded.y_references[k].size == times.size - len(rows)
    nominal = nominal_parameters(reference)
    for factor in [1.0, 0.7, 1.4]:
        pset = ParameterSet(
            sid="scaled",
            values={pid: factor * value for pid, value in nominal.values.items()},
        )
        assert log_likelihood(excluded, pset) == pytest.approx(
            log_likelihood(reference, pset), rel=1e-12
        )


#: the rows of the points of `PredosePoints` set to a value: a predose value
#: > 0 where the model is 0 before the dose at time 0, and a predose 0 with a
#: value below 0 after the dose
PREDOSE_POINTS: dict[int, dict[int, float]] = {0: {0: 0.02}, 2: {0: 0.0, 5: -0.1}}


class PredosePoints(ZeroPoints):
    """The curves of `ZeroPoints` with the rows of `PREDOSE_POINTS`."""

    def datasets(self) -> dict[str, DataSet]:
        datasets = {}
        for point, rows in PREDOSE_POINTS.items():
            factor = DOSES[point] / 100.0
            noise = np.random.default_rng(point).lognormal(0.0, 0.1, TIME[::40].size)
            df = pd.DataFrame({"time": TIME[::40], "C": factor * CONC[::40] * noise})
            for row, value in rows.items():
                df.loc[row, "C"] = value
            if self.LEFT_OUT:
                df = df.drop(index=list(rows)).reset_index(drop=True)
            datasets[f"tc{point}"] = DataSet.from_df(
                df, udict={"time": "hr", "C": "mg/l"}, ureg=self.ureg
            )
        return datasets


class LeftOutPredose(PredosePoints):
    LEFT_OUT = True


#: the log noise which leaves out the values <= 0 and the rows before the
#: first dose, the error model of the pharmacokinetics of pkpdsim
EXCLUDE_PREDOSE = replace(
    LIKELIHOOD,
    error_model=ErrorModel(on_nonpositive="exclude", on_predose="exclude"),
)


def test_an_error_model_excludes_predose_rows_only_under_log_noise() -> None:
    assert not ErrorModel().excludes_predose
    model = ErrorModel(on_nonpositive="exclude", on_predose="exclude")
    assert model.excludes_predose
    assert str(model) == "log, excludes values <= 0, excludes predose rows"
    assert ErrorModel.from_dict(json.loads(json.dumps(model.to_dict()))) == model
    assert hash(model) != hash(ErrorModel(on_nonpositive="exclude"))
    stored = EXCLUDE_PREDOSE.to_dict()
    assert stored["error_model"]["on_predose"] == "exclude"
    assert FitSettings.from_dict(json.loads(json.dumps(stored))) == EXCLUDE_PREDOSE
    with pytest.raises(ValueError, match="'on_predose' is one of"):
        ErrorModel(on_predose="drop")
    with pytest.raises(ValueError, match="only 'log' excludes the rows before"):
        ErrorModel(kind="additive", on_predose="exclude")


def _scan_problem(
    experiment: type[SimulationExperiment], settings: FitSettings, path: Path
) -> OptimizationProblem:
    """The problem of the volume of the curves of a scan over the doses."""
    volume = FitParameter(
        pid="V", lower_bound=1.0, upper_bound=100.0, start_value=30.0, unit="l"
    )
    problem = OptimizationProblem(
        "scans",
        [FitMappingCollection(experiment=experiment)],
        [volume],
        base_path=path,
        data_path=path,
    )
    return on_core(problem, settings)


def test_log_noise_of_a_predose_value_where_the_model_is_zero_is_not_finite(
    tmp_path: Path,
) -> None:
    """A value > 0 before the dose has no log-likelihood without the exclusion.

    The model is 0 before its dose at time 0, for every volume, so the log-normal
    noise of the value > 0 there is not finite and no start of a fit reaches a
    finite cost: the log-likelihood is refused.
    """
    settings = replace(LIKELIHOOD, error_model=ErrorModel(on_nonpositive="exclude"))
    problem = _scan_problem(PredosePoints, settings, tmp_path)
    assert problem.x_references[0][0] == 0.0
    with pytest.raises(ValueError, match="so it has no log-likelihood"):
        log_likelihood(problem, nominal_parameters(problem))


def test_log_noise_which_excludes_predose_leaves_out_the_rows_before_the_first_dose(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The rows at the start of the simulation where the model is 0 are left out.

    Every row left out is logged.

    The problem is the one of the data without the left out rows, and its
    log-likelihood is finite; the values <= 0 after the dose are left out as
    well. A fit of least squares has every row.
    """
    with caplog.at_level(logging.INFO, logger="sbmlsim.fit.optimization"):
        excluded = _scan_problem(PredosePoints, EXCLUDE_PREDOSE, tmp_path)
    assert (
        "'PredosePoints.fm_tc0': the rows [0] at the times [0.0] of the values "
        "[0.02] are left out, the error model leaves out the rows before the "
        "first dose, at the start of the simulation, where the model is 0."
    ) in caplog.text
    # the predose 0 is named once, as a value which is not positive
    assert "'PredosePoints.fm_tc2': the rows [0, 5] of the values [0.0, -0.1]" in (
        caplog.text
    )
    assert "'PredosePoints.fm_tc2': the rows [0] at the times" not in caplog.text
    reference = _scan_problem(
        LeftOutPredose, replace(LIKELIHOOD, error_model=ErrorModel()), tmp_path
    )
    times = TIME[::40]
    for k, rows in enumerate(PREDOSE_POINTS.values()):
        np.testing.assert_array_equal(excluded.x_left_out[k], times[list(rows)])
        np.testing.assert_array_equal(
            excluded.y_references[k], reference.y_references[k]
        )
    nominal = nominal_parameters(reference)
    assert np.isfinite(log_likelihood(excluded, nominal))
    assert log_likelihood(excluded, nominal) == pytest.approx(
        log_likelihood(reference, nominal), rel=1e-12
    )
    least_squares = _scan_problem(PredosePoints, FitSettings(), tmp_path)
    assert least_squares.y_references[0].size == times.size


def test_predose_probes_share_one_preparation(tmp_path: Path) -> None:
    """Only native sessions change with the row mask or the number of workers."""
    with (
        patch.object(
            optimization, "ExperimentRunner", wraps=optimization.ExperimentRunner
        ) as runner,
        patch.object(
            optimization, "simulation_plan", wraps=optimization.simulation_plan
        ) as plans,
        patch.object(optimization, "core_call", wraps=optimization.core_call) as probes,
        patch.object(
            core_problem, "model_sources", wraps=core_problem.model_sources
        ) as sources,
    ):
        problem = _scan_problem(PredosePoints, EXCLUDE_PREDOSE, tmp_path)
        assert probes.call_count == 2
        runner.assert_called_once()
        assert plans.call_count == len(problem.mapping_groups)
        one = problem._fit_handle(1)
        two = problem._fit_handle(2)
        assert one is not two
        sources.assert_called_once()
        point = problem.to_scale(problem.xmodel)
        np.testing.assert_array_equal(one.residuals(point)[0], two.residuals(point)[0])

        inputs = problem._core_inputs
        problem.initialize(EXCLUDE_PREDOSE, force=True)
        assert runner.call_count == sources.call_count == 2
        assert problem._core_inputs is not inputs


def test_predose_rebind_refills_missing_sd_from_retained_rows(tmp_path: Path) -> None:
    """The SD of a dropped row cannot supply the weight of a retained row."""
    get_data = FitData.get_data

    def measured(mapping: FitData) -> FitDataInitialized:
        data = get_data(mapping)
        assert data.y is not None
        sd = np.full(np.shape(data.y.magnitude), 0.25)
        sd[:2] = [100.0, np.nan]
        data.y_sd = sd * data.y.units
        return data

    with patch.object(FitData, "get_data", autospec=True, side_effect=measured) as read:
        problem = _scan_problem(PredosePoints, EXCLUDE_PREDOSE, tmp_path)
        assert read.call_count == len(problem.mapping_keys)
    errors = problem.y_errors[0]
    assert errors is not None
    np.testing.assert_allclose(errors, 0.25)


def test_failed_predose_rebind_keeps_previous_runtime(tmp_path: Path) -> None:
    """A failure after the probes must leave the previous fit usable."""
    problem = _scan_problem(PredosePoints, FitSettings(), tmp_path)
    runner, core, document = problem.runner_initialized, problem.core, problem.document
    handle = problem._fit_handle(1)
    point = problem.to_scale(problem.xmodel)
    residuals = core.residuals(point)[0]
    build = optimization.document_problem

    def fail_final(candidate: OptimizationProblem) -> Any:
        if candidate.x_left_out[0].size:
            raise RuntimeError("final binding failed")
        return build(candidate)

    with (
        patch.object(optimization, "document_problem", side_effect=fail_final),
        pytest.raises(RuntimeError, match="final binding failed"),
    ):
        problem.initialize(EXCLUDE_PREDOSE)
    assert problem.runner_initialized is runner
    assert problem.core is core
    assert problem.document is document
    assert problem._fit_handle(1) is handle
    np.testing.assert_array_equal(problem.core.residuals(point)[0], residuals)
    problem.initialize(EXCLUDE_PREDOSE)
    assert problem.x_left_out[0].tolist() == [0.0]


def test_a_mapping_of_no_time_has_no_predose_rows() -> None:
    """A value per simulation, a scan over another dimension or a timecourse over
    another selection than time has no rows before a dose."""
    mapping = FitMapping(
        None,
        reference=FitData(None, dataset="d", xid="time", yid="C"),
        observable=FitData(None, task="t", xid="time", yid="C"),
    )
    for timecourse, xid in [(False, None), (False, "dose"), (True, "[C]")]:
        assert not OptimizationProblem._has_predose_rows(
            EXCLUDE_PREDOSE, mapping, timecourse, xid
        )
    # least squares and an error model which keeps them
    for settings in [FitSettings(), replace(LIKELIHOOD, error_model=ErrorModel())]:
        assert not OptimizationProblem._has_predose_rows(
            settings, mapping, True, "time"
        )
    assert OptimizationProblem._has_predose_rows(EXCLUDE_PREDOSE, mapping, True, "time")
    left_out, keeps = OptimizationProblem._left_out_rows(
        EXCLUDE_PREDOSE,
        mapping,
        MappingKind.TRAINING,
        np.array([0.0, 1.0, 2.0]),
        None,
        np.zeros(3, dtype=bool),
        np.array([0.5, 1.0, 2.0]),
        "m",
    )
    assert left_out.size == 0 and not keeps


def test_log_noise_which_excludes_every_predose_row_refuses_the_training_mapping() -> (
    None
):
    mapping = FitMapping(
        None,
        reference=FitData(None, dataset="d", xid="time", yid="C"),
        observable=FitData(None, task="t", xid="time", yid="C"),
    )
    with pytest.raises(
        ValueError,
        match=r"'m': the error model leaves out all 2 values, the rows before the "
        r"first dose;",
    ):
        OptimizationProblem._left_out_rows(
            EXCLUDE_PREDOSE,
            mapping,
            MappingKind.TRAINING,
            np.array([0.0, 0.0]),
            (0.0, 1e-9),
            np.ones(2, dtype=bool),
            np.array([0.5, 1.0]),
            "m",
        )


def test_predose_rows_without_the_exclusion_of_values_which_are_not_positive(
    tmp_path: Path,
) -> None:
    """A predose 0 is left out, a value below 0 after the dose is still refused."""
    settings = replace(LIKELIHOOD, error_model=ErrorModel(on_predose="exclude"))
    with pytest.raises(ValueError, match=r"fm_tc2.*row 5.*-0\.1"):
        _scan_problem(PredosePoints, settings, tmp_path)


#: the times of the data of the profile of the last of two doses, 24 h apart,
#: in the time of the data: -24 h is the first dose at the start of the
#: simulation, 0 h the trough before the last dose
TROUGH_TIMES = np.array([-24.0, 0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
#: the file of the model of `TroughStudy` in the base path
PK_FILE = "pk.xml"


class TroughStudy(PKStudy):
    """The profile of the last of two doses, shifted to the time of the last dose."""

    #: the rows of the data, every row by default
    ROWS: ClassVar[slice] = slice(None)

    def models(self) -> dict[str, AbstractModel | Path]:
        # a file in the base path, which a PEtab export writes
        path = Path(self.base_path or ".") / PK_FILE
        return {"m": AbstractModel(source=path if path.exists() else sbml_pk())}

    def simulations(self) -> dict[str, Simulation | Scan]:
        return {
            "last": Simulation(
                end=48,
                steps=480,
                changes=[Change([0, 24], {"PODOSE": Q(100, "mg")})],
                time_shift=-24,
            )
        }

    def tasks(self) -> dict[str, Task]:
        return {"task_last": Task(model="m", simulation="last")}

    def datasets(self) -> dict[str, DataSet]:
        # a predose value > 0 at the first dose, the model is 0 there
        values = np.array([0.02, 1.5, 4.0, 5.0, 4.5, 3.0, 2.0, 1.0])
        df = pd.DataFrame({"time": TROUGH_TIMES, "C": values}).iloc[self.ROWS]
        return {
            "profile": DataSet.from_df(
                df.reset_index(drop=True),
                udict={"time": "hr", "C": "mg/l"},
                ureg=self.ureg,
            )
        }

    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm_last": FitMapping(
                self,
                reference=FitData(self, dataset="profile", xid="time", yid="C"),
                observable=FitData(self, task="task_last", xid="time", yid="[C]"),
            )
        }


class PredoseOnly(TroughStudy):
    """The predose row at the first dose alone."""

    ROWS = slice(0, 1)


def test_the_predose_rows_are_the_ones_at_the_start_of_the_simulation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The trough before the last dose at the time 0 of the data is kept.

    The profile of the last dose shifts the time of the result (`time_shift`),
    so the first dose at the start of the simulation is at -24 h of the data:
    only the row there is before the first dose, the trough at 0 h is > 0 in the
    model and kept.
    """
    with caplog.at_level(logging.INFO, logger="sbmlsim.fit.optimization"):
        problem = _scan_problem(TroughStudy, EXCLUDE_PREDOSE, tmp_path)
    assert (
        "'TroughStudy.fm_last': the rows [0] at the times [-24.0] of the values "
        "[0.02] are left out"
    ) in caplog.text
    np.testing.assert_array_equal(problem.x_left_out[0], [-24.0])
    np.testing.assert_array_equal(problem.x_references[0], TROUGH_TIMES[1:])
    assert np.isfinite(log_likelihood(problem, nominal_parameters(problem)))


class BolusStudy(TroughStudy):
    """A bolus into the central compartment at the start, its value at 0 > 0."""

    def simulations(self) -> dict[str, Simulation | Scan]:
        return {
            "last": Simulation(
                end=48, steps=480, changes=[Change(0, {"C": Q(50, "mg")})]
            )
        }

    def datasets(self) -> dict[str, DataSet]:
        df = pd.DataFrame(
            {"time": [0.0, 1.0, 2.0, 4.0, 8.0], "C": [1.5, 1.2, 1.0, 0.7, 0.3]}
        )
        return {
            "profile": DataSet.from_df(
                df, udict={"time": "hr", "C": "mg/l"}, ureg=self.ureg
            )
        }


def test_a_row_at_the_start_where_the_model_is_not_0_is_kept(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A dose in the observed compartment at the start informs the parameters.

    The model at the start is the dose over the volume, > 0 for every value of
    the parameters, so the row at the start of the simulation is no row before
    the first dose and is kept; so is a baseline of a model or of an effect.
    """
    with caplog.at_level(logging.INFO, logger="sbmlsim.fit.optimization"):
        problem = _scan_problem(BolusStudy, EXCLUDE_PREDOSE, tmp_path)
    assert "rows before the first dose" not in caplog.text
    assert problem.x_left_out[0].size == 0
    np.testing.assert_array_equal(problem.x_references[0], [0.0, 1.0, 2.0, 4.0, 8.0])
    assert np.isfinite(log_likelihood(problem, nominal_parameters(problem)))


def test_the_petab_export_of_an_error_model_which_excludes_predose_rows(
    tmp_path: Path,
) -> None:
    """The predose rows are no measurements, the extension keeps `on_predose`."""
    (tmp_path / PK_FILE).write_text(sbml_pk(), encoding="utf-8")
    problem = _scan_problem(TroughStudy, EXCLUDE_PREDOSE, tmp_path)
    yaml_file = to_petab(problem, tmp_path / "petab", settings=EXCLUDE_PREDOSE)
    measurements = pd.read_csv(tmp_path / "petab" / "measurements.tsv", sep="\t")
    assert len(measurements) == TROUGH_TIMES.size - 1
    assert (measurements["time"] > TROUGH_TIMES[0]).all()
    read, read_settings = from_petab(yaml_file, opid="read")
    assert read_settings.error_model == EXCLUDE_PREDOSE.error_model
    read.initialize(read_settings)
    assert [y.size for y in read.y_references] == [y.size for y in problem.y_references]
    nominal = nominal_parameters(problem)
    expected = log_likelihood(problem, nominal)
    # the data is far from the model at the start values (a log-likelihood of
    # about -1600), which turns the integration of the two doses into a
    # relative difference of about 3e-8
    assert log_likelihood(yaml_file, nominal) == pytest.approx(expected, rel=1e-7)
    assert log_likelihood(read, nominal) == pytest.approx(expected, rel=1e-7)


class EarlyStudy(TroughStudy):
    """A wrong time shift: the row of the first dose is before the start."""

    def simulations(self) -> dict[str, Simulation | Scan]:
        return {
            "last": Simulation(
                end=48,
                steps=480,
                changes=[Change([0, 24], {"PODOSE": Q(100, "mg")})],
                time_shift=-12,
            )
        }


def test_a_row_before_the_start_of_the_simulation_is_no_predose_row(
    tmp_path: Path,
) -> None:
    """Data before the start of the simulation is refused, also under `exclude`.

    A wrong time shift is no row before the first dose: only the rows at the
    start are, and the others are outside of the simulation.
    """
    with pytest.raises(ValueError, match="outside of its simulation"):
        _scan_problem(EarlyStudy, EXCLUDE_PREDOSE, tmp_path)


def test_an_evaluated_mapping_of_predose_rows_alone_keeps_the_noise_of_its_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A validation mapping whose every row is before the first dose keeps them.

    Its values are > 0 and the model is 0 there, so the log-normal noise of the
    group would have no finite log-likelihood: it takes the noise of its errors.
    """
    volume = FitParameter(
        pid="V", lower_bound=1.0, upper_bound=100.0, start_value=30.0, unit="l"
    )
    with caplog.at_level(logging.INFO, logger="sbmlsim.fit.optimization"):
        problem = on_core(
            OptimizationProblem(
                "predose",
                [
                    FitMappingCollection(experiment=TroughStudy),
                    FitMappingCollection(
                        experiment=PredoseOnly, kind=MappingKind.VALIDATION
                    ),
                ],
                [volume],
                base_path=tmp_path,
                data_path=tmp_path,
            ),
            EXCLUDE_PREDOSE,
        )
    assert (
        "'PredoseOnly.fm_last': the error model would leave out every row, the "
        "rows before the first dose, the validation data keeps"
    ) in caplog.text
    (k,) = problem.validation_indices
    assert problem.y_references[k].size == 1
    assert "sigma_s__" not in noise_model_of(problem, k).formula
    assert "sigma_s__C" in noise_model_of(problem, problem.training_indices[0]).formula


def test_the_error_model_reinitializes_without_its_parameters(tmp_path: Path) -> None:
    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    problem = _problem(ErrorExperiment, settings, tmp_path)
    problem.initialize(LIKELIHOOD)
    assert problem.pids == ["k"]
    assert noise_model_of(problem, 0).formula == "sd"
    problem.initialize(settings)
    assert problem.pids == ["k", "sigma_s__A"]


# --- the fit ---


@pytest.mark.parametrize(
    ("kind", "truth", "errors"),
    [
        ("log", {"s": 0.25}, ("sd", "se", "none", "gsd")),
        ("additive", {"a": 0.4}, ("sd", "se", "none")),
        ("proportional", {"b": 0.15}, ("sd", "se", "none")),
        ("combined", {"a": 0.3, "b": 0.1}, ("sd", "se", "none")),
    ],
)
def test_a_fit_recovers_the_noise_of_synthetic_data(
    tmp_path: Path, kind: str, truth: dict[str, float], errors: tuple[str, ...]
) -> None:
    """The estimated noise is within its profile CI of the noise the data has."""

    class Synthetic(ErrorExperiment):
        KIND = kind
        TRUTH = truth
        ERRORS = errors

    settings = replace(LIKELIHOOD, error_model=ErrorModel(kind=kind))
    problem = _problem(Synthetic, settings, tmp_path)
    result = run_optimization(problem, settings, size=3, seed=921, show_progress=False)
    # the result records the observables of its error group, see `FittedNoise`
    assert result.error_groups == problem.error_groups
    assert result.error_groups[0].observables == (("Synthetic", "A"),)
    read = OptimizationResult.from_json(result.to_json())
    assert read.error_groups == problem.error_groups
    best = min(result.fits, key=lambda fit: fit.cost)
    values = dict(zip(problem.pids, np.asarray(best.x, dtype=float), strict=True))
    assert values["k"] == pytest.approx(RATE, rel=0.05)
    pset = ParameterSet(sid="fit", values=values)
    assert best.cost == pytest.approx(-log_likelihood(problem, pset), rel=1e-9)
    noise = [pid for pid in problem.pids if pid != "k"]
    profiles = profile_likelihood(
        problem, settings, pset, pids=noise, show_progress=False
    ).profiles
    for pid in noise:
        role = pid.removeprefix("sigma_")[0]
        profile = profiles[pid]
        lower = -np.inf if profile.ci_lower is None else profile.ci_lower
        upper = np.inf if profile.ci_upper is None else profile.ci_upper
        assert lower < truth[role] < upper, (pid, values[pid], lower, upper)


# --- the export ---


@pytest.mark.parametrize("kind", ["log", "combined"])
def test_the_petab_export_of_an_error_model_has_the_log_likelihood_of_the_problem(
    tmp_path: Path, kind: str
) -> None:
    """The exported problem in sbmlsim-core and the problem read back agree to 1e-9."""

    class Exported(ErrorExperiment):
        KIND = kind
        TRUTH: ClassVar[dict[str, float]] = (
            {"s": 0.25} if kind == "log" else {"a": 0.3, "b": 0.1}
        )
        ERRORS = ("sd", "se", "none", "gsd") if kind == "log" else ("sd", "none")
        QUANTITIES: ClassVar[dict[str, str]] = {"none": "B"}

    settings = replace(LIKELIHOOD, error_model=ErrorModel(kind=kind))
    problem = _problem(Exported, settings, tmp_path)
    yaml_file = to_petab(problem, tmp_path / "petab", settings=settings)

    parameters = pd.read_csv(tmp_path / "petab" / "parameters.tsv", sep="\t")
    rows = parameters.set_index("parameterId").loc[problem.pids[1:]]
    assert rows["estimate"].astype(str).str.lower().isin({"true", "1"}).all()
    observables = pd.read_csv(tmp_path / "petab" / "observables.tsv", sep="\t")
    assert set(observables["noiseDistribution"]) == {
        "log-normal" if kind == "log" else "normal"
    }

    nominal = nominal_parameters(problem)
    shifted = ParameterSet(
        sid="shifted",
        values={pid: 1.3 * value for pid, value in nominal.values.items()},
    )
    read, read_settings = from_petab(yaml_file, opid="read")
    read.initialize(read_settings)
    assert read.pids == problem.pids
    # the noise parameters are read back as the ones of their error models
    assert [(p.pid, p.group, p.role) for p in read.noise_parameters] == [
        (p.pid, p.group, p.role) for p in problem.noise_parameters
    ]
    np.testing.assert_allclose(
        [(p.lower_bound, p.upper_bound, p.start_value) for p in read.noise_parameters],
        [
            (p.lower_bound, p.upper_bound, p.start_value)
            for p in problem.noise_parameters
        ],
        rtol=1e-12,
    )
    for pset in [nominal, shifted]:
        expected = log_likelihood(problem, pset)
        assert log_likelihood(yaml_file, pset) == pytest.approx(expected, rel=1e-9)
        assert log_likelihood(read, pset) == pytest.approx(expected, rel=1e-9)


def _sbmlsim_extension(yaml_file: Path) -> dict[str, Any]:
    """The extension of sbmlsim of an exported problem."""
    config = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    return config["extensions"]["sbmlsim"]


def test_the_petab_export_names_an_error_group_by_the_id_of_its_parameters(
    tmp_path: Path,
) -> None:
    """A mapping and its noise parameters name their group by one id, also read back.

    The group of a mapping without an `error_group` is its observed quantity.
    """

    class Named(ErrorExperiment):
        ERRORS = ("sd", "se", "none")
        QUANTITIES: ClassVar[dict[str, str]] = {"none": "B"}
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
            "sd": {"error_group": "[A] plasma"},
            "none": {"error_group": "1 serum (B)"},
        }

    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    problem = _problem(Named, settings, tmp_path)
    assert problem.pids == [
        "k",
        "sigma_s__A_plasma",
        "sigma_s__A",
        "sigma_s__g_1_serum_B",
    ]
    assert [spec[1] for spec in problem.error_models if spec] == [
        "A_plasma",
        "A",
        "g_1_serum_B",
    ]

    yaml_file = to_petab(problem, tmp_path / "petab", settings=settings)
    extension = _sbmlsim_extension(yaml_file)
    groups = {
        pid: info["group"]
        for pid, info in extension["parameters"].items()
        if "role" in info
    }
    assert groups == {
        "sigma_s__A_plasma": "A_plasma",
        "sigma_s__A": "A",
        "sigma_s__g_1_serum_B": "g_1_serum_B",
    }
    assert sorted(
        info["error_group"]
        for info in extension["observables"].values()
        if "error_model" in info
    ) == ["A", "A_plasma", "g_1_serum_B"]

    # the problem read back has the groups and the parameters of the export,
    # and its export the same error models, groups and parameters
    read, read_settings = from_petab(yaml_file, opid="error_model")
    read.initialize(read_settings)
    assert read.pids == problem.pids
    assert [spec[1] for spec in read.error_models if spec] == [
        "A_plasma",
        "A",
        "g_1_serum_B",
    ]
    assert {p.group for p in read.noise_parameters} == {"A_plasma", "A", "g_1_serum_B"}
    again = to_petab(read, tmp_path / "again", settings=read_settings)

    def models(extension: dict[str, Any]) -> dict[str, tuple[Any, str]]:
        return {
            key: (info["error_model"], info["error_group"])
            for key, info in extension["observables"].items()
            if "error_model" in info
        }

    assert models(_sbmlsim_extension(again)) == models(extension)
    assert _sbmlsim_extension(again)["parameters"] == extension["parameters"]
    pset = nominal_parameters(problem)
    assert log_likelihood(again, pset) == pytest.approx(
        log_likelihood(problem, pset), rel=1e-9
    )


# --- the results ---


def test_the_noise_parameters_are_counted_and_reported_apart(tmp_path: Path) -> None:
    """The AIC counts them, the reports have them in a table of their own."""

    class Reported(ErrorExperiment):
        KIND = "additive"
        TRUTH: ClassVar[dict[str, float]] = {"a": 0.4}
        ERRORS = ("sd", "none")

    settings = replace(LIKELIHOOD, error_model=ErrorModel(kind="additive"))
    problem = _problem(Reported, settings, tmp_path)
    pset = ParameterSet(
        sid="fit", values={"k": RATE, "sigma_a__A": 0.4}, units=problem.parameter_units
    )
    metrics = FitMetrics(problem, pset)
    assert metrics.n_parameters == 2
    assert metrics.summary()["k"] == 2

    # the standardized residuals of the data points, (y - f) / sigma
    points = metrics.datapoints_df()
    sd = np.array([0.2] * TIMES.size + [0.0] * TIMES.size)
    y = np.concatenate([problem.y_references[k] for k in range(2)])
    f = np.concatenate([_f(TIMES), _f(TIMES)])
    np.testing.assert_allclose(
        points["IWRES"], (y - f) / np.sqrt(sd**2 + 0.4**2), atol=1e-3
    )

    report = FitReport(
        problem=problem,
        settings=settings,
        parameter_sets=ParameterSets([pset]),
        mapping_figures=False,
    )
    results_dir = report.create(output_dir=tmp_path, name="report")
    text = (results_dir / "report.txt").read_text(encoding="utf-8")
    assert re.search(r"Noise parameters:\n\s*parameter.*\n\s*sigma_a__A", text)
    html = (results_dir / "index.html").read_text(encoding="utf-8")

    def table(start: str) -> str:
        part = html[html.index(start) :]
        return part[: part.index("</table>")]

    # the tables of the page and of the document of the report
    assert "sigma_a__A" not in table('<h3>Parameters</h3>\n  <div class="card">')
    assert re.search(
        r'<td class="mono">sigma_a__A</td><td class="mono">A</td>',
        table("<h3>Noise parameters"),
    )
    assert "sigma_a__A" not in table('<table id="tab:parameters:error_model">')
    assert "sigma_a__A" in table('<table id="tab:noise_parameters:error_model">')


def test_a_pickled_problem_has_the_parameters_of_its_definition(tmp_path: Path) -> None:
    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    problem = _problem(ErrorExperiment, settings, tmp_path)
    copied = pickle.loads(pickle.dumps(problem))
    assert copied.pids == ["k"]
    copied.initialize(settings)
    assert copied.pids == problem.pids


# --- the review: order, refusals and what the noise parameters are not ---


def _collections_problem(
    collections: list[FitMappingCollection],
    settings: FitSettings,
    base_path: Path,
    parameters: list[FitParameter] | None = None,
) -> OptimizationProblem:
    """The initialized problem of collections of the decay."""
    (base_path / MODEL_FILE).write_text(sbml(DECAY), encoding="utf-8")
    problem = OptimizationProblem(
        opid="error_model",
        mapping_collections=collections,
        fit_parameters=parameters
        or [
            FitParameter(
                pid="k", lower_bound=0.01, upper_bound=1.0, unit="dimensionless"
            )
        ],
        base_path=base_path,
        data_path=base_path,
    )
    return _initialized(problem, settings)


def test_the_noise_parameters_are_in_the_order_of_sbmlsim_core(tmp_path: Path) -> None:
    """A validation mapping of a group before the training data orders its group.

    sbmlsim-core joins a noise parameter at the first mapping of any kind
    which names it, so the vector of the engine is the one of `pids`.
    """

    class Validated(ErrorExperiment):
        KIND = "additive"
        TRUTH: ClassVar[dict[str, float]] = {"a": 0.3}
        ERRORS = ("sd",)
        QUANTITIES: ClassVar[dict[str, str]] = {"sd": "B"}

    class Trained(ErrorExperiment):
        KIND = "additive"
        TRUTH: ClassVar[dict[str, float]] = {"a": 0.3}
        ERRORS = ("none", "se")
        QUANTITIES: ClassVar[dict[str, str]] = {"se": "B"}

    problem = _collections_problem(
        [
            FitMappingCollection(experiment=Validated, kind=MappingKind.VALIDATION),
            FitMappingCollection(experiment=Trained),
        ],
        replace(LIKELIHOOD, error_model=ErrorModel(kind="additive")),
        tmp_path,
    )
    assert problem.pids == ["k", "sigma_a__B", "sigma_a__A"]
    assert list(problem.core.parameters) == problem.pids


def test_a_validation_mapping_of_data_which_is_not_positive_keeps_its_noise(
    tmp_path: Path,
) -> None:
    """Only training data under a log-normal error model must be positive."""

    class Zero(ErrorExperiment):
        ERRORS = ("sd",)

        def datasets(self) -> dict[str, DataSet]:
            df = _data("log", "sd", self.TRUTH, seed=0)
            df.loc[4, "A"] = 0.0
            return {"d_sd": DataSet.from_df(df, ureg=self.ureg)}

    class Positive(ErrorExperiment):
        ERRORS = ("none",)

    problem = _collections_problem(
        [
            FitMappingCollection(experiment=Zero, kind=MappingKind.VALIDATION),
            FitMappingCollection(experiment=Positive),
        ],
        replace(LIKELIHOOD, error_model=ErrorModel()),
        tmp_path,
    )
    assert problem.pids == ["k", "sigma_s__A"]
    assert noise_model_of(problem, 0).formula == "sd"
    assert "sigma_s__A" in noise_model_of(problem, 1).formula
    assert list(problem.core.parameters) == problem.pids


def test_a_noise_parameter_is_no_parameter_of_a_definition(tmp_path: Path) -> None:
    """The error models add their parameters, a definition does not give them."""
    noise = NoiseFitParameter("A", "s", 0.1, 0.01, 1.0, "dimensionless")
    with pytest.raises(ValueError, match=r"sigma_s__A.*error model"):
        _collections_problem(
            [FitMappingCollection(experiment=ErrorExperiment)],
            replace(LIKELIHOOD, error_model=ErrorModel()),
            tmp_path,
            parameters=[
                FitParameter(
                    pid="k", lower_bound=0.01, upper_bound=1.0, unit="dimensionless"
                ),
                noise,
            ],
        )


def test_an_error_model_of_a_mapping_of_least_squares_is_named(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class OwnKind(ErrorExperiment):
        ERRORS = ("sd",)
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
            "sd": {"error_model": ErrorModel(kind="additive")}
        }

    with caplog.at_level("WARNING", logger="sbmlsim.fit.optimization"):
        problem = _problem(OwnKind, FitSettings(), tmp_path)
    assert problem.pids == ["k"]
    assert re.search(r"OwnKind\.fm_sd.*least squares", caplog.text)


def test_an_adopted_record_has_the_parameters_of_the_model(tmp_path: Path) -> None:
    """The noise parameters belong to their fit and are no result to adopt."""
    from sbmlsim.fit.objects import FitParameter as Parameter
    from sbmlsim.fit.records import AdoptedRecord

    problem = _problem(
        ErrorExperiment, replace(LIKELIHOOD, error_model=ErrorModel()), tmp_path
    )
    stored = [p.to_dict() for p in problem.parameters]
    assert [type(Parameter.from_dict(p)) for p in stored] == [
        FitParameter,
        NoiseFitParameter,
    ]
    record = tmp_path / "fit"
    record.mkdir()
    values = {"k": 0.2, "sigma_s__A": 0.25}
    (record / "parameters.json").write_text(
        json.dumps(
            {
                "sets": [
                    {
                        "values": values,
                        "units": {"k": "dimensionless", "sigma_s__A": "dimensionless"},
                        "cost": 1.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    groups = [g.to_dict() for g in problem.error_groups]
    (record / "optimization_result.json").write_text(
        json.dumps(
            {
                "parameters": stored,
                "settings": {"parameter_scale": "LOG10"},
                "error_groups": groups,
            }
        ),
        encoding="utf-8",
    )
    profile = {"ci_lower": 0.1, "ci_upper": 0.3, "identifiability": "identifiable"}
    (record / "identifiability.json").write_text(
        json.dumps(
            {
                "profiles": dict.fromkeys(values, profile),
                "settings": {"alpha": 0.95, "degrees_of_freedom": 1},
            }
        ),
        encoding="utf-8",
    )
    loaded = AdoptedRecord.load(record)
    assert list(loaded.parameters) == ["k"]
    # the noise of the observations of its error group, for the prediction bands
    noise = ObservationNoise(kind="log", s=0.25, group="A", fit="fit")
    assert loaded.noise == (("ErrorExperiment", "A", noise),)
    # a record without its error groups is one of an older version
    (record / "optimization_result.json").write_text(
        json.dumps({"parameters": stored, "settings": {"parameter_scale": "LOG10"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"lacks 'error_groups'.*migrate"):
        AdoptedRecord.load(record)


@pytest.mark.parametrize("kind", ["additive", "log"])
def test_the_error_groups_of_a_problem_name_the_observables_of_their_mappings(
    kind: str, tmp_path: Path
) -> None:
    """A group per quantity with the experiment and the observed quantity of its mappings."""

    class Grouped(ErrorExperiment):
        KIND = kind
        TRUTH: ClassVar[dict[str, float]] = {"s": 0.25} if kind == "log" else {"a": 0.3}
        ERRORS = ("sd", "none", "gsd") if kind == "log" else ("sd", "none")
        QUANTITIES: ClassVar[dict[str, str]] = {"none": "B"}

    settings = replace(LIKELIHOOD, error_model=ErrorModel(kind=kind))
    problem = _problem(Grouped, settings, tmp_path)
    assert problem.error_groups == [
        ErrorGroup(group="A", name="A", kind=kind, observables=(("Grouped", "A"),)),
        ErrorGroup(group="B", name="B", kind=kind, observables=(("Grouped", "B"),)),
    ]
    # a problem without an error model has none
    (tmp_path / "plain").mkdir()
    plain = _problem(Grouped, FitSettings(), tmp_path / "plain")
    assert plain.error_groups == []


def test_the_priors_of_a_propagation_are_the_ones_of_the_model(tmp_path: Path) -> None:
    from sbmlsim.fit.priors import prior_distributions

    problem = _problem(
        ErrorExperiment, replace(LIKELIHOOD, error_model=ErrorModel()), tmp_path
    )
    assert list(prior_distributions(problem)) == ["k"]


def test_the_repeats_of_a_fit_are_the_values_of_the_model(tmp_path: Path) -> None:
    """A design of the repeats sets the parameters of the model, not the noise."""
    from sbmlsim.fit.result import OptimizationResult
    from sbmlsim.simulation.sampling.fit import fit_repeats

    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    problem = _problem(ErrorExperiment, settings, tmp_path)
    result = run_optimization(problem, settings, size=2, seed=921, show_progress=False)
    stored = OptimizationResult.from_json(result.to_json())
    for fit in (result, stored):
        dimension = fit_repeats(fit, size=2)
        assert list(dimension.values) == ["k"]


# --- the designs, the units of a group and the PEtab read-back ---


def test_the_designs_of_the_uncertainty_draw_the_parameters_of_the_model(
    tmp_path: Path,
) -> None:
    """The draws of a design are the marginal of the parameters of the model.

    The Fisher information and the Laplace posterior know their noise
    parameters, which no model has: the designs draw the parameters of the
    model from the block of the covariance of the whole fit.
    """
    from sbmlsim.fit.fisher import fisher_information
    from sbmlsim.fit.posterior import ParameterPosterior, posterior_laplace
    from sbmlsim.simulation.sampling.fit import fit_parameters, posterior_parameters

    settings = replace(LIKELIHOOD, error_model=ErrorModel())
    problem = _problem(ErrorExperiment, settings, tmp_path)
    pset = ParameterSet(sid="truth", values={"k": RATE, "sigma_s__A": 0.25})
    fisher = fisher_information(problem, settings, pset)
    posterior = posterior_laplace(problem, settings, pset, fisher=fisher)
    assert fisher.noise == ["sigma_s__A"]
    assert posterior.noise == ["sigma_s__A"]
    assert ParameterPosterior.from_dict(posterior.to_dict()).noise == posterior.noise

    for dimension, covariance in [
        (fit_parameters(fisher, 4000, seed=1), fisher.covariance),
        (posterior_parameters(posterior, 4000, seed=1), posterior.covariance),
    ]:
        assert list(dimension.values) == ["k"]
        values = dimension.values["k"]
        k = np.log10(np.asarray(getattr(values, "magnitude", values), dtype=float))
        assert k.std() == pytest.approx(np.sqrt(covariance[0, 0]), rel=0.05)


def test_an_additive_group_of_quantities_of_other_units_is_refused(
    tmp_path: Path,
) -> None:
    """One additive SD in two units is no SD, the mappings and units are named."""

    class Litres(ErrorExperiment):
        KIND = "additive"
        TRUTH: ClassVar[dict[str, float]] = {"a": 0.3, "b": 0.1, "s": 0.25}
        ERRORS = ("sd", "none")
        QUANTITIES: ClassVar[dict[str, str]] = {"none": "B"}
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
            "sd": {"error_group": "pooled"},
            "none": {"error_group": "pooled"},
        }

        def datasets(self) -> dict[str, DataSet]:
            sets = super().datasets()
            df = sets["d_none"].copy()
            df["B_unit"] = "l"
            return {**sets, "d_none": DataSet.from_df(df, ureg=self.ureg)}

    model = DECAY.replace("  B := 2 * A\n", "  B := 2 * A * 1 litre\n  B has litre\n")
    for kind in ["additive", "combined", "log"]:

        class Kind(Litres):
            KIND = kind

        problem = OptimizationProblem(
            opid="error_model",
            mapping_collections=[FitMappingCollection(experiment=Kind)],
            fit_parameters=[
                FitParameter(
                    pid="k", lower_bound=0.01, upper_bound=1.0, unit="dimensionless"
                )
            ],
            base_path=tmp_path,
            data_path=tmp_path,
        )
        (tmp_path / MODEL_FILE).write_text(sbml(model), encoding="utf-8")
        settings = replace(LIKELIHOOD, error_model=ErrorModel(kind=kind))
        if kind == "log":
            # the SD of the logarithm is relative, of no unit
            problem.initialize(settings)
            assert problem.pids == ["k", "sigma_s__pooled"]
            continue
        with pytest.raises(
            ValueError, match=r"'pooled'.*Kind\.fm_sd.*dimensionless.*Kind\.fm_none.*l"
        ):
            problem.initialize(settings)


def test_the_noise_parameters_are_resolved_without_the_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`noise_pids` reads the fit mappings alone: no model, no simulator.

    A mapping reads the counts of its dataset when it is created, the data of
    the experiment is read as far as the mappings read it.
    """

    class TwoGroups(ErrorExperiment):
        ERRORS = ("sd", "none", "se")
        QUANTITIES: ClassVar[dict[str, str]] = {"none": "B"}
        MAPPING: ClassVar[dict[str, dict[str, Any]]] = {
            "none": {"error_model": ErrorModel(kind="combined")},
            "se": {"noise": NoiseModel("0.5")},
        }

    (tmp_path / MODEL_FILE).write_text(sbml(DECAY), encoding="utf-8")
    problem = OptimizationProblem(
        opid="error_model",
        mapping_collections=[
            FitMappingCollection(experiment=TwoGroups, kind=MappingKind.VALIDATION),
            FitMappingCollection(experiment=TwoGroups, mappings=["fm_sd"]),
        ],
        fit_parameters=[
            FitParameter(
                pid="k", lower_bound=0.01, upper_bound=1.0, unit="dimensionless"
            )
        ],
        base_path=tmp_path,
        data_path=tmp_path,
    )

    def refused(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the noise parameters loaded a model")

    with monkeypatch.context() as patch:
        patch.setattr("sbmlsim.experiment.runner.load_model", refused)
        patch.setattr(SimulationExperiment, "initialize", refused)
        patch.setattr(OptimizationProblem, "initialize", refused)
        pids = problem.noise_pids(replace(LIKELIHOOD, error_model=ErrorModel()))
        # the group of `B` has no training data, `fm_se` has its own noise
        assert pids == ["sigma_s__A"]
        assert problem.noise_pids(FitSettings()) == []
    _initialized(problem, replace(LIKELIHOOD, error_model=ErrorModel()))
