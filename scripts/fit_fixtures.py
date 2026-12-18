"""Write the oracle fixtures of the fits.

    uv run python scripts/fit_fixtures.py --out /tmp/fit_fixtures
    uv run python scripts/fit_fixtures.py --check

Every evaluation, optimization and analysis of a fit of sbmlsim moves from
python into sbmlsim-core, built from one declarative document per problem,
`fitproblem/1` (`sbmlsim.fit.problem_contract`). The committed fixtures
(`tests/data/fit_fixtures` and their copy in `testdata/fit` of sbmlsim-core)
are the frozen record of what sbmlsim 0.57 computes for a corpus of problems,
the oracle the crates are tested against: they are never written again. The
script writes the fixtures of the current code into `--out`, and `--check`
writes them into a temporary directory and compares them with the committed
record by meaning (`compare`), which `tests/fit/test_fit_fixtures.py` does
per case. The python of 0.57 which wrote the record no longer exists, every
evaluation of a fit runs in sbmlsim-core: the record of the current code is
the document sbmlsim writes and what sbmlsim-core answers for it, and the
fields of the record which were the decisions of the python of 0.57 (the gaps
of the fit of the engine, of its jacobian, of a fit and of its profiles) are
not written again; a jacobian is computed the way the record states it was
(`record(recorded=)`).

The layout of a file, the fields of `fitproblem/1` and the rules of the
comparison are the text of `tests/data/fit_fixtures/README.md`. A case is one
problem, `<case>.json`, of the sections

- `problem`: the document `fitproblem/1`, and, of sbmlsim-core, the request
  `fit/1` it plans from the document and its residual layout, the plans of
  the groups and the models of the fit, the residuals and the jacobian at two
  points and the complete evaluation of every mapping at the first one; or
  the gaps of a problem sbmlsim-core refuses;
- `fits` (a few cases): seeded optimizations in python, their starts, their
  arguments and their optima;
- `analyses` (a few cases): the Fisher information, the Laplace posterior,
  the tables of the metrics and the profile of one parameter at a recorded
  parameter set.

The models are the SBML the engine loads (`SBMLModel.engine_sbml`), written
into `models/` and named by the stem of their source and the first 12 hex
digits of their sha256, which a case names with the sha256.

The `fits` and the `analyses` take seconds to minutes, the `problem` of every
case seconds: `write(sections=...)` writes some of them.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import logging
import math
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from sbmlsim.fit import FitMappingCollection, FitParameter, FitSettings
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import (
    CountWeightingType,
    LossFunctionType,
    OptimizationAlgorithmType,
    ParameterScaleType,
    ResidualType,
    WeightingPointsType,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
#: the committed record, the frozen fixtures
FIXTURES = ROOT / "tests" / "data" / "fit_fixtures"
#: the format of a file of the fixtures
FORMAT: Final = "fit-fixtures/1"
#: the sections of a case, in the order of a file
SECTIONS: Final = ("problem", "fits", "analyses")
#: the seed of every seeded fit
SEED: Final = 1234
#: what stands for the directory a case is built in, in a message
WORKDIR: Final = "{workdir}"
#: the weight of a mapping whose count differs per row in the record: the
#: fits of sbmlsim 0.57 weighted it with its smallest count, before the field
#: `count_weighting` of `FitSettings` (#786), which the settings of the record
#: name since they were migrated (`sbmlsim.fit.migration.migrate_settings`);
#: every case runs under it
RECORDED_COUNT_WEIGHTING: Final = CountWeightingType.SMALLEST

# --- the rules of the comparison ----------------------------------------------

#: the units in the last place a point of a case (the `log10` of numpy of a
#: value of the model), the start of a fit and its arguments may differ by
#: with glibc: numpy dispatches its transcendental functions by the CPU
ULPS: Final = 8
#: the units in the last place of a residual, a cost or a jacobian of
#: sensitivities with glibc: the values of the engine are its bits, and
#: numpy computes the residuals from them with the operations of the problem
RESIDUAL_ULPS: Final = 4
#: the relative difference of an integrated value with another C library than
#: glibc, `tests/native.py`
NATIVE_RTOL: Final = 1e-7
#: the relative difference, to the largest magnitude of its field, of a
#: jacobian of central differences: a residual which differs in its last
#: bits differs over the step of the differences
DIFFERENCES_RTOL: Final = 1e-6
#: the same with another C library, whose residuals are within `NATIVE_RTOL`
DIFFERENCES_OTHER_LIBC_RTOL: Final = 1e-3
#: the relative difference of the optimum of a seeded fit: BLAS of another
#: machine takes other steps to the same optimum, within the tolerances of
#: the optimizer
FIT_X_RTOL: Final = 1e-3
FIT_COST_RTOL: Final = 1e-6
#: the relative difference, to the largest magnitude of its field, of a
#: jacobian of the forward sensitivities: the record integrated them in the
#: steps of the states alone, which left their error uncontrolled, and
#: sbmlsim-core takes them into the error test of a step since 0.83.1. The
#: jacobians of `hctz_iv` and `hctz_pk` of the record are up to `6.7e-4` of
#: their field away from the converged ones (relative tolerance `1e-13`), the
#: ones of sbmlsim-core `1.3e-5`; a jacobian of the PK parameters of
#: `kept_reductions`, which does not converge better than `2.4e-4` up to
#: the relative tolerance `1e-10`, is `1.1e-3` away from the record
SENSITIVITIES_RTOL: Final = 2e-3
#: the relative difference, to the largest magnitude of its field, of the
#: Fisher information and the posterior, which are of the forward
#: sensitivities (`SENSITIVITIES_RTOL`): the Fisher information of `hctz_pk`
#: of the record is `7e-5` of itself away from the converged one, which
#: sbmlsim-core gives (623.785 against the recorded 623.829), its inverse
#: and the covariance of the posterior `3.6e-4` of their field
SENSITIVITY_ANALYSES_RTOL: Final = 1e-3
#: the analyses of the forward sensitivities, see `SENSITIVITY_ANALYSES_RTOL`
SENSITIVITY_ANALYSES: Final = frozenset({"fisher", "posterior"})
#: the states above which sbmlsim-core takes its sparse linear solver
#: (`SPARSE_THRESHOLD` of `sbmlsim-engine`, the linear solver `auto`)
SPARSE_THRESHOLD: Final = 6
#: the share of the relative tolerance of the integration, of the largest
#: magnitude of its field, within which a residual, a cost, the evaluation
#: and a metric of a record whose model takes the sparse solver agree: the
#: record was computed with KLU, the sparse solver of sbmlsim-core until its
#: own (0.87.0), which takes other steps (`Case::rule` of the tests of the
#: crate `sbmlsim-fitproblem`)
SOLVER_SHARE: Final = 10.0


# --- encoding -----------------------------------------------------------------


def jsonable(value: Any) -> Any:
    """Get a value as JSON types: a NaN `null`, an infinity `"inf"`/`"-inf"`."""
    from sbmlsim.simulator.plans import jsonable as plan_jsonable

    if isinstance(value, np.ndarray):
        return plan_jsonable(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, str):
        value = value.item()
    return plan_jsonable(value)


def dumps(data: Any) -> str:
    """Get the text of a JSON file of the fixtures."""
    return json.dumps(data, indent=1, allow_nan=False, ensure_ascii=False) + "\n"


def number(value: Any) -> float | None:
    """Get the double of a number of the fixtures, `None` for no number."""
    if isinstance(value, int):
        return None
    if isinstance(value, float):
        return value
    if value in ("inf", "-inf"):
        return float(value)
    return None


def _without_workdir(value: Any, workdir: str) -> Any:
    """Get a value whose texts name `WORKDIR` instead of the directory of a case."""
    if isinstance(value, str):
        return value.replace(workdir, WORKDIR)
    if isinstance(value, Mapping):
        return {k: _without_workdir(v, workdir) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_workdir(v, workdir) for v in value]
    return value


@contextlib.contextmanager
def _quiet() -> Generator[None]:
    """Silence the logs, the warnings and the console of the cases, no part of them."""
    previous = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(previous)


# --- the problems -------------------------------------------------------------


@dataclass(frozen=True)
class Fit:
    """A seeded optimization of a case.

    Attributes:
        name: the name of the run in the record.
        algorithm: `LEAST_SQUARE` or `DIFFERENTIAL_EVOLUTION`.
        size: the runs of the fit.
        arguments: the arguments of the optimizer.
        loss_function: the loss function of the settings of the fit, the one
            of the case without.
    """

    name: str
    algorithm: str
    size: int
    arguments: Mapping[str, Any] = field(default_factory=dict)
    loss_function: str | None = None


@dataclass(frozen=True)
class Case:
    """A problem of the corpus.

    Attributes:
        name: the name of the case, the stem of its file.
        description: what the case covers, one sentence.
        build: builds the problem in a directory and gives its settings.
        fits: the seeded optimizations of the case.
        analyses: the parameter set the analyses are computed at, by pid;
            no analyses without.
        profile: the parameter whose profile is computed.
        fit_x: whether the optima of the fits are compared besides their
            cost: not for fits which end on a ridge of the cost, whose point
            on the ridge depends on the steps of the optimizer.
    """

    name: str
    description: str
    build: Callable[[Path], tuple[OptimizationProblem, FitSettings]]
    fits: tuple[Fit, ...] = ()
    analyses: Mapping[str, float] | None = None
    profile: str | None = None
    fit_x: bool = True


def _hctz(subset: str) -> Callable[[Path], Any]:
    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from examples.hctz_fitting.fitting.fitting import FIT_DEFINITIONS, FIT_SETTINGS

        return FIT_DEFINITIONS[subset].problem(
            opid=f"hctz_{subset.lower()}"
        ), FIT_SETTINGS

    return build


def _versioned(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """The HCTZ fit of the PK data with the dissolution rate in two versions.

    `Ka_dis_hctz_po` writes `Ka_dis_hctz` in the simulations of the oral data
    and `Ka_dis_hctz_iv` in the ones of the intravenous data, a parameter for
    a part of the data each (`FitParameter.mappings`).
    """
    from examples.hctz_fitting.fitting.fitting import FIT_DEFINITIONS, FIT_SETTINGS
    from examples.hctz_fitting.fitting.parameters import PARAMETERS_BY_ROUTE

    parameters = [
        *PARAMETERS_BY_ROUTE,
        FitParameter(
            pid="Ka_dis_hctz_iv",
            start_value=0.35,
            lower_bound=0.01,
            upper_bound=10.0,
            unit="1/hr",
            target="Ka_dis_hctz",
            mappings=is_intravenous,
        ),
    ]
    definition = replace(FIT_DEFINITIONS["PK"], parameters=parameters)
    return definition.problem(opid="gap_parameter_versions"), FIT_SETTINGS


def is_intravenous(key: str, fit_mapping: Any) -> bool:
    """Select the intravenous data, the version `Ka_dis_hctz_iv`."""
    from examples.hctz_fitting.experiments.metadata import Route

    return fit_mapping.metadata.route == Route.IV


def _urine_at_change(mappings: list[str]) -> Callable[[Path], Any]:
    """The urine of `tests.fit.test_data_at_change` with the mappings of a case."""

    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from tests.fit.test_data_at_change import _problem

        problem = _problem(mappings, path)
        return problem, problem.settings_initialized

    return build


def _urine_noise(mappings: list[str]) -> Callable[[Path], Any]:
    """The urine of `tests.fit.test_data_at_change` fitted with its likelihood."""

    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from sbmlsim.fit.options import ObjectiveType
        from tests.fit.test_data_at_change import _problem

        problem = _problem(mappings, path)
        settings = replace(
            problem.settings_initialized, objective=ObjectiveType.LIKELIHOOD
        )
        problem.initialize(settings)
        return problem, settings

    return build


def _shifted_change(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """The urine on a grid from a negative start with a change at 1/3 h between them."""
    from tests.fit.shifted_change_study import shifted_change_problem

    return shifted_change_problem(path)


def _placeholder_rows(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """The urine of an observable model of two rows in a group which keeps its output."""
    from tests.fit.shifted_change_study import placeholder_problem

    return placeholder_problem(path)


def _toy(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.project_toy.fitting import FIT_DEFINITIONS

    return FIT_DEFINITIONS["DECAY"].problem(opid="toy_decay"), FitSettings()


def _own_linear(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """The decay of the toy project with a rate on the linear scale of its own."""
    from sbmlsim.fit.cli import FitDefinition
    from tests.project_toy import TOY_PATH
    from tests.project_toy.fitting import collections_decay

    definition = FitDefinition(
        mapping_collections=collections_decay,
        parameters=[
            FitParameter(
                pid="k",
                start_value=0.5,
                lower_bound=0.01,
                upper_bound=1.0,
                unit="1/min",
                scale=ParameterScaleType.LINEAR,
            ),
            FitParameter(pid="Vc", start_value=1.0, lower_bound=0.5, upper_bound=2.0),
        ],
        base_path=TOY_PATH,
        data_path=TOY_PATH,
        description="the rate of the decay on the linear scale of its own",
    )
    return definition.problem(opid="own_linear_scale"), _linear()


def _derived(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """The decay of the toy project at a rate a host derives from a parameter.

    The rate is `theta ** 2` times the rate of the model, a function of python
    of the external parameter `theta`, which no entity of the model is.
    """
    from sbmlsim.fit.cli import FitDefinition
    from sbmlsim.fit.objects import EXTERNAL_PREFIX
    from tests.fit.hooks import Squared
    from tests.project_toy import TOY_PATH
    from tests.project_toy.fitting import collections_decay

    definition = FitDefinition(
        mapping_collections=collections_decay,
        parameters=[
            FitParameter(
                pid="theta",
                start_value=1.2,
                lower_bound=0.5,
                upper_bound=2.0,
                unit="dimensionless",
                target=f"{EXTERNAL_PREFIX}theta",
            )
        ],
        base_path=TOY_PATH,
        data_path=TOY_PATH,
        description="the rate of the decay derived from theta by a function of python",
        hybridizations=(Squared(target="k", factor="theta"),),
    )
    return definition.problem(opid="derived"), FitSettings()


def _linear(**changes: Any) -> FitSettings:
    return FitSettings(parameter_scale=ParameterScaleType.LINEAR, **changes)


def _shifted(mapping: str, study: str) -> Callable[[Path], Any]:
    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from tests.fit import core_studies

        experiment = getattr(core_studies, study)
        return core_studies.shifted_problem(path, mapping, experiment), _linear()

    return build


def _zero(mapping: str, settings: str, weights: float | None = None) -> Any:
    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from tests.fit import core_studies

        problem = core_studies.zero_problem(path, mapping, weights=weights)
        return problem, getattr(core_studies, settings)()

    return build


def _two_models(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.core_studies import two_model_problem

    return two_model_problem(path), _linear()


def _urine(
    path: Path,
    opid: str,
    collections: list[FitMappingCollection],
    parameter: FitParameter,
) -> OptimizationProblem:
    """Get a problem of the urine model of `tests.fit.test_data_at_change`."""
    from tests.fit.test_data_at_change import MODEL_FILE
    from tests.simulator.models import sbml_pk

    (path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    return OptimizationProblem(
        opid,
        collections,
        [parameter],
        base_path=path,
        data_path=path,
    )


def _one_key(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.fit_fixture_studies import OtherKeyStudy
    from tests.fit.test_data_at_change import UrineStudy

    collections = [
        FitMappingCollection(experiment=UrineStudy, mappings=["fm_urine"]),
        FitMappingCollection(experiment=OtherKeyStudy, mappings=["fm_urine"]),
    ]
    parameter = FitParameter(
        pid="ka", lower_bound=0.1, upper_bound=10.0, start_value=1.0, unit="1/hr"
    )
    return _urine(path, "one_key", collections, parameter), _linear()


def _observables(mappings: Sequence[str], study: str) -> Callable[[Path], Any]:
    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from tests.fit import core_studies

        experiment = getattr(core_studies, study)
        problem = core_studies.observable_problem(path, list(mappings), experiment)
        return problem, _linear()

    return build


def _dose(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.core_studies import dose_problem

    return dose_problem(path), _linear()


def _redose(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """The dose of the fit, set at two changes of the plan."""
    from sbmlsim.fit import FitMappingCollection, FitParameter
    from sbmlsim.fit.optimization import OptimizationProblem
    from tests.fit import fit_fixture_studies as studies
    from tests.fit.test_data_at_change import MODEL_FILE
    from tests.simulator.models import sbml_pk

    (path / MODEL_FILE).write_text(sbml_pk(urine=True), encoding="utf-8")
    problem = OptimizationProblem(
        "redose",
        [FitMappingCollection(experiment=studies.RedoseStudy, mappings=["fm_folded"])],
        [
            FitParameter(
                pid="PODOSE",
                lower_bound=10.0,
                upper_bound=1000.0,
                start_value=100.0,
                unit="mg",
            )
        ],
        base_path=path,
        data_path=path,
    )
    return problem, _linear()


def _study(mapping: str, study: str) -> Callable[[Path], Any]:
    """`_shifted` of a study of `tests.fit.fit_fixture_studies`."""

    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from tests.fit import core_studies
        from tests.fit import fit_fixture_studies as studies

        experiment = getattr(studies, study)
        return core_studies.shifted_problem(path, mapping, experiment), _linear()

    return build


def _scan(study: str, mappings: Sequence[str], parameters: str | None = None) -> Any:
    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from tests.fit import test_fit_core_scans as scans
        from tests.fit import test_scalar_mappings

        experiment = getattr(scans, study, None) or getattr(test_scalar_mappings, study)
        chosen = None
        if parameters is not None:
            chosen = [getattr(scans, name) for name in parameters.split(",")]
        problem = scans.scan_problem(path, experiment, list(mappings), chosen)
        return problem, problem.settings_initialized

    return build


def _custom(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.test_scalar_mappings import CustomStudy, _problem

    problem = _problem(
        CustomStudy,
        ["fm_peak"],
        path,
        FitParameter(
            pid="V", lower_bound=1.0, upper_bound=19.0, start_value=10.0, unit="l"
        ),
    )
    return problem, problem.settings_initialized


def _custom_timecourse(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.fit_fixture_studies import CustomTimecourseStudy
    from tests.fit.test_scalar_mappings import _problem

    problem = _problem(
        CustomTimecourseStudy,
        ["fm_twice"],
        path,
        FitParameter(
            pid="V", lower_bound=1.0, upper_bound=19.0, start_value=10.0, unit="l"
        ),
    )
    return problem, problem.settings_initialized


def _custom_validation(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from sbmlsim.fit.objects import MappingKind
    from tests.fit.fit_fixture_studies import CustomValidationStudy

    problem = OptimizationProblem(
        "custom_validation",
        [
            FitMappingCollection(
                experiment=CustomValidationStudy, mappings=["fm_cmax"]
            ),
            FitMappingCollection(
                experiment=CustomValidationStudy,
                mappings=["fm_peak"],
                kind=MappingKind.VALIDATION,
            ),
        ],
        [
            FitParameter(
                pid="V", lower_bound=1.0, upper_bound=19.0, start_value=10.0, unit="l"
            )
        ],
        base_path=path,
        data_path=path,
    )
    return problem, _linear()


def _constant_fold(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit import core_studies, fit_fixture_studies

    problem = core_studies.shifted_problem(
        path, "fm_folded", fit_fixture_studies.ConstantFoldStudy
    )
    return problem, _linear()


def _petab(
    noise_formula: str = "0.05",
    distribution: str = "normal",
    sigma: bool = False,
    prior: str = "",
    objective: str = "likelihood",
) -> Callable[[Path], Any]:
    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from tests.fit.test_likelihood_objective import SETTINGS, _reader

        reader = _reader(path, noise_formula, distribution, sigma=sigma, prior=prior)
        return reader.to_optimization_problem(), replace(SETTINGS, objective=objective)

    return build


def _petab_placeholders(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """A noise placeholder which is one estimated parameter for some measurements."""
    from sbmlsim.fit.petab_v2.reader import PetabReader
    from tests.fit.test_likelihood_objective import LIKELIHOOD
    from tests.fit.test_petab_v2_reader import write_problem

    write_problem(
        path,
        {"prey_o": "prey"},
        {"e1": None},
        noise_parameters=lambda _, k: "alpha" if k < 5 else "beta",
    )
    reader = PetabReader.from_yaml(path / "problem.yaml")
    return reader.to_optimization_problem(), LIKELIHOOD


def _petab_formula(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """An observable which is a formula of two species, a fixed noise per measurement."""
    from sbmlsim.fit.petab_v2.reader import PetabReader
    from tests.fit.test_likelihood_objective import LIKELIHOOD
    from tests.fit.test_petab_v2_reader import write_problem

    write_problem(
        path,
        {"both": "prey + predator"},
        {"e1": None},
        noise_parameters=lambda _, k: "0.05" if k < 5 else "0.1",
    )
    reader = PetabReader.from_yaml(path / "problem.yaml")
    return reader.to_optimization_problem(), LIKELIHOOD


def _posterior(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit import test_posterior as posterior

    return posterior._problem(
        path,
        [
            posterior._parameter("p1", posterior.NORMAL_1),
            posterior._parameter("p2", posterior.NORMAL_2),
        ],
        ["y"],
        correlation=posterior.CORRELATION,
    )


def _nan(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.fit_fixture_studies import NanStudy

    collections = [FitMappingCollection(experiment=NanStudy, mappings=["fm_nan"])]
    parameter = FitParameter(
        pid="ke", lower_bound=0.01, upper_bound=1.0, start_value=0.5, unit="1/hr"
    )
    problem = _urine(path, "nan", collections, parameter)
    return problem, _linear(weighting_points=WeightingPointsType.ERROR_WEIGHTING)


def _gmean(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """Geometric means of counts with their GSDs, the likelihood of their log-normal noise."""
    from sbmlsim.fit.options import ObjectiveType
    from tests.fit.fit_fixture_studies import GmeanCountStudy

    problem = OptimizationProblem(
        "likelihood_gsd",
        [FitMappingCollection(experiment=GmeanCountStudy, mappings=["fm_gmean"])],
        [
            FitParameter(
                pid="V", lower_bound=1.0, upper_bound=100.0, start_value=30.0, unit="l"
            )
        ],
        base_path=path,
        data_path=path,
    )
    return problem, FitSettings(objective=ObjectiveType.LIKELIHOOD)


def _unbounded(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.test_data_at_change import UrineStudy

    collections = [FitMappingCollection(experiment=UrineStudy, mappings=["fm_urine"])]
    parameter = FitParameter(
        pid="ke", lower_bound=0.01, upper_bound=np.inf, start_value=0.5, unit="1/hr"
    )
    return _urine(path, "unbounded", collections, parameter), _linear()


def _two_reductions(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.fit_fixture_studies import TwoReductionsStudy

    collections = [
        FitMappingCollection(experiment=TwoReductionsStudy, mappings=["fm_range"])
    ]
    parameter = FitParameter(
        pid="ke", lower_bound=0.01, upper_bound=1.0, start_value=0.5, unit="1/hr"
    )
    return _urine(path, "two_reductions", collections, parameter), _linear()


def _fitted_dose(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.core_studies import ReductionStudy

    collections = [
        FitMappingCollection(experiment=ReductionStudy, mappings=["fm_cmax"])
    ]
    parameter = FitParameter(
        pid="PODOSE", lower_bound=10.0, upper_bound=1000.0, start_value=100.0, unit="mg"
    )
    return _urine(path, "fitted_dose", collections, parameter), _linear()


def _fitted_dose_parameters(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.fit_fixture_studies import FittedDoseStudy

    collections = [
        FitMappingCollection(
            experiment=FittedDoseStudy, mappings=["fm_cl_f", "fm_cmax_dn"]
        )
    ]
    parameter = FitParameter(
        pid="PODOSE", lower_bound=10.0, upper_bound=1000.0, start_value=100.0, unit="mg"
    )
    return _urine(path, "fitted_dose_parameters", collections, parameter), _linear()


def _equal_bounds(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    from tests.fit.test_data_at_change import UrineStudy

    collections = [FitMappingCollection(experiment=UrineStudy, mappings=["fm_urine"])]
    parameter = FitParameter(
        pid="ke", lower_bound=0.2, upper_bound=0.2, start_value=0.2, unit="1/hr"
    )
    return _urine(path, "equal_bounds", collections, parameter), _linear()


def _prior(
    prior: tuple[str, tuple[float, ...]],
    lower: float = 0.1,
    unit: str = "dimensionless",
    model: str = "MODEL",
) -> Callable[[Path], Any]:
    """Get a posterior of one parameter of `tests.fit.test_posterior` and a prior."""

    def build(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        from sbmlsim.fit.objects import Prior, PriorDistribution
        from tests.fit import test_posterior as posterior

        distribution = Prior(PriorDistribution(prior[0]), prior[1])
        parameter = posterior._parameter("p1", distribution, lb=lower, unit=unit)
        return posterior._problem(
            path, [parameter], ["y"], model=getattr(posterior, model)
        )

    return build


def _log_measurement(path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """A measurement of zero under a log-normal noise."""
    from sbmlsim.fit.petab_v2.reader import PetabReader
    from tests.fit.test_likelihood_objective import LIKELIHOOD, _reader

    _reader(path, "0.1", "log-normal")
    measurements = pd.read_csv(path / "measurements.tsv", sep="\t")
    measurements.loc[0, "measurement"] = 0.0
    measurements.to_csv(path / "measurements.tsv", sep="\t", index=False)
    reader = PetabReader.from_yaml(path / "problem.yaml")
    return reader.to_optimization_problem(), LIKELIHOOD


def _with_settings(
    build: Callable[[Path], Any], **changes: str
) -> Callable[[Path], Any]:
    """Get a builder whose settings have other enums, by the names of their members."""
    enums = {"loss_function": LossFunctionType, "residual": ResidualType}

    def built(path: Path) -> tuple[OptimizationProblem, FitSettings]:
        problem, settings = build(path)
        values = {key: enums[key][name] for key, name in changes.items()}
        return problem, replace(settings, **values)

    return built


#: the parameter sets of the analyses: the optimum of the second run of the
#: fit `lsq_linear` of `hctz_pk` and of the first one of `toy_decay` on the
#: machine which wrote the record, given as numbers so that the analyses do
#: not depend on the fits
HCTZ_PK_SET: Final = {
    "Ka_dis_hctz": 0.3469559347907037,
    "GU__HCTZABS_k": 0.018738516226117087,
    "KI__HCTZEX_k": 0.005325042947276851,
}
TOY_SET: Final = {"k": 0.20040751363831524}

#: the corpus, in the order of the record
CASES: Final[tuple[Case, ...]] = (
    Case(
        "hctz_pk",
        "the HCTZ fit of the pharmacokinetics data of three studies: timecourses "
        "of plasma, urine and feces with training, validation and outlier data, "
        "with the seeded fits and the analyses",
        _hctz("PK"),
        fits=(
            Fit("lsq_linear", "LEAST_SQUARE", 2),
            Fit("lsq_soft_l1", "LEAST_SQUARE", 2, {"x_scale": "jac"}, "SOFT_L1"),
            Fit("lsq_cauchy", "LEAST_SQUARE", 2, {"diff_step": 0.01}, "CAUCHY"),
            Fit(
                "lsq_arctan", "LEAST_SQUARE", 2, {"x_scale": [0.5, 1.0, 2.0]}, "ARCTAN"
            ),
            Fit("de_polish", "DIFFERENTIAL_EVOLUTION", 1, {"maxiter": 10}),
        ),
        analyses=HCTZ_PK_SET,
        profile="KI__HCTZEX_k",
        # the cost is flat along `Ka_dis_hctz * GU__HCTZABS_k` (two runs of
        # one fit end at Ka 1.10 and 0.35 with the same product), so where a
        # run ends on that ridge depends on the steps of the optimizer
        fit_x=False,
    ),
    Case(
        "gap_parameter_versions",
        "the HCTZ fit of the PK data with the dissolution rate of the tablets in a "
        "version of the oral and one of the intravenous data, parameters which write "
        "their target in the simulations of a part of the data",
        _versioned,
    ),
    Case(
        "gap_kept_change_times",
        "a group which keeps the explicit output times of its simulation, a grid "
        "without the time of the reset of the urine at 24 h, with a timecourse "
        "and a value per simulation of the run",
        _urine_at_change(["fm_coarse", "fm_coarse_late", "fm_coarse_max"]),
    ),
    Case(
        "gap_kept_value_per_simulation",
        "timecourses which read a value per simulation of the run, the urine over "
        "its maximum, by the observable and by the reduction in the formula, on the "
        "steps of the integrator",
        _urine_at_change(["fm_ratio", "fm_share"]),
    ),
    Case(
        "gap_kept_value_per_simulation_coarse",
        "the timecourses which read a value per simulation on a grid without the "
        "time of the reset",
        _urine_at_change(["fm_coarse_ratio", "fm_coarse_share"]),
    ),
    Case(
        "gap_kept_observable_model",
        "an observable model and noise models of the state at a change in a group "
        "which keeps the output of its simulation for the maximum of the urine",
        _urine_at_change(["fm_model", "fm_noise", "fm_depot_noise", "fm_urine_max"]),
    ),
    Case(
        "gap_kept_noise_model",
        "the likelihood of noise models of the state at a change, columns of the "
        "simulation, in a group which keeps the output of its simulation for the "
        "maximum of the urine",
        _urine_noise(["fm_noise", "fm_depot_noise", "fm_urine_max"]),
    ),
    Case(
        "gap_kept_shifted_change",
        "a group of explicit output times from a negative start, shifted by 24 h, with "
        "the reset of the urine at 1/3 h between them, a time which does not come "
        "back from the time of the plan shifted: its timecourse and the maximum and "
        "the mean of the run",
        _shifted_change,
    ),
    Case(
        "gap_kept_placeholder_rows",
        "an observable model of two rows of placeholders, a scale of the urine per "
        "measurement, in a group which keeps the output of its simulation for the "
        "maximum of the urine",
        _placeholder_rows,
    ),
    Case(
        "hctz_iv",
        "the HCTZ fit of the intravenous data of Beermann1976, four training "
        "mappings, which the parameters of the absorption do not move",
        _hctz("IV"),
    ),
    Case(
        "toy_decay",
        "the fit of the decay of the toy project, one parameter",
        _toy,
        fits=(Fit("lsq_linear", "LEAST_SQUARE", 2),),
        analyses=TOY_SET,
        profile="k",
    ),
    Case(
        "urine_shifted",
        "a simulation from a negative start with a reset of the urine and a time shift",
        _shifted("fm_shifted", "UrineStudy"),
    ),
    Case(
        "change_form",
        "a change of a linear formula of a state, a form of the engine",
        _shifted("fm_folded", "FoldedChangeStudy"),
    ),
    Case(
        "change_form_parameter",
        "a change of a linear formula over a parameter of the fit",
        _shifted("fm_folded", "ParameterChangeStudy"),
    ),
    Case(
        "change_fold_constant",
        "a change of a formula of constants of the simulation which is no linear "
        "form, folded into its number",
        _constant_fold,
    ),
    Case(
        "validation_custom",
        "a PK cmax of training data and a Custom observable of validation data in "
        "one group, which no curve of a request carries",
        _custom_validation,
    ),
    Case(
        "zero_measurement",
        "a measurement of zero under error weighting, a point of weight zero",
        _zero("fm_zero", "error_weighting"),
    ),
    Case(
        "zero_mapping_weight",
        "a mapping of the weight zero",
        _zero("fm_urine", "mapping_weighting", weights=0.0),
    ),
    Case("two_models", "two models under two keys of one study", _two_models),
    Case(
        "models_under_one_key",
        "two experiments which read two models under one key",
        _one_key,
    ),
    Case(
        "observables_pointwise",
        "timecourse observables which read each other and declare a unit",
        _observables(["fm_twice", "fm_four", "fm_grams"], "PointwiseStudy"),
    ),
    Case(
        "kept_reductions",
        "a group which keeps its output: PK parameters and formulas of max, min, "
        "mean and at",
        _observables(
            [
                "fm_urine",
                "fm_cmax",
                "fm_auc",
                "fm_urine_max",
                "fm_min",
                "fm_mean",
                "fm_at",
                "fm_grams_max",
                "fm_twice_max",
            ],
            "ReductionStudy",
        ),
    ),
    Case(
        "scan_doses",
        "the cmax of a PK observable over a scan of the doses, a curve per point",
        _scan("DoseStudy", ["fm_dose"]),
    ),
    Case(
        "scan_between",
        "data between the points of a scan, a curve over the dimension",
        _scan("BetweenStudy", ["fm_dose"]),
    ),
    Case(
        "scan_pinned",
        "a scan which sets the target of a parameter of the fit, which a formula "
        "before the simulation reads",
        _scan("RateSumPreinitStudy", ["fm_rate"], "KE,KA"),
    ),
    Case(
        "likelihood_normal",
        "the likelihood of a fixed normal noise of a PEtab problem",
        _petab(),
    ),
    Case(
        "likelihood_laplace",
        "the likelihood of a fixed Laplace noise",
        _petab(distribution="laplace"),
    ),
    Case(
        "likelihood_noise_parameter",
        "the likelihood of a noise whose scale is the estimated parameter",
        _petab("sigma", sigma=True),
    ),
    Case(
        "likelihood_formula",
        "an observable formula of two species and a noise placeholder of fixed "
        "values per measurement",
        _petab_formula,
    ),
    Case(
        "posterior_prior",
        "the posterior of a normal prior of a PEtab problem",
        _petab(prior="normal;1.3;0.1", objective="posterior"),
    ),
    Case(
        "posterior_correlated",
        "the posterior of two correlated normal priors, with the analyses",
        _posterior,
        analyses={"p1": 1.2, "p2": 2.0},
        profile="p1",
    ),
    Case(
        "likelihood_gsd",
        "geometric means of groups of subjects with their geometric standard deviations, "
        "the likelihood of a log-normal noise of a fixed scale per measurement, with the "
        "analyses",
        _gmean,
        analyses={"V": 10.5},
        profile="V",
    ),
    Case(
        "nan_data",
        "a missing measurement and a missing error under error weighting",
        _nan,
    ),
    Case(
        "gap_loss_function",
        "the HCTZ iv fit with the loss soft_l1, which the engine does not apply",
        _with_settings(_hctz("IV"), loss_function="SOFT_L1"),
    ),
    Case(
        "gap_residual",
        "the HCTZ iv fit with residuals to the baseline",
        _with_settings(_hctz("IV"), residual="ABSOLUTE_TO_BASELINE"),
    ),
    Case(
        "gap_parameter_bounds",
        "a parameter without an upper bound",
        _unbounded,
    ),
    Case(
        "gap_observable_x",
        "a timecourse over another selection than the time, of a group which "
        "keeps its output, which no curve of a reduction reads",
        _observables(["fm_over"], "UrineStudy"),
    ),
    Case(
        "gap_weights",
        "a mapping of an infinite weight",
        _zero("fm_urine", "mapping_weighting", weights=float("inf")),
    ),
    Case(
        "gap_weights_nan",
        "a mapping of a weight which is no number",
        _zero("fm_urine", "mapping_weighting", weights=float("nan")),
    ),
    Case(
        "gap_parameter_equal_bounds",
        "a parameter whose bounds are not increasing",
        _equal_bounds,
    ),
    Case(
        "gap_observable_two_reductions",
        "a value per simulation of a formula of two reductions",
        _two_reductions,
    ),
    Case(
        "gap_observable_fitted_dose",
        "the cmax of a PK observable whose dose is the parameter of the fit",
        _fitted_dose,
    ),
    Case(
        "gap_objective_prior_kind",
        "a gamma prior, a kind the engine does not evaluate",
        _prior(("gamma", (2.0, 1.0))),
    ),
    Case(
        "gap_objective_prior_support",
        "a uniform prior narrower than the bounds of its parameter",
        _prior(("uniform", (1.0, 2.0))),
    ),
    Case(
        "gap_objective_prior_unit",
        "a prior of a parameter whose unit factor into its target is not 1",
        _prior(("normal", (1.3, 0.2)), unit="1/minute", model="UNIT_MODEL"),
    ),
    Case(
        "gap_objective_prior_unit_inside",
        "a prior of a parameter whose unit factor into its target is not 1, at a density "
        "which does not underflow",
        _prior(("normal", (9.0, 2.0)), unit="1/minute", model="UNIT_MODEL"),
    ),
    Case(
        "gap_objective_prior_unit_chisquare",
        "a chi-squared prior of a parameter whose unit factor into its target is not 1",
        _prior(("chisquare", (12.0,)), unit="1/minute", model="UNIT_MODEL"),
    ),
    Case(
        "gap_objective_prior_cauchy",
        "a Cauchy prior, a kind sbmlsim 0.57 does not send to the engine",
        _prior(("cauchy", (1.0, 0.5))),
    ),
    Case(
        "gap_objective_prior_chisquare",
        "a chi-squared prior, a kind sbmlsim 0.57 does not send to the engine",
        _prior(("chisquare", (3.0,))),
    ),
    Case(
        "gap_objective_prior_exponential",
        "an exponential prior, a kind sbmlsim 0.57 does not send to the engine",
        _prior(("exponential", (2.0,))),
    ),
    Case(
        "gap_objective_prior_rayleigh",
        "a Rayleigh prior, a kind sbmlsim 0.57 does not send to the engine",
        _prior(("rayleigh", (1.5,))),
    ),
    Case(
        "gap_objective_log_measurement",
        "a measurement of zero under a log-normal noise",
        _log_measurement,
    ),
    Case(
        "gap_observable_reduction",
        "a timecourse observable which reads a reduction",
        _observables(["fm_share"], "UrineStudy"),
    ),
    Case(
        "gap_observable_custom",
        "a Custom observable of a value per simulation",
        _custom,
    ),
    Case(
        "gap_change_value",
        "a change of a formula which is no linear form",
        _shifted("fm_folded", "NoFormFoldStudy"),
    ),
    Case(
        "gap_parameter_value_steady_state",
        "a steady state whose pre-initialization reads a parameter of the fit",
        _shifted("fm_folded", "SteadyStateParameterStudy"),
    ),
    Case(
        "gap_parameter_value_change",
        "a parameter of the fit which a change of the plan sets, the dose",
        _dose,
    ),
    Case(
        "gap_change_value_parameter",
        "a change of a formula of the state and of the parameter of the fit which is no "
        "linear form",
        _study("fm_folded", "ParameterExpressionStudy"),
    ),
    Case(
        "gap_parameter_value_fold",
        "a change of a formula of the parameter of the fit alone which is no linear form",
        _study("fm_folded", "ParameterFoldStudy"),
    ),
    Case(
        "gap_parameter_value_steady_state_product",
        "a steady state whose pre-initialization is no linear form of the parameter of the "
        "fit",
        _study("fm_folded", "SteadyStateProductStudy"),
    ),
    Case(
        "gap_parameter_value_redose",
        "a parameter of the fit which two changes of the plan set, a repeated dose",
        _redose,
    ),
    Case(
        "gap_objective_placeholder",
        "a noise placeholder which is one of two estimated parameters per measurement",
        _petab_placeholders,
    ),
    Case(
        "gap_observable_custom_timecourse",
        "a `Custom` timecourse against the data of a timecourse, interpolated at its times",
        _custom_timecourse,
    ),
    Case(
        "gap_observable_fitted_dose_parameters",
        "the parameters of a PK observable which divide by its dose, the parameter of the "
        "fit",
        _fitted_dose_parameters,
    ),
    Case(
        "own_linear_scale",
        "a parameter on the linear scale of its own under a linear default, which a "
        "logarithmic sampling of the starts draws uniformly, next to one of the default "
        "scale, which it draws log-uniformly; with the seeded fits",
        _own_linear,
        fits=(Fit("lsq_linear", "LEAST_SQUARE", 2),),
        # the volume is no parameter the data of the concentration determines
        fit_x=False,
    ),
    Case(
        "gap_derived",
        "a rate which a function of python derives from an external parameter of the "
        "fit, `k = theta ** 2 * k` of the model (a hybridization without a network)",
        _derived,
    ),
)


# --- the record of a case -----------------------------------------------------


#: the SBML of the models of the records written in this process by its sha256,
#: which `compare` compares with a committed model by meaning, see `_same_models`
_ENGINE_SBML: dict[str, str] = {}


def _models(
    problem: OptimizationProblem, models_dir: Path | None
) -> dict[str, dict[str, str]]:
    """Get the SBML the engine loads of every model by its id, written into `models_dir`."""
    from sbmlsim.fit.problem_contract import model_ids, models_of

    found: dict[str, dict[str, str]] = {}
    for model_id, model in zip(model_ids(problem), models_of(problem), strict=True):
        sbml = model.engine_sbml()
        sha256 = hashlib.sha256(sbml.encode("utf-8")).hexdigest()
        _ENGINE_SBML[sha256] = sbml
        path = getattr(model.source, "path", None)
        stem = Path(str(path)).stem if path is not None else "inline"
        name = f"{stem}-{sha256[:12]}.xml"
        if models_dir is not None:
            target = models_dir / name
            if not target.exists():
                target.write_text(sbml, encoding="utf-8")
        found[model_id] = {"file": name, "sha256": sha256}
    return found


def _start(problem: OptimizationProblem) -> np.ndarray:
    """Get the first point, the start of the request in the space of the problem."""
    lower, upper = (np.asarray(bound, dtype=float) for bound in problem.bounds)
    return np.asarray(
        problem.to_scale(
            np.clip(np.asarray(problem.xmodel, dtype=float), lower, upper)
        ),
        dtype=float,
    )


def _second(problem: OptimizationProblem, x: np.ndarray) -> np.ndarray:
    """Get the second point: a step of 0.1 of a logarithm, 10 % of a linear value."""
    lower, upper = (
        np.asarray(problem.to_scale(np.asarray(bound, dtype=float)), dtype=float)
        for bound in problem.bounds
    )
    logs = np.array([scale.is_log for scale in problem.scales_initialized])
    second = np.where(logs, x + 0.1, x * 1.1)
    return np.clip(second, lower, upper)


def _point(
    problem: OptimizationProblem, x: np.ndarray, recorded: Mapping[str, Any] | None
) -> Any:
    """Get the residuals, the cost and the jacobian of the data at a point.

    The jacobian is the one of sbmlsim-core where it comes from as the
    recorded point states (`jacobian_of` and `step`), its own choice without
    a recorded point.
    """
    residuals = np.asarray(problem.residuals(x), dtype=float)
    failed = problem._last_evaluation_failed
    cost = problem._cost_of(residuals, failed)
    if recorded is None:
        jacobian, of, step = problem.jacobian(x)
    else:
        of = str(recorded["jacobian_of"])
        step = number(recorded["step"])
        jacobian, of, step = problem.jacobian(
            x, step=None if of == "sensitivities" else step, of=of
        )
    return {
        "x": jsonable(x),
        "residuals": jsonable(residuals),
        "cost": jsonable(cost),
        "failed": bool(failed),
        "jacobian_of": of,
        "step": jsonable(float(step)),
        "jacobian": jsonable(np.asarray(jacobian, dtype=float)),
    }


def _evaluation(problem: OptimizationProblem, x: np.ndarray) -> Any:
    """Get the complete evaluation of every mapping at a point, see `residuals`."""
    try:
        data = problem.residuals(x, complete_data=True)
    except ValueError as err:
        return {"error": {"type": type(err).__name__, "message": str(err)}}
    assert isinstance(data, Mapping)
    return {
        "mappings": [
            {
                "prediction": jsonable(np.asarray(prediction, dtype=float)),
                "residuals_weighted": jsonable(np.asarray(weighted, dtype=float)),
                "cost": jsonable(float(cost)),
            }
            for prediction, weighted, cost in zip(
                data["y_obsip"],
                data["residuals_weighted"],
                data["cost"],
                strict=True,
            )
        ]
    }


def _problem_section(
    problem: OptimizationProblem, recorded: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Get the section `problem` of a case of a problem sbmlsim-core fits.

    The document, the request of the cost sbmlsim-core plans from it with its
    residual layout, the plans of the groups and the models of the fit, the
    two points and the evaluation; a recorded section gives the jacobians of
    its points, see `_point`.
    """
    from sbmlsim.engine import core_module
    from sbmlsim.fit.core_problem import model_sources
    from sbmlsim.fit.problem_contract import fit_problem

    fitproblem = core_module("fitproblem")
    document = fit_problem(problem)
    models = model_sources(problem)
    cost = fitproblem.build(document, models)["cost"]
    points = [] if recorded is None else list(recorded.get("points") or [])
    first = _start(problem)
    xs = [first, _second(problem, first)]
    return {
        "problem": document,
        "request": jsonable(cost["request"]),
        "residual_rows": jsonable(cost["rows"]),
        "points": [
            _point(problem, x, points[k] if k < len(points) else None)
            for k, x in enumerate(xs)
        ],
        "evaluation": _evaluation(problem, first),
        "plans": jsonable(fitproblem.plans(document, models)),
        "fit_models": {
            name: {
                "constants": jsonable(dict(model.constants)),
                "rules": list(model.rules),
                "observables": list(model.observables),
            }
            for name, model in cost["models"].items()
        },
    }


def _refused_section(err: Any) -> dict[str, Any]:
    """Get the section `problem` of a case of a problem sbmlsim-core refuses.

    The document the problem resolves to and the gaps sbmlsim-core names.
    """
    return {
        "problem": err.document,
        "gaps": [{"code": code, "message": message} for code, message in err.gaps],
    }


def _fit_section(
    problem: OptimizationProblem, settings: FitSettings, fits: Sequence[Fit]
) -> list[dict[str, Any]]:
    """Get the seeded optimizations of a case, the fits of sbmlsim-core.

    The fits of the record are the ones of scipy in sbmlsim 0.57; the current
    code writes the fits of sbmlsim-core from the same starts, which no seed of
    a run draws (a run of differential evolution draws from the stream of the
    seed of the fit advanced by its index), and the arguments sbmlsim records
    with a run (`OptimizationProblem.optimizer_arguments`).
    """
    records = []
    for fit in fits:
        fitted = settings
        if fit.loss_function is not None:
            fitted = replace(
                settings, loss_function=LossFunctionType[fit.loss_function]
            )
        problem.initialize(fitted)
        algorithm = OptimizationAlgorithmType[fit.algorithm]
        arguments = dict(fit.arguments)
        starts = problem.start_values(fit.size, algorithm=algorithm, seed=SEED)
        results, _ = problem.optimize(
            size=fit.size, algorithm=algorithm, seed=SEED, **arguments
        )
        runs = []
        for start, result in zip(starts, results, strict=True):
            runs.append(
                {
                    "start": None if start is None else jsonable(np.asarray(start)),
                    "seed": None,
                    "arguments": jsonable(
                        problem.optimizer_arguments(algorithm, arguments)
                    ),
                    "x": jsonable(np.asarray(result.x, dtype=float)),
                    "cost": jsonable(float(result.cost)),
                    # the cost at the start, which a run of a ridge does not end above
                    "start_cost": None
                    if start is None
                    else jsonable(
                        float(problem.cost_least_square(problem.to_scale(start)))
                    ),
                    "nfev": jsonable(result.get("nfev")),
                    "status": jsonable(result.get("status")),
                    "success": jsonable(result.get("success")),
                    "message": str(result.get("message")),
                }
            )
        records.append(
            {
                "name": fit.name,
                "algorithm": fit.algorithm,
                "size": fit.size,
                "seed": SEED,
                "settings": jsonable(fitted.to_dict()),
                "runs": runs,
            }
        )
    problem.initialize(settings)
    return records


def _table(frame: pd.DataFrame) -> dict[str, Any]:
    """Get a table as its columns and its rows of JSON types."""
    return {
        "columns": [str(c) for c in frame.columns],
        "rows": [jsonable(list(row)) for row in frame.itertuples(index=False)],
    }


def _analysis_section(
    problem: OptimizationProblem,
    settings: FitSettings,
    values: Mapping[str, float],
    profile: str | None,
) -> dict[str, Any]:
    """Get the analyses of a case at a parameter set."""
    from sbmlsim.fit.fisher import fisher_information
    from sbmlsim.fit.identifiability import ProfileSettings, profile_likelihood
    from sbmlsim.fit.metrics import FitMetrics
    from sbmlsim.fit.parameters import ParameterSet
    from sbmlsim.fit.posterior import posterior_laplace

    problem.initialize(settings)
    pset = ParameterSet(
        sid="recorded",
        values=dict(values),
        units={pid: problem.parameter_units[pid] for pid in values},
    )
    fisher = fisher_information(problem, settings, pset)
    posterior = posterior_laplace(problem, settings, pset, fisher=fisher)
    metrics = FitMetrics(problem=problem, parameter_set=pset)
    section: dict[str, Any] = {
        "parameter_set": jsonable(dict(values)),
        "fisher": jsonable(fisher.to_dict()),
        "posterior": jsonable(posterior.to_dict()),
        "metrics": {
            "datapoints": _table(metrics.datapoints_df()),
            "mappings": _table(metrics.mappings_df()),
            "summary": _table(metrics.summary_df()),
        },
        "profile": None,
    }
    if profile is not None:
        profile_settings = ProfileSettings(max_points=10)
        result = profile_likelihood(
            problem,
            settings,
            pset,
            profile_settings,
            pids=[profile],
            show_progress=False,
        )
        section["profile"] = {
            "settings": jsonable(profile_settings.to_dict()),
            "result": jsonable(_without_times(result.to_dict())),
        }
    return section


def _without_times(value: Any) -> Any:
    """Get a record without the fields of the wall clock, which no run repeats."""
    if isinstance(value, Mapping):
        return {
            k: _without_times(v)
            for k, v in value.items()
            if k not in ("duration", "created", "time", "timestamp")
        }
    if isinstance(value, list):
        return [_without_times(v) for v in value]
    return value


def record(
    case: Case,
    sections: Sequence[str] = SECTIONS,
    models_dir: Path | None = None,
    recorded: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the problem of a case and get its record, see the module.

    Args:
        case: the case.
        sections: the sections of the record, every one by default; a section
            the case has not is `null`.
        models_dir: where the SBML of the models is written, nowhere without.
        recorded: the committed record of the case, whose points state where
            their jacobians come from; sbmlsim-core chooses without.

    Returns:
        The record, JSON types.
    """
    import sbmlsim_core

    from sbmlsim.fit.core_problem import CoreProblemError

    with tempfile.TemporaryDirectory() as directory, _quiet():
        workdir = Path(directory)
        problem, settings = case.build(workdir)
        settings = replace(settings, count_weighting=RECORDED_COUNT_WEIGHTING)
        try:
            problem.initialize(settings)
        except CoreProblemError as err:
            if err.problem is None:
                raise
            data = {
                "format": FORMAT,
                "case": case.name,
                "description": case.description,
                "core_version": sbmlsim_core.__version__,
                "models": _models(err.problem, models_dir),
                "problem": _refused_section(err) if "problem" in sections else None,
                "fits": None,
                "analyses": None,
            }
            return _without_workdir(data, str(workdir))
        data: dict[str, Any] = {
            "format": FORMAT,
            "case": case.name,
            "description": case.description,
            "core_version": sbmlsim_core.__version__,
            "models": _models(problem, models_dir),
            "problem": None,
            "fits": None,
            "analyses": None,
        }
        if "problem" in sections:
            data["problem"] = _problem_section(
                problem, None if recorded is None else recorded.get("problem")
            )
        if "fits" in sections and case.fits:
            data["fits"] = _fit_section(problem, settings, case.fits)
        if "analyses" in sections and case.analyses is not None:
            data["analyses"] = _analysis_section(
                problem, settings, case.analyses, case.profile
            )
        return _without_workdir(data, str(workdir))


def write(
    out: Path,
    names: Sequence[str] | None = None,
    sections: Sequence[str] = SECTIONS,
    core_testdata: Path | None = None,
) -> list[Path]:
    """Write the fixtures, see the module.

    Args:
        out: the directory of the fixtures.
        names: the cases, every one of `CASES` by default.
        sections: the sections of every case.
        core_testdata: where to copy the fixtures, the models and the README
            of the committed record, `testdata/fit` of sbmlsim-core; nothing is
            copied without.

    Returns:
        The written files.
    """
    out.mkdir(parents=True, exist_ok=True)
    models = out / "models"
    models.mkdir(exist_ok=True)
    cases = {case.name: case for case in CASES}
    written = []
    for name in names or list(cases):
        path = out / f"{name}.json"
        committed = FIXTURES / f"{name}.json"
        recorded = (
            json.loads(committed.read_text(encoding="utf-8"))
            if committed.exists()
            else None
        )
        data = record(cases[name], sections, models, recorded)
        path.write_text(dumps(data), encoding="utf-8")
        written.append(path)
    written.extend(sorted(models.glob("*.xml")))
    if core_testdata is not None:
        (core_testdata / "models").mkdir(parents=True, exist_ok=True)
        for path in written:
            shutil.copyfile(path, core_testdata / path.relative_to(out))
        # the contract and the layout of the record, the text of the fixtures
        shutil.copyfile(FIXTURES / "README.md", core_testdata / "README.md")
    return written


# --- the comparison by meaning ------------------------------------------------

Rule = Mapping[str, Any]

#: a leaf which is not compared, e.g. the evaluations of an optimizer
SKIP: Final[Rule] = {"rule": "skip"}


def _states(file: str) -> int:
    """Get the number of states of a model of the record, by its file."""
    from sbmlsim.engine import import_core

    if file not in _STATES:
        text = (FIXTURES / "models" / file).read_text(encoding="utf-8")
        compiled = import_core().compile_sbml(text, parameter_jacobian=False)
        _STATES[file] = len(compiled.description["states"])
    return _STATES[file]


#: the number of states of a model of the record by its file, see `_states`
_STATES: dict[str, int] = {}


def solver_share(record: Mapping[str, Any]) -> float | None:
    """Get the share of a record whose model takes the sparse solver.

    Args:
        record: the committed record of a case.

    Returns:
        `SOLVER_SHARE` times the relative tolerance of the document of the
        problem where a model of the case has more than `SPARSE_THRESHOLD`
        states, else `None`: the record holds to the rules of its C library.
    """
    problem = record.get("problem")
    if not problem or not problem.get("problem"):
        return None
    if all(
        _states(model["file"]) <= SPARSE_THRESHOLD
        for model in record["models"].values()
    ):
        return None
    return SOLVER_SHARE * float(problem["problem"]["settings"]["relative_tolerance"])


def _rules(glibc: bool, share: float | None = None) -> dict[str, Rule]:
    """Get the rules of the fields of a record, see the README.

    A rule `relative_to: field` is relative to the largest magnitude of the
    value of the innermost key a number is under (a whole matrix or array,
    one number of its own), a column of a table of the metrics. A `share`
    (`solver_share`) holds the residuals, the costs, the evaluation and the
    metrics of a record whose model takes the sparse solver within that
    share of their field, with every C library.
    """
    exact: Rule = {"rule": "ulps", "ulps": 0}
    if glibc:
        document: Rule = exact
        request: Rule = exact
        native: Rule = {"rule": "ulps", "ulps": RESIDUAL_ULPS}
        plain: Rule = {"rule": "ulps", "ulps": ULPS}
        differences: Rule = {
            "rule": "rtol",
            "rtol": DIFFERENCES_RTOL,
            "relative_to": "field",
        }
        analyses: Rule = {"rule": "rtol", "rtol": 1e-9, "relative_to": "field"}
    else:
        plain = {"rule": "rtol", "rtol": NATIVE_RTOL, "relative_to": "value"}
        # the data of a document carries the logarithms and exponentials of
        # numpy, e.g. the standard deviation of a geometric mean
        document = plain
        request = plain
        native = plain
        differences = {
            "rule": "rtol",
            "rtol": DIFFERENCES_OTHER_LIBC_RTOL,
            "relative_to": "field",
        }
        analyses = {"rule": "rtol", "rtol": 1e-5, "relative_to": "field"}
    if share is not None:
        native = {"rule": "rtol", "rtol": share, "relative_to": "field"}
        analyses = {
            "rule": "rtol",
            "rtol": max(share, analyses.get("rtol", 0.0)),
            "relative_to": "field",
        }
    return {
        "document": document,
        "request": request,
        "plain": plain,
        "native": native,
        "sensitivities": {
            "rule": "rtol",
            "rtol": SENSITIVITIES_RTOL,
            "relative_to": "field",
        },
        "central_differences": differences,
        "analyses": analyses,
        "sensitivity_analyses": {
            "rule": "rtol",
            "rtol": SENSITIVITY_ANALYSES_RTOL,
            "relative_to": "field",
        },
        "profile": {"rule": "rtol", "rtol": FIT_X_RTOL, "relative_to": "field"},
        "fit_x": {"rule": "rtol", "rtol": FIT_X_RTOL, "relative_to": "value"},
        "fit_cost": {"rule": "rtol", "rtol": FIT_COST_RTOL, "relative_to": "value"},
    }


def _ulps(a: float, b: float) -> float:
    """Get the distance of two finite doubles in units in the last place."""
    larger = max(abs(a), abs(b))
    return abs(a - b) / math.ulp(larger) if larger > 0.0 else 0.0


def _close(a: float, b: float, rule: Rule, scale: float) -> bool:
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if rule["rule"] == "ulps":
        return _ulps(a, b) <= rule["ulps"]
    if rule["rule"] == "rtol":
        bound = scale if rule["relative_to"] == "field" else max(abs(a), abs(b))
        return abs(a - b) <= rule["rtol"] * bound
    raise ValueError(f"no rule {rule}")


def _scale(value: Any) -> float:
    """Get the largest finite magnitude of the numbers of a field."""
    if isinstance(value, list):
        return max((_scale(v) for v in value), default=0.0)
    if isinstance(value, Mapping):
        return max((_scale(v) for v in value.values()), default=0.0)
    x = number(value)
    return abs(x) if x is not None and math.isfinite(x) else 0.0


def differences(
    got: Any, want: Any, rule: Rule, path: str, scale: float | None = None
) -> list[str]:
    """List where two values of JSON differ under a rule.

    The keys of a mapping, the lengths of a list, the integers, the booleans
    and the texts are compared as they are (a text with another C library
    than glibc between its numbers and every number by the rule), a double
    by the rule; a field of `relative_to: field` is relative to the largest
    magnitude of the field the rule was given for.
    """
    from tests.native import GLIBC, native_text

    if rule is SKIP:
        return []
    if scale is None and rule.get("relative_to") == "field":
        scale = max(_scale(want), _scale(got))
    if isinstance(want, Mapping):
        if not isinstance(got, Mapping) or list(got) != list(want):
            return [
                f"{path}: other keys {list(got) if isinstance(got, Mapping) else got!r}"
            ]
        found: list[str] = []
        for key in want:
            # the scale of a field is the one of the innermost key it is under
            found += differences(got[key], want[key], rule, f"{path}.{key}")
        return found
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return [f"{path}: other length"]
        found = []
        for k, (ours, theirs) in enumerate(zip(got, want, strict=True)):
            found += differences(ours, theirs, rule, f"{path}[{k}]", scale)
        return found
    a, b = number(got), number(want)
    if a is not None and b is not None:
        same = _close(a, b, rule, scale or 0.0)
        return [] if same else [f"{path}: {got!r} != {want!r}"]
    if type(got) is not type(want):
        return [f"{path}: {got!r} != {want!r}"]
    if isinstance(want, str) and not GLIBC:
        return [] if native_text(got, want) else [f"{path}: {got!r} != {want!r}"]
    return [] if got == want else [f"{path}: {got!r} != {want!r}"]


def _same_models(
    got: Mapping[str, Mapping[str, str]], want: Mapping[str, Mapping[str, str]]
) -> bool:
    """Check whether the models of a record are the committed ones by meaning.

    The SBML is no part of the record (the README), which names its file and
    its sha256: a model whose text changed, e.g. the added parameters which
    sbmlsim writes into the text since 0.69 where libsbml wrote the whole
    document again, is the same model when sbmlsim-core compiles both texts
    to the same description (`model/2`, without the version of its compiler).
    """
    from sbmlsim.engine import import_core

    if set(got) != set(want):
        return False
    core = import_core()
    for model_id, model in got.items():
        committed = want[model_id]
        if model["sha256"] == committed["sha256"]:
            continue
        text = _ENGINE_SBML.get(model["sha256"])
        if text is None:
            return False
        recorded = (FIXTURES / "models" / committed["file"]).read_text(encoding="utf-8")
        descriptions = [
            {
                k: v
                for k, v in core.compile_sbml(
                    t, parameter_jacobian=False
                ).description.items()
                if k != "compiler"
            }
            for t in (text, recorded)
        ]
        if descriptions[0] != descriptions[1]:
            return False
    return True


def compare(got: Mapping[str, Any], want: Mapping[str, Any]) -> list[str]:
    """List where the record of a case differs from the committed one by meaning.

    See the README for the rules; `core_version` is not compared, and a
    section which `got` does not have (`null`, not written) is skipped.

    Args:
        got: the record the current code writes.
        want: the committed record.

    Returns:
        The differences, empty for a record of the same meaning.
    """
    from tests.native import GLIBC

    rules = _rules(GLIBC, solver_share(want))
    found: list[str] = []
    if list(got) != list(want):
        return [f"other keys {list(got)}"]
    want = with_default_noise(want)
    for key in ("format", "case", "description"):
        if got[key] != want[key]:
            found.append(f"{key}: {got[key]!r} != {want[key]!r}")
    if got["models"] != want["models"] and not _same_models(
        got["models"], want["models"]
    ):
        found.append(f"models: {got['models']!r} != {want['models']!r}")
    if got["problem"] is not None:
        found += _compare_problem(got["problem"], want["problem"], rules, want["case"])
    if got["fits"] is not None:
        case = next((c for c in CASES if c.name == want["case"]), None)
        if want["case"] == "hctz_pk":
            found += _compare_ridge_fits(got["fits"], want["fits"], rules)
        else:
            compare_x = case is None or case.fit_x
            found += _compare_fits(got["fits"], want["fits"], rules, compare_x)
    if got["analyses"] is not None:
        ridge = want["case"] == "hctz_pk"
        found += _compare_analyses(got["analyses"], want["analyses"], rules, ridge)
    return found


def _scan_roundoff(
    row: dict[str, Any], field: str, values: list[float]
) -> dict[str, Any]:
    """Compare the exact fit of the interpolated scan at measurement precision.

    On macOS interpolating between doses can leave one ULP of the measured
    value after subtraction. A relative tolerance at zero cannot express
    that. Check the actual least-squares cost before comparing with zero.
    """
    residuals = row[field]
    if len(residuals) != len(values) or not all(
        isinstance(r, float) and abs(r) <= math.ulp(y)
        for r, y in zip(residuals, values, strict=True)
    ):
        return row
    if row["cost"] != sum(r * r for r in residuals) / 2:
        return row
    return {**row, field: [0.0] * len(values), "cost": 0.0}


def _compare_problem(
    got: Any, want: Any, rules: Mapping[str, Rule], case: str
) -> list[str]:
    """Compare the section `problem` of the current code with the record.

    The current code writes a part of the fields of the record: the document,
    and of sbmlsim-core either the request it plans with its residual layout,
    the plans, the models of the fit, the points and the evaluation, or the
    gaps it refuses the problem with. A field of the record which sbmlsim-core
    does not answer (the request of a problem 0.57 fitted in python, whose
    decisions are no longer made) is not compared.
    """
    if want is None or not isinstance(got, Mapping):
        return ["problem: other keys"]
    order = list(want)
    if [key for key in order if key in got] != list(got):
        return [f"problem: other keys {list(got)}"]
    if case == "scan_between":
        got = dict(got)
        values = want["request"]["curves"][0]["values"]
        if got.get("points"):
            first, *rest = got["points"]
            got["points"] = [_scan_roundoff(first, "residuals", values), *rest]
        if got.get("evaluation"):
            evaluation = got["evaluation"]
            mappings = [
                _scan_roundoff(row, "residuals_weighted", values)
                for row in evaluation["mappings"]
            ]
            got["evaluation"] = {**evaluation, "mappings": mappings}
    found: list[str] = []
    for key in got:
        if key == "points":
            if len(got[key]) != len(want[key]):
                found.append("problem.points: other length")
                continue
            for k, (ours, theirs) in enumerate(zip(got[key], want[key], strict=True)):
                at = f"problem.points[{k}]"
                ours, underflow = _compare_underflow(
                    case, want["problem"], ours, theirs, at
                )
                found += underflow
                found += _compare_point(ours, theirs, rules, at)
        elif key == "evaluation":
            found += differences(got[key], want[key], rules["native"], f"problem.{key}")
        elif key == "problem":
            found += differences(
                _without_newer_fields(case, got[key], want[key]),
                want[key],
                rules["document"],
                f"problem.{key}",
            )
        elif key == "gaps":
            # sbmlsim-core refuses in the words of 0.57: the gaps it names are
            # the ones of the record, by their codes and their messages, a gap
            # 0.57 named once per group of a problem named once
            recorded = sorted({(g["code"], g["message"]) for g in want[key]})
            named = sorted({(g["code"], g["message"]) for g in got[key]})
            if named != recorded:
                found.append(f"problem.gaps: {named} are not the recorded {recorded}")
        elif want[key] is None:
            # the request, the residual layout and the models of the fit of a
            # problem 0.57 fitted in python
            continue
        elif key == "fit_models":
            found += _compare_fit_models(got[key], want[key])
        else:
            # the request folds integrated values into its numbers, which are
            # bits with glibc (`tests/native.py`)
            found += differences(
                _as_recorded(got[key], want[key]),
                want[key],
                rules["request"],
                f"problem.{key}",
            )
    return found


#: the units in the last place of a value of the synthetic timecourse of the
#: batch of a `PK` reduction of a request, which the engine replaces: the
#: exponentials of the libm of sbmlsim-core against the ones of numpy
BATCH_ULPS: Final = 8


def _as_recorded(got: Any, want: Any, path: str = "") -> Any:
    """Get a value of sbmlsim-core in the shape of the record.

    A field of sbmlsim-core which the record does not write is a default of
    the contract and left out, as the tests of sbmlsim-core leave it out, a
    field of the record of no value which sbmlsim-core leaves out is no
    difference, the keys of a mapping are in the order of the record, and a value of the synthetic timecourse
    of the batch of a `PK` reduction within `BATCH_ULPS` of the record is the
    record's.
    """
    if isinstance(want, Mapping) and isinstance(got, Mapping):
        out: dict[str, Any] = {}
        for key in want:
            if key in got:
                out[key] = _as_recorded(got[key], want[key], f"{path}.{key}")
            elif want[key] is None:
                # a field of no value which sbmlsim-core leaves out
                out[key] = None
        return out
    if isinstance(want, list) and isinstance(got, list) and len(want) == len(got):
        if path.endswith(".batch.values"):
            return [
                b
                if (a := number(g)) is not None
                and (c := number(b)) is not None
                and math.isfinite(a)
                and math.isfinite(c)
                and _ulps(a, c) <= BATCH_ULPS
                else g
                for g, b in zip(got, want, strict=True)
            ]
        return [_as_recorded(g, b, f"{path}[]") for g, b in zip(got, want, strict=True)]
    return got


def _compare_fit_models(got: Any, want: Any) -> list[str]:
    """Compare the models of the fit by their ids, constants, rules and observables.

    The record has the MathML of every rule and observable, which the models
    of sbmlsim-core compile without handing it out: their ids are compared.
    """
    found: list[str] = []
    if sorted(got) != sorted(want):
        return [f"problem.fit_models: other models {sorted(got)}"]
    for name in want:
        ours, theirs = got[name], want[name]
        if ours["constants"] != theirs["constants"]:
            found.append(f"problem.fit_models.{name}.constants: {ours['constants']}")
        for key in ("rules", "observables"):
            if list(ours[key]) != list(theirs[key]):
                found.append(f"problem.fit_models.{name}.{key}: {ours[key]}")
    return found


#: the noise of a fit mapping without a noise model and without errors in the
#: records of 0.57: the fixed scale `1.0` in the unit of its observable, which
#: sbmlsim replaced with the scale of the data of the mapping, the mean of the
#: absolute values (`likelihood.default_sigma`, sbmlsim #920)
LEGACY_DEFAULT_NOISE: Final = "1.0"


def with_default_noise(want: Mapping[str, Any]) -> Mapping[str, Any]:
    """Get a record with the default noise of a mapping without errors of #920.

    The records have the noise `LEGACY_DEFAULT_NOISE` of a mapping which
    declares no noise model and whose data has no errors; since sbmlsim #920
    the noise is normal with the placeholder `sd` and `default_sigma(y)` of its
    data for every measurement, the default of the errors. The record is
    migrated by the closed form of that change, so the comparison stays
    exact: the noise of such a mapping in the document, and of a likelihood
    or a posterior its data residuals `r / s`, its scale residuals
    `sqrt(r^2 + 2 log s)`, its rows of the jacobians `/ s`, the costs of the
    points and its weighted residuals and cost of the evaluation. The
    record of a problem without such a mapping is returned as it is.
    """
    from sbmlsim.fit.petab_v2.likelihood import NOISE_PLACEHOLDER, default_sigma

    section = want.get("problem")
    if not isinstance(section, Mapping):
        return want
    document = section.get("problem")
    if not isinstance(document, Mapping):
        return want
    scales: dict[int, float] = {}
    mappings = []
    for k, mapping in enumerate(document["mappings"]):
        noise, data = mapping["noise"], mapping["data"]
        if (
            noise["declared"]
            or noise["formula"] != LEGACY_DEFAULT_NOISE
            or data["sd"] is not None
            or data["log_sd"] is not None
        ):
            mappings.append(mapping)
            continue
        s = default_sigma(data["y"])
        scales[k] = s
        noise = {
            **noise,
            "formula": NOISE_PLACEHOLDER,
            "placeholders": [NOISE_PLACEHOLDER],
            "placeholder_values": [[s] for _ in data["y"]],
        }
        mappings.append({**mapping, "noise": noise})
    if not scales:
        return want
    migrated = {**section, "problem": {**document, "mappings": mappings}}
    if document["settings"]["objective"] != "least_squares":
        # the rows of the residual vector: per training mapping its data
        # residuals, then its scale residuals, one each per measurement
        rows: dict[int, tuple[int, int, float]] = {}
        start = 0
        for k, mapping in enumerate(document["mappings"]):
            if mapping["kind"] != "training":
                continue
            n = len(mapping["data"]["y"])
            if k in scales:
                rows[k] = (start, n, scales[k])
            start += 2 * n
        if section.get("points"):
            migrated["points"] = [
                _point_with_default_noise(point, rows) for point in section["points"]
            ]
        if section.get("evaluation"):
            evaluation = section["evaluation"]
            migrated["evaluation"] = {
                **evaluation,
                "mappings": [
                    _evaluated_with_default_noise(mapping, scales[k])
                    if k in scales
                    else mapping
                    for k, mapping in enumerate(evaluation["mappings"])
                ],
            }
    return {**want, "problem": migrated}


def _finite(value: Any) -> float:
    """Get a number of a record, `nan` for one of no value."""
    x = number(value)
    return math.nan if x is None else x


def _point_with_default_noise(
    point: Mapping[str, Any], rows: Mapping[int, tuple[int, int, float]]
) -> Mapping[str, Any]:
    """Get a point of a record with the default noise of #920, see `_with_default_noise`.

    The cost is the half sum of the squares of the residuals minus the offset
    of the likelihood, which the recorded residuals and cost give.
    """
    if point["failed"] or not rows:
        return point
    recorded = np.array([_finite(r) for r in point["residuals"]])
    offset = 0.5 * np.sum(np.square(recorded)) - _finite(point["cost"])
    residuals = recorded.copy()
    jacobian = (
        [list(row) for row in point["jacobian"]] if point.get("jacobian") else None
    )
    for start, n, s in rows.values():
        for i in range(start, start + n):
            residuals[i] = recorded[i] / s
            if jacobian is not None:
                jacobian[i] = [_finite(value) / s for value in jacobian[i]]
        for i in range(start + n, start + 2 * n):
            residuals[i] = math.sqrt(recorded[i] ** 2 + 2.0 * math.log(s))
    cost = float(0.5 * np.sum(np.square(residuals)) - offset)
    return {
        **point,
        "residuals": residuals.tolist(),
        "jacobian": jacobian,
        "cost": cost,
    }


def _evaluated_with_default_noise(
    mapping: Mapping[str, Any], s: float
) -> Mapping[str, Any]:
    """Get the evaluation of a mapping with the default noise of #920.

    The weighted residuals are the normalized ones, `r / s`, and the cost of
    the normal noise of every measurement is `0.5 r^2 + 0.5 log(2 pi s^2)`.
    """
    weighted = [_finite(r) / s for r in mapping["residuals_weighted"]]
    cost = sum(0.5 * r * r + 0.5 * math.log(2.0 * math.pi * s * s) for r in weighted)
    return {**mapping, "residuals_weighted": weighted, "cost": cost}


#: the records written before the field `own_scale` of a parameter of
#: `fitproblem/1` (`problem_contract._own_scale`), whose documents carry it now:
#: for these records only, a fresh `own_scale: true` which the recorded parameter
#: has not is dropped before the comparison. Nothing else is: not in another
#: record, not a fresh `false` (the writer never writes one), not another field.
OWN_SCALE_EXEMPT: Final = {
    "gap_objective_placeholder": "frozen before the field: its parameters alpha "
    "and beta are on the linear scale of their own under a linear default, and "
    "the record has no fits and no starts the field would change",
    "likelihood_formula": "frozen before the field: its parameters alpha and beta "
    "are on the linear scale of their own under a linear default, and the record "
    "has no fits and no starts the field would change",
}


def _without_newer_fields(case: str, got: Any, want: Any) -> Any:
    """Get the document of a record of `OWN_SCALE_EXEMPT` without its newer field.

    Every parameter of the fresh document of such a record loses `own_scale`
    where it is `true` and the recorded parameter has no `own_scale`; the
    document of any other record is compared as it is.
    """
    if case not in OWN_SCALE_EXEMPT or not isinstance(got, Mapping):
        return got
    parameters = got.get("parameters")
    recorded = want.get("parameters") if isinstance(want, Mapping) else None
    if not isinstance(parameters, list) or not isinstance(recorded, list):
        return got
    stripped = []
    for k, parameter in enumerate(parameters):
        theirs = recorded[k] if k < len(recorded) else {}
        if parameter.get("own_scale") is True and "own_scale" not in theirs:
            parameter = {key: v for key, v in parameter.items() if key != "own_scale"}
        stripped.append(parameter)
    return {**got, "parameters": stripped}


#: the records of a prior whose density underflows in scipy at the recorded
#: points, which 0.57 scored with the penalty `PRIOR_PENALTY`: for these
#: records only, a residual which the record has as the penalty is compared
#: with the closed form of the log density of its prior (a normal prior
#: truncated at the bounds, `_normal_prior_row`), within `PRIOR_RTOL`, and
#: the cost of the point with the recorded cost corrected by that row; every
#: other residual by the rule of its field
PRIOR_UNDERFLOW_EXEMPT: Final = {
    "gap_objective_prior_unit": "the density of its prior at the recorded points "
    "(a normal prior of the mean 1.3 and the standard deviation 0.2 at 10, a "
    "score of 43.5) underflows in scipy, `exp(-946)`, which 0.57 scored with the "
    "penalty 1e3",
}

#: the residual of a prior whose density is zero in 0.57, see
#: `PRIOR_UNDERFLOW_EXEMPT`
PRIOR_PENALTY: Final = 1e3

#: the relative tolerance of the closed form of a prior row and of the cost
#: corrected by it, two orders of the same operations
PRIOR_RTOL: Final = 1e-12


def _normal_prior_row(document: Mapping[str, Any], index: int, value: float) -> float:
    """Get the residual of the normal prior of a parameter in closed form.

    `sqrt(c - 2 log p)` of the density of the normal prior truncated at the
    bounds of the parameter, with the offset `c` of the largest log density,
    at the mean, which sbmlsim-core evaluates in closed form.
    """
    parameter = document["parameters"][index]
    prior = parameter["prior"]
    if prior["distribution"] != "normal":
        raise ValueError(f"no closed form of the prior {prior}")
    mu, sigma = (float(v) for v in prior["parameters"])
    lower, upper = float(parameter["lower"]), float(parameter["upper"])

    def cdf(v: float) -> float:
        return 0.5 * math.erfc(-(v - mu) / (sigma * math.sqrt(2.0)))

    mass = cdf(upper) - cdf(lower)

    def log_density(v: float) -> float:
        z = (v - mu) / sigma
        return (
            -0.5 * z * z
            - math.log(sigma)
            - 0.5 * math.log(2.0 * math.pi)
            - math.log(mass)
        )

    offset = 2.0 * max(log_density(mu), 0.0) + 1.0
    return math.sqrt(offset - 2.0 * log_density(value))


def _compare_underflow(
    case: str, document: Mapping[str, Any], got: Any, want: Any, path: str
) -> tuple[Any, list[str]]:
    """Compare the rows of a prior which underflowed in 0.57, see `PRIOR_UNDERFLOW_EXEMPT`.

    Returns:
        The point of the current code with every such row and its cost the
        recorded ones, which the rules of the other fields compare, and the
        differences of the rows and of the cost from their closed form.
    """
    if case not in PRIOR_UNDERFLOW_EXEMPT or not isinstance(got, Mapping):
        return got, []
    found: list[str] = []
    residuals = list(got["residuals"])
    n_priors = sum(1 for p in document["parameters"] if p.get("prior"))
    first = len(want["residuals"]) - n_priors
    corrected = float(want["cost"])
    for k, value in enumerate(want["residuals"]):
        if number(value) != PRIOR_PENALTY or k < first:
            continue
        index = [i for i, p in enumerate(document["parameters"]) if p.get("prior")][
            k - first
        ]
        x = float(want["x"][index])
        closed = _normal_prior_row(document, index, x)
        ours = float(residuals[k])
        if abs(ours - closed) > PRIOR_RTOL * closed:
            found.append(
                f"{path}.residuals[{k}]: the prior row {ours} is not the closed form {closed}"
            )
        corrected += 0.5 * closed * closed - 0.5 * PRIOR_PENALTY * PRIOR_PENALTY
        residuals[k] = value
    cost = float(got["cost"])
    if abs(cost - corrected) > PRIOR_RTOL * abs(corrected):
        found.append(
            f"{path}.cost: {cost} is not the recorded cost corrected by the closed "
            f"form of its prior rows, {corrected}"
        )
    return {**got, "residuals": residuals, "cost": want["cost"]}, found


def _compare_point(
    got: Any, want: Any, rules: Mapping[str, Rule], path: str
) -> list[str]:
    """Compare a point by the rules of its fields.

    A recorded point whose evaluation failed is compared by its flag and its
    infinite cost: sbmlsim-core fails with the residuals `1e3` where 0.57
    wrote `5 * y`.
    """
    if list(got) != list(want):
        return [f"{path}: other keys"]
    found: list[str] = []
    failed = bool(want["failed"])
    for key in got:
        if failed and key in ("residuals", "jacobian", "jacobian_of", "step"):
            continue
        if key == "jacobian":
            rule = rules[want["jacobian_of"]]
        elif key in ("residuals", "cost"):
            rule = rules["native"]
        else:
            # the point is the scale (`log10`) of a value of the model
            rule = rules["plain"]
        found += differences(got[key], want[key], rule, f"{path}.{key}")
    return found


#: the stops of a run of scipy of the record by the status sbmlsim-core stops
#: with alike, a budget of the run and no convergence
SCIPY_STOPS: Final[dict[str, str]] = {
    "Maximum number of iterations has been exceeded.": "MaxIter",
}


def _compare_run_settings(
    a: Mapping[str, Any], b: Mapping[str, Any], rules: Mapping[str, Rule], at: str
) -> list[str]:
    """Compare the start and the arguments of a run, see the README.

    The seed of a run of scipy (`seed`, the `rng` of its arguments) is none of
    sbmlsim-core, whose run of differential evolution draws from the stream
    of the seed of the fit advanced by its index, so it is not compared.
    """
    found = differences(a["start"], b["start"], rules["plain"], f"{at}.start")
    recorded = {k: v for k, v in b["arguments"].items() if k != "rng"}
    found += differences(a["arguments"], recorded, rules["plain"], f"{at}.arguments")
    return found


def _stopped_alike(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether a run did not converge where its recorded run did not, at a budget."""
    return (
        not b["success"]
        and not a["success"]
        and SCIPY_STOPS.get(b["message"]) == a["status"]
    )


def _compare_fits(
    got: Any, want: Any, rules: Mapping[str, Rule], compare_x: bool
) -> list[str]:
    if want is None or len(got) != len(want):
        return ["fits: other fits"]
    found: list[str] = []
    for fit, (ours, theirs) in enumerate(zip(got, want, strict=True)):
        path = f"fits[{fit}]"
        for key in ("name", "algorithm", "size", "seed", "settings"):
            found += differences(
                ours[key], theirs[key], rules["plain"], f"{path}.{key}"
            )
        if len(ours["runs"]) != len(theirs["runs"]):
            found.append(f"{path}.runs: other length")
            continue
        for k, (a, b) in enumerate(zip(ours["runs"], theirs["runs"], strict=True)):
            at = f"{path}.runs[{k}]"
            found += _compare_run_settings(a, b, rules, at)
            if a["success"] != b["success"] and not _stopped_alike(a, b):
                found.append(f"{at}: success {a['success']} != {b['success']}")
            compared = [("cost", rules["fit_cost"])]
            if compare_x:
                compared.append(("x", rules["fit_x"]))
            for key, rule in compared:
                found += differences(a[key], b[key], rule, f"{at}.{key}")
    return found


#: the oracles of the ridge of `hctz_pk`, copies of the ones of sbmlsim-core
#: (`crates/fitproblem/tests/data/hctz_pk_second_start.json` and
#: `testdata/fit/analyses/hctz_pk_profile_nudged.json`): scipy's runs of the
#: second start of `lsq_linear`, `lsq_soft_l1` and `lsq_arctan` and the profiles
#: of `KI__HCTZEX_k` from the start and the parameter set moved by small offsets
RIDGE_DIR: Final = FIXTURES / "ridge"


def ridge_tolerance(fits: Sequence[Mapping[str, Any]]) -> float:
    """Get the tolerance of a cost on the ridge of a record, see the README.

    Twice the largest relative spread of the costs of the two runs of one
    recorded fit which both end on the ridge (a spread below one percent).
    """
    spreads = []
    for fit in fits:
        costs = [float(run["cost"]) for run in fit["runs"]]
        if len(costs) != 2:
            continue
        spread = abs(costs[0] - costs[1]) / min(costs)
        if spread < 1e-2:
            spreads.append(spread)
    if not spreads:
        raise ValueError("no fit of the record has two runs on its ridge")
    return 2.0 * max(spreads)


def _compare_ridge_fits(got: Any, want: Any, rules: Mapping[str, Rule]) -> list[str]:
    """Compare the seeded fits of a record whose cost has a ridge, see the README.

    The definition, the starts and the arguments of every run as in
    `_compare_fits`; every run converged (or stopped as its recorded run did,
    at the `maxiter` of its arguments) and ends no higher than its start;
    the best run of every fit within the tolerance of the ridge of the
    recorded best; a run within that tolerance of its recorded run, or, a run
    which ends elsewhere, within the costs of scipy's runs from its start moved
    by small offsets (`RIDGE_DIR`), widened by the tolerance.
    """
    if want is None or len(got) != len(want):
        return ["fits: other fits"]
    tolerance = ridge_tolerance(want)
    nudged = json.loads(
        (RIDGE_DIR / "hctz_pk_second_start.json").read_text(encoding="utf-8")
    )
    from scripts.native_oracles import read

    # the runs of scipy of `lsq_cauchy` from the second start moved, with the
    # residuals of the native engine (`native_oracles._cauchy_second_start`)
    cauchy = read("hctz_pk_cauchy_second_start")
    moved = {
        fit["name"]: (fit["start"], [float(run["cost"]) for run in fit["runs"]])
        for fit in (*nudged["fits"], cauchy)
    }
    found: list[str] = []
    for fit, (ours, theirs) in enumerate(zip(got, want, strict=True)):
        path = f"fits[{fit}]"
        for key in ("name", "algorithm", "size", "seed", "settings"):
            found += differences(
                ours[key], theirs[key], rules["plain"], f"{path}.{key}"
            )
        if len(ours["runs"]) != len(theirs["runs"]):
            found.append(f"{path}.runs: other length")
            continue
        costs = [float(run["cost"]) for run in ours["runs"]]
        recorded = [float(run["cost"]) for run in theirs["runs"]]
        if abs(min(costs) - min(recorded)) > tolerance * min(recorded):
            found.append(
                f"{path}: the best cost {min(costs)} is not within {tolerance:.3g} "
                f"of the recorded {min(recorded)}"
            )
        for k, (a, b) in enumerate(zip(ours["runs"], theirs["runs"], strict=True)):
            at = f"{path}.runs[{k}]"
            found += _compare_run_settings(a, b, rules, at)
            cost = float(a["cost"])
            # converged, or stopped where its recorded run stopped, e.g. at the
            # `maxiter` of a differential evolution which its arguments give
            if not a["success"] and not _stopped_alike(a, b):
                found.append(f"{at}: did not converge, {a['message']}")
            if a.get("start_cost") is not None and cost > float(a["start_cost"]):
                found.append(
                    f"{at}: the cost {cost} is above its start {a['start_cost']}"
                )
            want_cost = float(b["cost"])
            if abs(cost - want_cost) <= tolerance * want_cost:
                continue
            start, scipy = moved.get(ours["name"], (None, []))
            if start != b["start"] or not scipy:
                found.append(
                    f"{at}: the cost {cost} is not within {tolerance:.3g} of the "
                    f"recorded {want_cost}, and the record has no moved runs of its start"
                )
                continue
            low, high = min(scipy), max(scipy)
            if not low * (1.0 - tolerance) <= cost <= high * (1.0 + tolerance):
                found.append(
                    f"{at}: the cost {cost} is outside the costs of scipy's moved "
                    f"runs [{low}, {high}] widened by {tolerance:.3g}"
                )
    return found


def _compare_ridge_profile(got: Any, want: Any, rules: Mapping[str, Rule]) -> list[str]:
    """Compare the profile of a record whose cost has a ridge, see the README.

    The walked profile (`values`, `costs`, `paths`) of every parameter within
    the envelope of the profiles from the parameter set moved by small offsets
    (`RIDGE_DIR`), point for point, widened by `FIT_X_RTOL` of the field; the
    other fields by the rule of a profile.
    """
    nudged = json.loads(
        (RIDGE_DIR / "hctz_pk_profile_nudged.json").read_text(encoding="utf-8")
    )
    walked = ("values", "costs", "paths")
    found: list[str] = []
    profiles = got["result"]["profiles"]
    for pid, profile in profiles.items():
        at = f"analyses.profile.result.profiles.{pid}"
        for key in walked:
            runs = [np.asarray(run[key], dtype=float) for run in nudged["runs"]]
            ours = np.asarray(profile[key], dtype=float)
            if any(run.shape != ours.shape for run in runs):
                found.append(f"{at}.{key}: another shape than the moved profiles")
                continue
            stacked = np.stack(runs)
            scale = float(np.nanmax(np.abs(stacked)))
            low = np.min(stacked, axis=0) - FIT_X_RTOL * scale
            high = np.max(stacked, axis=0) + FIT_X_RTOL * scale
            outside = np.argwhere((ours < low) | (ours > high))
            for index in outside[:8]:
                position = tuple(int(i) for i in index)
                found.append(
                    f"{at}.{key}{list(position)}: {ours[position]} outside "
                    f"[{low[position]}, {high[position]}]"
                )
    rest_got = _without_walked(got, walked)
    rest_want = _without_walked(want, walked)
    found += differences(rest_got, rest_want, rules["profile"], "analyses.profile")
    return found


def _without_walked(section: Any, walked: Sequence[str]) -> Any:
    """Get a section of a profile without the walked profiles."""
    copied = json.loads(json.dumps(section))
    for profile in copied["result"]["profiles"].values():
        for key in walked:
            profile.pop(key, None)
    return copied


def _compare_analyses(
    got: Any, want: Any, rules: Mapping[str, Rule], ridge: bool = False
) -> list[str]:
    if want is None or list(got) != list(want):
        return ["analyses: other keys"]
    found: list[str] = []
    for key in got:
        if key == "profile" and got[key] is not None:
            # the record walked its profile in the python of sbmlsim 0.57,
            # which sbmlsim-core walks now: the place is not compared
            place = got[key]["result"].get("profiles_of")
            recorded = (want.get(key) or {}).get("result", {}).get("profiles_of")
            if place not in ("engine", recorded):
                found.append(f"analyses.profile: walked in '{place}'")
            got = {**got, key: _without_place(got[key])}
            want = {**want, key: _without_place(want[key])}
        if key == "profile" and ridge:
            found += _compare_ridge_profile(got[key], want[key], rules)
            continue
        if key == "profile":
            rule = rules["profile"]
        elif key in SENSITIVITY_ANALYSES:
            rule = rules["sensitivity_analyses"]
        else:
            rule = rules["analyses"]
        if key == "metrics":
            from scripts import native_oracles

            # CVODES 0.94.0 bounds its first step by the stop time. Compare
            # HCTZ to the frozen trajectory using the measured native C error
            # per column (as in sbmlsim-core's converged_field_differences).
            errors = native_oracles.read("hctz_metric_errors") if ridge else {}
            for table in got[key]:
                ours = _columns(got[key][table])
                theirs = _columns(want[key][table])
                if list(ours) != list(theirs):
                    found.append(f"analyses.metrics.{table}: other columns")
                    continue
                for column, values in theirs.items():
                    error = errors.get(table, {}).get(column, 0.0)
                    scale = _scale(values)
                    tolerance = rule["rtol"]
                    if error and scale:
                        tolerance = max(tolerance, min(100 * error / scale, 1e-3))
                    found += differences(
                        ours[column],
                        values,
                        {**rule, "rtol": tolerance},
                        f"analyses.metrics.{table}.{column}",
                        scale,
                    )
            continue
        found += differences(got[key], want[key], rule, f"analyses.{key}")
    return found


def _without_place(section: Any) -> Any:
    """Get a section of a profile without where it was walked."""
    if section is None:
        return None
    copied = json.loads(json.dumps(section))
    copied["result"].pop("profiles_of", None)
    return copied


def _columns(table: Mapping[str, Any]) -> dict[str, list[Any]]:
    """Get a table of the metrics by its columns, each compared on its own scale."""
    columns = list(table["columns"])
    if len(set(columns)) != len(columns):
        raise ValueError(f"a table of the metrics has a column twice: {columns}")
    return {
        column: [row[k] for row in table["rows"]] for k, column in enumerate(columns)
    }


def check(out: Path, names: Sequence[str] | None = None) -> list[str]:
    """Write the fixtures into `out` and compare them with the committed record."""
    write(out, names)
    found: list[str] = []
    for path in sorted(out.glob("*.json")):
        committed = FIXTURES / path.name
        if not committed.exists():
            found.append(f"{path.name}: no committed record")
            continue
        got = json.loads(path.read_text(encoding="utf-8"))
        want = json.loads(committed.read_text(encoding="utf-8"))
        from scripts.native_oracles import native_fit_reference

        found += [f"{path.name}: {d}" for d in compare(got, native_fit_reference(want))]
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Write or check the fixtures, see the module.

    Args:
        argv: the arguments, the ones of the command line by default.

    Returns:
        The exit code, 1 for a check which found a difference.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--core-testdata", type=Path, default=None)
    parser.add_argument(
        "--sections", default=",".join(SECTIONS), help="the sections, all without"
    )
    parser.add_argument("cases", nargs="*", help="the cases, every case without")
    args = parser.parse_args(argv)
    if args.check:
        with tempfile.TemporaryDirectory() as directory:
            found = check(Path(directory), args.cases or None)
        for line in found:
            print(line)
        return 1 if found else 0
    if args.out is None:
        parser.error("--out is required without --check")
    core = None if args.core_testdata is None else args.core_testdata.expanduser()
    sections = tuple(args.sections.split(","))
    for path in write(args.out, args.cases or None, sections, core):
        print(f"{path.stat().st_size:>9}  {path}")
    return 0


if __name__ == "__main__":
    # the studies of the cases are named by their module, which is
    # `scripts.fit_fixtures` and not `__main__` however the script runs
    sys.path.insert(0, str(ROOT))
    from scripts import fit_fixtures

    sys.exit(fit_fixtures.main())
