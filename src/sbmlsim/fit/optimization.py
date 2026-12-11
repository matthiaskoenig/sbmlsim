"""Optimization of parameter fitting problem."""

import logging
import numbers
from collections import defaultdict
from collections.abc import (
    Callable,
    Generator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import scipy

from sbmlsim.console import console
from sbmlsim.engine import CORE, check_removed, core_module, import_core
from sbmlsim.experiment import ExperimentRunner, SimulationExperiment
from sbmlsim.fit.core_problem import DERIVE, core_call, document_problem
from sbmlsim.fit.derived import (
    DerivedChanges,
    GroupDerivedChanges,
    describe,
    group_parameters,
    hook_summaries,
    resolve_derived_changes,
)
from sbmlsim.fit.error_model import (
    ErrorGroup,
    ErrorModel,
    MappingNoise,
    error_groups,
    estimated_groups,
    group_id,
    noise_model,
    noise_parameter_ids,
    sd_of_rows,
)
from sbmlsim.fit.helpers import _filters
from sbmlsim.fit.metrics import metadata_dict
from sbmlsim.fit.objects import (
    EXTERNAL_PREFIX,
    GSD_ERROR,
    UNUSED_KINDS,
    FitMapping,
    FitMappingCollection,
    FitParameter,
    MappingKind,
    NoiseFitParameter,
    NoiseModel,
    ObservableModel,
    describe_array,
)
from sbmlsim.fit.options import (
    CountWeightingType,
    DataAtChangeType,
    FitSettings,
    LossFunctionType,
    ObjectiveType,
    OptimizationAlgorithmType,
    ParameterScaleType,
    ResidualType,
    SamplingType,
    WeightingCurvesType,
    WeightingPointsType,
)
from sbmlsim.fit.parameter_mapping import ParameterMapping
from sbmlsim.fit.parameters import ParameterSet
from sbmlsim.fit.priors import JointPrior, check_prior_correlation
from sbmlsim.fit.problem_contract import fit_problem
from sbmlsim.fit.provenance import data_files
from sbmlsim.model import SBMLModel
from sbmlsim.model.model_sbml import IntegratorSetting
from sbmlsim.result.scan import TIME
from sbmlsim.serialization import ObjectJSONEncoder, to_json
from sbmlsim.simulation import ObservableKind, Scan, Simulation
from sbmlsim.simulation.definition import check_seed
from sbmlsim.simulation.scan import DimensionKind
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.observables import (
    compile_observables,
)
from sbmlsim.simulator.plan import (
    Plan,
    time_tolerance,
)
from sbmlsim.simulator.plans import compile_scan, simulation_plan
from sbmlsim.simulator.simulator import scan_point_plans
from sbmlsim.units import DimensionalityError, Quantity, UndefinedUnitError

if TYPE_CHECKING:
    from sbmlsim.uncertainty.covariance import Covariance

logger = logging.getLogger(__name__)


def _option_metadata(value: Any) -> Any:
    """Record optimizer options without serializing executable objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _option_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_option_metadata(v) for v in value]
    if isinstance(value, np.random.Generator):
        return {"generator_state": _option_metadata(value.bit_generator.state)}
    if callable(value):
        return {
            "callable": f"{getattr(value, '__module__', type(value).__module__)}."
            f"{getattr(value, '__qualname__', type(value).__qualname__)}"
        }
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}


def default_diff_step(relative_tolerance: float) -> float:
    """Get the relative step of the finite differences of the jacobian of a fit.

    A simulation is exact only to the relative tolerance of its integrator, so
    the residuals have a noise of about that size, and the step of a forward
    difference balances this error against the truncation error at the square
    root of the noise. The default of SciPy, the square root of the machine
    epsilon, is far below the noise: the jacobian is noise, and the optimizer
    stops next to its start.

    Args:
        relative_tolerance: relative tolerance of the integrator of the fit.

    Returns:
        The step, relative to the parameters in the space the optimizer
        searches.
    """
    return float(np.sqrt(relative_tolerance))


#: the tolerances `ftol`, `xtol` and `gtol` of scipy's least squares, its
#: default, the floor of `default_tolerance`
LEAST_SQUARES_TOLERANCE = 1e-8

#: the population of differential evolution per parameter, the default of a
#: fit; scipy's default is 15
DE_POPSIZE = 5

#: `polish` of differential evolution: the best member is polished by a least
#: squares optimization of the residuals, the default of a fit and the polish
#: sbmlsim-core runs (`False` is none)
LEAST_SQUARES_POLISH = "least_squares"

#: the status of a run of sbmlsim-core which the caller stopped, e.g. an
#: interrupt of the fit: the run did not finish and is no run of the fit
STOPPED = "UserRequested"

#: the defaults of the optimizers of sbmlsim-core which `optimizer_arguments`
#: does not set, the ones of scipy it runs, which a run records
OPTIMIZER_DEFAULTS: dict[OptimizationAlgorithmType, dict[str, Any]] = {
    OptimizationAlgorithmType.LEAST_SQUARE: {
        "method": "trf",
        "jac": "2-point",
        "loss": "linear",
        "x_scale": 1.0,
    },
    OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION: {
        "strategy": "best1bin",
        "maxiter": 1000,
        "tol": 0.01,
        "atol": 0.0,
        "mutation": [0.5, 1.0],
        "recombination": 0.7,
        "init": "latinhypercube",
    },
}


def fit_seed(seed: int | None) -> int:
    """Get the seed of a fit, a seed of 64 bits drawn for `None`.

    sbmlsim-core draws the start values and the populations of a fit from the
    streams of one seed, so a fit without a seed draws one, which is not
    reproducible.
    """
    if seed is None:
        return int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise ValueError(f"The seed of a fit is a non-negative integer, not {seed!r}.")
    return int(seed)


def optimizer_options(
    algorithm: OptimizationAlgorithmType, kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Get the arguments of the optimizer of a fit as sbmlsim-core takes them.

    The arguments of scipy by their names as values of JSON: an array, e.g.
    the `x_scale` of every parameter, is a list, and a number of numpy a
    number. An argument which is a function of python, e.g. a `jac` or a
    `polish` of the caller, is none an optimizer of sbmlsim-core runs.

    Raises:
        ValueError: for an argument which is a function, naming it.
    """
    options: dict[str, Any] = {}
    for name, value in kwargs.items():
        if callable(value):
            raise ValueError(
                f"The arguments of the optimizer of the {algorithm.name} fit are "
                f"invalid: the argument '{name}' is a function of python, which "
                f"the optimizers of sbmlsim-core do not run."
            )
        options[str(name)] = _option_metadata(value)
    return options


def default_tolerance(relative_tolerance: float) -> float:
    """Get the tolerances `ftol`, `xtol` and `gtol` of the least squares of a fit.

    A simulation is exact only to the relative tolerance of its integrator, so
    the cost has a noise of about that size: scipy's default of `1e-8` below
    it only adds the steps which chase the noise. The tolerances are the
    relative tolerance of the integrator, at least the default of scipy. On
    the fits of the HCTZ example this took 13 to 27 % fewer evaluations to
    the same optima.

    Args:
        relative_tolerance: relative tolerance of the integrator of the fit.

    Returns:
        The tolerance.
    """
    return max(float(relative_tolerance), LEAST_SQUARES_TOLERANCE)


def run_indices(size: int, indices: Sequence[int] | None = None) -> list[int]:
    """Get the repeats of a fit which run, all of them by default.

    A fit draws the start values and the seeds of all its `size` repeats and
    runs the given ones of them, every one with its index, so a fit split into
    pieces of repeats gives the repeats of the whole fit.

    Args:
        size: number of repeats of the fit.
        indices: the repeats which run, all if `None`.

    Returns:
        The indices of the repeats which run, ascending: a fit returns its
        repeats in the order of their index.

    Raises:
        ValueError: if no index is given, if an index is no integer (a bool is
            none), or if an index is outside of `range(size)` or given twice.
    """
    if indices is None:
        return list(range(size))
    indices = list(indices)
    if not indices:
        raise ValueError(
            "The indices select no repeat, a fit runs at least one; `None` "
            "runs all repeats."
        )
    invalid = [
        k for k in indices if isinstance(k, bool) or not isinstance(k, numbers.Integral)
    ]
    if invalid:
        raise ValueError(f"The indices {invalid} are not integers.")
    selected = [int(k) for k in indices]
    outside = [k for k in selected if not 0 <= k < size]
    if outside:
        raise ValueError(
            f"The indices {outside} are not repeats of a fit of size {size}, "
            f"the indices are in 'range({size})'."
        )
    repeated = sorted({k for k in selected if selected.count(k) > 1})
    if repeated:
        raise ValueError(f"The indices {repeated} are given more than once.")
    return sorted(selected)


def _check_symbols(model: SBMLModel, observable: ObservableModel, name: str) -> None:
    """Check that the symbols of an observable model are selections of a model.

    Args:
        model: the model the observable is simulated with.
        observable: the observable model.
        name: name of the fit mapping, for the error.

    Raises:
        ValueError: if a symbol is not a selection of the model.
    """
    for symbol in observable.symbols:
        if not model.has_selection(symbol):
            raise ValueError(
                f"{name}: the symbol '{symbol}' of the observable "
                f"'{observable.formula}' is not a selection of the model, nor a "
                f"placeholder of the observable."
            )


def _noise_selections(
    model: SBMLModel, noise: NoiseModel | None, name: str
) -> tuple[str, ...]:
    """Get the symbols of a noise model which the simulation selects.

    A noise formula which is not valid math does not stop a fit, which does
    not use it; the log-likelihood reports it.

    Args:
        model: the model the noise is simulated with.
        noise: the noise model of the fit mapping.
        name: name of the fit mapping, for the warning.

    Returns:
        The selections, the other symbols are parameters of the noise model.
    """
    if noise is None:
        return ()
    try:
        symbols = noise.symbols
    except ValueError as err:
        logger.warning("%s: the noise model cannot be evaluated: %s", name, err)
        return ()
    return tuple(s for s in symbols if model.has_selection(s))


#: the relative tolerance within which a reference x of a mapping over a
#: dimension matches an end value of the dimension, the rounding of a unit
#: conversion of the reference into the unit of the model
END_RTOL = 1e-9

#: the share of the largest value of a curve up to which a value at the start of
#: the curve is `0`, the start of a collection, for the data read off a figure,
#: see `OptimizationProblem._warn_start_at_jump`
ZERO_OF_A_CURVE = 0.01


class ObservationKind(StrEnum):
    """What the observable of a fit mapping is, see `OptimizationProblem.initialize`.

    The kind is decided from the dimensions of the observable after its `sel`:
    a timecourse over the time (or another selection), a value per
    simulation of a plain simulation or of a scan with every dimension
    selected, or values over the one dimension of a scan which is left, which
    are matched to the reference data by the values of the dimension.
    """

    TIMECOURSE = "timecourse"
    SCALAR = "scalar"
    DIMENSION = "dimension"


@dataclass(frozen=True)
class _Observation:
    """The observable of a fit mapping, see `OptimizationProblem._observation_of`.

    Attributes:
        kind: the kind of the observable.
        x: the x of the observable, `None` for a value per simulation.
        y: the y of the observable, a selection, an observable output or the
            name of an observable model.
        x_unit: the unit of x in the model, `None` for a value per simulation.
        y_unit: the unit of y.
        dim: the dimension of the values over a dimension, else `None`.
        observed: whether y is an output of the observables of the
            experiment, which the simulation of its group evaluates.
        positions: the index of every point of the scan of the task the
            observable reads along every dimension, a row per point; `None`
            for a plain simulation.
        dim_values: the values of the target of x at the points, in the unit
            of the target in the model, for the values over a dimension.
    """

    kind: ObservationKind
    x: str | None
    y: str
    x_unit: str | None
    y_unit: str
    dim: str | None = None
    observed: bool = False
    positions: np.ndarray | None = None
    dim_values: np.ndarray | None = None


def _left_dimensions(scan: Scan | None, sel: dict[str, Any]) -> list[str]:
    """Get the dimensions of a scan which a selection does not fix to one label."""
    if scan is None:
        return []
    return [
        d.id
        for d in scan.dimensions
        if d.id not in sel or isinstance(sel[d.id], list | tuple | np.ndarray)
    ]


def _scan_positions(scan: Scan, sel: dict[str, Any]) -> np.ndarray:
    """Get the points of a scan which a selection selects, in C order.

    Returns:
        The index of every point along every dimension, a row per point; a
        dimension selected by labels has the points of the labels in their
        order, a dimension which is not selected all its points.
    """
    if not scan.dimensions:
        return np.zeros((1, 0), dtype=int)
    axes: list[np.ndarray] = []
    for dimension in scan.dimensions:
        labels = np.asarray(dimension.labels).tolist()
        if dimension.id not in sel:
            axes.append(np.arange(len(labels)))
            continue
        label = sel[dimension.id]
        wanted = (
            list(label) if isinstance(label, list | tuple | np.ndarray) else [label]
        )
        axes.append(np.array([labels.index(w) for w in wanted], dtype=int))
    grid = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in grid], axis=1)


@dataclass(frozen=True)
class MappingEvaluation:
    """The simulation of a fit mapping at its reference data.

    Attributes:
        prediction: the observable at every data point, as it is simulated.
    """

    prediction: np.ndarray


def _row_count_weights(
    counts: np.ndarray | None, mapping_id: str, mapping: FitMapping
) -> np.ndarray:
    """Get the count of every data point of a mapping as its weight.

    The weight of a mapping whose count differs per row under
    `CountWeightingType.ROW`: a data point which is the mean of `n` subjects
    has the variance `sigma^2 / n`, so `n` is its weight.

    Args:
        counts: the counts of the data points, after the points without a
            value were removed.
        mapping_id: the id of the mapping, `<experiment>.<mapping>`.
        mapping: the mapping.

    Returns:
        The counts as weights, a copy.

    Raises:
        ValueError: if a data point has no positive count.
    """
    if counts is None:
        raise ValueError(f"{mapping_id}: the data has no count of its rows.")
    weights = np.asarray(counts, dtype=float).copy()
    invalid = ~(np.isfinite(weights) & (weights > 0))
    if np.any(invalid):
        raise ValueError(
            f"{mapping_id}: the count '{mapping.reference.count_source}' weights "
            f"every data point of {mapping} with the count of its row "
            f"(count_weighting='row'), but the data points "
            f"{np.flatnonzero(invalid).tolist()} have the counts "
            f"{weights[invalid].tolist()}, which are no positive numbers. Give "
            f"them a count, give the mapping a 'weight' or weight the mapping "
            f"with its smallest count (count_weighting='smallest')."
        )
    return weights


def _sd_of_se(
    se: np.ndarray, counts: np.ndarray | None, y: np.ndarray, mapping: str
) -> np.ndarray:
    """Convert the standard errors of a mapping to standard deviations.

    The standard deviation of a data point is `SE * sqrt(count)`, with the
    count of its row, so that every error of a problem is a standard
    deviation. A row without a value has no error to convert.

    Args:
        se: the standard errors of the rows.
        counts: the counts of the rows, `None` without a count.
        y: the values of the rows.
        mapping: the key of the mapping, for the message.

    Returns:
        The standard deviations of the rows.

    Raises:
        ValueError: if a row with a value and a standard error has no count.
    """
    with_error = ~np.isnan(y) & np.isfinite(se) & (se != 0.0)
    valid = (
        np.zeros(se.shape, dtype=bool)
        if counts is None
        else np.isfinite(counts) & (counts > 0)
    )
    missing = np.flatnonzero(with_error & ~valid)
    if missing.size:
        raise ValueError(
            f"{mapping}: the standard error of the rows {missing.tolist()} cannot "
            f"be converted to a standard deviation without a count."
        )
    if counts is None:
        return se
    return se * np.sqrt(np.where(valid, counts, 1.0))


#: the residual of a measurement whose simulation or likelihood failed, the
#: `FAILED_RESIDUAL` of sbmlsim-core, see `OptimizationProblem.residuals`
LIKELIHOOD_FAILURE_RESIDUAL = 1e3


def _sanitized(values: Any, failed: bool) -> tuple[np.ndarray, bool]:
    """Get the residuals of an evaluation of sbmlsim-core and whether it failed.

    A residual which is not finite, e.g. of the half-life of a `PK` observable
    without a terminal phase or of a `Custom` observable which answers `NaN`,
    fails the evaluation as a failed integration does: it is the failure
    residual `LIKELIHOOD_FAILURE_RESIDUAL` and the cost is infinite, so an
    optimizer continues from it.
    """
    residuals = np.asarray(values, dtype=float)
    finite = np.isfinite(residuals)
    if finite.all():
        return residuals, bool(failed)
    return np.where(finite, residuals, LIKELIHOOD_FAILURE_RESIDUAL), True


def _given_start(
    mapping: FitMapping, x: Quantity, unit: Any, name: str
) -> float | None:
    """Get the start of the curve of a mapping in the unit of the x of the model.

    Args:
        mapping: the mapping, whose `start` is a quantity or a number in the
            unit of the x of its reference data.
        x: the x of the reference data, in the unit of the data.
        unit: the unit of the x of the observable.
        name: the name of the mapping in the messages.

    Returns:
        The start in `unit`, `None` for a mapping without one.

    Raises:
        ValueError: for a start of another dimension than the x.
    """
    if mapping.start is None:
        return None
    start = (
        mapping.start
        if isinstance(mapping.start, Quantity)
        else float(mapping.start) * x.units
    )
    try:
        return float(start.to(unit).magnitude)
    except DimensionalityError as err:
        raise ValueError(
            f"{name}: the start '{mapping.start}' of its curve is no x of the "
            f"unit '{unit}'."
        ) from err


def _curve_start(
    mapping: FitMapping, given: float | None, x: np.ndarray | None, name: str
) -> float:
    """Get the start of the curve of a mapping, see `FitMapping.start`.

    Args:
        mapping: the mapping.
        given: its start in the unit of the x of the model, `None` without.
        x: the times of the rows of the data with a value, the rows which the
            error model leaves out included, of a timecourse over the time;
            `None` for another mapping.
        name: the name of the mapping in the messages.

    Returns:
        The start, the smallest time of the data without one; `NaN` for a
        mapping which is no timecourse over the time or has no finite time.

    Raises:
        ValueError: for a start of a mapping which is no timecourse over the
            time, and a start which is not finite or after the data (beyond
            the resolution of the time, a start within it is the smallest
            time).
    """
    if x is None:
        if mapping.start is not None:
            raise ValueError(
                f"{name}: the start '{mapping.start}' is the start of the curve "
                "of a timecourse over the time, the mapping is none."
            )
        return float("nan")
    finite = x[np.isfinite(x)]
    smallest = float(np.min(finite)) if finite.size else float("nan")
    if given is None:
        return smallest
    # a start within the resolution of the time of the curve, see
    # `time_tolerance`, of its smallest time is that time
    largest = float(np.max(finite)) if finite.size else float("nan")
    tolerance = time_tolerance(min(given, smallest), largest)
    if not np.isfinite(given) or not given <= smallest + tolerance:
        raise ValueError(
            f"{name}: the start '{mapping.start}' of its curve is not at or "
            f"before the smallest time of its data, {smallest}."
        )
    return min(given, smallest)


def _log_sd_of_gsd(gsd: np.ndarray, y: np.ndarray, mapping: str) -> np.ndarray:
    """Get the standard deviations of the logarithm from geometric standard deviations.

    Args:
        gsd: the geometric standard deviations of the rows, factors of at
            least 1, `NaN` for a row without one.
        y: the values of the rows, geometric means.
        mapping: the key of the mapping, for the message.

    Returns:
        `log(gsd)`, `NaN` for a row without a geometric SD; a geometric SD of
        1 is no error, as an SD of 0 is none.

    Raises:
        ValueError: if a row with a value has a geometric SD below 1, or a
            row with a geometric SD has a value which is no positive number,
            which a geometric mean is.
    """
    with_error = ~np.isnan(y) & ~np.isnan(gsd)
    below = np.flatnonzero(with_error & ~(gsd >= 1.0))
    if below.size:
        raise ValueError(
            f"{mapping}: the geometric standard deviation of the rows "
            f"{below.tolist()} is below 1, it is a factor of at least 1."
        )
    negative = np.flatnonzero(with_error & ~(y > 0.0))
    if negative.size:
        raise ValueError(
            f"{mapping}: the rows {negative.tolist()} have a geometric standard "
            f"deviation, but their values are no positive geometric means."
        )
    with np.errstate(invalid="ignore"):
        return np.log(gsd)


def _sd_of_log_sd(log_sd: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Get the standard deviations of geometric means from the SD of their logarithm.

    The SD of a point is the one of a log-normal distribution with the
    coefficient of variation of the geometric SD, `sqrt(exp(log_sd**2) - 1)`
    (the geometric CV), around the geometric mean, so that the weights of
    the errors (`WeightingPointsType.ERROR_WEIGHTING`, the inverse of the
    coefficient of variation) and the residuals of a fit treat a geometric
    mean as a mean with that coefficient of variation.

    Args:
        log_sd: the standard deviations of the logarithms, `log(gsd)`.
        y: the geometric means.

    Returns:
        The standard deviations, in the unit of the means.
    """
    return np.abs(y) * np.sqrt(np.expm1(np.square(log_sd)))


def _at_start(x: Any, start: tuple[float, float]) -> np.ndarray:
    """Get whether the rows are at the start of their simulation.

    Args:
        x: the times of the rows in the time of the data.
        start: the start of the simulation in the time of the data and the
            tolerance of a time at it, see `OptimizationProblem._start_of_data`.
    """
    time, tolerance = start
    return np.abs(np.asarray(x, dtype=float) - time) <= tolerance


class OptimizationProblem(ObjectJSONEncoder):
    """Parameter optimization problem."""

    def __init__(
        self,
        opid: str,
        mapping_collections: list[FitMappingCollection],
        fit_parameters: list[FitParameter],
        base_path: Path | None = None,
        data_path: Path | Sequence[Path] | None = None,
        hybridizations: Sequence[DerivedChanges] | None = None,
        prior_correlation: Covariance | None = None,
        fixed_values: Mapping[str, float] | None = None,
        draw_seed: int | None = None,
    ):
        """Optimization problem.

        The problem must be pickable for parallelization !
        So initialize must be run to create the non-pickable instances.

        Args:
            opid: id for optimization problem.
            mapping_collections: the fit mappings of the problem.
            fit_parameters: the parameters of the fit.
            base_path: directory the models of the experiments are relative
                to.
            data_path: directory or directories of the data of the
                experiments.
            hybridizations: the derived changes of the problem, i.e. changes
                of a simulation which are calculated from the parameters of
                the fit, see `sbmlsim.fit.derived`. The hybridizations of the
                neural networks of a hybrid problem are what implements
                them. They are part of the definition and are pickled with
                it.
            prior_correlation: the correlation of the normal scores of the
                priors of some parameters, `Covariance.correlation` by their
                pids, which have a normal or a log-normal prior; the priors
                are independent without, see `sbmlsim.fit.priors`.
            fixed_values: the values the problem keeps fixed by the id of their
                entity in the model, in the units of the model, e.g. the
                fitted values of the adopted fits of the other subsets of a
                project (`sbmlsim.fit.project_fits.fixed_values`). They are
                pre-initialization changes of every simulation of a model
                which has the entity (`fixed_changes`), so the problem
                simulates them whatever value the model holds; a change of
                the model of an experiment and one of its simulation win over
                them, and a value of an entity which a parameter of the
                problem writes is left out, the parameter sets it.
            draw_seed: the seed of the draws of distrib in the initial
                assignments of the models, an integer in `[0, 2^64)`, which a
                problem of a model with draws needs; `None` without. The
                condition `i` of the problem draws from `child_seed(draw_seed,
                i)` of sbmlsim-core, the same at every evaluation, in every
                fit and in every analysis of the problem, whatever the `seed`
                of the starts of a fit; the seeds of the simulations of the
                experiments draw nothing in a fit.

        Raises:
            ValueError: if the problem has no parameters or two parameters of
                one id, or the priors do not take the correlation.
            TypeError: if a hybridization does not provide the derived
                changes.
        """
        super().__init__()
        self.opid: str = opid
        self.hybridizations: list[DerivedChanges] = list(hybridizations or [])
        for hybridization in self.hybridizations:
            if not isinstance(hybridization, DerivedChanges):
                raise TypeError(
                    f"'{opid}': the hybridization '{hybridization}' does not "
                    f"provide `sbmlsim.fit.derived.DerivedChanges`."
                )
        self.mapping_collections = []
        for collection in mapping_collections:
            if collection.exclude:
                logger.warning("FitMappingCollection excluded: %s", collection)
            else:
                self.mapping_collections.append(collection)
        if not fit_parameters:
            raise ValueError(
                f"'{opid}': an OptimizationProblem requires fit parameters, but "
                f"'{fit_parameters}' were given."
            )
        noise = [p.pid for p in fit_parameters if isinstance(p, NoiseFitParameter)]
        if noise:
            raise ValueError(
                f"'{opid}': the noise parameters {noise} are parameters of an error "
                f"model, which `initialize` adds; the start and the bounds of one "
                f"are the ones of its error model, `ErrorModel(bounds=..., "
                f"start=...)`."
            )
        pids = [p.pid for p in fit_parameters]
        if len(pids) > len(set(pids)):
            raise ValueError(
                f"'{opid}': duplicate fit parameters are not allowed: '{sorted(pids)}'."
            )
        # the problem owns its parameters: the start values, which `x0` sets,
        # and the other fields of one problem change neither the parameters
        # it was given nor another problem of the same definition; the values
        # of a parameter are immutable, a selector and a prior are shared
        self.parameters = [copy(p) for p in fit_parameters]
        #: the values the problem keeps fixed by entity, see `fixed_changes`
        written = {p.target_id for p in self.parameters}
        self.fixed_values: dict[str, float] = {
            target: float(value)
            for target, value in (fixed_values or {}).items()
            if target not in written
        }
        check_prior_correlation(self.parameters, prior_correlation)
        #: the correlation of the priors, see `sbmlsim.fit.priors`
        self.prior_correlation: Covariance | None = prior_correlation

        # parameter information
        self._set_parameters(self.parameters)

        # paths
        self.base_path = base_path
        self.data_path = data_path
        #: the name of the engine the models are loaded in and simulated
        #: with, the engine core, see `sbmlsim.fit.core_problem`
        self.engine: str = CORE
        #: the seed of the draws of distrib of the models, see `__init__`
        self.draw_seed: int | None = check_seed(draw_seed)
        #: the problem of sbmlsim-core which every evaluation runs on, built by
        #: `initialize`, see `core`
        self._core: Any = None
        #: the document `fitproblem/1` of the initialized problem, see `document`
        self._document: dict[str, Any] | None = None
        #: the problems of sbmlsim-core a fit runs on, by their threads and the
        #: start values of the parameters, see `_fit_handle`
        self._fit_handles: dict[tuple[Any, ...], Any] = {}

        # set in initialization
        self.runner: ExperimentRunner | None = None
        self.settings: FitSettings | None = None

        # whether the last evaluation of `residuals` failed
        self._last_evaluation_failed = False
        # the constant of the cost of the last evaluation of `residuals`, of a
        # likelihood and of the priors, `DocumentProblem.offset`
        self._cost_offset = 0.0
        # the prior of the parameters, see `_prior_residuals`
        self._prior: JointPrior | None = None
        self._reset_mappings()

    def _set_parameters(self, parameters: Sequence[FitParameter]) -> None:
        """Set the parameters of the fit with their ids, units, bounds and model values.

        The parameters are the ones of the definition followed by the noise
        parameters of the error models of an initialized problem, see
        `noise_parameters`.
        """
        self.parameters = list(parameters)
        self.pids = [p.pid for p in self.parameters]
        #: the unit of every parameter as the user defined it, `FitParameter.unit`
        #: (a unit of pint or with the unit ids of the model of its target,
        #: `None` for the unit of the model); `parameter_units` has the units of
        #: pint of the values
        self.punits = [p.unit for p in self.parameters]
        lb = [p.lower_bound for p in self.parameters]
        ub = [p.upper_bound for p in self.parameters]
        self.bounds = [lb, ub]
        self.xmodel: np.ndarray = np.empty(shape=(len(self.pids)))

    @property
    def model_parameters(self) -> list[FitParameter]:
        """Get the parameters of the definition, which write the models.

        They are the parameters of the fit but the noise parameters of the
        error models, which follow them, see `noise_parameters`.
        """
        return [p for p in self.parameters if not isinstance(p, NoiseFitParameter)]

    @property
    def noise_parameters(self) -> list[NoiseFitParameter]:
        """Get the estimated noise parameters of the error models of the problem.

        `initialize` adds them to the parameters of the fit, after the ones of
        the definition, one per parameter of the error model of a group of
        mappings with training data, in the order of the first
        mapping of the group, see `sbmlsim.fit.error_model`. sbmlsim-core
        estimates them as the noise parameters of the document of the
        problem, which joins them in this order.
        """
        return [p for p in self.parameters if isinstance(p, NoiseFitParameter)]

    def noise_pids(self, settings: FitSettings) -> list[str]:
        """Get the ids of the noise parameters the problem has with settings.

        The noise parameters which `initialize` adds with the settings, see
        `noise_parameters`, resolved from the fit mappings of the experiments
        alone: their error models, error groups, observed quantities and
        kinds. The experiments are created and give their fit mappings, which
        read what they read of the datasets (e.g. a column of counts), but no
        model is loaded or compiled and no simulator is created, so this is
        cheap where `initialize` is not, e.g. for the plan of the profiles of
        a fit.

        `initialize` refuses what this does not check, e.g. training data a
        log-normal noise does not take. The ids are in the order of
        `noise_parameters` but where `initialize` leaves out the evaluated
        mappings of data a log-normal noise does not take, which may move the
        first mapping of a group.

        Args:
            settings: the settings of the fit.

        Returns:
            The ids, `sigma_<role>__<group>`, none for a fit of least squares.

        Raises:
            ValueError: for a mapping which is no mapping of its experiment,
                and the errors of `sbmlsim.fit.error_model.error_groups`.
        """
        from sbmlsim.units import ureg as package_ureg

        if settings.objective is ObjectiveType.LEAST_SQUARES:
            return []
        mappings: list[MappingNoise] = []
        training: set[int] = set()
        experiments: dict[type[SimulationExperiment], dict[str, FitMapping]] = {}
        for collection in self.mapping_collections:
            if collection.kind in UNUSED_KINDS:
                continue
            cls = collection.experiment_class
            if cls not in experiments:
                experiment = cls(
                    base_path=self.base_path,
                    data_path=self.data_path,
                    ureg=package_ureg,
                )
                experiments[cls] = experiment.fit_mappings()
            defined = experiments[cls]
            for mapping_id in collection.mappings or list(defined):
                if mapping_id not in defined:
                    raise ValueError(
                        f"'{self.opid}': the mapping '{mapping_id}' is no fit "
                        f"mapping of the experiment '{cls.__name__}', which has "
                        f"{sorted(defined)}."
                    )
                mapping = defined[mapping_id]
                observable = mapping.observable.y
                if collection.kind is MappingKind.TRAINING:
                    training.add(len(mappings))
                mappings.append(
                    MappingNoise(
                        name=f"{cls.__name__}.{mapping_id}",
                        model=mapping.error_model,
                        group=mapping.error_group,
                        observable=(
                            observable.index
                            if mapping.observable_model is not None
                            else observable.selection
                        ),
                        own_noise=mapping.noise is not None,
                    )
                )
        groups = error_groups(mappings, settings.error_model, self.opid)
        return noise_parameter_ids(groups, estimated_groups(groups, training))

    @property
    def error_groups(self) -> list[ErrorGroup]:
        """Get the error groups whose noise the fit estimates, with their observables.

        A group of an error model with noise parameters, in the order of its
        parameters (`noise_parameters`), with the experiment and the observed
        quantity of every mapping of the group, training and evaluated; the
        result of the fit stores them, so a run over the draws of the fit
        finds the noise of the observations of a curve, see
        `sbmlsim.fit.error_model.FittedNoise`. Empty before `initialize` and
        for a problem without error models.
        """
        observables: dict[str, list[tuple[str, str]]] = {}
        kinds: dict[str, tuple[str, str]] = {}
        for k, error_model in enumerate(self.error_models):
            if error_model is None:
                continue
            model, name = error_model
            gid = group_id(name)
            kinds[gid] = (name, model.kind)
            observable = (self.experiment_keys[k], self.yid_observable[k])
            seen = observables.setdefault(gid, [])
            if observable not in seen:
                seen.append(observable)
        order = list(dict.fromkeys(p.group for p in self.noise_parameters))
        return [
            ErrorGroup(
                group=gid,
                name=kinds[gid][0],
                kind=kinds[gid][1],
                observables=tuple(observables[gid]),
            )
            for gid in order
        ]

    def files(self) -> list[Path]:
        """Get the files a fit of the problem reads, the models and the data.

        The models are the SBML files of the experiments, the data are the files
        below `data_path` without python code and caches (`data_files`). An
        uninitialized problem is initialized first, with the settings of the
        problem or the default settings.

        Returns:
            The sorted paths of the files.
        """
        if not self.is_initialized:
            self.initialize(self.settings if self.settings else FitSettings())
        paths: set[Path] = set()
        if self.runner is not None:
            for experiment in self.runner.experiments.values():
                for model in experiment._models.values():
                    if model.source.path is not None:
                        paths.add(Path(model.source.path).resolve())
        data_path = self.data_path
        if data_path is not None:
            roots = [data_path] if isinstance(data_path, (str, Path)) else data_path
            paths.update(data_files(map(Path, roots)))
        return sorted(paths)

    @property
    def x0(self) -> list[float | None]:
        """Current start values of the parameter definitions.

        The start of a noise parameter is the one of its error model again
        after `initialize`, which adds the noise parameters anew.
        """
        return [p.start_value for p in self.parameters]

    @x0.setter
    def x0(self, values: Sequence[float | None]) -> None:
        """Update start values without retaining a competing vector."""
        if len(values) != len(self.parameters):
            raise ValueError("One start value per fit parameter is required.")
        for parameter, value in zip(self.parameters, values, strict=True):
            parameter.start_value = value

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the definition of the problem, not its resolved data.

        An initialized problem holds the experiment runner with the models and
        the unit registry, which cannot be pickled. A problem which is
        unpickled initializes itself again, so what it needs is the
        definition: a pickled problem is uninitialized, whether the original
        was initialized or not.
        """
        fresh = OptimizationProblem(
            opid=self.opid,
            mapping_collections=self.mapping_collections,
            fit_parameters=self.model_parameters,
            base_path=self.base_path,
            data_path=self.data_path,
            hybridizations=self.hybridizations,
            prior_correlation=self.prior_correlation,
            fixed_values=self.fixed_values,
            draw_seed=self.draw_seed,
        )
        return fresh.__dict__

    def _reset_mappings(self) -> None:
        """Reset the data collected for the fit mappings.

        The data of the mappings is collected in `initialize`, which can be called
        more than once, e.g., to run an optimization and to analyze it afterwards.
        """
        self.experiment_keys: list[str] = []
        self.mapping_keys: list[str] = []
        self.mapping_kinds: list[MappingKind] = []
        #: the metadata of every mapping by field, `MappingMetaData.to_dict`
        #: with the values as strings, empty for a mapping without metadata
        self.mapping_metadata: list[dict[str, str]] = []
        # the collection of `mapping_collections` every mapping comes from
        self.collection_indices: list[int] = []
        #: the x of the observable of every mapping: the time (or another
        #: selection) of a timecourse, `<dimension>.<target>` of values over a
        #: dimension, `None` for a value per simulation
        self.xid_observable: list[str | None] = []
        self.yid_observable: list[str] = []
        #: the unit of the x of every mapping in the model, `None` for a value
        #: per simulation
        self.x_units: list[str | None] = []
        #: the unit of the y of every mapping in the model
        self.y_units: list[str] = []
        #: the kind of the observable of every mapping, see `ObservationKind`
        self.observation_kinds: list[ObservationKind] = []
        #: the dimension of every mapping of values over a dimension, `None`
        #: for the other kinds
        self.observation_dims: list[str | None] = []
        self.x_references: list[Any] = []
        #: the x of the rows of every mapping which its error model left out
        #: (`ErrorModel.on_nonpositive`, `ErrorModel.on_predose`), empty for
        #: none
        self.x_left_out: list[np.ndarray] = []
        #: the start of the curve of every timecourse over the time, in the
        #: time of `x_references`: `FitMapping.start`, else the smallest time
        #: of its data before the rows its error model leaves out; `NaN` for
        #: the other mappings, see `_first_after`
        self.curve_starts: list[float] = []
        # whether a mapping has a start of its own, `FitMapping.start`
        self.mapping_starts: list[bool] = []
        #: whether every evaluated mapping keeps the noise of its errors since
        #: its error model would leave out every row
        self._keeps_noise_of_errors: list[bool] = []
        #: the rows before the first dose of a value > 0 which a first
        #: initialization kept, by the index of the mapping: the name of the
        #: mapping, the rows in its data and their positions in its reference,
        #: see `_predose_zeros_at_start`
        self._predose_candidates: dict[int, tuple[str, np.ndarray, np.ndarray]] = {}
        self.y_references: list[Any] = []
        #: the error of every data point as a standard deviation, see
        #: `y_errors_type`
        self.y_errors: list[Any] = []
        #: the error the data of every mapping has: `SD` for a standard
        #: deviation or a standard error, `GSD_ERROR` for a geometric standard
        #: deviation (#403), whose SD is the one of a log-normal distribution
        #: with the coefficient of variation of the geometric SD,
        #: `y * sqrt(exp(log(gsd)**2) - 1)`, `None` without errors
        self.y_errors_type: list[str | None] = []
        #: the standard deviation of the logarithm of every data point,
        #: `log(gsd)`, of a mapping of geometric standard deviations, `None`
        #: for the other mappings; its noise is log-normal, see
        #: `sbmlsim.fit.petab_v2.likelihood.default_noise_model`
        self.y_errors_log: list[np.ndarray | None] = []
        #: the count of every data point, the number of subjects, `None` for a
        #: mapping without a count, see `FitDataInitialized.count`
        self.y_counts: list[np.ndarray | None] = []
        #: which errors of `y_errors` the data has, `None` for a mapping without
        #: errors: a zero or missing error of a point is filled with the
        #: largest error of the mapping for the weights, but it is no standard
        #: deviation of the point, see `FitMetrics.datapoints_df`
        self.y_errors_measured: list[np.ndarray | None] = []
        #: the noise model of every mapping, `None` for a mapping without one,
        #: see `sbmlsim.fit.petab_v2.likelihood`
        self.noise_models: list[NoiseModel | None] = []
        #: the error model and the id of the error group of every mapping whose
        #: noise is the one of an error model (`group_id`, the group of its
        #: noise parameters), `None` for every other mapping, see
        #: `sbmlsim.fit.error_model`
        self.error_models: list[tuple[ErrorModel, str] | None] = []
        #: the values of a parameter set which the problem does not use and
        #: which `bind_parameter_set` has named, so a propagation which binds
        #: a set per draw says it once (#641)
        self._named_extras: set[tuple[str, ...]] = set()
        #: the observable model of every mapping, `None` for a mapping which
        #: observes a selection, with the placeholder values of the data which
        #: is fitted
        self.observable_models: list[ObservableModel | None] = []
        #: the symbols of the noise model of every mapping which the
        #: simulation selects, see `evaluations`
        self.noise_selections: list[tuple[str, ...]] = []
        # total weights for points (data points and curve weights)
        self.weights: list[Any] = []
        self.weights_points: list[Any] = []  # weights for data points based on errors
        self.weights_curves: list[Any] = []  # user defined weights per mapping/curve
        #: the count of every data point as its weight, for a mapping whose
        #: count differs per row and weights it under the weighting
        #: `WeightingCurvesType.MAPPING` with `CountWeightingType.ROW`, `None`
        #: for every other mapping, whose curve weight has its count; the
        #: weight of a point is `weights_curves * weights_points * weights_counts`,
        #: see `point_weights`
        self.weights_counts: list[np.ndarray | None] = []
        #: whether the weight of every mapping in the weighted least squares
        #: under the weighting `WeightingCurvesType.MAPPING` is a count which
        #: differs per row, weighted as `FitSettings.count_weighting` says:
        #: in its points with a value for `row` (`weights_counts`), in all its
        #: rows for `smallest`, see `FitMapping.count_differs`
        self.counts_differ: list[bool] = []

        self.models: list[Any] = []
        #: the simulation of every mapping with the changes of its model, see
        #: `initialize`
        self.simulations: list[Simulation] = []
        #: the pre-initialization changes of every simulation as defined, the
        #: values of the parameters replace them in an evaluation
        self.defined_changes: list[dict[str, Any]] = []
        #: the plan of the simulation of every group, see `_compile_plans`
        self.plans: list[Plan] = []
        #: the scan of the task of every mapping, `None` for a simulation
        self.scans: list[Scan | None] = []
        #: the simulation and the scan of every task, see `_simulation_of`
        self._simulation_cache: dict[
            tuple[str, str, str], tuple[Simulation, Scan | None]
        ] = {}
        #: the start of every simulation in the time of the data and its
        #: tolerance, see `_start_of_data`
        self._data_starts: dict[tuple[int, int], tuple[float, float]] = {}
        #: the points of the scan of every mapping, see `_Observation`
        self._positions: list[np.ndarray | None] = []
        #: the values of the dimension of every mapping of values over a
        #: dimension, at the points of its group, see `_Observation`
        self._dimension_values: list[np.ndarray | None] = []
        #: whether the y of every mapping is an output of the observables of
        #: its experiment
        self._observed: list[bool] = []
        #: target, index into the parameter vector and factor into the unit
        #: of the target in the model, of every parameter of a group
        self._group_targets: list[list[tuple[str, int, float]]] = []
        #: the change whose state before it every data point of a timecourse
        #: over the time takes, its index into `Plan.change_times` of the one
        #: point of its group, `-1` for a point which takes the state after
        #: it or is at no change; `None` for the other mappings and with
        #: `DataAtChangeType.AFTER`, see `_first_after`
        self._before_change: list[np.ndarray | None] = []
        self.selections: list[Any] = []
        #: id of the model and of the simulation of every mapping in its
        #: experiment
        self.model_keys: list[str] = []
        self.simulation_keys: list[str] = []
        #: the derived changes of every simulation group with the values of
        #: the model they read, see `_group_derived_changes`
        self.group_derived: list[GroupDerivedChanges] = []
        # indices of the mappings which share a simulation, see `_group_mappings`
        self.mapping_groups: list[list[int]] = []
        #: which parameter writes which entity in which simulation, resolved
        #: by `initialize`, see `sbmlsim.fit.parameter_mapping`
        self.parameter_mapping: ParameterMapping | None = None

    def indices(self, kind: MappingKind | None = None) -> list[int]:
        """Get the indices of the fit mappings of a kind.

        Args:
            kind: kind of the mappings, all mappings if `None`.

        Returns:
            Indices into the resolved data of the mappings.
        """
        if kind is None:
            return list(range(len(self.mapping_keys)))
        return [k for k, mk in enumerate(self.mapping_kinds) if mk is kind]

    @property
    def training_indices(self) -> list[int]:
        """Indices of the fit mappings which are fitted."""
        return self.indices(MappingKind.TRAINING)

    @property
    def validation_indices(self) -> list[int]:
        """Indices of the fit mappings which are only evaluated."""
        return self.indices(MappingKind.VALIDATION)

    @property
    def outlier_indices(self) -> list[int]:
        """Indices of the fit mappings whose data a fit dropped as unusable."""
        return self.indices(MappingKind.OUTLIER)

    def mapping_counts(self) -> dict[MappingKind, int]:
        """Get the number of resolved fit mappings per kind."""
        return {
            kind: len(self.indices(kind)) for kind in MappingKind if self.indices(kind)
        }

    def start_before_data(self, k: int) -> float | None:
        """Get the start of the curve of a mapping where it is before its data.

        The start of a timecourse over the time (`curve_starts`) is the time of
        the dose or of the collection the curve starts at, `FitMapping.start`,
        else the smallest time of the data before the rows its error model
        leaves out. The document of the problem and the PEtab export carry it
        only where it is before the smallest time of the data, which is the
        start without it.

        Args:
            k: index of the fit mapping.

        Returns:
            The start, in the time of `x_references`; `None` for a start at the
            smallest time of the data and a mapping which is no timecourse over
            the time.
        """
        start = self.curve_starts[k]
        times = np.asarray(self.x_references[k], dtype=float)
        finite = times[np.isfinite(times)]
        if np.isnan(start) or not finite.size or start >= np.min(finite):
            return None
        return float(start)

    def times_before_changes(self, k: int) -> np.ndarray:
        """Get the times of the data of a mapping compared before a change.

        A data point of a timecourse over the time whose time is the time of
        a change after the start of its simulation, up to the resolution of
        the time (`sbmlsim.simulator.plan.time_tolerance`), is compared with
        the state before the change, except the first point of the curve,
        see `FitSettings.data_at_change`.

        Args:
            k: index of the fit mapping.

        Returns:
            The times of the reference data which are compared with the state
            before a change, in the time of the data; empty for a mapping
            which is no timecourse over the time and with
            `DataAtChangeType.AFTER`.

        Raises:
            ValueError: if the problem is not initialized.
        """
        if not self.is_initialized:
            raise ValueError(
                f"'{self.opid}': the times of the data require the resolved "
                f"mappings, call `initialize(settings)` first."
            )
        before_change = self._before_change[k]
        if before_change is None:
            return np.empty(0)
        return np.asarray(self.x_references[k], dtype=float)[before_change >= 0]

    @property
    def is_initialized(self) -> bool:
        """Check if the problem was initialized, i.e., the data is resolved."""
        return self.runner is not None and bool(self.mapping_keys)

    @property
    def settings_initialized(self) -> FitSettings:
        """Settings of the problem, set in `initialize`.

        Raises:
            ValueError: if the problem was not initialized.
        """
        if self.settings is None:
            raise ValueError(
                f"OptimizationProblem '{self.opid}' must be initialized first."
            )
        return self.settings

    @property
    def residual(self) -> ResidualType:
        """Handling of the residuals, see `FitSettings`."""
        return self.settings_initialized.residual

    @property
    def objective(self) -> ObjectiveType:
        """What the fit minimizes, see `FitSettings` and `ObjectiveType`."""
        return self.settings_initialized.objective

    @property
    def loss_function(self) -> LossFunctionType:
        """Loss function of the fit, see `FitSettings`."""
        return self.settings_initialized.loss_function

    @property
    def weighting_curves(self) -> Sequence[WeightingCurvesType]:
        """Weighting of the curves, see `FitSettings`."""
        return self.settings_initialized.weighting_curves

    @property
    def weighting_points(self) -> WeightingPointsType:
        """Weighting of the data points, see `FitSettings`."""
        return self.settings_initialized.weighting_points

    def point_weights(self, k: int) -> np.ndarray:
        """Get the weight of every data point of a mapping without the curve weight.

        The weight of a point is the curve weight (`weights_curves`) times this
        weight: the weight of its error (`weights_points`) and, for a mapping
        weighted by the counts of its rows (`weights_counts`), the count of its
        row. The document of the problem carries it as `weights.points`.

        Args:
            k: index of the fit mapping.

        Returns:
            The weights of the points, `weights_points` itself for a mapping
            without weights of its rows.
        """
        points = self.weights_points[k]
        counts = self.weights_counts[k]
        return points if counts is None else points * counts

    @property
    def count_weighted_mappings(self) -> list[int]:
        """The indices of the mappings weighted by the counts of their rows.

        The mappings whose count differs per row and weights them under
        `WeightingCurvesType.MAPPING` with `CountWeightingType.ROW`, see
        `weights_counts`.
        """
        return [k for k, counts in enumerate(self.weights_counts) if counts is not None]

    def __repr__(self) -> str:
        """Get representation."""
        return f"<OptimizationProblem: {self.opid}>"

    def __str__(self) -> str:
        """Get string representation.

        This can be run before initialization. The elements of a network are
        listed as one line per array.
        """
        single, groups = group_parameters(
            self.parameters, hook_summaries(self.hybridizations)
        )
        info = [
            "-" * 80,
            f"{self.__class__.__name__}: {self.opid}",
            "-" * 80,
            "Experiments",
        ]
        info.extend([f"\t{e}" for e in self.mapping_collections])
        info.append("Parameters")
        info.extend([f"\t{p}" for p in single])
        info.extend(
            "\t" + describe_array(g.label, len(g.ids), m, [p.start_value for p in m])
            for g, m in groups
        )
        return "\n".join(info)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        d = {}
        for key in [
            "opid",
            "mapping_collections",
            "parameters",
            "base_path",
            "data_path",
        ]:
            d[key] = self.__dict__[key]
        d["hybridizations"] = [describe(h) for h in self.hybridizations]
        d["engine"] = self.engine
        d["fixed_values"] = dict(self.fixed_values)
        return d

    def to_json(self, path: Path | None = None) -> str | Path:
        """Store OptimizationResult as json.

        Uses the to_dict method.
        """
        return to_json(object=self, path=path)

    def report(self, path: Path | None = None, print_output: bool = True) -> str:
        """Print and write report.

        Can only be called after initialization.
        """
        core_info = self.__str__()
        counts = ", ".join(
            f"{count} {kind.value}" for kind, count in self.mapping_counts().items()
        )
        all_info = [
            core_info,
            str(self.settings_initialized),
            f"Engine: {self.engine}",
            f"Mappings: {len(self.mapping_keys)} ({counts})",
            "Data",
        ]
        for key in [
            "experiment_keys",
            "mapping_keys",
            "xid_observable",
            "yid_observable",
            "x_references",
            "y_references",
            "y_errors",
            "y_errors_type",
            "y_errors_log",
            "weights",
            "weights_points",
            "weights_curves",
            "weights_counts",
        ]:
            all_info.append(f"\t{key}: {getattr(self, key)!s}")

        info = "\n".join(all_info)

        if print_output:
            console.log(info)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(info)
        return info

    def initialize(self, settings: FitSettings, force: bool = False) -> None:
        """Initialize the optimization problem for the given settings.

        Resolves the data of the fit mappings, converts it to the units of the
        model, calculates the weights and attaches a simulator. The problem is
        only initialized once for a given set of settings. New runtime state is
        committed after initialization succeeds. Reports copy the definition
        and initialize their own runtime, preserving the original fit session.

        Every fit mapping is one of three kinds, see `ObservationKind`,
        decided from the dimensions of its observable after its `sel`
        (`observation_kinds`, `observation_dims`): a timecourse, whose
        reference x are times; a value per simulation, whose reference has
        no x (`x_references` is `NaN`) and every row of which compares with
        the one simulated value; or values over one dimension of a scan,
        whose reference x are values of the target of the dimension, which
        the values of the dimension must cover. The groups, the plans of the
        points of a scan and the observables are built here, also for a
        problem which was pickled, which initializes its definition again.

        Args:
            settings: settings of the fit, they decide how the residuals and
                the weights are calculated.
            force: initialize again even if the settings did not change.

        Raises:
            TypeError: if the settings are not a `FitSettings`.
            ValueError: if a mapping is none of the kinds (see
                `_observation_of`), a baseline residual is asked for a mapping
                which is no timecourse, or the reference x of a mapping over a
                dimension are outside of the values of the dimension.
        """
        if not isinstance(settings, FitSettings):
            raise TypeError(
                f"'settings' must be a 'FitSettings', but '{type(settings)}' given."
            )
        if not force and self.is_initialized and self.settings == settings:
            logger.debug("%s: already initialized, skipping", self.opid)
            return

        # Build new runtime state without changing a usable existing problem.
        # Native models stay in the old runtime; initialization creates new ones.
        candidate = self._candidate(None)
        candidate._initialize_inplace(settings)
        # the rows before the first dose of a value > 0 are left out where the
        # model is 0 at the start of the simulation, which an initialization
        # with them evaluates, see `ErrorModel.on_predose`
        zeros = candidate._predose_zeros_at_start()
        if zeros:
            candidate = self._candidate(zeros)
            candidate._initialize_inplace(settings)
        self.__dict__.clear()
        self.__dict__.update(candidate.__dict__)

    #: the rows before the first dose where the model is 0 at the start of the
    #: simulation, by the name of the mapping, `None` before they are
    #: evaluated, see `_predose_zeros_at_start`
    _predose_zeros: dict[str, np.ndarray] | None = None

    def _candidate(self, predose_zeros: dict[str, np.ndarray] | None) -> Self:
        """Get a copy of the problem to initialize, with its own runtime state.

        Args:
            predose_zeros: the rows before the first dose of every mapping
                where the model is 0 at the start of the simulation, by the
                name of the mapping, `None` before they are evaluated, see
                `_predose_zeros_at_start`.
        """
        candidate = object.__new__(type(self))
        candidate.__dict__ = self.__dict__.copy()
        candidate.xmodel = self.xmodel.copy()
        candidate.mapping_collections = deepcopy(self.mapping_collections)
        candidate._predose_zeros = predose_zeros
        return candidate

    def _initialize_inplace(self, settings: FitSettings) -> None:
        """Build an isolated candidate runtime, committed only after success."""
        self.settings = settings
        # the noise parameters of the error models are added again below, with
        # the starts of their error models, and the prior is the one of them
        self._set_parameters(self.model_parameters)
        self._prior = None
        #: the space the optimizer searches every parameter in
        self.scales: list[ParameterScaleType] = [
            settings.parameter_scale if p.scale is None else p.scale
            for p in self.parameters
        ]
        self._validate_parameters()
        if settings.objective is not ObjectiveType.LEAST_SQUARES and (
            settings.residual
            in {ResidualType.ABSOLUTE_TO_BASELINE, ResidualType.NORMALIZED_TO_BASELINE}
        ):
            raise ValueError(
                f"'{self.opid}': the objective '{settings.objective.value}' is the "
                f"likelihood of the measurements, which the residual "
                f"'{settings.residual.name}' shifts to the baseline of their "
                f"curve; choose the residual 'ABSOLUTE' or 'NORMALIZED'."
            )
        # initialize can be called more than once, e.g. for the report of a fit
        self._reset_mappings()

        # Create experiment runner (loads the experiments & all models)
        exp_classes: set[type[SimulationExperiment]] = {
            collection.experiment_class for collection in self.mapping_collections
        }

        # the simulator of the experiments loads the models in the engine core
        simulator = self._simulator(settings)
        self.runner = ExperimentRunner(
            experiment_classes=list(exp_classes),
            base_path=self.base_path,
            data_path=self.data_path,
            simulator=simulator,
            # a fit needs every experiment, its definition errors are raised
            on_error="raise",
        )

        # the fit mappings every versioned parameter selects, by the index of
        # the parameter. The filters need the `FitMapping`, which the problem
        # does not keep, so they are evaluated while it is in scope
        selected_mappings: dict[int, set[int]] = {}
        # the error model, the error group and the rows of the data of every
        # resolved mapping, see `_add_error_models`
        error_specs: list[tuple[ErrorModel | None, str | None, np.ndarray]] = []

        # Collect information for simulations
        for collection_index, mapping_collection in enumerate(self.mapping_collections):
            # get simulation experiment
            sid = mapping_collection.experiment_class.__name__
            sim_experiment = self.runner.experiments[sid]

            # a FitMappingCollection without mappings uses all mappings of the experiment
            mapping_collection.resolve_mappings(sim_experiment._fit_mappings.keys())

            # collect information for single mapping
            for k, mapping_id in enumerate(mapping_collection.mappings):
                # sanity checks
                if mapping_id not in sim_experiment._fit_mappings:
                    raise ValueError(
                        f"Mapping key '{mapping_id}' not defined in "
                        f"SimulationExperiment\n"
                        f"{sim_experiment}\n"
                        f"{mapping_collection}"
                    )

                mapping: FitMapping = sim_experiment._fit_mappings[mapping_id]
                # the selections of the mapping alone: a group simulates the
                # union of the selections of its mappings and nothing else
                selections_set: set[str] = set()

                if mapping_collection.kind in UNUSED_KINDS:
                    # the data the model does not describe is not resolved, it
                    # is neither fitted nor evaluated. An outlier is resolved:
                    # it stays out of the cost, but it is simulated with the
                    # validation data so that a report has its metrics
                    continue

                if mapping.observable.task_id is None:
                    raise ValueError(
                        f"Only observables from tasks supported: '{mapping.observable}'"
                    )
                if mapping.reference.dset_id is None:
                    raise ValueError(
                        f"Only references from datasets supported: "
                        f"'{mapping.reference}'"
                    )

                # get weight for curve
                if mapping_collection.use_mapping_weights:
                    # use provided mapping weights
                    weight_curve_user = mapping.weight
                    mapping_collection.weights[k] = weight_curve_user
                    if weight_curve_user is None:
                        raise ValueError(
                            f"If `use_mapping_weights` is set on a FitMappingCollection "
                            f"then all mappings must have a weight. But "
                            f"weight '{weight_curve_user}' in {mapping}."
                        )
                else:
                    weight_curve_user = mapping_collection.weights[k]

                if weight_curve_user is not None and weight_curve_user < 0:
                    raise ValueError(
                        f"Mapping weights must be positive but "
                        f"weight '{weight_curve_user}' in {mapping}"
                    )

                task_id = mapping.observable.task_id
                task = sim_experiment._tasks[task_id]
                model: SBMLModel = sim_experiment._models[task.model_id]
                simulation, scan = self._simulation_of(
                    f"{sid}.{mapping_id}",
                    task.model_id,
                    task.simulation_id,
                    sim_experiment,
                    model,
                )
                observation = self._observation_of(
                    f"{sid}.{mapping_id}",
                    mapping,
                    sim_experiment,
                    model,
                    simulation,
                    scan,
                )
                scalar = observation.kind is ObservationKind.SCALAR
                timecourse = observation.kind is ObservationKind.TIMECOURSE
                baseline = self.residual in [
                    ResidualType.ABSOLUTE_TO_BASELINE,
                    ResidualType.NORMALIZED_TO_BASELINE,
                ]
                if baseline and not timecourse:
                    compared = (
                        "a value per simulation"
                        if scalar
                        else f"values over the dimension '{observation.dim}'"
                    )
                    raise ValueError(
                        f"{sid}.{mapping_id}: the baseline residuals "
                        f"'{self.residual.name}' need a timecourse, whose first "
                        f"point is the baseline, but the mapping compares "
                        f"{compared}; choose a residual without a baseline."
                    )

                # observable units
                obs_xid = observation.x
                obs_yid = observation.y
                obs_x_unit = observation.x_unit
                obs_y_unit = observation.y_unit
                observable_model = mapping.observable_model
                if observable_model is not None:
                    # the observable is a formula of selections, its `y` is a
                    # name
                    _check_symbols(model, observable_model, f"{sid}.{mapping_id}")
                    selections_set.update(observable_model.symbols)
                elif not observation.observed:
                    selections_set.add(obs_yid)
                if timecourse and obs_xid is not None:
                    selections_set.add(obs_xid)

                # prepare data
                try:
                    data_ref = mapping.reference.get_data()
                except ValueError as err:
                    # e.g. a selection of rows which no row of the dataset has
                    raise ValueError(f"{sid}.{mapping_id}: {err}") from err
                if data_ref.y is None or (data_ref.x is None and not scalar):
                    raise ValueError(
                        f"{sid}.{mapping_id}: reference data requires x and y data."
                    )
                given_start: float | None = None
                if data_ref.x is not None and timecourse and obs_xid == TIME:
                    given_start = _given_start(
                        mapping, data_ref.x, obs_x_unit, f"{sid}.{mapping_id}"
                    )
                if data_ref.x is not None and not scalar:
                    try:
                        data_ref.x = data_ref.x.to(obs_x_unit)
                    except DimensionalityError as e:
                        logger.error(
                            "%s.%s: Unit conversion fails for '%s' to '%s",
                            sid,
                            mapping_id,
                            data_ref.x,
                            obs_x_unit,
                        )
                        raise e
                try:
                    data_ref.y = data_ref.y.to(obs_y_unit)
                except DimensionalityError as e:
                    logger.error(
                        "%s.%s: Unit conversion fails for '%s' to '%s'.",
                        sid,
                        mapping_id,
                        data_ref.y,
                        obs_y_unit,
                    )
                    raise e
                y_ref = data_ref.y.magnitude
                # a value per simulation has no x, every row of the reference
                # compares with the one simulated value
                if scalar and data_ref.x is not None:
                    logger.debug(
                        "%s.%s: the x of the reference is not used, a value per "
                        "simulation compares every row with the one simulated "
                        "value.",
                        sid,
                        mapping_id,
                    )
                x_ref = (
                    np.full(np.shape(y_ref), np.nan)
                    if scalar or data_ref.x is None
                    else data_ref.x.magnitude
                )

                if baseline:
                    # Changes to baseline, which is the first point
                    y_ref = y_ref - y_ref[0]

                # a log-normal noise which excludes the values which are not
                # positive or the rows before the first dose leaves them out,
                # see `ErrorModel.on_nonpositive` and `ErrorModel.on_predose`;
                # they are left out of the errors as well, as rows of no value
                predose_at = (
                    self._start_of_data(model, simulation)
                    if self._has_predose_rows(settings, mapping, timecourse, obs_xid)
                    else None
                )
                zeros = np.zeros(np.shape(y_ref), dtype=bool)
                if predose_at is not None and self._predose_zeros:
                    zeros[self._predose_zeros.get(f"{sid}.{mapping_id}", [])] = True
                nonpositive, keeps_errors = self._left_out_rows(
                    settings,
                    mapping,
                    mapping_collection.kind,
                    x_ref,
                    predose_at,
                    zeros,
                    y_ref,
                    f"{sid}.{mapping_id}",
                )
                # the values of the rows which the errors are converted with
                y_rows = np.array(data_ref.y.magnitude, dtype=float)
                y_rows[nonpositive] = np.nan

                # the errors which the data has, the others are filled for the
                # weights, see `y_errors_measured`
                y_measured: np.ndarray | None = None
                # --- errors on data ---
                # every error is a standard deviation: an SD is used, else an SE
                # is converted with the count of its row, `SE * sqrt(count)`;
                # a geometric SD is the SD of the logarithm, `log(gsd)`, from
                # which the SD of the point follows, see `_sd_of_log_sd`
                y_counts = None if data_ref.count is None else np.array(data_ref.count)
                y_ref_err = None
                y_ref_err_type: str | None = None
                y_ref_log_err: np.ndarray | None = None
                if data_ref.y_gsd is not None:
                    y_ref_log_err = _log_sd_of_gsd(
                        np.array(data_ref.y_gsd.to("dimensionless").magnitude),
                        y_rows,
                        f"{sid}.{mapping_id}",
                    )
                    y_ref_err = np.array(y_ref_log_err)
                    y_ref_err_type = GSD_ERROR
                elif data_ref.y_sd is not None:
                    y_ref_err = np.array(data_ref.y_sd.to(obs_y_unit).magnitude)
                    y_ref_err_type = "SD"
                elif data_ref.y_se is not None:
                    y_ref_err = _sd_of_se(
                        np.array(data_ref.y_se.to(obs_y_unit).magnitude),
                        y_counts,
                        np.where(np.isnan(y_rows), np.nan, y_ref),
                        f"{sid}.{mapping_id}",
                    )
                    y_ref_err_type = "SD"
                if y_ref_err is not None and nonpositive.size:
                    # the error of a left out row neither fills the missing
                    # errors nor makes the mapping one with errors
                    y_ref_err = np.array(y_ref_err, dtype=float)
                    y_ref_err[nonpositive] = np.nan

                # handle special case of all NaN
                if y_ref_err is not None and np.all(np.isnan(y_ref_err)):
                    y_ref_err = None
                    y_ref_err_type = None

                # handle missing data (0.0 and NaN)
                if y_ref_err is not None:
                    # remove 0.0 from y-error
                    y_ref_err[(y_ref_err == 0.0)] = np.nan
                    if np.all(np.isnan(y_ref_err)):
                        # handle special case of all NaN errors
                        logger.warning(
                            "Errors are all NaN '%s.%s' y data: '%s'",
                            sid,
                            mapping_id,
                            y_ref_err,
                        )
                        y_ref_err = None
                        y_ref_err_type = None
                    else:
                        # FIXME: this must be based on coefficient of variation
                        # some NaNs could exist (err is maximal error of all points)
                        y_measured = ~np.isnan(y_ref_err)
                        y_ref_err[np.isnan(y_ref_err)] = np.nanmax(y_ref_err)
                if y_ref_err_type == GSD_ERROR:
                    # the errors are the SD of the logarithm, a missing one is
                    # the largest relative error of the mapping
                    y_ref_log_err = y_ref_err
                    if y_ref_log_err is not None:
                        y_ref_err = _sd_of_log_sd(
                            y_ref_log_err, np.array(data_ref.y.magnitude)
                        )
                    else:
                        y_ref_err_type = None

                if (
                    observable_model is not None
                    and observable_model.placeholders
                    and len(observable_model.placeholder_values) != len(y_ref)
                ):
                    raise ValueError(
                        f"{sid}.{mapping_id}: the observable model has the "
                        f"placeholder values of "
                        f"'{len(observable_model.placeholder_values)}' "
                        f"measurements, but the reference data has "
                        f"'{len(y_ref)}' values."
                    )

                # remove NaN from y-data
                nonnan_mask = ~np.isnan(y_ref)
                if not np.all(nonnan_mask):
                    logger.debug(
                        "Removing NaN values in '%s.%s' y data: '%s'",
                        sid,
                        mapping_id,
                        y_ref,
                    )
                nonnan_mask[nonpositive] = False
                x_left_out = x_ref[nonpositive]
                curve_start = _curve_start(
                    mapping,
                    given_start,
                    x_ref[~np.isnan(y_ref)] if timecourse and obs_xid == TIME else None,
                    f"{sid}.{mapping_id}",
                )
                x_rows_all, y_rows_all = x_ref, y_ref
                x_ref = x_ref[nonnan_mask]
                y_ref = y_ref[nonnan_mask]
                # only the training data enters the cost, the normalized
                # residuals of other data with a zero mean are not finite
                if (
                    mapping_collection.kind is MappingKind.TRAINING
                    and self.residual
                    in {ResidualType.NORMALIZED, ResidualType.NORMALIZED_TO_BASELINE}
                    and (y_ref.size == 0 or np.mean(y_ref) == 0.0)
                ):
                    raise ValueError(
                        f"{sid}.{mapping_id}: normalized residuals require "
                        "training data with a nonzero mean."
                    )
                if observable_model is not None:
                    observable_model = observable_model.select(nonnan_mask)
                noise = mapping.noise
                if noise is not None and (
                    not noise.placeholders
                    or len(noise.placeholder_values) == nonnan_mask.size
                ):
                    # a noise model of other measurements is reported by the
                    # log-likelihood
                    noise = noise.select(nonnan_mask)
                noise_selections = _noise_selections(
                    model, noise, f"{sid}.{mapping_id}"
                )
                if noise_selections and not timecourse:
                    raise ValueError(
                        f"{sid}.{mapping_id}: the noise model reads the "
                        f"selections {list(noise_selections)}, which are "
                        f"timecourses and have no value at the data of a mapping "
                        f"of the kind '{observation.kind.value}'."
                    )
                selections_set.update(noise_selections)
                if y_ref_log_err is not None:
                    y_ref_log_err = y_ref_log_err[nonnan_mask]
                if y_ref_err is not None:
                    y_ref_err = y_ref_err[nonnan_mask]
                    y_measured = (
                        np.ones(y_ref_err.shape, dtype=bool)
                        if y_measured is None
                        else y_measured[nonnan_mask]
                    )
                if y_counts is not None:
                    y_counts = y_counts[nonnan_mask]

                # at this point all x_ref, y_ref and y_ref_err must be finite,
                # but for a time `inf`, which is the steady state
                for data_key, data in [
                    ("x_ref", x_ref),
                    ("y_ref", y_ref),
                    ("y_ref_err", y_ref_err),
                ]:
                    if data is None:
                        # no error data on the mapping
                        continue
                    if data_key == "x_ref" and scalar:
                        # a value per simulation has no x
                        continue
                    if data_key == "x_ref" and obs_xid == "time":
                        data = data[~np.isposinf(data)]
                    if np.any(~np.isfinite(data)):
                        raise ValueError(
                            f"{mapping_collection}.{mapping_id}: NaN or INF in "
                            f"'{data_key}': '{data}'"
                        )

                if observation.dim_values is not None:
                    # the values of the dimension are matched to the x of the
                    # reference, which they must cover like the time does; an
                    # end value is matched within the rounding of a unit
                    # conversion, e.g. 1.001 g are 1000.9999999999999 mg
                    values = observation.dim_values
                    low, high = float(values.min()), float(values.max())
                    at_end = np.isclose(x_ref, low, rtol=END_RTOL, atol=0.0) | (
                        np.isclose(x_ref, high, rtol=END_RTOL, atol=0.0)
                    )
                    outside = x_ref[((x_ref < low) | (x_ref > high)) & ~at_end]
                    if outside.size:
                        raise ValueError(
                            f"{sid}.{mapping_id}: the data has the x values "
                            f"{outside.tolist()}, which are outside of the values "
                            f"{values.tolist()} of '{obs_xid}' along the dimension "
                            f"'{observation.dim}' of the scan of its task."
                        )
                    x_ref = np.clip(x_ref, low, high)

                # --- WEIGHTS ---

                # weight points (default to 1.0)
                weight_points: np.ndarray
                if self.weighting_points == WeightingPointsType.NO_WEIGHTING:
                    # local weights are by default 1.0
                    weight_points = np.ones_like(y_ref)

                elif self.weighting_points == WeightingPointsType.ERROR_WEIGHTING:
                    # Challenging to combine datasets with errors and without
                    # due to the weighting based on the error

                    if y_ref_err is not None:
                        # Scale with coefficient of variation (1/CV)
                        # the larger the error, the smaller the weight
                        # weight_points = 1.0 / y_ref_err
                        # CV = SD/mean; scaling with 1/CV (CV=1 -> w=1; CV=0.1 -> w=10);
                        # The weighting must be normalized to the curve!, i.e. be a
                        # unitless quantity approximately the same for the different
                        # datasets.
                        weight_points = np.abs(y_ref / y_ref_err)
                        # weight_points = 1.0 / y_ref_err  # scale with error;
                    else:
                        # Weights must be comparable to datasets with data (1/CV)
                        # Assuming an error with CV of 0.5 -> w=2, the mappings
                        # without errors are in the report of the problem
                        weight_points = 2 * np.ones_like(y_ref)

                else:
                    raise ValueError(
                        f"Unsupported WeightingPointsType: '{self.weighting_points}'"
                    )

                # curve weight
                weight_curve: float = 1.0
                # the count of every row as its weight, see `weights_counts`
                weight_counts: np.ndarray | None = None
                count_differs = False
                if WeightingCurvesType.MAPPING in self.weighting_curves:
                    if weight_curve_user is None:
                        raise ValueError(
                            f"{sid}.{mapping_id}: weight of mapping is required."
                        )
                    # the weight of a mapping without one is its count, which
                    # may differ per row; only the weighted least squares reads
                    # the weights, a likelihood or a posterior is the one of
                    # sbmlsim 0.59
                    reads_count = (
                        self.objective is ObjectiveType.LEAST_SQUARES
                        and mapping_collection.use_mapping_weights
                        and mapping.count_differs
                    )
                    if reads_count and (
                        self.settings_initialized.count_weighting
                        is CountWeightingType.ROW
                    ):
                        # the counts of the points with a value, after the
                        # filter: counts which differ only in rows without a
                        # value are the count of the curve, as a count of
                        # every row is
                        fitted = (
                            np.unique(np.asarray(y_counts, dtype=float))
                            if y_counts is not None
                            else np.empty(0)
                        )
                        if (
                            len(fitted) == 1
                            and np.isfinite(fitted[0])
                            and fitted[0] > 0
                        ):
                            weight_curve = weight_curve * float(fitted[0])
                        else:
                            count_differs = True
                            weight_counts = _row_count_weights(
                                y_counts, f"{sid}.{mapping_id}", mapping
                            )
                    else:
                        weight_curve = weight_curve * weight_curve_user
                        if reads_count:
                            count_differs = True
                            logger.warning(
                                "%s: %s",
                                f"{sid}.{mapping_id}",
                                mapping.count_weight_warning(),
                            )
                if WeightingCurvesType.POINTS in self.weighting_curves:
                    weight_curve = weight_curve / len(y_ref)
                # if WeightingCurvesType.MEAN in self.weighting_curves:
                #     weight_curve = weight_curve_user / np.mean(y_ref)

                # total weight (apply local weighting & user defined weighting)
                # w{k} * w{k,i}, times the count of every row for a mapping
                # weighted by them
                weight = weight_curve * weight_points
                if weight_counts is not None:
                    weight = weight * weight_counts
                if np.any(weight < 0):
                    raise ValueError("Negative weights encountered.")

                selections: list[str] = list(selections_set)

                # lookup maps
                self.models.append(model)
                self.simulations.append(simulation)
                self.selections.append(selections)
                self.model_keys.append(task.model_id)
                self.simulation_keys.append(task.simulation_id)

                # store information
                self.experiment_keys.append(sid)
                self.mapping_keys.append(mapping_id)

                k_mapping = len(self.mapping_keys) - 1
                for k_parameter, parameter in enumerate(self.parameters):
                    if not parameter.is_versioned:
                        continue
                    if all(
                        f(mapping_id, mapping) for f in _filters(parameter.mappings)
                    ):
                        selected_mappings.setdefault(k_parameter, set()).add(k_mapping)

                self.mapping_kinds.append(mapping_collection.kind)
                self.mapping_metadata.append(
                    metadata_dict(mapping.metadata, f"{sid}.{mapping_id}")
                )
                self.collection_indices.append(collection_index)
                self.xid_observable.append(obs_xid)
                self.x_units.append(obs_x_unit)
                self.yid_observable.append(obs_yid)
                self.y_units.append(obs_y_unit)
                self.observation_kinds.append(observation.kind)
                self.observation_dims.append(observation.dim)
                self.scans.append(scan)
                self._positions.append(observation.positions)
                self._dimension_values.append(observation.dim_values)
                self._observed.append(observation.observed)
                self.x_references.append(x_ref)
                self.x_left_out.append(np.asarray(x_left_out, dtype=float))
                self.curve_starts.append(curve_start)
                self.mapping_starts.append(given_start is not None)
                self._keeps_noise_of_errors.append(keeps_errors)
                if predose_at is not None and self._predose_zeros is None:
                    # the rows before the first dose of a value > 0 are kept,
                    # the model at the start decides (`_predose_zeros_at_start`)
                    rows = ~np.isnan(y_rows_all) & (y_rows_all > 0.0)
                    rows &= _at_start(x_rows_all, predose_at)
                    rows &= nonnan_mask
                    if rows.any():
                        self._predose_candidates[len(self.x_left_out) - 1] = (
                            f"{sid}.{mapping_id}",
                            np.flatnonzero(rows),
                            np.flatnonzero(rows[nonnan_mask]),
                        )
                self.y_references.append(y_ref)
                self.y_errors.append(y_ref_err)
                self.y_errors_type.append(y_ref_err_type)
                self.y_errors_log.append(y_ref_log_err)
                self.y_counts.append(y_counts)
                self.y_errors_measured.append(y_measured)
                self.noise_models.append(noise)
                error_specs.append(
                    (
                        mapping.error_model,
                        mapping.error_group,
                        np.flatnonzero(nonnan_mask),
                    )
                )
                self.noise_selections.append(noise_selections)
                self.observable_models.append(observable_model)
                # weights
                self.weights.append(weight)
                self.weights_points.append(weight_points)
                self.weights_curves.append(weight_curve)
                self.weights_counts.append(weight_counts)
                self.counts_differ.append(count_differs)

                logger.debug(
                    "%s.%s: weight_curve=%s, weight_points=%s",
                    sid,
                    mapping_id,
                    weight_curve,
                    weight_points,
                )

        self._add_error_models(settings, error_specs)
        # initial parameter values of the models
        self._store_model_parameters()
        self._group_mappings()

        if not self.training_indices:
            raise ValueError(
                f"'{self.opid}': no training data, at least one fit mapping must "
                f"be '{MappingKind.TRAINING.value}'."
            )

        #: the pre-initialization changes of every fit mapping as the
        #: experiment defines them: an evaluation replaces the values of the
        #: parameters and the derived changes, and an export writes the
        #: definition
        self.defined_changes = [
            dict(simulation.preinit_changes) for simulation in self.simulations
        ]
        self.parameter_mapping = ParameterMapping(
            # the noise parameters follow them and write no model
            parameters=self.model_parameters,
            mapping_indices=selected_mappings,
            groups=self.mapping_groups,
            mapping_keys=self.mapping_keys,
            group_names=[
                f"{self.experiment_keys[group[0]]}|{self.mapping_keys[group[0]]}"
                for group in self.mapping_groups
            ],
            # the unit of a parameter may have the unit ids of the model of its
            # target
            units=[self.models[group[0]].uinfo for group in self.mapping_groups],
        )
        self._group_derived_changes()

        self._apply_integrator_settings(simulator)
        self._compile_plans()
        # every evaluation runs in sbmlsim-core, which refuses here what it
        # does not fit; the document is built once, every problem of the
        # engine of this initialization is built from it
        self._document = fit_problem(self)
        self._fit_handles = {}
        self._core = document_problem(self)

    def _simulator(self, settings: FitSettings) -> Simulator:
        """Get the simulator of the experiments of the problem.

        The engine core with the integrator settings of the fit (its
        tolerances and its initial time step), serial: the experiments are run
        up to their tasks with it, which loads their models, and the settings
        of the integrator of every model are the settings of the requests of
        the document, see `_apply_integrator_settings`; the output of a
        simulation is the one of its plan, the steps of the integrator or its
        times.
        """
        integrator: dict[str, Any] = {
            "absolute_tolerance": settings.absolute_tolerance,
            "relative_tolerance": settings.relative_tolerance,
        }
        # the first step of the integrator, a field of the requests of the
        # engine core; zero, its default, is the step CVODE chooses
        if settings.initial_time_step:
            integrator["initial_time_step"] = settings.initial_time_step
        return Simulator(n_workers=1, **integrator)

    def _apply_integrator_settings(self, simulator: Simulator) -> None:
        """Set the integrator settings of a simulator on every model of the fit.

        The settings of the integrator of a model are the settings of the
        requests of its simulations in the document of the problem, see
        `sbmlsim.fit.problem_contract`.
        """
        for model in {id(m): m for m in self.models}.values():
            model.set_integrator_settings(**simulator.integrator_settings)

    @contextmanager
    def integrating(
        self, settings: FitSettings, **extra: IntegratorSetting
    ) -> Generator[None]:
        """Evaluate the problem with other settings of the integrator.

        Within the context every model of the problem integrates with the
        settings of the integrator of `settings` (its tolerances, see
        `_simulator`) and the `extra` settings, e.g. `maximum_bdf_order`, and
        the problem of the engine is built again from the document of these
        settings; the state of the integrator of every model
        (`SBMLModel.integrator_state`), the settings and the problem of the
        engine are set back when the context exits, also after an error.
        Nothing else of the problem depends on the integrator: its data,
        weights, groups and plans are kept, so an evaluation within the
        context is the one of the problem initialized with `settings` (and
        the models given the `extra` settings), without initializing it
        again. The checks of the verification of a credibility assessment
        evaluate the adopted fits so, see `sbmlsim.credibility.verification`.

        Args:
            settings: the settings whose integrator settings are used; the
                other settings, e.g. the residuals, stay the ones the problem
                was initialized with.
            **extra: further settings of the integrator by their names, set
                after the ones of `settings`.

        Yields:
            Nothing; the evaluations of the problem in the context use the
            settings.

        Raises:
            ValueError: if the problem was not initialized, or the engine of a
                model has no setting of a name (nothing is changed then).
        """
        self.runner_initialized  # noqa: B018
        models = list({id(m): m for m in self.models}.values())
        states = [model.integrator_state() for model in models]
        before = (self.settings, self._core, self._document, self._fit_handles)
        integrator = {**self._simulator(settings).integrator_settings, **extra}
        try:
            for model in models:
                model.set_integrator_settings(**integrator)
            self.settings = replace(
                self.settings_initialized,
                absolute_tolerance=settings.absolute_tolerance,
                relative_tolerance=settings.relative_tolerance,
            )
            # the settings of the integrator are part of the document, of its
            # settings and of the request of every group
            self._document = fit_problem(self)
            self._fit_handles = {}
            self._core = document_problem(self)
            yield
        finally:
            for model, state in zip(models, states, strict=True):
                model.set_integrator_state(state)
            self.settings, self._core, self._document, self._fit_handles = before

    @property
    def parameter_scale(self) -> ParameterScaleType:
        """Get the space the optimizer searches the parameters in."""
        return self.settings_initialized.parameter_scale

    @property
    def scales_initialized(self) -> list[ParameterScaleType]:
        """Get the space the optimizer searches every parameter in.

        The scale of a parameter is its `FitParameter.scale` and the
        `parameter_scale` of the settings for a parameter without one.

        Raises:
            ValueError: if the problem was not initialized.
        """
        self.settings_initialized  # noqa: B018
        return self.scales

    def _scaled(self, x: Any, to_scale: bool) -> np.ndarray:
        """Transform one value per parameter, every one with its own scale."""
        values = np.asarray(x, dtype=float)
        scales = self.scales_initialized
        if values.shape != (len(scales),):
            raise ValueError(
                f"'{self.opid}': the transformation requires one value per "
                f"parameter, but values of the shape '{values.shape}' are given "
                f"for the '{len(scales)}' parameters '{self.pids}'."
            )
        if len(set(scales)) == 1:
            # one scale, which is one call of numpy
            scale = scales[0]
            scaled = scale.to_scale(values) if to_scale else scale.from_scale(values)
            return np.asarray(scaled, dtype=float)
        return np.array(
            [
                scale.to_scale(value) if to_scale else scale.from_scale(value)
                for scale, value in zip(scales, values, strict=True)
            ],
            dtype=float,
        )

    def to_scale(self, x: Any) -> np.ndarray:
        """Transform parameters of the model into the space of the optimizer.

        Args:
            x: one value per parameter, in the units of the model.

        Returns:
            The values in the space the optimizer searches, every parameter
            with its own scale.

        Raises:
            ValueError: if `x` does not have one value per parameter.
        """
        return self._scaled(x, to_scale=True)

    def from_scale(self, x: Any) -> np.ndarray:
        """Transform parameters of the optimizer into the units of the model.

        Args:
            x: one value per parameter, in the space the optimizer searches.

        Returns:
            The values in the units of the model.

        Raises:
            ValueError: if `x` does not have one value per parameter.
        """
        return self._scaled(x, to_scale=False)

    def _validate_parameters(
        self, algorithm: OptimizationAlgorithmType | None = None
    ) -> None:
        """Check that the parameters can be optimized.

        An optimization on a logarithmic scale, which is the default, requires
        finite positive bounds and start values. A parameter on the linear
        scale may have infinite bounds, which the local optimizer takes; the
        global optimizer samples a finite box.

        Args:
            algorithm: the algorithm of the optimization, `None` for the
                checks which hold for every algorithm.

        Raises:
            ValueError: if a bound or a start value does not suit the scale
                or the algorithm, or, for an optimization, if the bounds of a
                parameter are equal.
        """
        for p, scale in zip(self.parameters, self.scales_initialized, strict=True):
            space = f"'{scale.name}' parameter space"
            if algorithm is not None and p.lower_bound == p.upper_bound:
                # a problem of equal bounds evaluates stored parameters, e.g. for
                # a report, and has nothing to search
                raise ValueError(
                    f"{self.opid}: FitParameter '{p.pid}' has the equal bounds "
                    f"[{p.lower_bound}, {p.upper_bound}], which no optimizer "
                    f"searches."
                )
            for key in ["lower_bound", "upper_bound"]:
                value = getattr(p, key)
                if not np.isfinite(value):
                    if scale.is_log:
                        raise ValueError(
                            f"{self.opid}: the optimization is performed in "
                            f"{space}, which requires a finite '{key}', but "
                            f"FitParameter '{p.pid}' has '{value}'."
                        )
                    if algorithm == OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION:
                        raise ValueError(
                            f"{self.opid}: the optimization with "
                            f"'{algorithm.name}' samples a finite box and "
                            f"requires a finite '{key}', but FitParameter "
                            f"'{p.pid}' has '{value}'."
                        )
                    if p.start_value is None:
                        raise ValueError(
                            f"{self.opid}: FitParameter '{p.pid}' has the "
                            f"infinite '{key}' '{value}' and is not sampled, so "
                            f"it requires a 'start_value'."
                        )
                    continue
                if scale.is_log and value <= 0.0:
                    raise ValueError(
                        f"{self.opid}: the optimization is performed in {space}, "
                        f"which requires a positive '{key}', but FitParameter "
                        f"'{p.pid}' has '{value}'."
                    )
            if scale.is_log and p.start_value is not None and p.start_value <= 0.0:
                raise ValueError(
                    f"{self.opid}: the optimization is performed in {space}, "
                    f"which requires a positive 'start_value', but FitParameter "
                    f"'{p.pid}' has '{p.start_value}'."
                )

    def _group_mappings(self) -> None:
        """Group the fit mappings which are simulated together.

        Several fit mappings read different observables of the same simulation,
        e.g. the plasma concentration and the amount in urine of one dosing,
        or the concentration and its cmax. The simulation of such a group runs
        once per evaluation of the residuals with the selections and
        observables of all its mappings, which is where the time of a fit
        goes. The mappings of a scan task are grouped by the points of the
        scan their selection selects: the mappings of one point, or of the
        points along one dimension, share them, while another selection of
        the same task is another group.
        """
        groups: dict[
            tuple[int, int, tuple[tuple[int, ...], ...] | None], list[int]
        ] = {}
        for k in range(len(self.mapping_keys)):
            positions = self._positions[k]
            points = (
                None if positions is None else tuple(map(tuple, positions.tolist()))
            )
            key = (id(self.models[k]), id(self.simulations[k]), points)
            groups.setdefault(key, []).append(k)
        self.mapping_groups = list(groups.values())

        logger.debug(
            "%s: %s fit mappings in %s simulations",
            self.opid,
            len(self.mapping_keys),
            len(self.mapping_groups),
        )

    def _simulation_of(
        self,
        name: str,
        model_id: str,
        simulation_id: str,
        experiment: SimulationExperiment,
        model: SBMLModel,
    ) -> tuple[Simulation, Scan | None]:
        """Get the simulation of a task with the changes of its model.

        The simulation is created once per experiment, model and simulation,
        so the fit mappings of a task share it and are simulated together,
        see `_group_mappings`. The simulation of a scan task is the
        simulation of the scan, whose points apply the values of the
        dimensions to its plan, see `_compile_plans`; a scan without
        dimensions is its simulation.

        Args:
            name: `<experiment>.<mapping>` of the mapping which reads the
                task, for the error.
            model_id: the id of the model of the task.
            simulation_id: the id of the simulation of the task.
            experiment: the simulation experiment of the task.
            model: the loaded model of the task.

        Returns:
            The simulation with the changes of the model as defaults of its
            pre-initialization changes, and the scan of a scan task (`None`
            for a simulation and a scan without dimensions).

        Raises:
            ValueError: if the simulation is a scan with a dimension which
                does not set values, i.e. of simulations or of models.
        """
        key = (type(experiment).__name__, model_id, simulation_id)
        if key in self._simulation_cache:
            return self._simulation_cache[key]
        definition = experiment._simulations[simulation_id]
        scan: Scan | None = None
        if isinstance(definition, Scan):
            for dimension in definition.dimensions:
                if dimension.kind is not DimensionKind.VALUES:
                    raise ValueError(
                        f"{name}: the simulation '{simulation_id}' of the task is a "
                        f"scan with the dimension '{dimension.id}' of "
                        f"{dimension.kind.value}; a fit simulates the points of a "
                        f"scan whose dimensions all set values."
                    )
            scan = definition if definition.dimensions else None
            definition = definition.simulation
        simulation = definition.with_preinit_defaults(
            {**self.fixed_changes(model), **model.changes}
        )
        self._simulation_cache[key] = (simulation, scan)
        return simulation, scan

    def fixed_changes(self, model: SBMLModel) -> dict[str, float]:
        """Get the fixed values of the problem which apply to a model.

        They are the defaults of the pre-initialization changes of every
        simulation of the model, below the changes of the model, see
        `_simulation_of`; a value of an entity the model does not have, e.g.
        of a parameter of another model of the project, is left out.

        Args:
            model: the loaded model.

        Returns:
            The fixed values of the entities of the model, in its units.
        """
        changes: dict[str, float] = {}
        for target, value in self.fixed_values.items():
            drawn = _drawn_value(model, target)
            if drawn:
                raise ValueError(
                    f"'{self.opid}': the fixed value of '{target}' is {drawn}: "
                    f"a draw has no fixed value."
                )
            # a value the draws of distrib move is an entity without a value
            # as loaded, which the fixed value replaces
            if not model.is_drawn(target):
                try:
                    model.loaded_value(target)
                except KeyError:
                    continue
            changes[target] = value
        return changes

    def _observation_of(
        self,
        name: str,
        mapping: FitMapping,
        experiment: SimulationExperiment,
        model: SBMLModel,
        simulation: Simulation,
        scan: Scan | None,
    ) -> _Observation:
        """Classify the observable of a fit mapping, see `ObservationKind`.

        The kind follows from the x of the observable and from the dimensions
        of the scan of its task which its `sel` leaves: no x is a value per
        simulation and no dimension may be left, the time (or another
        selection) is a timecourse and no dimension may be left, and
        `<dimension>.<target>` (a target the dimension changes) is values over
        that dimension, which must be the only one left. The y must be a
        timecourse (a selection or a timecourse observable) for a timecourse
        and a value per simulation (e.g. a parameter of a `PK` observable)
        otherwise; the kinds and units of the observables come from the
        observables the y needs, compiled on the plan of the first point,
        whose dosing decides the parameters of a `PK` observable.

        Args:
            name: `<experiment>.<mapping>`, for the errors.
            mapping: the fit mapping.
            experiment: the simulation experiment of the mapping.
            model: the loaded model of the task.
            simulation: the simulation of the task, see `_simulation_of`.
            scan: the scan of the task, `None` for a simulation.

        Returns:
            The observable of the mapping.

        Raises:
            ValueError: if the selection names no dimension of the scan; the
                x is none of the above; the selection leaves other dimensions
                than the kind allows; the y is a coordinate of the scan or of
                the other kind; the observables do not fit the model; or the
                values of the dimension are not strictly monotonic.
        """
        observable = mapping.observable
        task_id = observable.task_id
        sel = observable.sel
        dims = [] if scan is None else [d.id for d in scan.dimensions]
        unknown = [dim for dim in sel if dim not in dims]
        if unknown:
            raise ValueError(
                f"{name}: the observable of the task '{task_id}' selects {unknown}, "
                f"but a fit selects the points of a scan by its dimensions "
                f"{dims}."
            )
        positions = None if scan is None else _scan_positions(scan, sel)
        left = _left_dimensions(scan, sel)

        # the y: a selection, an observable output or an observable model
        observed = False
        observable_model = mapping.observable_model
        if observable_model is not None:
            y = observable.y.index
            y_kind = ObservableKind.TIMECOURSE
            y_unit = observable_model.unit
        else:
            y = observable.y.selection
            index_kind = experiment._index_kind(observable.y)
            if index_kind == "coordinate":
                raise ValueError(
                    f"{name}: the y '{y}' of the observable is a coordinate of the "
                    f"scan of the task '{task_id}', which is set and not "
                    f"simulated; compare a selection or an observable."
                )
            if index_kind == "observable":
                observed = True
                plan = simulation_plan(model, simulation, model_changes=False)
                if scan is not None and positions is not None:
                    plan = scan_point_plans(scan, model, plan, positions[:1])[0]
                try:
                    graph = compile_observables(
                        experiment._needed_observables([y]),
                        model,
                        keep=[y],
                        plans=[plan],
                    )
                except ValueError as err:
                    raise ValueError(f"{name}: {err}") from err
                y_kind = graph.kinds[y]
                y_unit = graph.units[y]
            else:
                y_kind = ObservableKind.TIMECOURSE
                y_unit = model.uinfo[y]

        # the x and the dimensions it leaves
        kind: ObservationKind
        dim: str | None = None
        target = ""
        x: str | None = None
        if observable.x is None:
            kind = ObservationKind.SCALAR
        else:
            x = observable.x.selection
            index_kind = experiment._index_kind(observable.x)
            head, _, target = x.partition(".")
            if index_kind in ("time", "selection"):
                kind = ObservationKind.TIMECOURSE
            elif (
                index_kind == "coordinate"
                and scan is not None
                and head in dims
                and target in scan.dimensions[dims.index(head)].values
            ):
                kind = ObservationKind.DIMENSION
                dim = head
            else:
                raise ValueError(
                    f"{name}: the x '{x}' of the observable is neither the time, "
                    f"a selection of the model nor '<dimension>.<target>' of a "
                    f"dimension of the scan of the task '{task_id}' {dims} and a "
                    f"target the dimension changes."
                )
        expected = [] if dim is None else [dim]
        if left != expected:
            compared = {
                ObservationKind.SCALAR: "a value per simulation (without x)",
                ObservationKind.TIMECOURSE: f"a timecourse over '{x}'",
                ObservationKind.DIMENSION: f"values over the dimension '{dim}'",
            }[kind]
            extra = [d for d in left if d not in expected]
            fix = (
                f"select one label of {extra} with sel=, e.g. "
                f"sel={{'{extra[0]}': <label>}}, or name the one dimension "
                f"which is left as x, '<dimension>.<target>'"
                if extra
                else f"select several labels of '{dim}' with sel= or none"
            )
            raise ValueError(
                f"{name}: the observable '{y}' of the task '{task_id}' has the "
                f"dimensions {left} after its selection, but {compared} has "
                f"{expected or 'none'}: {fix}."
            )
        if (
            kind is ObservationKind.TIMECOURSE
            and y_kind is not ObservableKind.TIMECOURSE
        ):
            raise ValueError(
                f"{name}: the observable '{y}' is a value per simulation, which a "
                f"timecourse over '{x}' cannot compare: leave out x (xid=None) to "
                f"compare it as a value per simulation, or name a dimension of a "
                f"scan as x, '<dimension>.<target>'."
            )
        if (
            kind is not ObservationKind.TIMECOURSE
            and y_kind is not ObservableKind.SCALAR
        ):
            raise ValueError(
                f"{name}: the observable '{y}' is a timecourse, which a mapping of "
                f"the kind '{kind.value}' cannot compare: name the time as x "
                f"(xid='time'), or compare a value per simulation, e.g. a "
                f"parameter of a PK observable."
            )

        x_unit: str | None = None
        dim_values: np.ndarray | None = None
        if kind is ObservationKind.TIMECOURSE and x is not None:
            x_unit = model.uinfo[x]
        elif (
            kind is ObservationKind.DIMENSION
            and scan is not None
            and positions is not None
        ):
            axis = dims.index(str(dim))
            x_unit = model.uinfo[target]
            try:
                compiled = compile_scan(scan, [model], model_changes=False)
                vector = compiled.vectors[0][axis][target]
            except ValueError as err:
                raise ValueError(f"{name}: {err}") from err
            dim_values = vector[positions[:, axis]]
            steps = np.diff(dim_values)
            if steps.size and not (np.all(steps > 0) or np.all(steps < 0)):
                raise ValueError(
                    f"{name}: the values {dim_values.tolist()} of '{x}' along the "
                    f"dimension '{dim}' are not strictly monotonic, which the "
                    f"matching of the data by its x needs; select the labels in "
                    f"the order of their values with sel=."
                )
        return _Observation(
            kind=kind,
            x=x,
            y=y,
            x_unit=x_unit,
            y_unit=y_unit,
            dim=dim,
            observed=observed,
            positions=positions,
            dim_values=dim_values,
        )

    def _compile_plans(self) -> None:
        """Compile the simulation of every group into a plan, and its parameters.

        The plan of a group is the plan of its simulation, which the PEtab
        export writes, see `sbmlsim.fit.petab_v2.export`; what a fit
        simulates is planned by sbmlsim-core from the document of the
        problem, see `sbmlsim.fit.core_problem`. The factors convert the
        values of the parameters into the units of their targets, which the
        document carries.

        A data point at the time of a change after the start is compared with
        the state before the change, except the first point of a curve
        (`FitSettings.data_at_change`, `_first_after`), which
        `times_before_changes` reports.

        Raises:
            ValueError: if a time of the data of a timecourse is outside of
                its simulation.
        """
        mapping = self.parameter_mapping_initialized
        self.plans = []
        self._group_targets = []
        factors: dict[tuple[str, str], float] = {}
        external = {k for k, p in enumerate(self.parameters) if p.is_external}
        self._before_change = [None] * len(self.mapping_keys)
        before = self.settings_initialized.data_at_change is DataAtChangeType.BEFORE
        for k_group, group in enumerate(self.mapping_groups):
            k0 = group[0]
            model: SBMLModel = self.models[k0]
            plan = simulation_plan(model, self.simulations[k0], model_changes=False)
            scan = self.scans[k0]
            positions = self._positions[k0]
            # the plan of the first point, whose changes a timecourse has
            first = plan
            if scan is not None and positions is not None:
                first = scan_point_plans(scan, model, plan, positions[:1])[0]
            for k in group:
                if (
                    self.observation_kinds[k] is not ObservationKind.TIMECOURSE
                    or self.xid_observable[k] != TIME
                ):
                    continue
                times = np.asarray(self.x_references[k], dtype=float)
                finite = times[np.isfinite(times)]
                start, end = plan.start + plan.time_shift, plan.end + plan.time_shift
                # in the time of the plan, a time within the resolution of the
                # time of its start or its end is that time, see `merge_times`
                tolerance = time_tolerance(plan.start, plan.end)
                shifted = finite - plan.time_shift
                outside = finite[
                    (shifted < plan.start - tolerance)
                    | (shifted > plan.end + tolerance)
                ]
                if outside.size:
                    raise ValueError(
                        f"'{self.opid}': the data of '{self.experiment_keys[k]}."
                        f"{self.mapping_keys[k]}' has the times {outside.tolist()}, "
                        f"which are outside of its simulation [{start}, {end}]."
                    )
                curve_start = self.curve_starts[k] - plan.time_shift
                if curve_start < plan.start - tolerance:
                    raise ValueError(
                        f"'{self.opid}': the curve of '{self._name(k)}' starts at "
                        f"{self.curve_starts[k]}, which is before its simulation "
                        f"[{start}, {end}]."
                    )
                if before:
                    at_change = first.at_change(times - plan.time_shift)
                    self._before_change[k] = self._first_after(k, plan, at_change)
                    self._warn_start_at_jump(k, first, at_change)
            self.plans.append(plan)

            targets: list[tuple[str, int, float]] = []
            for target, index in mapping.indices_for(k_group).items():
                if index in external:
                    continue
                self._warn_dimension_target(k_group, scan, target, index)
                # the unit of the parameter with the unit ids of the model
                # resolved; one conversion per pair of units, not per group
                punit = mapping.parameter_units[index]
                key = (str(punit), str(model.uinfo.get(target)))
                if key not in factors:
                    factors[key] = self._unit_factor(index, model, punit)
                targets.append((target, index, factors[key]))
            self._group_targets.append(targets)

    def _predose_zeros_at_start(self) -> dict[str, np.ndarray]:
        """Get the rows before the first dose where the model is 0 at the start.

        A row before the first dose (`_start_of_data`) of a value > 0 is left
        out where the model is 0 at the start of the simulation for every
        value of the parameters, e.g. a drug before its first dose: the row
        holds no information on the parameters, and its log-normal noise has
        no finite log-likelihood. The model is evaluated at two points, the
        start values and the middle of the bounds in the space of the
        optimizer, and a row of a prediction of exactly 0 at both is 0 for
        every value; a baseline of the model, a dose in the observed
        compartment at the start (an initial value) or an observable of the
        effect keep their rows, which inform the parameters. A point the model
        does not simulate is left out of the decision.

        Returns:
            The rows of the data of every mapping with such rows, by its name;
            empty if there are none.
        """
        if not self._predose_candidates:
            return {}
        starts = [
            model if p.start_value is None else p.start_value
            for p, model in zip(self.parameters, self.xmodel, strict=True)
        ]
        lower, upper = (self.to_scale(bound) for bound in self.bounds)
        points = [self.to_scale(starts), (lower + upper) / 2.0]
        zero = {
            k: np.ones(positions.size, dtype=bool)
            for k, (_, _, positions) in self._predose_candidates.items()
        }
        evaluated_any = False
        for point in points:
            try:
                evaluated = core_call(
                    self.opid, lambda point=point: self.core.evaluate(point), self.core
                )
            except (RuntimeError, ValueError) as err:
                logger.warning(
                    "'%s': the model at the start of the simulations is not "
                    "evaluated at %s for the rows before the first dose: %s",
                    self.opid,
                    point.tolist(),
                    err,
                )
                continue
            evaluated_any = True
            for evaluation in evaluated:
                k = int(evaluation["mapping"])
                if k in zero:
                    predictions = np.asarray(evaluation["predictions"], dtype=float)
                    positions = self._predose_candidates[k][2]
                    zero[k] &= predictions[positions] == 0.0
        if not evaluated_any:
            return {}
        return {
            name: rows[zero[k]]
            for k, (name, rows, _) in self._predose_candidates.items()
            if zero[k].any()
        }

    @staticmethod
    def _has_predose_rows(
        settings: FitSettings, mapping: FitMapping, timecourse: bool, xid: str | None
    ) -> bool:
        """Check whether the error model of a mapping leaves out predose rows.

        A log-normal noise with `on_predose="exclude"` (the error model of the
        mapping, else of the settings) of a mapping without a noise of its own,
        of a fit which is no fit of least squares, and of a timecourse over
        time, see `ErrorModel.on_predose`.
        """
        error_model = mapping.error_model or settings.error_model
        return not (
            settings.objective is ObjectiveType.LEAST_SQUARES
            or mapping.noise is not None
            or error_model is None
            or not error_model.excludes_predose
            or not timecourse
            or xid != TIME
        )

    def _start_of_data(self, model: SBMLModel, simulation: Any) -> tuple[float, float]:
        """Get the start of a simulation in the time of the data, and its tolerance.

        The rows at the start of the simulation of a timecourse are before its
        first dose: the doses of a simulation are changes at its start or
        later, and a sample at the time of the dose is taken before it. In the
        time of the data, the start of the simulation is its start and its
        time shift (`Plan.time_shift`), e.g. the time of the first of several
        doses of a profile of the last dose, so the trough before the last
        dose at the time 0 of the data is no predose row. A row is at the
        start within the resolution of the time of the simulation
        (`time_tolerance`); a row before the start is outside of the
        simulation, which `_compile_plans` refuses. Cached by simulation.

        Returns:
            The start in the time of the data and the tolerance of a time at
            it, in the time unit of the model.
        """
        key = (id(model), id(simulation))
        if key not in self._data_starts:
            plan = simulation_plan(model, simulation, model_changes=False)
            self._data_starts[key] = (
                plan.start + plan.time_shift,
                time_tolerance(plan.start, plan.end),
            )
        return self._data_starts[key]

    @staticmethod
    def _left_out_rows(
        settings: FitSettings,
        mapping: FitMapping,
        kind: MappingKind,
        x: np.ndarray,
        predose_at: tuple[float, float] | None,
        zeros: np.ndarray,
        y: np.ndarray,
        name: str,
    ) -> tuple[np.ndarray, bool]:
        """Get the rows of a mapping which its error model leaves out.

        A log-normal noise (the error model of the mapping, else of the
        settings) of a mapping without a noise of its own and of a fit which
        is no fit of least squares (which refuses the residuals to a baseline)
        leaves out the rows of a value which is not positive with
        `on_nonpositive="exclude"`, and the rows at the start of the
        simulation of a timecourse, before its first dose, with
        `on_predose="exclude"` (`_start_of_data`) of a value which is not
        positive or where the model is 0 at the start (`zeros`); every row it
        leaves out is logged.
        An evaluated mapping (validation or outlier) of which every row would
        be left out keeps its rows with the noise of its errors, as without
        the exclusion.

        Args:
            settings: the settings of the fit.
            mapping: the mapping.
            kind: the kind of the mapping.
            x: the x of the reference.
            predose_at: the start of the simulation in the time of the data
                and its tolerance, the time of the rows before the first dose,
                `None` for a mapping without predose rows, see
                `_start_of_data`.
            zeros: whether the model is 0 at a row, at the start of the
                simulation, see `_predose_zeros_at_start`.
            y: the values of the reference.
            name: the name of the mapping in the messages.

        Returns:
            The indices of the rows which are left out, sorted, and whether an
            evaluated mapping keeps the noise of its errors, since every row
            would be left out.

        Raises:
            ValueError: for training data of which every row is left out.
        """
        none = np.empty(0, dtype=int)
        error_model = mapping.error_model or settings.error_model
        if (
            settings.objective is ObjectiveType.LEAST_SQUARES
            or mapping.noise is not None
            or error_model is None
        ):
            return none, False
        values = ~np.isnan(y)
        nonpositive = (
            values & ~(y > 0.0)
            if error_model.excludes_nonpositive
            else np.zeros(y.shape, dtype=bool)
        )
        predose = (
            values & _at_start(x, predose_at) & (~(y > 0.0) | zeros)
            if predose_at is not None
            else np.zeros(y.shape, dtype=bool)
        )
        left_out = np.flatnonzero(nonpositive | predose)
        if not left_out.size:
            return none, False
        if left_out.size == np.count_nonzero(values):
            reasons = " and ".join(
                reason
                for reason, rows in (
                    ("the values which are not positive", nonpositive),
                    ("the rows before the first dose", predose),
                )
                if rows.any()
            )
            if kind is MappingKind.TRAINING:
                raise ValueError(
                    f"'{name}': the error model leaves out all "
                    f"{left_out.size} values, {reasons}; leave the mapping out "
                    "of the fit or give it an error model which takes its "
                    "values."
                )
            logger.info(
                "'%s': the error model would leave out every row, %s, the %s "
                "data keeps its rows with the noise of its errors.",
                name,
                reasons,
                kind.value,
            )
            return none, True
        if nonpositive.any():
            rows = np.flatnonzero(nonpositive)
            logger.info(
                "'%s': the rows %s of the values %s are left out, the error "
                "model leaves out the values which are not positive.",
                name,
                rows.tolist(),
                y[rows].tolist(),
            )
        if (predose & ~nonpositive).any():
            rows = np.flatnonzero(predose & ~nonpositive)
            logger.info(
                "'%s': the rows %s at the times %s of the values %s are left "
                "out, the error model leaves out the rows before the first "
                "dose, at the start of the simulation, where the model is 0.",
                name,
                rows.tolist(),
                np.asarray(x, dtype=float)[rows].tolist(),
                y[rows].tolist(),
            )
        return left_out, False

    def _warn_start_at_jump(self, k: int, plan: Plan, at_change: np.ndarray) -> None:
        """Warn about a curve which starts at a jump with a value which is not 0.

        The points at the start of a curve take the state after a change at
        it, the start of a collection, see `_first_after`. Where the change
        assigns the observed quantity, e.g. the reset of a collected amount,
        and such a point is not `0` (up to `ZERO_OF_A_CURVE` of the largest
        value of the curve), the data is more likely the end of a collection
        which started before it, e.g. urine collected from the dose whose first
        row is the amount at the reset, which takes the state before the change
        with the start of the curve at the dose (`FitMapping.start`). A curve
        with a start of its own, a curve of a single time, a curve at the start
        of its simulation and a collection starting at `0` at its reset are
        quiet. Only the assignment of the observed quantity itself counts: a
        dose into another state at the start of a curve of a concentration,
        e.g. a plasma curve from a dose which resets the urine, is the start of
        that curve; a quantity which the observed one reads through a rule or
        an observable model is not followed.

        Args:
            k: the index of the mapping, a timecourse over the time.
            plan: the plan of the first point of the mapping, the plan of its
                scan point, which `at_change` indexes.
            at_change: the change of every time of the data, see
                `Plan.at_change`.
        """
        if self.mapping_starts[k]:
            return
        first = self._at_start(k, plan)
        if not np.any(first) or np.all(first):
            return
        y = np.abs(np.asarray(self.y_references[k], dtype=float))
        values = np.asarray(self.y_references[k], dtype=float)[first]
        # `0` up to the precision of data read off a figure, a hundredth of
        # the largest value of the curve
        if not np.any(np.abs(values) > ZERO_OF_A_CURVE * np.nanmax(y)):
            return
        observed = self.yid_observable[k].strip("[]")
        events = plan.change_events
        tolerance = time_tolerance(plan.start, plan.end)
        for c in sorted(set(at_change[first].tolist()) - {-1}):
            if events[c].time <= plan.start + tolerance:
                # the data at the start sees the changes at the start
                continue
            jumps = [
                a.target
                for a in events[c].assignments
                if a.target.strip("[]") == observed
            ]
            if jumps:
                logger.warning(
                    "'%s': the curve of '%s' starts at the time %s, a change of "
                    "%s, so its first points %s take the state after it, the "
                    "start of a collection; if the data is the end of a "
                    "collection which started before, give the mapping the "
                    "start of its curve, e.g. FitMapping(..., start=0) for a "
                    "collection from a dose at 0.",
                    self.opid,
                    self._name(k),
                    self.curve_starts[k],
                    jumps,
                    values.tolist(),
                )
                return

    def _first_after(self, k: int, plan: Plan, at_change: np.ndarray) -> np.ndarray:
        """Get the change whose state before it every data point of a mapping takes.

        A data point at the time of a change after the start takes the state
        before the change, except the first points of a curve, the points at
        the start of the curve (`curve_starts`, up to the resolution of the
        time) if the mapping has data at a later time, which take the state
        after the change: the start of a collection, e.g. a cumulative amount
        which starts at `0` at a reset. A curve of a single time is no start of
        a collection, e.g. a total amount at the end of a collection or a
        pre-dose trough, and takes the state before the change. A curve whose
        start is before its data (`FitMapping.start`), e.g. urine collected
        from the dose whose first row is the end of the first collection, has
        no first points, and its point at the reset takes the amount collected.

        Args:
            k: index of the fit mapping, a timecourse over the time.
            plan: the plan of its group.
            at_change: the change every data point is at, see `Plan.at_change`.

        Returns:
            The index of the change of every data point which takes the state
            before it, `-1` for the other points.
        """
        first = self._at_start(k, plan)
        if np.all(first):
            return at_change
        return np.where(first, -1, at_change)

    def _at_start(self, k: int, plan: Plan) -> np.ndarray:
        """Get whether every data point of a mapping is at the start of its curve.

        Args:
            k: index of the fit mapping, a timecourse over the time.
            plan: the plan of its group.

        Returns:
            Whether the time of every data point is at the start of the curve
            (`curve_starts`) or before it, up to the resolution of the time.
        """
        times = np.asarray(self.x_references[k], dtype=float) - plan.time_shift
        start = self.curve_starts[k] - plan.time_shift
        return times <= start + time_tolerance(plan.start, plan.end)

    def _warn_dimension_target(
        self, k_group: int, scan: Scan | None, target: str, index: int
    ) -> None:
        """Warn about a fitted parameter whose target a dimension of the group sets.

        The points of a scan apply the values of its dimensions after the
        fitted values, so a dimension without `at` which sets the target of a
        fitted parameter wins and the parameter has no effect in the group. A
        dimension with `at` sets the target from its time on, before it the
        fitted value holds.
        """
        if scan is None:
            return
        for dimension in scan.dimensions:
            if dimension.at is None and target in dimension.values:
                logger.warning(
                    "'%s': the parameter '%s' is fitted in '%s', whose scan sets "
                    "its target '%s' in the dimension '%s'; the values of the "
                    "dimension win, so the parameter has no effect there.",
                    self.opid,
                    self.parameters[index].pid,
                    self.parameter_mapping_initialized.group_names[k_group],
                    target,
                    dimension.id,
                )

    def _group_derived_changes(self) -> None:
        """Resolve the derived changes of every simulation group.

        See `sbmlsim.fit.derived.resolve_derived_changes`, whose checks refuse
        what would make the objective flat or wrong.
        """
        self.group_derived = resolve_derived_changes(self)

    def _unit_factor(
        self,
        index: int,
        model: SBMLModel,
        unit: str | None,
        to_model: bool = True,
    ) -> float:
        """Get the factor between the unit of a parameter and its target in a model.

        A value is converted only when both the parameter and its target have
        a unit: a parameter without a unit is in the unit of the model, and a
        target without one, e.g. an entity of an SBML model without unit
        annotations, takes the value of the parameter as it is.

        Args:
            index: index of the parameter.
            model: the model of the target.
            unit: the unit of the parameter with the unit ids of the model
                resolved, see `ParameterMapping.parameter_units`.
            to_model: the factor from the unit of the parameter to the unit of
                the model, else from the unit of the model to the unit of the
                parameter.

        Returns:
            The factor a value is multiplied with, `1` without a conversion.

        Raises:
            UndefinedUnitError: if a unit is not a unit of pint.
            DimensionalityError: if the units have different dimensions.
        """
        parameter = self.parameters[index]
        target = parameter.target_id
        model_unit = model.uinfo.get(target)
        if not unit or not model_unit:
            return 1.0
        source, destination = (unit, model_unit) if to_model else (model_unit, unit)
        try:
            return float(
                model.uinfo.ureg.Quantity(1.0, source).to(destination).magnitude
            )
        except (UndefinedUnitError, DimensionalityError) as err:
            err.add_note(
                f"'{self.opid}': the parameter '{parameter.pid}' in "
                f"'{parameter.unit}' writes '{target}' in '{model_unit}', the "
                f"unit of the model. The unit of a parameter is a unit of pint "
                f"and of the unit ids of the model of its target."
            )
            raise

    def _add_error_models(
        self,
        settings: FitSettings,
        specs: Sequence[tuple[ErrorModel | None, str | None, np.ndarray]],
    ) -> None:
        """Add the noise models of the error models and their parameters.

        A mapping without a noise model of its own has the error model of its
        `FitMapping` or else the one of the settings, see
        `sbmlsim.fit.error_model`. The mappings of a group, the error group of
        a mapping or else its observed quantity, share the parameters of their
        error model, which a group with training data adds to the parameters
        of the fit (`noise_parameters`); a mapping of a group without training
        data keeps the noise of its errors. A fit of least squares reads no
        noise and adds none.

        Args:
            settings: the settings of the fit.
            specs: the error model, the error group and the rows of the data
                of every mapping.

        Raises:
            ValueError: for the mappings of a group with different error
                models, an additive SD of mappings of other units, two groups
                of one id, a noise parameter which is a
                parameter of the definition, or training data of a log-normal
                error model which is not positive; an evaluated mapping of such
                data keeps the noise of its errors.
        """
        from sbmlsim.fit.petab_v2.likelihood import default_sigma

        self.error_models = [None] * len(specs)
        if settings.objective is ObjectiveType.LEAST_SQUARES:
            named = [
                self._name(k)
                for k, (own, group, _) in enumerate(specs)
                if own is not None or group is not None
            ]
            if named:
                logger.warning(
                    "'%s': the error models and error groups of the mappings %s "
                    "are not used: a fit of least squares reads no noise.",
                    self.opid,
                    ", ".join(named),
                )
            return
        training = set(self.training_indices)
        # the error model and the mappings of every group, by its id
        groups = error_groups(
            [
                MappingNoise(
                    name=self._name(k),
                    model=own,
                    group=group,
                    observable=self.yid_observable[k],
                    own_noise=self.noise_models[k] is not None,
                )
                for k, (own, group, _) in enumerate(specs)
            ],
            settings.error_model,
            self.opid,
        )
        for _, model, mappings in groups.values():
            if not model.is_log:
                continue
            for k in list(mappings):
                y = np.asarray(self.y_references[k], dtype=float)
                below = np.flatnonzero(y <= 0.0)
                if k not in training and self._keeps_noise_of_errors[k]:
                    # evaluated data of which the error model would leave out
                    # every row, e.g. a predose row at the start alone, keeps the
                    # noise of its errors
                    mappings.remove(k)
                    continue
                if not below.size:
                    continue
                if k not in training:
                    # evaluated data which a log-normal noise does not take
                    # keeps the noise of its errors
                    mappings.remove(k)
                    continue
                row = int(specs[k][2][below[0]])
                raise ValueError(
                    f"'{self.opid}': the mapping '{self._name(k)}' has in row "
                    f"{row} of its data the value {float(y[below[0]])}, which the "
                    f"log-normal noise of its error model '{model.kind}' does not "
                    f"take: a log-normal noise requires positive training data."
                )
        defined = set(self.pids)
        noise_parameters: list[NoiseFitParameter] = []
        for gid in estimated_groups(groups, training):
            name, model, mappings = groups[gid]
            units = {k: str(self.y_units[k]) or "dimensionless" for k in mappings}
            if "a" in model.roles and len(set(units.values())) > 1:
                # an additive SD is one in the unit of every mapping of its
                # group; a relative one (`b`, `s`) has no unit
                named = ", ".join(f"'{self._name(k)}' ({units[k]})" for k in mappings)
                raise ValueError(
                    f"'{self.opid}': the error group '{name}' of the error model "
                    f"'{model.kind}' has the mappings {named} of other units; "
                    f"its additive SD 'a' is one in a single unit: group the "
                    f"quantities of one unit, or use the kind 'proportional' "
                    f"or 'log', whose SD is relative."
                )
            # the scale of the data of the group, which the bounds of `a` follow
            scale = default_sigma(
                np.concatenate(
                    [
                        np.asarray(self.y_references[k], dtype=float)
                        for k in mappings
                        if k in training
                    ]
                )
            )
            parameters: list[NoiseFitParameter] = []
            for role in model.roles:
                lower, upper, start = model.parameter_bounds(role, scale)
                parameter = NoiseFitParameter(
                    group=gid,
                    role=role,
                    start_value=start,
                    lower_bound=lower,
                    upper_bound=upper,
                    # a dimensionless unit of pint is the empty text
                    unit=units[mappings[0]] if role == "a" else "dimensionless",
                )
                if parameter.pid in defined:
                    raise ValueError(
                        f"'{self.opid}': the noise parameter '{parameter.pid}' of "
                        f"the error group '{groups[gid][0]}' is a parameter of the "
                        f"problem; a parameter of the model has another id."
                    )
                parameters.append(parameter)
            noise_parameters.extend(parameters)
            for k in mappings:
                sd = sd_of_rows(
                    model,
                    self.y_references[k],
                    self.y_errors[k],
                    self.y_errors_measured[k],
                    self.y_errors_log[k],
                )
                self.noise_models[k] = noise_model(model, gid, sd, parameters)
                self.error_models[k] = (model, gid)
        if not noise_parameters:
            return
        self._set_parameters([*self.parameters, *noise_parameters])
        self.scales = [
            *self.scales,
            *(ParameterScaleType.LOG10 for _ in noise_parameters),
        ]
        self._validate_parameters()

    def _check_drawn_target(self, parameter: FitParameter, model: SBMLModel) -> None:
        """Check a parameter whose target the draws of distrib of a model move.

        The value a draw takes is no parameter of a fit: the simulation draws
        it from its seed, and its distribution is fitted by the parameters
        the draw reads, e.g. `mu` of `k = normal(mu, 0.1)`. A value which
        follows a draw, e.g. `kd = 2 * k`, is fitted as any value of an
        initial assignment, the value of the parameter replaces it; it has no
        value as loaded, so the parameter starts from its start value.

        Raises:
            ValueError: if the target is the target of a draw, naming the
                draw and the parameters it reads, or if a target which follows
                a draw has no start value.
        """
        target = parameter.target_id
        drawn = _drawn_value(model, target)
        if drawn:
            raise ValueError(
                f"'{self.opid}': FitParameter '{parameter.pid}' writes "
                f"'{target}', {drawn}: a draw is no parameter of a fit."
            )
        if parameter.start_value is None and target not in model.changes:
            raise ValueError(
                f"'{self.opid}': FitParameter '{parameter.pid}' writes "
                f"'{target}', which follows the draws of distrib "
                f"{', '.join(model.draws)} of the model '{model}' and has no "
                f"value as loaded, so it requires a 'start_value'."
            )

    def _store_model_parameters(self) -> None:
        """Store the initial values of the fitted parameters in the models.

        The values are read from the first model as loaded, a model which
        starts from different values is reported: the current values of a
        model are the ones the simulation before it left, e.g. the references
        of a design of an experiment (#315). A parameter which is not an
        entity of the model starts from its start value.

        Raises:
            ValueError: if a parameter which is not an entity of the model
                has no start value, or if the target of a parameter is not an
                entity of the model.
            UndefinedUnitError: if the unit of a parameter is not a unit of
                pint and of the unit ids of the model, see `_unit_factor`.
            DimensionalityError: if the unit of a parameter and the unit of
                its target have different dimensions.
        """
        # `models` holds the model of every fit mapping, a model is read once
        models = list({id(model): model for model in self.models}.values())
        for k_model, model in enumerate(models):
            for k, parameter in enumerate(self.parameters):
                if isinstance(parameter, NoiseFitParameter):
                    self.xmodel[k] = parameter.start_value
                    continue
                target = parameter.target_id
                if parameter.is_external:
                    if parameter.start_value is None:
                        raise ValueError(
                            f"'{self.opid}': FitParameter '{parameter.pid}' "
                            f"writes '{target}', which is not an entity of the "
                            f"model, so it requires a 'start_value'."
                        )
                    self.xmodel[k] = parameter.start_value
                    continue
                drawn = model.is_drawn(target)
                if drawn:
                    # no value as loaded, see `_check_drawn_target`
                    self._check_drawn_target(parameter, model)
                    pid_value = np.nan
                else:
                    try:
                        pid_value = model.loaded_value(target)
                    except KeyError as err:
                        raise ValueError(
                            f"'{self.opid}': FitParameter '{parameter.pid}' writes "
                            f"'{target}', which is not an entity of the model "
                            f"'{model}'. A parameter which is not an entity of a "
                            f"model has the target '{EXTERNAL_PREFIX}<id>'."
                        ) from err
                if target in model.changes:
                    change = model.changes[target]
                    # the changes of a loaded model are in the units of the model
                    pid_value = (
                        change.magnitude if isinstance(change, Quantity) else change
                    )
                elif drawn:
                    # the start value is in the unit of the parameter
                    if k_model == 0:
                        self.xmodel[k] = parameter.start_value
                    continue
                if parameter.unit is not None:
                    pid_value *= self._unit_factor(
                        k,
                        model,
                        model.uinfo.resolve_unit(parameter.unit),
                        to_model=False,
                    )
                if k_model == 0:
                    self.xmodel[k] = pid_value
                elif not np.isclose(self.xmodel[k], pid_value):
                    logger.warning(
                        "%s: models start from different values for '%s': "
                        "'%s' != '%s'; the value of the first model is reported.",
                        self.opid,
                        parameter.pid,
                        self.xmodel[k],
                        pid_value,
                    )

    def parameter_set_model(self, sid: str = "model") -> ParameterSet:
        """Get the initial values of the fitted parameters in the model.

        The set is the reference a fitted set is compared against in a report.

        Args:
            sid: identifier of the set.

        Returns:
            Parameter set of the values the models start from.
        """
        return ParameterSet.from_model(
            parameters=self.parameters,
            x=self.xmodel,
            sid=sid,
            units=self.parameter_units,
        )

    def bind_parameter_set(self, parameter_set: ParameterSet) -> ParameterSet:
        """Convert a set to fit units, resolving declared model unit aliases.

        A value which the problem neither fits nor uses in its noise models
        changes nothing: the model keeps its own value. The set of a joint fit
        reported on one of its subsets carries such values, and the report
        would name them and simulate the model instead, so they are logged
        (#641). They stay in the set, which the report stores, and the bound
        set names them in `ParameterSet.unapplied`, so the stored
        `parameters.json`, the record of an adopted fit and the
        `credibility.json` of an assessment say which of their numbers took
        effect (#643).
        """
        units = self.parameter_units
        source_units = dict(parameter_set.units)
        for parameter in self.parameters:
            if (
                parameter.unit is not None
                and source_units.get(parameter.pid) == parameter.unit
            ):
                source_units[parameter.pid] = units[parameter.pid]
        known = set(units)
        for noise in self.noise_models:
            if noise is not None:
                known.update(parameter.pid for parameter in noise.parameters)
        extra = sorted(pid for pid in parameter_set.values if pid not in known)
        if extra and tuple(extra) not in self._named_extras:
            self._named_extras.add(tuple(extra))
            fitted = sorted(units)
            logger.warning(
                "'%s': the parameter set '%s' has the values %s, which the "
                "problem neither fits nor uses in its noise: they change "
                "nothing, the model keeps its values. The problem fits the "
                "%d parameters %s.",
                self.opid,
                parameter_set.sid,
                extra,
                len(fitted),
                fitted if len(fitted) <= 10 else [*fitted[:10], "..."],
            )
        return ParameterSet(
            parameter_set.sid,
            dict(parameter_set.values),
            source_units,
            parameter_set.cost,
            parameter_set.provenance,
            tuple(extra),
        ).to_units(units)

    @property
    def parameter_units(self) -> dict[str, str | None]:
        """Get the unit of every parameter in the units of pint, by parameter id.

        A unit id of the model of the target of a parameter is replaced by its
        expression, see `ParameterMapping.parameter_units`, so the units are
        the ones of the values of the parameter sets, the Fisher information
        and the designs of `sbmlsim.simulation.sampling`, which have no model.
        `None` is the unit of the model.

        Raises:
            ValueError: if the problem was not initialized.
        """
        units = [
            *self.parameter_mapping_initialized.parameter_units,
            *(p.unit for p in self.noise_parameters),
        ]
        return dict(zip(self.pids, units, strict=True))

    def set_simulator(self, simulator: Simulator | None) -> None:
        """Set the simulator on the runner and the experiments.

        The simulator runs the experiments of the runner, while the
        evaluations of the problem integrate with the settings of the
        integrator of its `FitSettings` of `initialize`. `None` keeps the
        simulator.

        Args:
            simulator: the simulator of the experiments.

        Raises:
            ValueError: if the problem was not initialized.
        """
        runner = self.runner_initialized
        runner.set_simulator(simulator)

    @property
    def runner_initialized(self) -> ExperimentRunner:
        """Runner of the problem, created in `initialize`."""
        if self.runner is None:
            raise ValueError(
                f"OptimizationProblem '{self.opid}' must be initialized first."
            )
        return self.runner

    @property
    def parameter_mapping_initialized(self) -> ParameterMapping:
        """Binding of the parameters to the simulations, created in `initialize`.

        Raises:
            ValueError: if the problem was not initialized.
        """
        if self.parameter_mapping is None:
            raise ValueError(
                f"No parameter mapping on OptimizationProblem '{self.opid}', "
                f"it is not initialized."
            )
        return self.parameter_mapping

    def optimize(
        self,
        size: int = 5,
        algorithm: OptimizationAlgorithmType = OptimizationAlgorithmType.LEAST_SQUARE,
        sampling: SamplingType = SamplingType.LOGUNIFORM_LHS,
        seed: int | None = None,
        timeout: float | None = None,
        on_run_finished: (
            Callable[[int, scipy.optimize.OptimizeResult, list[float]], None] | None
        ) = None,
        indices: Sequence[int] | None = None,
        threads: int | None = None,
        **kwargs: Any,
    ) -> tuple[list[scipy.optimize.OptimizeResult], list[list[float]]]:
        """Run the parameter optimization in sbmlsim-core.

        The problem must be initialized, i.e., the settings of the fit are the
        settings it was initialized with. sbmlsim-core fits the document of
        the problem (`DocumentProblem.fit`): it draws the start values of the
        runs from the seed (`start_values`), runs the optimizer of every run,
        the trust region reflective of `scipy.optimize.least_squares` or the
        differential evolution of `scipy.optimize.differential_evolution` with
        the least squares polish of its best member, next to each other on its
        threads, and reports every run as soon as it finished. A run of
        differential evolution draws its population from the stream of the
        seed of the fit advanced by its index. The optima agree with the ones
        of scipy within the tolerances of the optimizer, and a seed gives the
        same runs for any number of threads.

        A run converged when its status is one of `sbmlsim_core.FIT_CONVERGED`
        (of differential evolution the status of its population, a run
        stopped at its `maxiter` did not; the status of its polish is the
        `polish_status` of the run), and when its optimum is no failed
        evaluation: the residuals of a failed simulation are a finite penalty,
        whose plateau can meet the tolerances of the optimizer, so the optimum
        of every run is evaluated again and a failed one has an infinite cost.

        Args:
            size: number of optimizations, every one starts from its own sample.
            algorithm: optimization algorithm.
            sampling: sampling of the start values of least squares.
            seed: seed of the start values and of the populations; `None`
                draws one.
            timeout: seconds a single optimization may run, no limit if `None`.
                A run which is out of time keeps the parameters it reached and
                did not converge.
            on_run_finished: called with the index, the fit and the trajectory
                (empty, the engine answers with the cost of a run and not of
                its steps) of every finished optimization, as soon as it
                finished, i.e., to report the progress of a fit and to store
                the runs while it runs; a run which an interrupt stopped is not
                reported.
            indices: the runs which run, all `size` runs if `None`. Every given
                run keeps its index, its start values and its stream of a
                differential evolution, so the runs are the ones of the whole
                fit.
            threads: the threads of sbmlsim-core the runs run on, the CPUs of
                the process without (`sbmlsim.fit.core_problem.threads`).
            **kwargs: the arguments of the optimizer, see
                `check_optimizer_arguments`.

        A run which fails with an error of its own, of its optimizer or of the
        evaluations it asks for (e.g. a hook of a hybridization which raises),
        or whose optimum cannot be evaluated again, is a run of the status
        `sbmlsim_core.FIT_FAILED_RUN` with its message and an infinite cost,
        reported and kept
        as every run is, and the other runs go on.

        Returns:
            The fits and the trajectories of the optimizations, in the order of
            their index; a run which failed is part of them with its message.

        Raises:
            ValueError: if the indices are invalid, see `run_indices`, a bound
                does not suit the algorithm, or an argument of the optimizer
                is none sbmlsim-core runs, naming it.
            KeyboardInterrupt: if the fit is interrupted (Ctrl-C); the runs
                which finished were reported to `on_run_finished`.
        """
        if not isinstance(algorithm, OptimizationAlgorithmType):
            raise ValueError(f"optimizer is not supported: {algorithm!r}")
        selected = run_indices(size, indices)
        self._validate_parameters(algorithm)
        arguments = optimizer_options(algorithm, kwargs)
        seed = fit_seed(seed)
        options: dict[str, Any] = {
            "algorithm": algorithm.name,
            "size": int(size),
            "sampling": sampling.name,
            "arguments": arguments,
        }
        if timeout is not None:
            options["max_seconds"] = float(timeout)
        if indices is not None:
            options["indices"] = selected
        handle = self._fit_handle(threads)
        recorded = _option_metadata(self.optimizer_metadata(algorithm, kwargs))
        fits: dict[int, scipy.optimize.OptimizeResult] = {}

        def report(k: int, run: Mapping[str, Any]) -> None:
            """Keep a run which the engine reported and pass it on."""
            if run["status"] == STOPPED:
                # a run the interrupt stopped is no run of the fit
                return
            fit = self._fit_of(run, algorithm, recorded)
            fits[k] = fit
            if on_run_finished is not None:
                on_run_finished(k, fit, [])

        try:
            core_call(
                self.opid,
                lambda: handle.fit(seed=seed, on_run=report, **options),
                handle,
            )
        finally:
            # the error of a hook a failed run raised is the failure of that run
            # and of no later call of the problem of the fit
            derive = getattr(handle, DERIVE, None)
            if derive is not None:
                derive.error = None
        ordered = [fits[k] for k in selected if k in fits]
        return ordered, [[] for _ in ordered]

    def _fit_of(
        self,
        run: Mapping[str, Any],
        algorithm: OptimizationAlgorithmType,
        recorded: Mapping[str, Any],
    ) -> scipy.optimize.OptimizeResult:
        """Get a run of sbmlsim-core as the run of a fit, see `optimize`.

        The values of a run of the engine are the values of the entities of
        the model, which the factors of the units of the parameters carry
        into the units of the parameters (`fit_core._factors_of`), and its
        cost is the half sum of the squares of the rows of its request, which
        `fit_core.likelihood_constant` carries onto the cost of the problem.
        The optimum is evaluated again: a failed evaluation has an infinite
        cost and did not converge, see `optimize`, and an error of that
        evaluation fails the run alone. A run which failed with an error of
        its own (`sbmlsim_core.FIT_FAILED_RUN`, e.g. a hook of a hybridization
        which raised)
        stays at its start with an infinite cost and the error as its message,
        as a run of sbmlsim 0.57 which raised did. A run of differential
        evolution starts from no point of its own, as a run of scipy, so its
        start is `None`.
        """
        from sbmlsim.fit import core_problem, fit_core

        factors = np.asarray(fit_core._factors_of(self), dtype=float)
        x = np.asarray(run["values"], dtype=float) / factors
        status = str(run["status"])
        cost = float(run["cost"]) + fit_core.likelihood_constant(self)
        core = import_core()
        failed_run = str(core.FIT_FAILED_RUN)
        success = status in core.FIT_CONVERGED
        message = status
        if status == failed_run:
            cost, success = float("inf"), False
            reason = str(run.get("message") or "the run failed")
            # a wall clock deadline which fired names itself and what to do
            interrupted = core_problem.deadline_error(self.opid, reason)
            message = f"{status}: {reason if interrupted is None else interrupted}"
            logger.error("%s: a run of the fit failed: %s", self.opid, message)
        else:
            try:
                _, failed = _sanitized(
                    *core_call(
                        self.opid,
                        lambda: self.core.residuals(self.to_scale(x)),
                        self.core,
                    )
                )
            except Exception as err:
                # an error of the evaluation of the optimum fails the run alone
                failed = True
                message = (
                    f"{failed_run}: the evaluation of the optimum failed: "
                    f"{type(err).__name__}: {err}"
                )
                logger.error("%s: a run of the fit failed: %s", self.opid, message)
            if failed or not np.isfinite(cost):
                cost, success = float("inf"), False
                if message == status:
                    message = (
                        f"{status}: the optimum is a failed simulation or a cost "
                        f"which is not finite"
                    )
        fit = scipy.optimize.OptimizeResult(
            x=x,
            x0=None
            if algorithm is OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION
            else np.asarray(run["start"], dtype=float) / factors,
            cost=cost,
            success=success,
            status=status,
            message=message,
            duration=float(run["seconds"]),
            nfev=int(run["evaluations"]),
            algorithm=algorithm.name,
            optimizer_kwargs={**recorded, "jacobian": str(run["jacobian"])},
        )
        if run.get("polish_status") is not None:
            fit.polish_status = str(run["polish_status"])
        return fit

    def _fit_handle(self, threads: int | None) -> Any:
        """Get the problem of sbmlsim-core a fit of some threads runs on.

        A fit runs on a problem of its own, built from the document of the
        problem (`_fit_document`) for its number of threads and the start
        values of the parameters, the one of the last fit kept, and not on the
        one the evaluations run on (`core`):
        the engine reports a run of a fit while the fit runs on, and the
        optimum of the run is evaluated again on `core` meanwhile, see
        `_fit_of`.
        """
        from sbmlsim.fit import core_problem

        n = core_problem.threads() if threads is None else max(1, int(threads))
        document = self._fit_document()
        key = (n, tuple(p.start_value for p in self.parameters))
        handle = self._fit_handles.get(key)
        if handle is None:
            handle = core_problem.build(self, document, n_threads=n)
            # the problem of the last fit is kept, so a problem whose start
            # values change between its fits holds one and no more
            self._fit_handles = {key: handle}
        return handle

    def _fit_document(self) -> dict[str, Any]:
        """Get the document of a fit, with the start values the parameters have now.

        The start values of the parameters are what a fit starts from with
        `SamplingType.START` and what a parameter of an infinite bound starts
        from, and a caller sets them after `initialize` (`x0`), so the
        document of a fit carries the ones the parameters have when it runs.
        """
        document = self.document
        starts = [
            None if p.start_value is None else float(p.start_value)
            for p in self.model_parameters
        ]
        # the start of a noise parameter is its value in the noise of the
        # mappings, which sbmlsim-core joins to the parameters
        noise_starts = {p.pid: float(p.start_value) for p in self.noise_parameters}  # ty: ignore[invalid-argument-type]
        named = [
            parameter
            for mapping in document["mappings"]
            for parameter in mapping["noise"]["parameters"]
            if parameter["estimate"] and parameter["id"] in noise_starts
        ]
        if starts == [p["start_value"] for p in document["parameters"]] and all(
            parameter["value"] == noise_starts[parameter["id"]] for parameter in named
        ):
            return document
        document = deepcopy(document)
        for parameter, start in zip(document["parameters"], starts, strict=True):
            parameter["start_value"] = start
        for mapping in document["mappings"]:
            for parameter in mapping["noise"]["parameters"]:
                if parameter["estimate"] and parameter["id"] in noise_starts:
                    parameter["value"] = noise_starts[parameter["id"]]
        return document

    def start_values(
        self,
        size: int,
        algorithm: OptimizationAlgorithmType = OptimizationAlgorithmType.LEAST_SQUARE,
        sampling: SamplingType = SamplingType.LOGUNIFORM_LHS,
        seed: int | None = None,
    ) -> list[np.ndarray | None]:
        """Get the start values of the runs of a fit, the ones sbmlsim-core draws.

        `sbmlsim_core.fitproblem.starts` of the document of the problem: the
        start values of all runs at once, so that they only depend on the seed
        and the number of runs, the ones `optimize` starts from, see
        `SamplingType`. The problem must be initialized.

        Args:
            size: number of optimizations.
            algorithm: optimization algorithm. The global optimizer draws its
                own population, its runs start from `None`.
            sampling: sampling of the start values of the local optimizer.
            seed: seed of the sampling; `None` draws one.

        Returns:
            One start vector per run, in the units of the parameters, `None`
            for the global optimizer.
        """
        if algorithm is not OptimizationAlgorithmType.LEAST_SQUARE:
            return [None] * size
        fitproblem = core_module("fitproblem")
        starts = core_call(
            self.opid,
            lambda: fitproblem.starts(
                self._fit_document(),
                size=int(size),
                seed=fit_seed(seed),
                sampling=sampling.name,
            ),
        )
        return [np.asarray(start, dtype=float) for start in starts]

    @staticmethod
    def check_optimizer_arguments(
        algorithm: OptimizationAlgorithmType,
        arguments: Mapping[str, Any],
    ) -> None:
        """Check that sbmlsim-core runs the arguments of the optimizer of a fit.

        The arguments of a fit are the ones of `scipy.optimize.least_squares`
        or `scipy.optimize.differential_evolution` which the optimizers of
        sbmlsim-core run (`sbmlsim_core.fitproblem.check_options`): of least
        squares `method="trf"`, `jac="2-point"`, `x_scale`, `diff_step`,
        `ftol`, `xtol`, `gtol` and `max_nfev`, of differential evolution
        `maxiter`, `popsize`, `tol`, `atol`, `mutation`, `recombination` and
        `polish` (`"least_squares"` or `False`), with the strategy, the
        initialization and the updating sbmlsim-core runs. Any other argument
        is refused by its name, e.g. `method="lm"`, a robust `loss` of scipy
        (the loss of a fit is `FitSettings.loss_function`) or `workers`
        (sbmlsim-core runs the fit on its threads).

        Args:
            algorithm: optimization algorithm.
            arguments: the arguments of the optimizer by their names.

        Raises:
            TypeError: for a removed argument, e.g. `engine_fit`, naming it,
                see `sbmlsim.engine.REMOVED_ARGUMENTS`.
            ValueError: if the algorithm is none of `OptimizationAlgorithmType`
                or an argument is none sbmlsim-core runs, naming it.
        """
        check_removed(arguments, "The optimizer of a fit")
        if not isinstance(algorithm, OptimizationAlgorithmType):
            raise ValueError(f"optimizer is not supported: {algorithm!r}")
        fitproblem = core_module("fitproblem")
        options = {
            "seed": 0,
            "algorithm": algorithm.name,
            "arguments": optimizer_options(algorithm, arguments),
        }
        try:
            fitproblem.check_options(options)
        except fitproblem.FitProblemError as err:
            raise ValueError(
                f"The arguments of the optimizer of the {algorithm.name} fit are "
                f"invalid: {err}"
            ) from err

    def optimizer_arguments(
        self, algorithm: OptimizationAlgorithmType, kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Get the arguments of the optimizer with the defaults of the problem.

        The defaults which follow the relative tolerance of the integrator of
        the settings, as sbmlsim-core applies them: an omitted derivative step
        retains the automatic integration-noise rule, and the tolerances
        `ftol`, `xtol` and `gtol` of `default_tolerance`, unless given, and
        differential evolution its population of `DE_POPSIZE` members per
        parameter, updated once per generation (`updating="deferred"`), and
        the least squares polish of its best member (`LEAST_SQUARES_POLISH`),
        unless given. They are the arguments a run records, and the ones
        sbmlsim-core re-optimizes a point of a profile with, see
        `sbmlsim.fit.identifiability`.

        Args:
            algorithm: optimization algorithm.
            kwargs: the arguments given for the optimizer.

        Returns:
            The arguments.
        """
        arguments = dict(kwargs)
        relative_tolerance = self.settings_initialized.relative_tolerance
        if algorithm is OptimizationAlgorithmType.LEAST_SQUARE:
            for name in ("ftol", "xtol", "gtol"):
                arguments.setdefault(name, default_tolerance(relative_tolerance))
        if algorithm is OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION:
            arguments.setdefault("updating", "deferred")
            arguments.setdefault("popsize", DE_POPSIZE)
            arguments.setdefault("polish", LEAST_SQUARES_POLISH)
        return arguments

    def optimizer_metadata(
        self, algorithm: OptimizationAlgorithmType, kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Get the arguments of the optimizer a run records, preserving step omission.

        `optimizer_arguments` with the defaults of the optimizers of
        sbmlsim-core for the arguments it does not set (`OPTIMIZER_DEFAULTS`,
        of least squares `max_nfev` 100 per parameter), which the methods of a
        report describe the optimizer by. An automatic `diff_step` stays
        omitted so replay cannot turn it into an explicit relative step.
        """
        defaults = dict(OPTIMIZER_DEFAULTS[algorithm])
        if algorithm is OptimizationAlgorithmType.LEAST_SQUARE:
            defaults["max_nfev"] = 100 * len(self.parameters)
            if "diff_step" not in kwargs:
                # Omission selects the ODE-noise-aware automatic step. Explicit
                # None is SciPy's machine-precision rule and must stay distinct.
                defaults.pop("diff_step", None)
        return {**defaults, **self.optimizer_arguments(algorithm, kwargs)}

    def predictions(
        self,
        x: np.ndarray,
        indices: Sequence[int] | None = None,
        *,
        factors: Mapping[str, float] | None = None,
    ) -> dict[int, np.ndarray]:
        """Get the simulation of fit mappings at their reference data.

        See `evaluations`, whose predictions these are; a prediction without a
        value is `NaN`.

        Args:
            x: values of the parameters in the units of the parameters, i.e.
                on the linear scale, in the order of the parameters.
            indices: indices of the fit mappings, the training data by
                default.
            factors: the factors of the values of targets of a subject, see
                `evaluations`.

        Returns:
            The prediction at the reference data of every mapping, by the
            index of the mapping.
        """
        return {
            k: evaluation.prediction
            for k, evaluation in self.evaluations(x, indices, factors=factors).items()
        }

    def evaluations(
        self,
        x: np.ndarray,
        indices: Sequence[int] | None = None,
        *,
        factors: Mapping[str, float] | None = None,
    ) -> dict[int, MappingEvaluation]:
        """Get the simulation of fit mappings at their reference data.

        The predictions are the values of the observable as they are
        simulated, i.e. the baseline of a curve is not subtracted, whatever
        the residual of the settings is. A prediction without a value, e.g. a
        PK parameter of a point without a terminal phase, stays `NaN` here, so
        that a likelihood sees it, while `residuals` gives the failure residual
        for it, which keeps an optimizer going. sbmlsim-core simulates them:
        the evaluation of every mapping without factors, the predictions of
        the complete data bit for bit, and a subject with them, see
        `subject_predictions`.

        Args:
            x: values of the parameters in the units of the parameters, i.e.
                on the linear scale, in the order of the parameters of the
                problem.
            indices: indices of the fit mappings, the training data by
                default.
            factors: target -> the factor of its value in every simulation,
                the inputs of a subject relative to the inputs of the
                simulations (e.g. a body weight 1.2 times the one of every
                study group), applied after the parameters; `None` for the
                simulations as defined.

        Returns:
            The prediction at the reference data of every mapping, by the
            index of the mapping.

        Raises:
            ValueError: if the problem is not initialized, if `x` does not have
                a value for every parameter, if an index is not the index of a
                fit mapping, if a simulation failed or a target of the factors
                cannot be scaled.
        """
        if not factors:
            return self._evaluated(x, indices)
        targets = tuple(factors)
        row = np.array([[float(factors[t]) for t in targets]], dtype=float)
        ((evaluated, failed),) = self.subject_predictions(x, targets, row, indices)
        if failed:
            raise ValueError(
                f"'{self.opid}': the simulation of the fit mappings "
                f"{[self._name(k) for k in sorted(evaluated)]} failed for the "
                f"parameters '{dict(zip(self.pids, np.asarray(x), strict=True))}'."
            )
        return {k: MappingEvaluation(prediction=v) for k, v in evaluated.items()}

    def _evaluated(
        self, x: np.ndarray, indices: Sequence[int] | None
    ) -> dict[int, MappingEvaluation]:
        """Get the evaluations of fit mappings of no subject, see `evaluations`.

        The predictions of sbmlsim-core of the chosen mappings, which simulates
        their groups and no other, so a failure of another group does not
        raise: the simulated values of the complete data
        (`residuals(complete_data=True)`) bit for bit.
        """
        values = np.asarray(x, dtype=float)
        if values.shape != (len(self.pids),):
            raise ValueError(
                f"'{self.opid}': the predictions require one value per "
                f"parameter, but '{values.size}' values are given for the "
                f"'{len(self.pids)}' parameters '{self.pids}'."
            )
        chosen = sorted(set(self.training_indices if indices is None else indices))
        invalid = sorted(set(chosen) - set(self.indices()))
        if invalid:
            raise ValueError(
                f"'{self.opid}': the indices {', '.join(f"'{k}'" for k in invalid)} "
                f"are not indices of fit mappings, which are '0' to "
                f"'{len(self.mapping_keys) - 1}'."
            )
        xlog = self.to_scale(values)
        # the groups of the chosen mappings and no other, as sbmlsim 0.57 simulated them
        predictions, failed = core_call(
            self.opid, lambda: self.core.predictions(xlog, chosen), self.core
        )
        if failed:
            raise ValueError(
                f"'{self.opid}': the simulation of the fit mappings "
                f"{[self._name(k) for k in chosen]} failed for the parameters "
                f"'{dict(zip(self.pids, values, strict=True))}'."
            )
        return {
            k: MappingEvaluation(prediction=np.asarray(predictions[k], dtype=float))
            for k in chosen
        }

    def subject_predictions(
        self,
        x: np.ndarray,
        targets: Sequence[str],
        factors: np.ndarray,
        indices: Sequence[int] | None = None,
    ) -> list[tuple[dict[int, np.ndarray], bool]]:
        """Get the predictions of subjects, one batch of sbmlsim-core.

        A subject is the problem with the values of `targets` in every
        simulation times its factors, applied after the parameters; the
        problems of a set of targets and mappings are prepared once on the
        problem of the engine.

        Args:
            x: values of the parameters in the units of the parameters, i.e.
                on the linear scale, in the order of the parameters.
            targets: the targets of the factors.
            factors: the factors of every subject, a row per subject and a
                column per target.
            indices: indices of the fit mappings, the training data by
                default.

        Returns:
            Per subject the prediction of every mapping by its index (`NaN`
            where it has none) and whether its simulation failed.

        Raises:
            ValueError: if `x` does not have a value for every parameter, if an
                index is not the index of a fit mapping, or if sbmlsim-core
                refuses a target of the factors.
        """
        values = np.asarray(x, dtype=float)
        if values.shape != (len(self.pids),):
            raise ValueError(
                f"'{self.opid}': the predictions require one value per "
                f"parameter, but '{values.size}' values are given for the "
                f"'{len(self.pids)}' parameters '{self.pids}'."
            )
        chosen = sorted(set(self.training_indices if indices is None else indices))
        invalid = sorted(set(chosen) - set(self.indices()))
        if invalid:
            raise ValueError(
                f"'{self.opid}': the indices {', '.join(f"'{k}'" for k in invalid)} "
                f"are not indices of fit mappings, which are '0' to "
                f"'{len(self.mapping_keys) - 1}'."
            )
        rows = np.atleast_2d(np.asarray(factors, dtype=float))
        if rows.shape[1] != len(targets):
            raise ValueError(
                f"'{self.opid}': a subject has a factor per target {list(targets)}, "
                f"but the factors have the shape {rows.shape}."
            )
        answers = core_call(
            self.opid,
            lambda: self.core.subject_predictions(
                [(values, row) for row in rows], list(targets), indices=chosen
            ),
            self.core,
        )
        return [
            (
                {k: np.asarray(predictions[k], dtype=float) for k in chosen},
                bool(failed),
            )
            for predictions, failed in answers
        ]

    def _name(self, k: int) -> str:
        """Get `<experiment>.<mapping>` of a fit mapping."""
        return f"{self.experiment_keys[k]}.{self.mapping_keys[k]}"

    def cost_least_square(self, xlog: np.ndarray) -> float:
        """Get the cost of parameters, `0.5 * sum(r**2)` of the residuals.

        The cost of a likelihood objective is the negative log-likelihood or
        log posterior, the half sum of squares of its residuals without the
        constant of their offsets, `DocumentProblem.offset` of sbmlsim-core.
        """
        res_weighted: np.ndarray = self.residuals(xlog)  # ty: ignore[invalid-assignment]
        return self._cost_of(res_weighted, self._last_evaluation_failed)

    def _cost_of(self, residuals: np.ndarray, failed: bool) -> float:
        """Get the cost of a residual vector, infinite for a failed evaluation."""
        if failed:
            return float("inf")
        return float(0.5 * np.sum(np.square(residuals))) - self.core.offset

    @property
    def prior(self) -> JointPrior:
        """Get the prior of the parameters, see `sbmlsim.fit.priors`."""
        if self._prior is None:
            self._prior = JointPrior(self.parameters, self.prior_correlation)
        return self._prior

    @property
    def prior_residual_count(self) -> int:
        """Get the number of residuals of the priors, the last ones of `residuals`.

        They are part of the residuals of a fit of `ObjectiveType.POSTERIOR`
        only, the others have none.
        """
        if self.objective is not ObjectiveType.POSTERIOR:
            return 0
        return len(self.prior)

    def log_prior_density(self, x: np.ndarray) -> float:
        """Get the log density of the prior of the parameters.

        Args:
            x: values of the parameters on the linear scale.

        Returns:
            The log density of the joint prior, see `sbmlsim.fit.priors`, also
            for an objective which does not use it.
        """
        return self.prior.log_density(np.asarray(x, dtype=float))

    def evaluate_cost(self, xlog: np.ndarray) -> float:
        """Get the cost of parameters, `cost_least_square`, of one evaluation.

        Args:
            xlog: the parameters in the space the optimizer searches.

        Returns:
            The cost, infinite for a simulation which failed.
        """
        return self.evaluate_residuals(xlog)[1]

    def evaluate_residuals(self, xlog: np.ndarray) -> tuple[np.ndarray, float]:
        """Get the residuals and the cost of parameters, one evaluation.

        Args:
            xlog: the parameters in the space the optimizer searches.

        Returns:
            The weighted residuals and the cost the run records, which is
            infinite for a simulation which failed.
        """
        return self._evaluate_batch([xlog])[0]

    def evaluate_residuals_many(
        self, vectors: Sequence[np.ndarray], threads: int | None = None
    ) -> list[tuple[np.ndarray, float]]:
        """Get the residuals and the cost of a batch of parameter vectors.

        What `evaluate_residuals` is for one vector: the vectors of a batch
        are one batch of sbmlsim-core, which runs their simulations on its
        threads (`sbmlsim.fit.core_problem.threads`).

        The value of a vector is the one of its own evaluation: the engine
        holds no state between two requests and every thread simulates on an
        instance of its own, so the batch changes no number.

        Args:
            vectors: the parameter vectors in the space the optimizer
                searches.
            threads: not used, the threads of the problem of the engine are
                the ones of `initialize`.

        Returns:
            The weighted residuals and the cost of every vector, in the order
            of the vectors.
        """
        return self._evaluate_batch(vectors)

    def evaluate_cost_many(
        self, vectors: Sequence[np.ndarray], threads: int | None = None
    ) -> list[float]:
        """Get the cost of a batch of parameter vectors, see `evaluate_residuals_many`.

        Args:
            vectors: the parameter vectors in the space the optimizer
                searches.
            threads: not used, see `evaluate_residuals_many`.

        Returns:
            The cost of every vector, in the order of the vectors, infinite
            for a simulation which failed.
        """
        return [cost for _, cost in self._evaluate_batch(vectors)]

    def _evaluate_batch(
        self, vectors: Sequence[np.ndarray]
    ) -> list[tuple[np.ndarray, float]]:
        """Evaluate every vector of a batch as one batch of sbmlsim-core.

        Args:
            vectors: the parameter vectors in the space the optimizer
                searches.

        Returns:
            The residuals and the cost of every vector, in the order of the
            vectors.
        """
        if not len(vectors):
            return []
        answers = core_call(
            self.opid,
            lambda: self.core.residuals_many(
                [np.asarray(xlog, dtype=float) for xlog in vectors]
            ),
            self.core,
        )
        evaluated = [_sanitized(values, failed) for values, failed in answers]
        return [
            (residuals, self._cost_of(residuals, failed))
            for residuals, failed in evaluated
        ]

    @property
    def document(self) -> dict[str, Any]:
        """Get the document `fitproblem/1` of the initialized problem.

        Built once by `initialize` (`sbmlsim.fit.problem_contract.fit_problem`),
        the document every problem of sbmlsim-core of the problem is built
        from: the one of the evaluations (`core`), the ones of a fit
        (`_fit_handle`), the request of the profiles of the engine and the
        likelihood of a problem of least squares. A copy is changed, never
        the document.

        Raises:
            ValueError: if the problem is not initialized.
        """
        if self._document is None:
            raise ValueError(
                f"OptimizationProblem '{self.opid}' must be initialized first."
            )
        return self._document

    @property
    def core(self) -> Any:
        """Get the problem of sbmlsim-core, built by `initialize`.

        The `sbmlsim_core.fitproblem.DocumentProblem` of the document of the
        problem, which every evaluation runs on, see
        `sbmlsim.fit.core_problem`.

        Raises:
            ValueError: if the problem is not initialized.
        """
        if self._core is None:
            raise ValueError(
                f"OptimizationProblem '{self.opid}' must be initialized first."
            )
        return self._core

    def jacobian(
        self, xlog: np.ndarray, step: float | None = None, of: str = "auto"
    ) -> tuple[np.ndarray, str, float]:
        """Get the jacobian of the residuals of the data at a point.

        The jacobian of sbmlsim-core, `DocumentProblem.jacobian`: the forward
        sensitivities of its conditions where the problem has them
        (`refused_jacobian` is `None`), else the central differences of the
        residuals at the relative `step`; the rows of the priors of a
        posterior are no part of it.

        Args:
            xlog: the point, in the space the optimizer searches.
            step: the relative step of the central differences, the cube root
                of the relative tolerance of the integrator without.
            of: `"auto"`, `"sensitivities"` or `"central_differences"`.

        Returns:
            The jacobian (a row per residual of the data and a column per
            parameter), where it comes from (`"sensitivities"` or
            `"central_differences"`) and the step it took, `0` for the
            sensitivities.

        Raises:
            ValueError: if the problem is not initialized, or sbmlsim-core
                refuses the jacobian, e.g. the sensitivities of a problem which
                has none.
        """
        answer = core_call(
            self.opid,
            lambda: self.core.jacobian(np.asarray(xlog, dtype=float), step=step, of=of),
            self.core,
        )
        return (
            np.asarray(answer["values"], dtype=float),
            str(answer["jacobian_of"]),
            float(answer["step"]),
        )

    @property
    def refused_jacobian(self) -> str | None:
        """Get why the problem has no forward sensitivities, `None` if it has them.

        Its `jacobian` is the one of the central differences then, see
        `DocumentProblem.refused_jacobian` of sbmlsim-core.
        """
        refused: str | None = self.core.refused_jacobian
        return refused

    def optimizer_jacobian(self, xlog: np.ndarray) -> np.ndarray:
        """Get the jacobian an optimizer of sbmlsim-core steps with at a point.

        The jacobian of the whole residual vector, the rows of the priors
        included, in the space the optimizer searches.
        """
        return np.asarray(
            core_call(
                self.opid,
                lambda: self.core.optimizer_jacobian(np.asarray(xlog, dtype=float)),
                self.core,
            ),
            dtype=float,
        )

    def residuals(
        self, xlog: np.ndarray, complete_data: bool = False
    ) -> np.ndarray | dict[str, list[Any]]:
        """Calculate residuals for given parameter vector.

        Optimization is performed in logarithmic parameter space to
        account for xtol in largely varying parameters.
        see https://github.com/scipy/scipy/issues/7632

        sbmlsim-core evaluates the problem: the residuals of the training data
        through the weights, the noise and the loss of the settings, the rows
        of the scales of the noise of a likelihood and of the priors of a
        posterior in their places, see `sbmlsim.fit.core_problem`. A failed
        evaluation has the residuals of a failure and an infinite cost.

        Args:
            xlog: logarithmic parameter vector.
            complete_data: return the simulations, residuals and costs of every
                fit mapping instead of the vector of weighted residuals.

        Returns:
            Vector of weighted residuals, or the complete data of the mappings.

        Raises:
            ValueError: if the problem is not initialized, or the complete
                data of a failed simulation is asked for.
        """
        if complete_data:
            return self._complete_data(np.asarray(xlog, dtype=float))
        ((values, failed),) = core_call(
            self.opid,
            lambda: self.core.residuals_many([np.asarray(xlog, dtype=float)]),
            self.core,
        )
        residuals, failed = _sanitized(values, failed)
        self._last_evaluation_failed = failed
        self._cost_offset = self.core.offset
        return residuals

    def _complete_data(self, xlog: np.ndarray) -> dict[str, list[Any]]:
        """Get the complete data of every fit mapping at a point, see `residuals`.

        Per mapping in its order the curve of its simulation for a report
        (`x_obs`, `y_obs`), its predictions at its data (`y_obsip`, the
        baseline subtracted for the residuals to the baseline), its residuals
        (in units of the scale of the noise for a likelihood), its weighted
        residuals, its absolute and normalized residuals and its cost, all of
        sbmlsim-core: the evaluation of every mapping and the curves of a
        report. A mapping whose curve sbmlsim-core does not draw has no curve,
        empty `x_obs` and `y_obs`, and the reason is logged.
        """
        from sbmlsim.fit.petab_v2.likelihood import noise_model_of, normalized_of_data

        evaluated = core_call(self.opid, lambda: self.core.evaluate(xlog), self.core)
        curves = core_call(self.opid, lambda: self.core.curves(xlog), self.core)
        curve_of = {int(curve["mapping"]): curve for curve in curves}
        likelihood = self.objective is not ObjectiveType.LEAST_SQUARES
        residual_data: dict[str, list[Any]] = defaultdict(list)
        for evaluation in sorted(evaluated, key=lambda e: int(e["mapping"])):
            k = int(evaluation["mapping"])
            y_obsip = np.asarray(evaluation["predictions"], dtype=float)
            weighted = np.asarray(evaluation["weighted"], dtype=float)
            reference = np.asarray(self.y_references[k], dtype=float)
            res_abs = y_obsip - reference
            mean = np.mean(reference)
            res_norm = res_abs / mean if mean != 0.0 else np.full_like(res_abs, np.nan)
            scale = np.asarray(evaluation["scale"] or [], dtype=float)
            if likelihood:
                distribution = noise_model_of(self, k).distribution
                residuals = normalized_of_data(weighted, distribution)
                squares = np.sum(np.square(weighted)) + np.sum(np.square(scale))
                cost = 0.5 * float(squares) - float(evaluation["offset"])
            else:
                normalized = self.residual in {
                    ResidualType.NORMALIZED,
                    ResidualType.NORMALIZED_TO_BASELINE,
                }
                residuals = res_norm if normalized else res_abs
                if normalized and not (mean != 0.0 and np.isfinite(mean)):
                    # data of a zero mean has no normalized residuals, which
                    # divide by the mean: sbmlsim-core gives such a mapping of
                    # the evaluation measurements of no information, whose
                    # weighted residuals and cost are `NaN` here as in 0.57
                    weighted = np.full_like(weighted, np.nan)
                cost = 0.5 * float(np.sum(np.power(weighted, 2)))
            curve = curve_of.get(k)
            if curve is None or curve["refused"] is not None:
                # a mapping whose curve sbmlsim-core does not draw has none
                logger.warning(
                    "%s: the fit mapping '%s' has no curve of its simulation: %s",
                    self.opid,
                    self.mapping_keys[k],
                    "sbmlsim-core draws none" if curve is None else curve["refused"],
                )
                x_obs = np.empty(0)
                y_obs = np.empty(0)
            else:
                x_obs = np.asarray(curve["x"], dtype=float)
                y_obs = np.asarray(curve["y"], dtype=float)
            residual_data["x_obs"].append(x_obs)
            residual_data["y_obs"].append(y_obs)
            residual_data["y_obsip"].append(y_obsip)
            residual_data["residuals"].append(residuals)
            residual_data["weights_curve"].append(self.weights_curves[k])
            residual_data["residuals_weighted"].append(weighted)
            residual_data["res_abs"].append(res_abs)
            residual_data["res_norm"].append(res_norm)
            residual_data["cost"].append(cost)
        return residual_data


def _drawn_value(model: SBMLModel, target: str) -> str | None:
    """Describe a target which is the value of a draw of distrib, see `_check_drawn_target`.

    Args:
        model: the model.
        target: the target, e.g. `k` or the concentration `[S]` of a species.

    Returns:
        The value of the draw in words, naming the draw and the parameters
        it reads to fit instead, `None` for a target which is no draw.
    """
    symbol = target[1:-1] if target.startswith("[") and target.endswith("]") else target
    draws = model.draws_at(symbol)
    if not draws:
        return None
    reads = model.assignment_reads(symbol)
    instead = (
        f"the parameters it reads instead, '{', '.join(reads)}'"
        if reads
        else "a parameter of its distribution instead"
    )
    return (
        f"the value of the draw {', '.join(draws)} of distrib of the model "
        f"'{model}', which every simulation draws from its seed; fit {instead}"
    )
