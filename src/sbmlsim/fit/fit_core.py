"""The profiles of an optimization problem walked in the engine, the contract `fit/1`.

The engine walks the profiles of the identifiability of an optimum itself,
from one request: the two sides of every profile and the fits of the other
parameters at its points all run in rust, on the threads of one batch, and
the analysis reaches python once, as an answer.

The request is the one sbmlsim-core plans from the document `fitproblem/1` of
the problem (`OptimizationProblem.document`, `sbmlsim_core.fitproblem.build`),
the one every evaluation of the problem runs on as well
(`sbmlsim.fit.core_problem`), with the optimum and the identifiability of an
analysis (`request_of`). `profile_points` walks the profiles on it, and
`gaps_of_the_profiles` says what keeps an analysis out of the engine: an
argument of the optimizer of a point which is no setting of the engine, the
derived values of a hybridization, which the host answers in the words of the
document only, or an analysis the engine does not walk. A fit itself runs on
the problem of the document, `OptimizationProblem.optimize`.

The engine searches the values of the entities of the model, so a parameter
of its own unit is carried into the unit of its target by its factor
(`_factors_of`), and the cost of a run or of a point of a likelihood or of a
posterior is the half sum of the squares of the rows of the request, which
`likelihood_constant` carries onto the cost of the problem.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from sbmlsim.engine import core_module, import_core
from sbmlsim.fit.core_problem import core_call, model_sources, observe_of
from sbmlsim.fit.options import ObjectiveType, OptimizationAlgorithmType

if TYPE_CHECKING:  # pragma: no cover
    from sbmlsim.fit.optimization import OptimizationProblem

if TYPE_CHECKING:
    # `sbmlsim.fit.identifiability` imports this module, so the settings of a
    # profile are a type and no import of its own
    from sbmlsim.fit.identifiability import ProfileSettings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Gap:
    """Something of an optimization problem which the engine cannot fit.

    Attributes:
        code: what the gap is about, e.g. `objective` or `observable`.
        message: what keeps the problem out of the engine, a sentence.
    """

    code: str
    message: str


#: the algorithm of a request of the engine, by the algorithm of the fit; the
#: differential evolution of the engine takes the block of its population
ALGORITHMS: dict[OptimizationAlgorithmType, str] = {
    OptimizationAlgorithmType.LEAST_SQUARE: "trust_region",
    OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION: "differential_evolution",
}

#: where a jacobian of a step of the engine comes from: the forward
#: sensitivities of the conditions of the request, which are the derivatives
#: of the residuals, or a forward difference quotient of a relative step of
#: `1e-3`
SENSITIVITIES = "sensitivities"
DIFFERENCE_QUOTIENT = "difference_quotient"

#: the iterations of the optimizer of a point of a profile, which fits the
#: other parameters while one of them is held at a value: the fit of the
#: request takes none of its own, so that the profiles are walked around the
#: optimum the caller gives, see `profile_points`
MAX_ITERATIONS_OF_A_POINT: int = 100

#: the settings of the optimizer of a point of a profile by the arguments of
#: `scipy.optimize.least_squares` they are, the arguments of a point the
#: engine takes, see `profile_points`
POINT_TOLERANCES: Mapping[str, str] = MappingProxyType(
    {
        "gtol": "gradient_tolerance",
        "xtol": "step_tolerance",
        "ftol": "cost_tolerance",
    }
)

#: the codes a point of a profile of the engine stops with which are a point
#: its optimizer
#: cannot improve on (`basin::TerminationCode`), i.e. the `success` of a run
#: of scipy: a tolerance of the gradient, of the step or of the cost, and the
#: codes of a trust region whose step collapsed (`NumericalNoProgress`, a
#: rejected trial which changes no parameter, and `SolverFailed`, a step the
#: solver cannot take), which is what the `xtol` of
#: `scipy.optimize.least_squares` stops at. The trust region of scipy of
#: sbmlsim-core 0.47 reports the statuses of scipy by these names as well
#: (`SolverConverged` its `gtol`, `RelativeCostTolerance` its `ftol`,
#: `RelativeParamTolerance` its `xtol` and `RelativeCostAndParamTolerance`
#: both) and its differential evolution `PopulationConverged` at the `tol` of
#: its population. A code which is a budget of the run (its iterations,
#: `MaxEvaluations`, its time), a stop of the caller or a failure of the model
#: is none of them. The success of a run of a fit is the narrower
#: `sbmlsim_core.FIT_CONVERGED` of its optimizers of scipy, see
#: `OptimizationProblem.optimize`.
CONVERGED: frozenset[str] = frozenset(
    {
        "GradientTolerance",
        "RelativeGradientTolerance",
        "ProjectedGradientTolerance",
        "ParamTolerance",
        "RelativeParamTolerance",
        "CostTolerance",
        "RelativeCostTolerance",
        "RelativeCostAndParamTolerance",
        "PopulationConverged",
        "TargetCost",
        "SolverConverged",
        "NoImprovement",
        "NumericalNoProgress",
        "SolverFailed",
        "RhoTolerance",
    }
)

#: the request of the cost of a problem and the models of its fit, kept per
#: problem with the problem of the engine they were built for, see `_built`
_BUILT: weakref.WeakKeyDictionary[OptimizationProblem, tuple[Any, Any, Any]] = (
    weakref.WeakKeyDictionary()
)

#: the constant of the cost of a run of a problem, kept per problem with the
#: problem of the engine it was computed for, see `likelihood_constant`
_CONSTANTS: weakref.WeakKeyDictionary[OptimizationProblem, tuple[Any, float]] = (
    weakref.WeakKeyDictionary()
)


def _built(problem: OptimizationProblem) -> tuple[dict[str, Any], dict[str, Any]]:
    """Get the request of the cost of a problem and the loaded models of its fit.

    sbmlsim-core plans the request from the document of the problem and
    compiles the models of the fit (`sbmlsim_core.fitproblem.build`), once per
    problem of the engine (`OptimizationProblem.core`), so a problem which is
    initialized again plans them again.

    Args:
        problem: the initialized problem.

    Returns:
        The planned request of the cost (`request`, `rows`, ...) and the loaded
        model of the fit by its id.

    Raises:
        CoreProblemError: if sbmlsim-core refuses the document.
    """
    core = problem.core
    kept = _BUILT.get(problem)
    if kept is not None and kept[0] is core:
        return kept[1], kept[2]
    fitproblem = core_module("fitproblem")
    cost = core_call(
        problem.opid,
        lambda: fitproblem.build(problem.document, model_sources(problem))["cost"],
    )
    loaded = core_call(problem.opid, lambda: fitproblem.loaded_models(cost))
    _BUILT[problem] = (core, cost, loaded)
    return cost, loaded


def loaded_models(problem: OptimizationProblem) -> dict[str, Any]:
    """Get the loaded models of the fit of a problem, which `engine_fit` fits.

    Args:
        problem: the initialized problem.

    Returns:
        The `LoadedModel` of the bindings of sbmlsim-core by the id of its
        model (`sbmlsim.fit.problem_contract.model_ids`), the models of the
        fit sbmlsim-core compiled for the request, see `_built`.
    """
    return _built(problem)[1]


def request_of(
    problem: OptimizationProblem,
    *,
    starts: Sequence[Sequence[float] | np.ndarray] = (),
    algorithm: OptimizationAlgorithmType = OptimizationAlgorithmType.LEAST_SQUARE,
    max_iterations: int = 100,
    max_seconds: float | None = None,
    gradient_tolerance: float | None = None,
    step_tolerance: float | None = None,
    cost_tolerance: float | None = None,
    evolution: Mapping[str, Any] | None = None,
    identifiability: Mapping[str, Any] | None = None,
    jacobian: str | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Get the request of the contract `fit/1` of the fit of a problem.

    The request of the cost sbmlsim-core plans from the document of the
    problem (`_built`) with the optimizer, the starts and the identifiability
    of a fit.

    Args:
        problem: the initialized problem.
        starts: the points the fit starts from, the values of the parameters
            in their own units, one run of the fit per point; the start of
            the parameters themselves without.
        algorithm: the optimizer of the fit.
        max_iterations: the largest number of iterations of a run.
        max_seconds: the time the fit may take, after which the optimizer
            stops at its best point; no budget without one.
        gradient_tolerance: the tolerance of the scaled gradient a step
            converges at; the one of the optimizer without.
        step_tolerance: the tolerance of the step a run converges at,
            relative to the point it steps from, the `xtol` of
            `scipy.optimize.least_squares`; no test of the step without one,
            which spends the last iterations of a run on the noise of the
            integrator (#607).
        cost_tolerance: the tolerance of the change of the cost a run
            converges at, relative to the cost before the step, the `ftol` of
            `scipy.optimize.least_squares`; no test of the cost without one.
        evolution: the population of a differential evolution and how it is
            drawn, the fields of `Evolution` of the engine, e.g. the `seed`.
        identifiability: the identifiability of the optimum, the fields of
            `Identifiability` of the engine (`parameters`, `walk`, `steps`,
            `profiles`, `fisher`, `optimizer`); none of it without.
        jacobian: where the jacobian of a step comes from, `"auto"`,
            `"sensitivities"` or `"difference_quotient"`; `"auto"` without.
        threads: the threads of the batch of an evaluation; the CPUs of the
            machine without.

    Returns:
        The request, a dictionary of the fields of the contract.

    Raises:
        ValueError: if the problem is not initialized, or a start is not one
            value per parameter.
    """
    cost, _ = _built(problem)
    request: dict[str, Any] = {
        key: value
        for key, value in cost["request"].items()
        if key not in ("optimizer", "starts", "identifiability", "jacobian", "threads")
    }
    optimizer: dict[str, Any] = {
        "algorithm": _algorithm(algorithm, evolution),
        "max_iterations": int(max_iterations),
    }
    if max_seconds is not None:
        optimizer["max_seconds"] = float(max_seconds)
    for name, tolerance in (
        ("gradient_tolerance", gradient_tolerance),
        ("step_tolerance", step_tolerance),
        ("cost_tolerance", cost_tolerance),
    ):
        if tolerance is not None:
            optimizer[name] = float(tolerance)
    request["optimizer"] = optimizer
    if len(starts):
        request["starts"] = [_start(problem, start) for start in starts]
    if identifiability is not None:
        request["identifiability"] = dict(identifiability)
    if jacobian is not None:
        request["jacobian"] = jacobian
    if threads is not None:
        request["threads"] = int(threads)
    return request


def likelihood_constant(problem: OptimizationProblem) -> float:
    """Get what the cost of a run of the engine misses for a likelihood.

    The engine minimizes the half sum of the squares of the rows of the
    request, while the cost of the problem is the half sum of the squares of
    its whole residual vector less the constant of the cost
    (`DocumentProblem.offset`): the residuals of the scales of a noise the fit
    does not move are constants of the data which the request does not carry
    and which sbmlsim-core places in the residual vector, the rows which are
    no row of the request, and the offsets of a likelihood and of the priors
    are no rows at all. So the constant is the half sum of the squares of
    those placed rows less the constant of the cost.

    Args:
        problem: the initialized problem.

    Returns:
        The constant, `0.0` for a fit of least squares.
    """
    if problem.settings_initialized.objective is ObjectiveType.LEAST_SQUARES:
        return 0.0
    kept = _CONSTANTS.get(problem)
    if kept is not None and kept[0] is problem.core:
        return kept[1]
    cost, _ = _built(problem)
    lower, upper = (np.asarray(bound, dtype=float) for bound in problem.bounds)
    x = problem.to_scale(np.clip(np.asarray(problem.xmodel, dtype=float), lower, upper))
    values, _ = core_call(problem.opid, lambda: problem.core.residuals(x), problem.core)
    placed = np.delete(np.asarray(values, dtype=float), np.asarray(cost["rows"]))
    constant = 0.5 * float(np.sum(np.square(placed))) - float(problem.core.offset)
    _CONSTANTS[problem] = (problem.core, constant)
    return constant


def _gaps_of_the_host(problem: OptimizationProblem) -> list[Gap]:
    """Get what keeps the fit of a problem with derived values out of the engine.

    The derived values of the hybridizations of a problem are answered by the
    host in the words of the document (`sbmlsim.fit.core_problem.derive_of`),
    which a request of a whole fit is not given; the problem is evaluated by
    sbmlsim-core and optimized in python instead.
    """
    if not any(problem.group_derived):
        return []
    return [
        Gap(
            "derived",
            "the derived values of the hybridizations are answered by the host "
            "for the problem of the document, which a request of a whole fit "
            "does not carry",
        )
    ]


def walk_of(settings: ProfileSettings) -> dict[str, Any]:
    """Get the walk of the engine of the settings of a profile likelihood.

    The walk of the engine is the walk of `sbmlsim.fit.identifiability`: it
    steps away from the optimum until the cost reaches the threshold of the
    parameter, reducing a step which raises the cost by more than
    `max_cost_fraction` of the distance to the threshold and enlarging one
    which raises it by little, so the fields are the ones of the settings. The
    `delta` of the engine is the rise of the cost which bounds a parameter,
    i.e. half the quantile of the chi square distribution, which is what
    `ProfileSettings.threshold` adds to the cost of the optimum.

    Args:
        settings: the settings of the analysis.

    Returns:
        The `walk` of the identifiability of a request.
    """
    return {
        "points": settings.max_points,
        "step": settings.initial_step,
        "min_step": settings.min_step,
        "max_step": settings.max_step,
        "factor": settings.step_factor,
        "rise": settings.max_cost_fraction,
        "delta": settings.delta / 2.0,
    }


def gaps_of_the_profiles(
    problem: OptimizationProblem, settings: ProfileSettings
) -> list[Gap]:
    """Get the gaps of a profile likelihood of the engine.

    The objective of the problem is the request sbmlsim-core builds from its
    document, a problem whose derived values the host answers excepted
    (`_gaps_of_the_host`), and the walk of the analysis has to be the walk of
    the engine (`walk_of`): a scan
    which holds the other parameters at the optimum instead of fitting them
    again is none of it, and neither is an argument of the optimizer of a
    point which is no setting of the engine. A fit of one parameter is none of
    it either: every point of its profile holds that parameter and fits
    nothing, which the optimizer of the engine refuses and python evaluates as
    the cost at the point.

    Args:
        problem: the initialized problem.
        settings: the settings of the analysis.

    Returns:
        The gaps of the analysis, empty for one the engine walks.
    """
    gaps = _gaps_of_the_host(problem)
    if len(problem.parameters) < 2:
        gaps.append(
            Gap(
                "parameters",
                "the fit has one parameter, so a point of its profile holds "
                "that parameter and has none left to fit again",
            )
        )
    if not settings.reoptimize:
        gaps.append(
            Gap(
                "reoptimize",
                "the analysis scans the cost with the other parameters at the "
                "optimum, where a profile of the engine fits them again at "
                "every point",
            )
        )
    for key in settings.optimizer_kwargs:
        if key not in POINT_TOLERANCES:
            gaps.append(
                Gap(
                    "optimizer",
                    f"the argument '{key}' of the optimizer of a point is no "
                    f"setting of the optimizer of the engine",
                )
            )
    return gaps


def profile_points(
    problem: OptimizationProblem,
    settings: ProfileSettings,
    at: Sequence[float] | np.ndarray,
    pids: Sequence[str],
    steps: Sequence[float],
    *,
    threads: int | None = None,
    jacobian: str | None = None,
) -> dict[str, tuple[list[tuple[np.ndarray, float, bool]], ...]]:
    """Walk the profiles of the parameters of a problem in the engine.

    The engine walks the two sides of every profile next to each other on the
    threads of one batch, so the whole analysis is one call and not a process
    per scan. The optimum is the one of the caller: the fit of the request
    takes no iteration of its own, it is the point the profiles are walked
    around.

    Args:
        problem: the initialized problem, of sbmlsim-core.
        settings: the settings of the analysis.
        at: the optimum, in the space the parameters are searched.
        pids: the parameters to profile, in the order of the profiles.
        steps: the first step of the walk of every parameter of `pids`, in its
            order and in the space that parameter is searched, which replaces
            the `step` of the walk for it, see
            `sbmlsim.fit.identifiability.first_steps`.
        threads: the threads of the batch of the analysis, all cores of the
            machine without.
        jacobian: where the jacobian of a step of a point comes from, see
            `request_of`.

    Returns:
        The points of the two sides of every profile by parameter id, from the
        optimum outward, as the scans of `sbmlsim.fit.identifiability` carry
        them: the parameters of a point in the space the search runs in, its
        cost on the scale of `OptimizationProblem.cost_least_square`, shifted
        by `likelihood_constant` as the cost of a run is, and whether the
        optimizer of the point converged.

    Raises:
        ValueError: if `steps` is not one first step per parameter of `pids`.
    """
    at = np.asarray(at, dtype=float)
    if len(steps) != len(pids):
        raise ValueError(
            f"'{problem.opid}': the analysis walks {len(pids)} parameters with "
            f"{len(steps)} first steps."
        )
    points: dict[str, Any] = {"max_iterations": MAX_ITERATIONS_OF_A_POINT}
    for key, value in settings.optimizer_kwargs.items():
        points[POINT_TOLERANCES[key]] = float(value)
    # the tolerances a point of a profile in python gets from
    # `OptimizationProblem.optimizer_arguments`, as a run of a fit does
    # (#607): without a test of its step and of the change
    # of its cost the fit of a point chases the noise of the integrator and
    # ends in `NumericalNoProgress` or `SolverFailed`, which took the profiles
    # of the PK fit of HCTZ of pkdb_models 102 s instead of 35 s, to the same
    # intervals
    from sbmlsim.fit.optimization import default_tolerance

    tolerance = default_tolerance(problem.settings_initialized.relative_tolerance)
    for name in ("gradient_tolerance", "step_tolerance", "cost_tolerance"):
        points.setdefault(name, tolerance)
    request = request_of(
        problem,
        # the starts of a request are the values of the parameters, the walk
        # and the optimum of the caller are in the space they are searched
        starts=[np.asarray(problem.from_scale(at), dtype=float)],
        # the optimum is the one of the caller, the engine does not look for
        # another one: the fit of no iteration answers with that point and the
        # points of the profiles fit the other parameters themselves
        max_iterations=0,
        jacobian=jacobian,
        identifiability={
            "parameters": list(pids),
            "walk": walk_of(settings),
            "steps": [float(step) for step in steps],
            "profiles": True,
            "fisher": False,
            "optimizer": points,
        },
    )
    answer = engine_fit(problem, request, threads=threads)
    # the cost of a point is the half sum of the squares of the rows of its
    # request, as the cost of a run is, so `likelihood_constant` carries it
    # onto the scale of `OptimizationProblem.cost_least_square`
    # (`OptimizationProblem._fit_of`),
    # which the optimum and the threshold of the analysis are computed in
    constant = likelihood_constant(problem)
    walked: dict[str, tuple[list[tuple[np.ndarray, float, bool]], ...]] = {}
    for profile in answer["profiles"]:
        index = problem.pids.index(profile["id"])
        below: list[tuple[np.ndarray, float, bool]] = []
        above: list[tuple[np.ndarray, float, bool]] = []
        for point in profile["points"]:
            side = above if point["x"] > at[index] else below
            side.append(
                (
                    _theta_of(problem, index, point),
                    float(point["cost"]) + constant,
                    point["status"] in CONVERGED,
                )
            )
        # the points of the engine ascend, the scan of a side runs outward
        below.reverse()
        walked[profile["id"]] = (below, above)
    return walked


def _theta_of(
    problem: OptimizationProblem, index: int, point: Mapping[str, Any]
) -> np.ndarray:
    """Get the parameters of a point of a profile in the space of the search.

    A point of the engine carries the value the parameter is held at and the
    values the other parameters reached, in their order in the fit, which is
    the order of the problem without the one which is held.
    """
    values = list(point["values"])
    values.insert(index, float(point["value"]))
    return np.asarray(problem.to_scale(np.asarray(values, dtype=float)), dtype=float)


def _start(
    problem: OptimizationProblem, start: Sequence[float] | np.ndarray
) -> list[float]:
    """Get a start of a request, the values of the parameters in the model."""
    values = np.asarray(start, dtype=float)
    if values.shape != (len(problem.parameters),):
        raise ValueError(
            f"'{problem.opid}': a start of the fit is one value per parameter, "
            f"but '{values.shape}' values are given for "
            f"{len(problem.parameters)} parameters."
        )
    return [
        float(value * factor)
        for value, factor in zip(values, _factors_of(problem), strict=True)
    ]


def _factors_of(problem: OptimizationProblem) -> list[float]:
    """Get the factor of every parameter into the units of its target.

    The parameters of a problem are in their own units and the factor of a
    target carries a value into the model (`OptimizationProblem._group_targets`),
    which is where the values of a request are: the engine sets the entity of
    the model.
    """
    factors = [1.0] * len(problem.parameters)
    for targets in problem._group_targets:
        for _, index, factor in targets:
            factors[index] = float(factor)
    return factors


def _algorithm(
    algorithm: OptimizationAlgorithmType, evolution: Mapping[str, Any] | None
) -> Any:
    """Get the algorithm of the optimizer of a request."""
    name = ALGORITHMS[algorithm]
    if algorithm is OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION:
        return {name: dict(evolution or {})}
    return name


def engine_fit(
    problem: OptimizationProblem,
    request: dict[str, Any],
    *,
    threads: int | None = None,
    on_run: Any = None,
) -> dict[str, Any]:
    """Run a request of `fit/1` in the engine, on the models of the fit of a problem.

    The models are the ones sbmlsim-core compiled for the request
    (`request_of`); a fit of one model is `LoadedModel.fit` of that model and
    a fit of several `sbmlsim_core.fit_models`, which takes them by their id
    (`sbmlsim.fit.problem_contract.model_ids`). The `Custom` observables of the
    problem are answered by the host, `sbmlsim.fit.core_problem.observe_of`.

    Args:
        problem: the initialized problem.
        request: the request of the fit (`request_of`).
        threads: the threads of the batch of an evaluation; the CPUs of the
            machine without.
        on_run: what the engine calls with the index of a run of the fit and
            the run itself as soon as it finished; nothing without.

    Returns:
        The answer of the fit, a dictionary of the fields of the contract.
    """
    models = loaded_models(problem)
    hosts: dict[str, Any] = {"observe": observe_of(problem)}
    if on_run is not None:
        hosts["on_run"] = on_run
    if len(models) == 1:
        loaded = next(iter(models.values()))
        return core_call(
            problem.opid, lambda: loaded.fit(request, threads=threads, **hosts)
        )
    core = import_core()
    return core_call(
        problem.opid,
        lambda: core.fit_models(models, request, threads=threads, **hosts),
    )
