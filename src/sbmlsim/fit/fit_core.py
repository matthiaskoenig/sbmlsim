"""The runs of a fit of sbmlsim-core in the terms of the problem of sbmlsim.

A fit runs on the problem of the document of an `OptimizationProblem`
(`OptimizationProblem.optimize`, `DocumentProblem.fit` of sbmlsim-core),
which reports a run in the terms of the request it plans from the document:
the engine searches the values of the entities of the model, so a parameter of
its own unit is carried into the unit of its target by its factor
(`_factors_of`), and the cost of a run of a likelihood or of a posterior is
the half sum of the squares of the rows of the request, which
`likelihood_constant` carries onto the cost of the problem.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

import numpy as np

from sbmlsim.engine import core_module
from sbmlsim.fit.core_problem import core_call, model_runtime, model_sources
from sbmlsim.fit.options import ObjectiveType

if TYPE_CHECKING:  # pragma: no cover
    from sbmlsim.fit.optimization import OptimizationProblem

#: the rows of the request of the cost of a problem, kept per problem with the
#: problem of the engine they were planned for, see `_rows`
_ROWS: weakref.WeakKeyDictionary[OptimizationProblem, tuple[Any, list[int]]] = (
    weakref.WeakKeyDictionary()
)

#: the constant of the cost of a run of a problem, kept per problem with the
#: problem of the engine it was computed for, see `likelihood_constant`
_CONSTANTS: weakref.WeakKeyDictionary[OptimizationProblem, tuple[Any, float]] = (
    weakref.WeakKeyDictionary()
)


def _rows(problem: OptimizationProblem) -> list[int]:
    """Get the rows of the residual vector of a problem which its request carries.

    sbmlsim-core plans the request of the cost from the document of the
    problem (`sbmlsim_core.fitproblem.build`), once per problem of the engine
    (`OptimizationProblem.core`), so a problem which is initialized again
    plans it again.

    Raises:
        CoreProblemError: if sbmlsim-core refuses the document.
    """
    core = problem.core
    kept = _ROWS.get(problem)
    if kept is not None and kept[0] is core:
        return kept[1]
    fitproblem = core_module("fitproblem")
    cost = core_call(
        problem.opid,
        lambda: fitproblem.build(
            problem.document,
            model_sources(problem),
            runtime=model_runtime(problem),
            seed=problem.draw_seed,
        )["cost"],
    )
    rows = [int(row) for row in cost["rows"]]
    _ROWS[problem] = (core, rows)
    return rows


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
    rows = _rows(problem)
    lower, upper = (np.asarray(bound, dtype=float) for bound in problem.bounds)
    x = problem.to_scale(np.clip(np.asarray(problem.xmodel, dtype=float), lower, upper))
    values, _ = core_call(problem.opid, lambda: problem.core.residuals(x), problem.core)
    placed = np.delete(np.asarray(values, dtype=float), np.asarray(rows, dtype=int))
    constant = 0.5 * float(np.sum(np.square(placed))) - float(problem.core.offset)
    _CONSTANTS[problem] = (problem.core, constant)
    return constant


def _factors_of(problem: OptimizationProblem) -> list[float]:
    """Get the factor of every parameter into the units of its target.

    The parameters of a problem are in their own units and the factor of a
    target carries a value into the model (`OptimizationProblem._group_targets`),
    which is where the values of a run of the engine are: the engine sets the
    entity of the model.
    """
    factors = [1.0] * len(problem.parameters)
    for targets in problem._group_targets:
        for _, index, factor in targets:
            factors[index] = float(factor)
    return factors
