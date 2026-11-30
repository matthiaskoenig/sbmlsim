"""The evaluation of several parameter vectors as one batch of the engine (#556).

One evaluation of the objective of a fit is one simulation per condition, and
the Jacobian of a step of a least squares optimizer is that evaluation once
per parameter: `(parameters + 1) * conditions` simulations which do not depend
on each other. sbmlsim-core evaluates a batch of vectors as one batch on
threads of its own, see `OptimizationProblem.evaluate_residuals_many`, and a
worker of a pool keeps its one thread, the processes of the pool already use
the CPUs of the machine (`sbmlsim.fit.core_problem.threads`).

The batch is the serial evaluation bitwise: the engine holds no state between
two requests and every thread simulates on an instance of its own.
"""

import numpy as np
import pytest

from sbmlsim import parallel
from sbmlsim.engine import Engine
from sbmlsim.fit import FitSettings
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.simulator import Simulator
from tests.engines import require


@pytest.fixture
def problem_core(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> OptimizationProblem:
    """Get the initialized problem of the pharmacokinetics on sbmlsim-core."""
    require(Engine.CORE)
    op_hctz_pk.initialize(fit_settings)
    op_hctz_pk.set_simulator(Simulator(n_workers=1, engine=Engine.CORE))
    return op_hctz_pk


def _vectors(problem: OptimizationProblem) -> list[np.ndarray]:
    """Get the parameter vectors of a batch, the model values and two steps."""
    x = problem.to_scale(problem.xmodel)
    return [x, x * 1.001, x * 0.999]


def test_the_residuals_of_a_batch_are_the_ones_of_its_vectors(
    problem_core: OptimizationProblem,
) -> None:
    """A batch evaluates the residuals of every vector, bitwise."""
    vectors = _vectors(problem_core)
    serial = [problem_core.evaluate_residuals(x) for x in vectors]
    batched = problem_core.evaluate_residuals_many(vectors)

    assert len(batched) == len(vectors)
    for k, ((residuals, cost), (r_many, cost_many)) in enumerate(
        zip(serial, batched, strict=True)
    ):
        assert np.array_equal(residuals, r_many), (
            f"the residuals of the vector {k} of the batch are not the ones of "
            f"its evaluation"
        )
        assert cost == cost_many, k


def test_the_costs_of_a_batch_are_the_ones_of_its_vectors(
    problem_core: OptimizationProblem,
) -> None:
    """A batch evaluates the cost of every vector, bitwise."""
    vectors = _vectors(problem_core)
    serial = [problem_core.evaluate_cost(x) for x in vectors]

    assert problem_core.evaluate_cost_many(vectors) == serial


def test_a_batch_of_one_vector_is_its_evaluation(
    problem_core: OptimizationProblem,
) -> None:
    """A batch of one vector gives the residuals of that vector."""
    x = problem_core.to_scale(problem_core.xmodel)

    ((residuals, cost),) = problem_core.evaluate_residuals_many([x])
    one, cost_one = problem_core.evaluate_residuals(x)

    assert np.array_equal(one, residuals)
    assert cost_one == cost


def test_an_empty_batch_is_no_evaluation(problem_core: OptimizationProblem) -> None:
    """A batch without a vector simulates nothing and gives nothing."""
    assert problem_core.evaluate_residuals_many([]) == []
    assert problem_core.evaluate_cost_many([]) == []


def test_a_residual_vector_is_the_one_of_its_batch(
    problem_core: OptimizationProblem,
) -> None:
    """The residuals of an evaluation are the ones of a batch of its vector."""
    x = problem_core.to_scale(problem_core.xmodel)

    residuals = np.asarray(problem_core.residuals(x))

    ((batched, cost),) = problem_core.evaluate_residuals_many([x])
    assert np.array_equal(residuals, batched)
    assert cost == problem_core.cost_least_square(x)


def test_an_evaluation_in_a_worker_keeps_its_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker of a pool evaluates on one thread of the engine.

    The processes of the pool already use the CPUs of the machine: a worker
    which took them for the threads of its batch would oversubscribe them.
    """
    from sbmlsim.fit import core_problem

    monkeypatch.setattr(parallel, "in_worker", lambda: True)
    assert core_problem.threads() == 1
