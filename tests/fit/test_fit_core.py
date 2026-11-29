"""The runs of a fit of sbmlsim-core and the jacobian of the engine (#556).

A run of a fit of the engine is a run of scipy by its status, and the
jacobian and the Fisher information of the engine are the derivatives of the
residuals. The iv data of the HCTZ example is the problem of these tests, four
training mappings of one simulation, with the weighting of a real fit
(`fit_settings`: normalized residuals, the points of the curves and the errors
of the data). The fit itself is `tests/fit/test_core_fit.py`, the profiles
`tests/fit/test_identifiability.py`.
"""

import dataclasses

import numpy as np
import pytest

from sbmlsim.fit import FitSettings
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import OptimizationAlgorithmType
from tests.fit.core_studies import on_core


@pytest.mark.parametrize(
    ("status", "polish_status"),
    [
        ("RelativeCostAndParamTolerance", None),
        ("PopulationConverged", None),
        ("PopulationConverged", "RelativeParamTolerance"),
    ],
)
def test_a_status_of_scipy_of_the_engine_is_a_converged_run(
    op_hctz_iv: OptimizationProblem,
    fit_settings: FitSettings,
    status: str,
    polish_status: str | None,
) -> None:
    """The statuses of the optimizers of scipy of the engine are convergences.

    A run which stops at both the `ftol` and the `xtol` of scipy, and an
    evolution whose population converged, are a `success`. The status of a
    run is one name, of an evolution the one of its population; the polish of
    an evolution answers its status as `polish_status`, which no success
    reads.
    """
    problem = on_core(op_hctz_iv, fit_settings)
    values = list(problem.from_scale(np.asarray(problem.to_scale(problem.x0))))
    run = {
        "values": values,
        "start": values,
        "cost": 1.0,
        "status": status,
        "seconds": 0.0,
        "evaluations": 3,
    }
    if polish_status is not None:
        run["polish_status"] = polish_status
    run["jacobian"] = "sensitivities"
    fit = problem._fit_of(run, OptimizationAlgorithmType.LEAST_SQUARE, {})
    assert fit.success
    assert fit.status == status
    assert fit.get("polish_status") == polish_status


# ----------------------------------------------------------------------------
# the jacobian of the residuals, the Fisher information of the optimum
# ----------------------------------------------------------------------------
def test_the_jacobian_of_the_engine_is_the_derivative_of_the_residuals(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The forward sensitivities are the derivative the differences converge to.

    At a tolerance of `1e-10` the central differences of sbmlsim-core reach
    the sensitivities point for point over a step of `1e-3`. The jacobian of
    the data of an iv fit says nothing about the absorption of an oral dose,
    so the columns of its two absorption parameters are zero.
    """
    tight = dataclasses.replace(
        fit_settings, relative_tolerance=1e-10, absolute_tolerance=1e-12
    )
    problem = on_core(op_hctz_iv, tight)
    x = problem.to_scale(problem.xmodel)

    sensitivities, of, step = problem.jacobian(x, of="sensitivities")

    assert (of, step) == ("sensitivities", 0.0)
    differences, of, step = problem.jacobian(x, step=1e-3, of="central_differences")
    assert (of, step) == ("central_differences", 1e-3)
    assert sensitivities.shape == (len(problem.residuals(x)), len(problem.parameters))
    np.testing.assert_allclose(sensitivities, differences, rtol=1e-4, atol=1e-6)
    assert np.all(sensitivities[:, :2] == 0.0)
    assert np.linalg.norm(sensitivities[:, 2]) > 0.0


def test_the_sensitivities_hold_at_the_tolerance_of_a_fit(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """Which is what the Fisher information takes them for.

    The sensitivities are integrated next to the states and not differenced,
    so the information they give at the default tolerance of a fit (`1e-6`) is
    the one of a tolerance of `1e-10`; the central differences of that
    tolerance are off it by percents, whatever their step, because they divide
    the noise of the integrator by it.
    """
    tight = dataclasses.replace(
        fit_settings, relative_tolerance=1e-10, absolute_tolerance=1e-12
    )
    problem = on_core(op_hctz_iv, tight)
    x = problem.to_scale(problem.xmodel)
    exact, _, _ = problem.jacobian(x, of="sensitivities")
    information = exact.T @ exact

    problem.initialize(fit_settings)
    sensitivities, _, _ = problem.jacobian(x, of="sensitivities")

    np.testing.assert_allclose(
        sensitivities.T @ sensitivities, information, rtol=1e-3, atol=1e-12
    )
    for step in (1e-2, 1e-3):
        differences, _, _ = problem.jacobian(x, step=step, of="central_differences")
        off = abs(float((differences.T @ differences)[2, 2] / information[2, 2] - 1.0))
        assert off > 5e-3, f"the differences of the step {step} are off by {off:g}"


def test_the_information_of_the_engine_is_the_one_of_the_problem(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The Fisher information takes the sensitivities where the engine has them."""
    from sbmlsim.fit.fisher import (
        CENTRAL_DIFFERENCES,
        SENSITIVITIES,
        FisherInformation,
        default_step,
        fisher_information,
    )

    problem = on_core(op_hctz_pk, fit_settings)
    parameter_set = problem.parameter_set_model()

    information = fisher_information(problem, fit_settings, parameter_set, n_cores=2)

    assert information.jacobian_of == SENSITIVITIES
    assert information.step == 0.0
    assert information.rank == information.k
    # the record says which jacobian the matrix came from
    again = FisherInformation.from_dict(information.to_dict())
    assert again.jacobian_of == SENSITIVITIES

    # the central differences are the same information, to their accuracy
    differences = fisher_information(
        problem,
        fit_settings,
        parameter_set,
        step=default_step(fit_settings.relative_tolerance),
    )
    assert differences.jacobian_of == CENTRAL_DIFFERENCES
    np.testing.assert_allclose(
        information.matrix, differences.matrix, rtol=2e-2, atol=1e-6
    )
    np.testing.assert_allclose(
        information.summary_df.se.to_numpy(),
        differences.summary_df.se.to_numpy(),
        rtol=2e-2,
    )


def test_a_step_of_the_information_asks_for_the_differences(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A caller which gives a step wants the differences of that step."""
    from sbmlsim.fit.fisher import CENTRAL_DIFFERENCES, fisher_information

    problem = on_core(op_hctz_pk, fit_settings)

    information = fisher_information(
        problem, fit_settings, problem.parameter_set_model(), step=1e-3, n_cores=2
    )

    assert information.jacobian_of == CENTRAL_DIFFERENCES
    assert information.step == 1e-3
