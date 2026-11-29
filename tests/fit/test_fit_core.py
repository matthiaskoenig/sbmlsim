"""The profiles of an optimization problem in the engine, `sbmlsim.fit.fit_core` (#556).

The engine walks the profiles of the identifiability of an optimum itself:
the two sides of every profile and the fits of the other parameters at its
points run in rust on the threads of one batch, on the request sbmlsim-core
plans from the document of the problem, the one every evaluation of the
problem runs on, and the profiles of the engine are the ones of python. The
jacobian and the Fisher information of the engine are the derivatives of the
residuals. The iv data of the HCTZ example is the problem of these tests, four
training mappings of one simulation, with the weighting of a real fit
(`fit_settings`: normalized residuals, the points of the curves and the errors
of the data). The fit itself is `tests/fit/test_core_fit.py`.
"""

import dataclasses
from typing import Any

import numpy as np
import pytest

from sbmlsim.fit import FitSettings, fit_core, identifiability
from sbmlsim.fit.fit_core import gaps_of_the_profiles, walk_of
from sbmlsim.fit.identifiability import ProfileSettings, profile_likelihood
from sbmlsim.fit.optimization import OptimizationProblem, default_tolerance
from sbmlsim.fit.options import (
    RUN_IN_PYTHON,
    RUN_IN_THE_ENGINE,
    OptimizationAlgorithmType,
)
from tests.fit.core_studies import on_core


def test_the_walk_of_the_engine_is_the_settings_of_the_analysis() -> None:
    """The fields of the walk of the engine are the ones of `ProfileSettings`."""
    settings = ProfileSettings(
        alpha=0.9,
        degrees_of_freedom=2,
        initial_step=0.2,
        min_step=0.05,
        max_step=0.5,
        step_factor=3.0,
        max_cost_fraction=0.1,
        max_points=11,
    )

    walk = walk_of(settings)

    assert walk == {
        "points": 11,
        "step": 0.2,
        "min_step": 0.05,
        "max_step": 0.5,
        "factor": 3.0,
        "rise": 0.1,
        # the delta of the engine is the rise of the cost which bounds a parameter
        "delta": settings.delta / 2.0,
    }
    assert settings.threshold(1.0) == pytest.approx(1.0 + walk["delta"])


def test_a_scan_which_holds_the_other_parameters_is_a_gap_of_the_profiles(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The engine fits the other parameters at every point of a profile."""
    problem = on_core(op_hctz_iv, fit_settings)

    assert gaps_of_the_profiles(problem, ProfileSettings()) == []
    gaps = gaps_of_the_profiles(problem, ProfileSettings(reoptimize=False))

    assert [gap.code for gap in gaps] == ["reoptimize"]


def test_an_analysis_walks_one_first_step_per_parameter(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A walk of other than one first step per parameter is refused."""
    problem = on_core(op_hctz_iv, fit_settings)
    at = problem.to_scale(problem.parameter_set_model().x(problem.pids))

    with pytest.raises(ValueError, match="3 parameters with 2 first steps"):
        fit_core.profile_points(
            problem, ProfileSettings(), at, problem.pids, [0.1, 0.2]
        )


def test_the_request_of_an_analysis_carries_the_first_step_of_every_parameter(
    op_hctz_iv: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The walk of the engine starts at the steps the analysis computed."""
    problem = on_core(op_hctz_iv, fit_settings)
    computed = [0.11, 0.22, 0.33]
    monkeypatch.setattr(
        identifiability, "first_steps", lambda *args, **kwargs: computed
    )
    spy = spy_on(problem, monkeypatch)

    profile_likelihood(
        problem,
        fit_settings,
        problem.parameter_set_model(),
        ProfileSettings(max_points=1),
        show_progress=False,
        engine_profiles=True,
    )

    (request,) = spy.requests
    analysis = request["identifiability"]
    assert analysis["parameters"] == problem.pids
    assert analysis["steps"] == computed
    # the walk keeps the one step of the settings, which no parameter takes
    assert analysis["walk"]["step"] == ProfileSettings().initial_step


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # the tolerances of a point in python, `default_tolerance`
        ({}, {}),
        # an argument of the analysis replaces its default
        (
            {"xtol": 1e-5, "ftol": 1e-4},
            {"step_tolerance": 1e-5, "cost_tolerance": 1e-4},
        ),
    ],
)
def test_a_point_of_a_profile_of_the_engine_tests_its_step_and_its_cost(
    op_hctz_iv: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, float],
    expected: dict[str, float],
) -> None:
    """The fit of a point stops at the tolerances of a point in python.

    Without a tolerance of its step and of the change of its cost the
    optimizer of the engine chases the noise of the integrator at every point
    and ends in `NumericalNoProgress` or `SolverFailed`: the profiles of the
    PK fit of HCTZ of pkdb_models took 102 s instead of 35 s, to the same
    intervals.
    """
    problem = on_core(op_hctz_iv, fit_settings)
    settings = ProfileSettings(max_points=1, optimizer_kwargs=kwargs)
    assert gaps_of_the_profiles(problem, settings) == []
    spy = spy_on(problem, monkeypatch)

    profile_likelihood(
        problem,
        fit_settings,
        problem.parameter_set_model(),
        settings,
        show_progress=False,
        engine_profiles=True,
    )

    (request,) = spy.requests
    tolerance = default_tolerance(problem.settings_initialized.relative_tolerance)
    assert request["identifiability"]["optimizer"] == {
        "max_iterations": fit_core.MAX_ITERATIONS_OF_A_POINT,
        "gradient_tolerance": tolerance,
        "step_tolerance": tolerance,
        "cost_tolerance": tolerance,
        **expected,
    }


def test_the_profiles_of_the_engine_are_the_profiles_of_python(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The walk of the engine is the walk of `profile_likelihood`, point for point."""
    problem = on_core(op_hctz_iv, fit_settings)
    settings = ProfileSettings(max_points=8)
    parameter_set = problem.parameter_set_model()
    walked = {
        where: profile_likelihood(
            problem,
            fit_settings,
            parameter_set,
            settings,
            show_progress=False,
            engine_profiles=where == "engine",
        )
        for where in ("engine", "python")
    }

    assert walked["engine"].profiles_of == RUN_IN_THE_ENGINE
    assert walked["python"].profiles_of == RUN_IN_PYTHON
    assert walked["engine"].cost == pytest.approx(walked["python"].cost, rel=1e-9)
    for pid, profile in walked["engine"].profiles.items():
        expected = walked["python"].profiles[pid]
        assert len(profile) == len(expected), pid
        np.testing.assert_allclose(profile.values, expected.values, rtol=1e-4)
        np.testing.assert_allclose(profile.costs, expected.costs, rtol=1e-4)
        assert profile.index_optimum == expected.index_optimum
        assert profile.converged.all() == expected.converged.all()
        assert profile.identifiability == expected.identifiability, pid
        for bound, other in (
            (profile.ci_lower, expected.ci_lower),
            (profile.ci_upper, expected.ci_upper),
        ):
            assert (bound is None) == (other is None), pid
            if bound is not None and other is not None:
                assert bound == pytest.approx(other, rel=1e-3)


def test_the_profiles_may_be_held_out_of_the_engine(
    op_hctz_iv: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`engine_profiles=False` scans in python, which does not reach for the engine."""
    problem = on_core(op_hctz_iv, fit_settings)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the analysis walked in the engine")

    monkeypatch.setattr(fit_core, "profile_points", refuse)

    result = profile_likelihood(
        problem,
        fit_settings,
        problem.parameter_set_model(),
        ProfileSettings(max_points=2),
        show_progress=False,
        engine_profiles=False,
    )

    assert len(result.profiles) == len(problem.pids)


def test_profiles_which_must_be_walked_in_the_engine_name_their_gaps(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """`engine_profiles=True` refuses an analysis the engine cannot walk."""
    problem = on_core(op_hctz_iv, fit_settings)

    with pytest.raises(ValueError, match="reoptimize"):
        profile_likelihood(
            problem,
            fit_settings,
            problem.parameter_set_model(),
            ProfileSettings(reoptimize=False),
            show_progress=False,
            engine_profiles=True,
        )


class Spy:
    """A loaded model which keeps the requests of its fits.

    The requests say what a fit asked the engine for, see `fit_core.run`.
    """

    def __init__(self, loaded: Any) -> None:
        self.loaded = loaded
        self.requests: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        """Everything but the fit is the loaded model itself."""
        return getattr(self.loaded, name)

    def fit(self, request: Any, **kwargs: Any) -> Any:
        """Answer the fit of a request."""
        self.requests.append(request)
        return self.loaded.fit(request, **kwargs)


def spy_on(problem: OptimizationProblem, monkeypatch: pytest.MonkeyPatch) -> Spy:
    """Let the fits of a problem run through a `Spy` on its loaded model."""
    (loaded,) = fit_core.loaded_models(problem).values()
    spy = Spy(loaded)
    monkeypatch.setattr(fit_core, "loaded_models", lambda _: {"model": spy})
    return spy


@pytest.mark.parametrize(
    ("status", "polish_status"),
    [
        ("RelativeCostAndParamTolerance", None),
        ("PopulationConverged", None),
        ("PopulationConverged", "RelativeParamTolerance"),
    ],
)
def test_a_status_of_scipy_of_the_engine_is_a_converged_run_and_point(
    op_hctz_iv: OptimizationProblem,
    fit_settings: FitSettings,
    status: str,
    polish_status: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The statuses of the optimizers of scipy of the engine are convergences.

    A run which stops at both the `ftol` and the `xtol` of scipy, and an
    evolution whose population converged, are a `success`, and so is a point
    of a profile of that status. The status of a run is one name, of an
    evolution the one of its population; the polish of an evolution answers
    its status as `polish_status`, which no success reads.
    """
    problem = on_core(op_hctz_iv, fit_settings)
    n = len(problem.pids)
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

    at = np.asarray(problem.to_scale(np.asarray(values)), dtype=float)
    point = {
        "x": float(at[0]) + 0.1,
        "value": float(problem.from_scale(at + 0.1)[0]),
        "values": values[1:],
        "cost": 2.0,
        "status": status,
    }
    answer = {"profiles": [{"id": problem.pids[0], "points": [point]}]}
    monkeypatch.setattr(fit_core, "engine_fit", lambda *args, **kwargs: answer)
    walked = fit_core.profile_points(
        problem, ProfileSettings(), at, [problem.pids[0]], [0.1]
    )
    below, above = walked[problem.pids[0]]
    assert below == []
    assert [converged for _, _, converged in above] == [True]
    assert n == len(above[0][0])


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
