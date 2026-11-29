"""The fit of an optimization problem in the engine, `sbmlsim.fit.fit_core` (#556).

The engine fits a problem itself: its optimizer, the runs of its starts and
the profiles of its identifiability run in rust on the threads of one batch,
on the request sbmlsim-core plans from the document of the problem, the one
every evaluation of the problem runs on. A fit of the engine and a fit of the
optimizer of python on the residuals of sbmlsim-core find the same optimum,
and the profiles of the engine are the ones of python. The iv data of the
HCTZ example is the problem of these tests, four training mappings of one
simulation, with the weighting of a real fit (`fit_settings`: normalized
residuals, the points of the curves and the errors of the data).
"""

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sbmlsim.fit import FitSettings, fit_core, identifiability
from sbmlsim.fit.fit_core import CONVERGED, gaps_of_the_profiles, run, walk_of
from sbmlsim.fit.identifiability import ProfileSettings, profile_likelihood
from sbmlsim.fit.optimization import OptimizationProblem, default_tolerance
from sbmlsim.fit.options import (
    RUN_IN_PYTHON,
    RUN_IN_THE_ENGINE,
    OptimizationAlgorithmType,
)
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.fit.runner import run_optimization
from sbmlsim.fit.sampling import SamplingType
from tests.fit.core_studies import linear_settings, observable_problem, on_core
from tests.fit.test_data_at_change import TRUE_KE


def test_the_cost_of_the_optimum_of_the_engine_is_the_cost_of_the_problem(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The engine minimizes the objective of the problem and reports its cost."""
    problem = on_core(op_hctz_iv, fit_settings)
    (start,) = problem.start_values(1, sampling=SamplingType.START)
    assert start is not None
    residuals = np.asarray(problem.residuals(problem.to_scale(start)), dtype=float)
    cost_of_the_start = 0.5 * float(np.sum(np.square(residuals)))

    result = run(
        problem,
        fit_settings,
        size=1,
        sampling=SamplingType.START,
        max_iterations=10,
        threads=2,
    )

    assert len(result.fits) == 1
    fit = result.fits[0]
    assert fit.cost < cost_of_the_start
    assert fit.duration > 0.0
    assert isinstance(fit.message, str) and fit.message
    optimum = np.asarray(problem.residuals(problem.to_scale(fit.x)), dtype=float)
    assert fit.cost == pytest.approx(0.5 * float(np.sum(np.square(optimum))), rel=1e-9)
    np.testing.assert_allclose(fit.x0, np.asarray(start, dtype=float), rtol=1e-12)


def test_a_fit_of_the_engine_of_many_starts_is_a_run_per_start(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """Every start of a multi start fit is a run of the result, the best of them first."""
    problem = on_core(op_hctz_iv, fit_settings)

    result = run(problem, fit_settings, size=3, seed=1234, max_iterations=2, threads=2)

    assert len(result.fits) == 3
    starts = problem.start_values(3, seed=1234)
    for fit, start in zip(result.fits, starts, strict=True):
        np.testing.assert_allclose(fit.x0, np.asarray(start, dtype=float), rtol=1e-12)
    costs = list(result.df_fits["cost"])
    assert costs == sorted(costs)
    assert len(result.df_traces) == 0


def test_the_result_of_a_fit_of_the_engine_is_the_result_of_a_fit(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings, tmp_path: Path
) -> None:
    """The result of the engine is an `OptimizationResult` like any other."""
    problem = on_core(op_hctz_iv, fit_settings)

    result = run(problem, fit_settings, size=1, max_iterations=2, threads=2)

    assert result.opid == problem.opid
    assert [p.pid for p in result.parameters] == problem.pids
    assert result.settings == fit_settings
    path = tmp_path / "result.json"
    result.to_json(path)
    read = OptimizationResult.from_json(path)
    np.testing.assert_allclose(read.fits[0].x, result.fits[0].x, rtol=1e-12)
    assert read.fits[0].cost == pytest.approx(result.fits[0].cost)
    assert read.settings == fit_settings


def test_a_fit_of_a_problem_of_the_engine_runs_in_the_engine(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The runner fits a problem without gaps in the engine itself."""
    problem = on_core(op_hctz_iv, fit_settings)

    result = run_optimization(
        problem, fit_settings, size=2, seed=1234, show_progress=False
    )

    assert len(result.fits) == 2
    assert result.optimizer_of == RUN_IN_THE_ENGINE
    for fit in result.fits:
        assert fit.optimizer_kwargs["engine"] == "core"
        assert fit.message in CONVERGED or "Max" in fit.message


def test_a_fit_which_the_engine_cannot_run_stays_in_python(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A gap of the problem or of the optimizer keeps the fit in python."""
    problem = on_core(op_hctz_iv, fit_settings)

    # `max_nfev` is a budget of evaluations, which the engine has not
    result = run_optimization(
        problem, fit_settings, size=1, seed=1234, show_progress=False, max_nfev=3
    )

    assert "engine" not in result.fits[0].optimizer_kwargs
    assert result.optimizer_of == RUN_IN_PYTHON


def test_a_fit_may_be_held_out_of_the_engine(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """`engine_fit=False` fits with the optimizer in python."""
    problem = on_core(op_hctz_iv, fit_settings)

    result = run_optimization(
        problem,
        fit_settings,
        size=1,
        seed=1234,
        show_progress=False,
        engine_fit=False,
    )

    assert "engine" not in result.fits[0].optimizer_kwargs
    assert result.optimizer_of == RUN_IN_PYTHON


def test_a_fit_which_must_run_in_the_engine_names_the_gaps_of_the_problem(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """`engine_fit=True` refuses a fit the engine cannot run, with its gaps."""
    problem = on_core(op_hctz_iv, fit_settings)

    # `max_nfev` is a budget of evaluations, which the engine has not
    with pytest.raises(ValueError, match="max_nfev"):
        run_optimization(
            problem,
            problem.settings_initialized,
            size=1,
            show_progress=False,
            engine_fit=True,
            max_nfev=3,
        )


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


def interrupt_after(
    problem: OptimizationProblem, monkeypatch: pytest.MonkeyPatch, runs: int
) -> None:
    """Let the engine report `runs` runs of a fit and be interrupted then.

    The fit of the engine reports a run of it as soon as that run finished and
    raises the `KeyboardInterrupt` of a Ctrl-C which reaches it, which this is
    for a fit of the test: the runs are the ones the engine ran, in the order it
    reported them, and the fit is stopped after them.
    """
    (loaded,) = fit_core.loaded_models(problem).values()
    fit = loaded.fit

    def interrupted(request: Any, *, on_run: Any = None, **kwargs: Any) -> Any:
        """Report the first runs of the fit of a request, then interrupt it."""
        answer = fit(request, **kwargs)
        for index, finished in enumerate(answer["runs"][:runs]):
            if on_run is not None:
                on_run(index, finished)
        raise KeyboardInterrupt

    monkeypatch.setattr(
        fit_core,
        "loaded_models",
        lambda _: {"model": SimpleNamespace(fit=interrupted)},
    )


def test_the_whole_fit_of_the_engine_is_one_request(
    op_hctz_iv: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every start of a fit is in one request, which fills the pool of the engine."""
    problem = on_core(op_hctz_iv, fit_settings)
    spy = spy_on(problem, monkeypatch)

    result = run(problem, fit_settings, size=5, seed=1234, max_iterations=2, threads=2)

    assert [len(request["starts"]) for request in spy.requests] == [5]
    assert len(result.fits) == 5
    assert not result.interrupted
    starts = problem.start_values(5, seed=1234)
    for fit, start in zip(result.fits, starts, strict=True):
        np.testing.assert_allclose(fit.x0, np.asarray(start, dtype=float), rtol=1e-12)


def test_a_fit_of_the_engine_reports_a_run_as_soon_as_it_finished(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """`on_run` gets the index of every run of the fit and its result."""
    problem = on_core(op_hctz_iv, fit_settings)
    reported: list[tuple[int, float]] = []

    result = run(
        problem,
        fit_settings,
        size=3,
        seed=1234,
        max_iterations=2,
        threads=1,
        indices=[2, 0],
        on_run=lambda k, fit: reported.append((k, fit.cost)),
    )

    assert [k for k, _ in reported] == [2, 0]
    assert [cost for _, cost in reported] == [fit.cost for fit in result.fits]


def test_a_fit_of_the_engine_which_is_interrupted_keeps_the_runs_it_reported(
    op_hctz_iv: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted fit is the runs the engine reported, as in python.

    The engine of the test reports two of the five runs of the fit and is then
    interrupted, as Ctrl-C of a terminal interrupts a fit which runs.
    """
    problem = on_core(op_hctz_iv, fit_settings)
    interrupt_after(problem, monkeypatch, runs=2)
    reported: list[int] = []

    result = run(
        problem,
        fit_settings,
        size=5,
        seed=1234,
        max_iterations=2,
        threads=2,
        on_run=lambda k, _: reported.append(k),
    )

    assert result.interrupted
    assert reported == [0, 1]
    starts = problem.start_values(5, seed=1234)[:2]
    assert len(result.fits) == 2
    for fit, start in zip(result.fits, starts, strict=True):
        np.testing.assert_allclose(fit.x0, np.asarray(start, dtype=float), rtol=1e-12)


def test_a_fit_of_the_engine_which_is_interrupted_before_a_run_is_no_fit(
    op_hctz_iv: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fit which has no run to keep is interrupted, it is not an empty result."""
    problem = on_core(op_hctz_iv, fit_settings)
    interrupt_after(problem, monkeypatch, runs=0)

    with pytest.raises(KeyboardInterrupt):
        run(problem, fit_settings, size=2, max_iterations=2, threads=2)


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
    fit = fit_core._fit_of(problem, run, OptimizationAlgorithmType.LEAST_SQUARE, {})
    assert fit.success
    assert fit.message == status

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


def test_a_differential_evolution_of_the_engine_is_a_run_of_its_population(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A differential evolution draws its population in the engine, without a start.

    The starts of the fit are no starts of such a request: the engine draws the
    members from the seed of the evolution and answers with the best of them.
    """
    problem = on_core(op_hctz_iv, fit_settings)

    result = run(
        problem,
        fit_settings,
        size=1,
        algorithm=OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION,
        max_iterations=3,
        threads=2,
        evolution={"population": 8, "seed": 1234, "polish": False},
    )

    assert len(result.fits) == 1
    fit = result.fits[0]
    assert fit.algorithm == "DIFFERENTIAL_EVOLUTION"
    assert np.isfinite(fit.cost)
    lower = np.asarray([p.lower_bound for p in problem.parameters], dtype=float)
    upper = np.asarray([p.upper_bound for p in problem.parameters], dtype=float)
    assert np.all(fit.x >= lower) and np.all(fit.x <= upper)


def test_a_differential_evolution_of_many_runs_of_the_engine_is_no_fit(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """Every run of such a fit would draw the same population, which is one run."""
    problem = on_core(op_hctz_iv, fit_settings)

    with pytest.raises(ValueError, match="draws its population from one seed"):
        run(
            problem,
            fit_settings,
            size=2,
            algorithm=OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION,
            max_iterations=1,
        )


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


def test_a_fit_of_reductions_in_the_engine_finds_the_optimum_of_python(
    tmp_path: Path,
) -> None:
    """The engine and python fit the same problem to the same optimum."""
    results = {}
    for engine_fit in (True, False):
        (tmp_path / str(engine_fit)).mkdir()
        problem = on_core(
            observable_problem(
                tmp_path / str(engine_fit),
                ["fm_urine", "fm_cmax", "fm_auc", "fm_urine_max"],
            ),
            linear_settings(),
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
    np.testing.assert_allclose(engine.x, [TRUE_KE], rtol=1e-3)
