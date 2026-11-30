"""Test that a fit survives runs which fail or run out of time."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim.engine import DEFAULT_ENGINE, import_core
from sbmlsim.fit import FitSettings
from sbmlsim.fit.optimization import (
    OptimizationProblem,
)
from sbmlsim.fit.options import OptimizationAlgorithmType
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.fit.runner import run_optimization


def _derived_problem() -> OptimizationProblem:
    """Get the decay of the toy project at a rate a hook derives from `theta`."""
    from sbmlsim.fit import FitParameter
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
        hybridizations=(Squared(target="k", factor="theta"),),
    )
    problem = definition.problem(opid="derived")
    problem.initialize(FitSettings())
    return problem


def test_a_failing_run_keeps_the_other_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One optimization which raises does not lose the others.

    A hook of a hybridization raises at the first evaluation of the first run
    (one thread, the runs in their order): that run fails with the error as
    its message and is stored as every run is, the others go on.
    """
    from sbmlsim.fit import core_problem

    problem = _derived_problem()
    # the problem of the fit asks the hook when it is built, before the runs
    problem._fit_handle(1)
    real = core_problem.derived_values
    armed = {"raise": True}

    def flaky(*args: Any, **kwargs: Any) -> Any:
        if armed["raise"]:
            armed["raise"] = False
            raise ValueError("the first run explodes")
        return real(*args, **kwargs)

    monkeypatch.setattr(core_problem, "derived_values", flaky)
    result = run_optimization(
        problem,
        problem.settings_initialized,
        size=3,
        seed=1234,
        n_cores=1,
        show_progress=False,
        runs_dir=tmp_path,
    )

    fits = result.fits
    assert len(fits) == 3
    assert [fit.success for fit in fits].count(False) >= 1
    assert any(fit.success for fit in fits)
    failed = next(fit for fit in fits if not fit.success)
    assert "the first run explodes" in failed.message
    assert failed.status == import_core().FIT_FAILED_RUN and failed.cost == np.inf
    np.testing.assert_array_equal(failed.x, failed.x0)
    # every run is a file, the failed one as well, and reads back
    assert len(list(tmp_path.glob("*.json"))) == 3
    stored = OptimizationResult.from_directory(tmp_path)
    assert sum(not fit.success for fit in stored.fits) == 1
    # the problem evaluates after the fit, the error of the hook was its run's
    assert np.isfinite(problem.cost_least_square(problem.to_scale([1.0])))


def test_an_optimum_which_cannot_be_evaluated_fails_its_run_alone(
    op_hctz_pk: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error of the evaluation of the optimum of a run is the failure of that run."""
    op_hctz_pk.initialize(fit_settings)
    real = op_hctz_pk.core.residuals
    calls = {"n": 0}

    def flaky(x: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("the evaluation explodes")
        return real(x)

    monkeypatch.setattr(op_hctz_pk.core, "residuals", flaky)
    fits, trajectories = op_hctz_pk.optimize(size=3, seed=1234, threads=1, max_nfev=3)

    assert len(fits) == 3 and len(trajectories) == 3
    failed = [fit for fit in fits if "the evaluation explodes" in fit.message]
    assert len(failed) == 1
    assert not failed[0].success and failed[0].cost == np.inf


def test_a_run_which_is_out_of_time_keeps_what_it_reached(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A run which is out of its budget is no success and keeps its point (#607).

    The engine runs the optimizer with the budget of the run and reports it
    (`MaxTime`); the run contributes the finite point it reached.
    """
    assert op_hctz_pk.engine is DEFAULT_ENGINE

    opt_result = run_optimization(
        problem=op_hctz_pk,
        settings=fit_settings,
        size=2,
        n_cores=1,
        serial=True,
        seed=1234,
        timeout=1e-9,
        show_progress=False,
    )

    assert opt_result.size == 2
    assert not any(fit.success for fit in opt_result.fits)
    for fit in opt_result.fits:
        assert fit.message, "a run which stopped says why"
        # the parameters it reached, not nothing
        assert fit.x is not None
        assert np.all(np.isfinite(fit.x))


def test_timeout_does_not_outlive_the_run(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The deadline of a run is over when it is, the report evaluates again."""
    run_optimization(
        problem=op_hctz_pk,
        settings=fit_settings,
        size=1,
        n_cores=1,
        serial=True,
        seed=1234,
        timeout=1e-9,
        show_progress=False,
    )
    # the residuals are evaluated for the report, this must not time out
    residuals = op_hctz_pk.residuals(np.log10(op_hctz_pk.xmodel))
    assert isinstance(residuals, np.ndarray)
    assert np.all(np.isfinite(residuals))


def test_runs_are_stored_while_the_fit_runs(
    tmp_path: Path, op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """Every run is a file, so an interrupted fit leaves what it finished."""
    runs_dir = tmp_path / "runs"
    opt_result = run_optimization(
        problem=op_hctz_pk,
        settings=fit_settings,
        size=2,
        n_cores=1,
        serial=True,
        seed=1234,
        runs_dir=runs_dir,
        show_progress=False,
    )
    assert len(list(runs_dir.glob("*.json"))) == 2

    # the runs alone recover the result of the fit
    recovered = OptimizationResult.from_directory(runs_dir)
    assert recovered.size == opt_result.size
    assert recovered.settings == fit_settings
    assert recovered.df_fits.cost.iloc[0] == pytest.approx(
        opt_result.df_fits.cost.iloc[0]
    )


def test_from_directory_without_runs(tmp_path: Path) -> None:
    """An empty directory of runs is reported."""
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No optimization run"):
        OptimizationResult.from_directory(tmp_path / "empty")


def test_mappings_are_grouped_by_simulation(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The fit mappings which share a simulation are simulated together."""
    op = op_hctz_pk
    op.initialize(fit_settings)

    # every mapping is in exactly one group
    grouped = [k for group in op.mapping_groups for k in group]
    assert sorted(grouped) == list(range(len(op.mapping_keys)))

    # and the mappings of this problem share their simulations
    assert len(op.mapping_groups) < len(op.mapping_keys)
    for group in op.mapping_groups:
        simulations = {id(op.simulations[k]) for k in group}
        assert len(simulations) == 1


def test_differential_evolution_without_convergence(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A global fit which does not converge still reports its cost.

    `differential_evolution` reports `fun`, not `cost`, and a run which only
    reached its iteration limit is not a failure.
    """

    opt_result = run_optimization(
        problem=op_hctz_pk,
        settings=fit_settings,
        algorithm=OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION,
        size=1,
        n_cores=1,
        serial=True,
        seed=1234,
        maxiter=1,
        # the smallest population and no polishing by least squares, which
        # would be most of the evaluations
        popsize=2,
        polish=False,
        show_progress=False,
    )
    assert opt_result.size == 1
    assert np.isfinite(opt_result.df_fits.cost.iloc[0])


def test_start_values_are_the_ones_of_the_seed(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The start points of a fit depend on its seed and its size alone."""
    op_hctz_pk.initialize(fit_settings)
    starts = op_hctz_pk.start_values(size=6, seed=1234)
    again = op_hctz_pk.start_values(size=6, seed=1234)

    assert len(starts) == 6
    for x0, x0_again in zip(starts, again, strict=True):
        assert x0 is not None
        assert x0_again is not None
        assert np.allclose(x0, x0_again)
    # and the start points of the runs differ from each other
    assert len({tuple(np.asarray(x0)) for x0 in starts}) == 6


def test_every_global_run_draws_its_own_population(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The runs of the global optimizer draw from streams of their own."""

    opt_result = run_optimization(
        problem=op_hctz_pk,
        settings=fit_settings,
        algorithm=OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION,
        size=2,
        seed=1234,
        maxiter=1,
        popsize=2,
        polish=False,
        show_progress=False,
    )
    first, second = opt_result.fits
    assert not np.array_equal(first.x, second.x)
