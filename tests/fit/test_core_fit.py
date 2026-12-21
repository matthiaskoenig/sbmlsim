"""The fit of an optimization problem in sbmlsim-core.

A fit runs on the problem of the document of the problem in the engine
(`OptimizationProblem.optimize`, `DocumentProblem.fit`): the starts of its
runs, the optimizer of every run (the trust region reflective of
`scipy.optimize.least_squares`, the differential evolution of
`scipy.optimize.differential_evolution` with its least squares polish) and
their evaluations run in the engine, on its threads, and the engine reports a
run as soon as it finished. The iv data of the HCTZ example is the problem of
most of these tests, four training mappings of one simulation, with the
weighting of a real fit; the toy project and the record of sbmlsim 0.57
(`tests/data/fit_fixtures`) are the ones of the starts and the optima.
"""

import _thread
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim.engine import import_core
from sbmlsim.fit import FitSettings
from sbmlsim.fit.cli import run_fit
from sbmlsim.fit.objects import OptimizeResult
from sbmlsim.fit.optimization import OPTIMIZER_DEFAULTS, OptimizationProblem
from sbmlsim.fit.options import (
    RUN_IN_THE_ENGINE,
    OptimizationAlgorithmType,
    SamplingType,
)
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.fit.runner import run_optimization
from tests.fit.core_studies import linear_settings, observable_problem, on_core
from tests.fit.test_data_at_change import TRUE_KE

FIXTURES = Path(__file__).parents[1] / "data" / "fit_fixtures"

DE = OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION


def _toy() -> OptimizationProblem:
    """Get the initialized problem of the toy project, the one of `toy_decay`."""
    from tests.project_toy.fitting import FIT_DEFINITIONS

    problem = FIT_DEFINITIONS["DECAY"].problem(opid="toy_decay")
    problem.initialize(FitSettings())
    return problem


def _record(name: str) -> dict[str, Any]:
    """Get a case of the record of the fits of sbmlsim 0.57."""
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _fit(problem: OptimizationProblem, **kwargs: Any) -> OptimizationResult:
    """Fit a problem with its settings and without the progress on the console."""
    arguments: dict[str, Any] = {"seed": 1234, "show_progress": False}
    return run_optimization(
        problem, problem.settings_initialized, **{**arguments, **kwargs}
    )


def _runs(result: OptimizationResult) -> list[tuple[Any, ...]]:
    """Get the runs of a result by their numbers, without their time."""
    return [
        (
            tuple(np.asarray(fit.x, dtype=float).tolist()),
            fit.cost,
            fit.success,
            fit.message,
            fit.nfev,
        )
        for fit in result.fits
    ]


def test_the_starts_of_a_seed_are_the_ones_of_sbmlsim_057() -> None:
    """sbmlsim-core draws the starts of `create_samples` of 0.57 bit for bit."""
    problem = _toy()
    recorded = _record("toy_decay")["fits"][0]
    starts = problem.start_values(len(recorded["runs"]), seed=recorded["seed"])
    assert [None if start is None else list(start) for start in starts] == [
        run["start"] for run in recorded["runs"]
    ]
    assert problem.start_values(2, algorithm=DE, seed=1) == [None, None]


def test_the_optima_of_the_toy_are_the_ones_of_sbmlsim_057() -> None:
    """The trust region of the engine ends where scipy ended, within its tolerances.

    The toy converges at its gradient and its one parameter is determined by
    the data: every run within `ftol` of the cost and `xtol` of the optimum of
    the run of scipy from the same start.
    """
    problem = _toy()
    recorded = _record("toy_decay")["fits"][0]
    arguments = recorded["runs"][0]["arguments"]
    result = _fit(problem, size=len(recorded["runs"]), seed=recorded["seed"])
    for fit, run in zip(result.fits, recorded["runs"], strict=True):
        assert list(fit.x0) == run["start"]
        assert fit.success
        assert abs(fit.cost - run["cost"]) <= arguments["ftol"] * run["cost"]
        assert abs(fit.x[0] - run["x"][0]) <= arguments["xtol"] * run["x"][0]


def test_the_cost_of_the_optimum_of_the_engine_is_the_cost_of_the_problem(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The engine minimizes the objective of the problem and reports its cost."""
    problem = on_core(op_hctz_iv, fit_settings)
    (start,) = problem.start_values(1, sampling=SamplingType.START)
    assert start is not None
    cost_of_the_start = problem.cost_least_square(problem.to_scale(start))

    result = _fit(problem, size=1, sampling=SamplingType.START, max_nfev=10, n_cores=2)

    (fit,) = result.fits
    assert fit.cost < cost_of_the_start
    assert fit.duration > 0.0
    assert fit.cost == pytest.approx(
        problem.cost_least_square(problem.to_scale(fit.x)), rel=1e-9
    )
    np.testing.assert_allclose(fit.x0, np.asarray(start, dtype=float), rtol=1e-12)


def test_a_fit_of_many_starts_is_a_run_per_start(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings, tmp_path: Path
) -> None:
    """Every start is a run of the result, the best first, stored as it finished."""
    problem = on_core(op_hctz_iv, fit_settings)

    result = _fit(problem, size=3, max_nfev=4, n_cores=2, runs_dir=tmp_path)

    assert len(result.fits) == 3
    assert result.optimizer_of == RUN_IN_THE_ENGINE
    assert not result.interrupted
    starts = problem.start_values(3, seed=1234)
    for fit, start in zip(result.fits, starts, strict=True):
        np.testing.assert_allclose(fit.x0, np.asarray(start, dtype=float), rtol=1e-12)
        assert "engine" not in fit.optimizer_kwargs
        assert fit.optimizer_kwargs["max_nfev"] == 4
        assert fit.algorithm == "LEAST_SQUARE"
        assert fit.success == (fit.status in import_core().FIT_CONVERGED)
    costs = list(result.df_fits["cost"])
    assert costs == sorted(costs)
    assert len(result.df_traces) == 0
    stored = OptimizationResult.from_directory(tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.json")) == [
        f"{problem.opid}_run_{k}.json" for k in range(3)
    ]
    assert stored.optimizer_of == RUN_IN_THE_ENGINE
    assert [fit.cost for fit in stored.fits] == [fit.cost for fit in result.fits]


def test_the_result_of_a_fit_round_trips(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings, tmp_path: Path
) -> None:
    """The result of the engine is an `OptimizationResult` like any other."""
    problem = on_core(op_hctz_iv, fit_settings)

    result = _fit(problem, size=1, max_nfev=3)

    assert result.opid == problem.opid
    assert [p.pid for p in result.parameters] == problem.pids
    assert result.settings == fit_settings
    path = tmp_path / "result.json"
    result.to_json(path)
    read = OptimizationResult.from_json(path)
    np.testing.assert_allclose(read.fits[0].x, result.fits[0].x, rtol=1e-12)
    assert read.fits[0].cost == pytest.approx(result.fits[0].cost)
    assert read.settings == fit_settings
    assert read.optimizer_of == RUN_IN_THE_ENGINE


@pytest.mark.parametrize(
    ("arguments", "name"),
    [
        ({"method": "lm"}, "'method'"),
        ({"loss": "soft_l1"}, "'loss'"),
        ({"f_scale": 2.0}, "'f_scale'"),
        ({"workers": 4}, "'workers'"),
        ({"jac": "3-point"}, "'jac'"),
        ({"jac": lambda x: x}, "'jac'"),
        ({"callback": print}, "'callback'"),
    ],
)
def test_an_argument_the_engine_does_not_run_is_refused_by_its_name(
    arguments: dict[str, Any], name: str
) -> None:
    """An argument of scipy is refused before the problem is initialized."""
    from tests.project_toy.fitting import FIT_DEFINITIONS

    problem = FIT_DEFINITIONS["DECAY"].problem(opid="toy_decay")
    with pytest.raises(ValueError, match=name):
        run_optimization(
            problem, FitSettings(), size=1, show_progress=False, **arguments
        )
    assert not problem.is_initialized
    with pytest.raises(ValueError, match=name):
        OptimizationProblem.check_optimizer_arguments(
            OptimizationAlgorithmType.LEAST_SQUARE, arguments
        )


def test_an_argument_of_differential_evolution_is_refused_by_its_name() -> None:
    """The polish of scipy by L-BFGS-B is none of the engine."""
    with pytest.raises(ValueError, match="'polish'"):
        OptimizationProblem.check_optimizer_arguments(DE, {"polish": True})
    with pytest.raises(ValueError, match="'strategy'"):
        OptimizationProblem.check_optimizer_arguments(DE, {"strategy": "rand1bin"})
    OptimizationProblem.check_optimizer_arguments(DE, {"maxiter": 3, "popsize": 4})


def test_a_fit_in_python_is_refused() -> None:
    """`engine_fit` of sbmlsim 0.61 is no argument, refused as removed."""
    problem = _toy()
    with pytest.raises(TypeError, match="takes no 'engine_fit'"):
        _fit(problem, size=1, engine_fit=False)
    result = _fit(problem, size=1, max_nfev=2)
    assert result.optimizer_of == RUN_IN_THE_ENGINE


def test_a_fit_does_not_depend_on_the_number_of_threads() -> None:
    """A seed gives the same runs, bit for bit, on 1, 2 and 8 threads."""
    problem = _toy()
    variants: list[dict[str, Any]] = [
        {"size": 3},
        {"size": 3, "algorithm": DE, "maxiter": 3},
    ]
    for kwargs in variants:
        one = _runs(_fit(problem, n_cores=1, **kwargs))
        assert _runs(_fit(problem, n_cores=2, **kwargs)) == one
        assert _runs(_fit(problem, n_cores=8, **kwargs)) == one
        assert _runs(_fit(problem, serial=True, **kwargs)) == one


def test_a_piece_of_a_fit_is_the_runs_of_the_whole_fit(tmp_path: Path) -> None:
    """The runs of `indices` keep their index, their start and their stream.

    The runs of differential evolution draw their populations from streams of
    their own, so a run numbered by its position in the piece would be another
    run; every run is reported and stored under its index.
    """
    problem = _toy()
    variants: list[dict[str, Any]] = [
        {"size": 3},
        {"size": 3, "algorithm": DE, "maxiter": 3},
    ]
    for kwargs in variants:
        whole = _runs(_fit(problem, **kwargs))
        assert whole[1] != whole[2]
        reported: list[int] = []

        def report(k: int, fit: OptimizeResult, trajectory: list[float]) -> None:
            reported.append(k)  # noqa: B023

        fits, _ = problem.optimize(
            seed=1234, indices=[2, 0], on_run_finished=report, **kwargs
        )
        assert sorted(reported) == [0, 2]
        assert len(fits) == 2
        # the runs of the result are in the order of their index
        piece = _fit(problem, indices=[2, 0], runs_dir=tmp_path, **kwargs)
        assert _runs(piece) == [whole[0], whole[2]]
    assert sorted(p.name for p in tmp_path.glob("*.json")) == [
        "toy_decay_run_0.json",
        "toy_decay_run_2.json",
    ]


def test_a_fit_which_is_interrupted_keeps_the_runs_which_finished(
    tmp_path: Path,
) -> None:
    """Ctrl-C stops the fit, which keeps the runs which finished before it."""
    problem = _toy()
    reported: list[int] = []

    def interrupt(k: int, fit: OptimizeResult, trajectory: list[float]) -> None:
        reported.append(k)
        if len(reported) == 1:
            _thread.interrupt_main()

    # the runner keeps what `on_run_finished` reported
    with pytest.raises(KeyboardInterrupt):
        problem.optimize(size=2000, seed=1234, threads=1, on_run_finished=interrupt)
    assert 1 <= len(reported) < 2000

    result = _fit_interrupted(problem, tmp_path)
    assert result.interrupted
    assert 1 <= len(result.fits) < 2000
    assert len(list(tmp_path.glob("*.json"))) == len(result.fits)


def _fit_interrupted(
    problem: OptimizationProblem, runs_dir: Path
) -> OptimizationResult:
    """Fit with a store of the runs which interrupts the fit after its first run."""
    from sbmlsim.fit import runner

    real = runner._store_run
    stored: list[int] = []

    def store(**kwargs: Any) -> None:
        real(**kwargs)
        stored.append(kwargs["run"])
        if len(stored) == 1:
            _thread.interrupt_main()

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(runner, "_store_run", store)
        return _fit(problem, size=2000, n_cores=1, runs_dir=runs_dir)


def test_a_fit_which_is_interrupted_before_a_run_finished_is_no_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fit which has no run to keep is interrupted, it is not an empty result."""
    problem = _toy()
    handle = problem._fit_handle(1)

    def interrupted(**kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(handle, "fit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _fit(problem, size=2, n_cores=1)


def test_a_differential_evolution_at_its_maxiter_did_not_converge() -> None:
    """The status of an evolution is the one of its population, as scipy's success.

    An evolution stopped at its `maxiter` is no success, whatever its polish
    did, whose status is recorded as `polish_status`; a run of an evolution
    has no start of its own.
    """
    problem = _toy()
    (fit,) = _fit(problem, size=1, algorithm=DE, maxiter=2).fits
    assert fit.status == "MaxIter"
    assert not fit.success
    assert fit.polish_status in import_core().FIT_CONVERGED
    assert fit.x0 is None
    assert fit.optimizer_kwargs["polish"] == "least_squares"
    assert fit.optimizer_kwargs["popsize"] == 5
    converged = _fit(problem, size=1, algorithm=DE).fits[0]
    assert converged.status == "PopulationConverged" and converged.success


def test_a_run_out_of_time_keeps_what_it_reached(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The timeout of a run is the time of the run of the engine."""
    problem = on_core(op_hctz_iv, fit_settings)
    (fit,) = _fit(problem, size=1, timeout=0.0).fits
    assert fit.status == "MaxTime"
    assert not fit.success
    assert np.isfinite(fit.cost)
    with pytest.raises(ValueError, match="max_seconds"):
        _fit(problem, size=1, timeout=-1.0)


def test_an_optimum_which_is_a_failed_simulation_did_not_converge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plateau of failed simulations meets the tolerances, it is no optimum.

    The residuals of a failed simulation are a finite penalty, so the optimum
    of every run is evaluated again: one which fails has an infinite cost and
    did not converge.
    """
    problem = _toy()
    real = problem.core.residuals

    def failing(x: Any) -> Any:
        values, _ = real(x)
        return values, True

    monkeypatch.setattr(problem.core, "residuals", failing)
    (fit,) = _fit(problem, size=1).fits
    assert fit.cost == float("inf")
    assert not fit.success
    assert "failed simulation" in fit.message


def test_a_fit_of_reductions_finds_the_true_rate(tmp_path: Path) -> None:
    """A group which keeps its output with values per simulation fits the truth."""
    problem = on_core(
        observable_problem(tmp_path, ["fm_urine", "fm_cmax", "fm_auc", "fm_urine_max"]),
        linear_settings(),
    )
    (fit,) = _fit(problem, size=1).fits
    np.testing.assert_allclose(fit.x, [TRUE_KE], rtol=1e-3)
    assert fit.success


def test_the_fit_of_a_definition_records_no_seed_of_a_run(tmp_path: Path) -> None:
    """A run of the engine draws from the stream of the seed of the fit."""
    from tests.project_toy.fitting import FIT_DEFINITIONS

    runs = run_fit(
        FIT_DEFINITIONS["DECAY"],
        opid="toy",
        size=2,
        seed=7,
        output_dir=tmp_path,
        algorithm=DE,
        maxiter=2,
    )
    provenance = runs["toy"].result.provenance
    assert provenance is not None
    assert provenance.seed == 7
    assert provenance.run_seeds == [None, None]
    with pytest.raises(TypeError, match="takes no 'engine_fit'"):
        run_fit(FIT_DEFINITIONS["DECAY"], opid="toy", size=1, engine_fit=False)
    with pytest.raises(ValueError, match="'method'"):
        run_fit(FIT_DEFINITIONS["DECAY"], opid="toy", size=1, method="lm")


def test_validation_and_outlier_data_never_enter_the_cost(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The cost of a run of a problem with validation and outliers is the training data's."""
    problem = on_core(op_hctz_pk, fit_settings)
    assert problem.validation_indices and problem.outlier_indices
    (fit,) = _fit(problem, size=1, max_nfev=3).fits
    x = problem.to_scale(fit.x)
    assert fit.cost == pytest.approx(problem.cost_least_square(x), rel=1e-9)
    training = sum(len(problem.y_references[k]) for k in problem.training_indices)
    residuals = np.asarray(problem.residuals(x), dtype=float)
    assert residuals.size == training


def test_a_fit_of_two_models_runs_in_the_engine(tmp_path: Path) -> None:
    """A problem of two models under two keys is fitted by the optimizer of the core."""
    from tests.fit.core_studies import two_model_problem

    problem = on_core(two_model_problem(tmp_path), linear_settings())
    assert len({id(model) for model in problem.models}) == 2
    result = _fit(problem, size=2, n_cores=2)
    assert result.optimizer_of == RUN_IN_THE_ENGINE
    best = result.fits[int(np.argmin([fit.cost for fit in result.fits]))]
    assert best.success, best.message
    assert best.cost == pytest.approx(
        problem.cost_least_square(problem.to_scale(best.x)), rel=1e-9
    )


def test_a_fit_of_three_parameters_does_not_depend_on_the_threads(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The runs of a seed of the iv fit of HCTZ are the same on 1, 2 and 8 threads."""
    problem = on_core(op_hctz_iv, fit_settings)
    assert len(problem.parameters) == 3
    one = _runs(_fit(problem, size=3, max_nfev=6, n_cores=1))
    assert _runs(_fit(problem, size=3, max_nfev=6, n_cores=2)) == one
    assert _runs(_fit(problem, size=3, max_nfev=6, n_cores=8)) == one


def test_the_recorded_defaults_are_the_ones_the_engine_applies(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """`optimizer_metadata` records the settings sbmlsim-core translates the arguments to.

    The optimizer of the request of the cost of a fit (`fitproblem.build` with
    the options of the fit) is what the engine runs; the recorded arguments of
    a run of three parameters name the same steps, tolerances, budgets and
    population.
    """
    from sbmlsim.engine import core_module
    from sbmlsim.fit.core_problem import model_sources

    problem = on_core(op_hctz_iv, fit_settings)
    fitproblem = core_module("fitproblem")
    n = len(problem.parameters)

    def applied(
        algorithm: OptimizationAlgorithmType, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        options: dict[str, Any] = {"seed": 1, "algorithm": algorithm.name, "size": 1}
        if arguments is not None:
            options["arguments"] = arguments
        built = fitproblem.build(problem.document, model_sources(problem), fit=options)
        return built["cost"]["request"]["optimizer"]

    lsq = OptimizationAlgorithmType.LEAST_SQUARE
    recorded = problem.optimizer_metadata(lsq, {})
    engine = applied(lsq)
    assert engine["algorithm"] == "trust_region" and recorded["method"] == "trf"
    assert "diff_step" not in recorded and "diff_step" not in engine
    assert engine["automatic_diff_step"] == pytest.approx(
        fit_settings.relative_tolerance**0.5
    )
    for step in (None, 0.1):
        explicit = applied(lsq, {"diff_step": step})
        metadata = problem.optimizer_metadata(lsq, {"diff_step": step})
        assert "automatic_diff_step" not in explicit
        assert metadata["diff_step"] == step
        # Core normalizes explicit null to its zero sentinel for sqrt(eps).
        assert explicit["diff_step"] == (0.0 if step is None else step)
        assert applied(lsq, metadata) == explicit
    assert engine["gradient_tolerance"] == recorded["gtol"]
    assert engine["step_tolerance"] == recorded["xtol"]
    assert engine["cost_tolerance"] == recorded["ftol"]
    assert engine["max_evaluations"] == recorded["max_nfev"] == 100 * n

    recorded = problem.optimizer_metadata(DE, {})
    engine = applied(DE)
    evolution = engine["algorithm"]["differential_evolution"]
    assert evolution["population"] == recorded["popsize"] * n
    assert engine["max_iterations"] == recorded["maxiter"]
    assert evolution["cr"] == recorded["recombination"]
    assert evolution["polish"] is (recorded["polish"] == "least_squares")
    assert recorded["updating"] == "deferred"
    # the polish is the least squares of the defaults above
    polish = applied(lsq)
    assert engine["automatic_diff_step"] == polish["automatic_diff_step"]
    assert engine["max_evaluations"] == polish["max_evaluations"]

    # every recorded default given as an argument is the optimizer of no argument: the
    # engine writes a setting which is no default of its own (`tol`, `atol`, the dither of
    # `mutation`, `x_scale`), so a recorded default which is none of the engine's differs
    for algorithm in (lsq, DE):
        recorded = problem.optimizer_metadata(algorithm, {})
        assert applied(algorithm, recorded) == applied(algorithm)
    defaults = OPTIMIZER_DEFAULTS[DE]
    assert (defaults["tol"], defaults["atol"]) == (0.01, 0.0)
    assert defaults["mutation"] == [0.5, 1.0]
    assert OPTIMIZER_DEFAULTS[lsq]["x_scale"] == 1.0
    # and a value which is none of the defaults is written by the engine: the pin sees it
    for algorithm, other in (
        (DE, {"tol": 0.02}),
        (DE, {"atol": 1e-3}),
        (DE, {"mutation": [0.4, 1.0]}),
        (lsq, {"x_scale": 2.0}),
    ):
        assert applied(algorithm, other) != applied(algorithm), other
    # the engine runs the deferred updating alone, which a fit records
    OptimizationProblem.check_optimizer_arguments(DE, {"updating": "deferred"})
    with pytest.raises(ValueError, match="'updating'"):
        OptimizationProblem.check_optimizer_arguments(DE, {"updating": "immediate"})
