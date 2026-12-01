"""Module for running parameter optimizations.

A fit runs in sbmlsim-core: the optimizer of every repeat (the trust region
reflective of `scipy.optimize.least_squares` or the differential evolution of
`scipy.optimize.differential_evolution` with the least squares polish), the
starts of the repeats and the evaluations of the objective all run in the
engine, on the threads of one batch, see `OptimizationProblem.optimize`. The
repeats of a fit run next to each other on these threads and the engine
reports every repeat as soon as it finished, so the runner stores it and
counts it while the fit runs. The number of threads changes no number of the
result: a fit of a seed is the same on one thread and on many.

The runner only optimizes. Its result carries the fitted parameters and the
settings of the fit, and `sbmlsim.fit.report.FitReport` turns them into figures
and reports, see `sbmlsim.fit.parameters`.
"""

import logging
from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from scipy.optimize import OptimizeResult

from sbmlsim import cgroup
from sbmlsim.events import emit
from sbmlsim.fit import display
from sbmlsim.fit.derived import hook_summaries
from sbmlsim.fit.optimization import OptimizationProblem, run_indices
from sbmlsim.fit.options import (
    RUN_IN_THE_ENGINE,
    FitSettings,
    OptimizationAlgorithmType,
    SamplingType,
)
from sbmlsim.fit.provenance import FitProvenance
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.progress import Activity, remaining
from sbmlsim.progress import activity as progress_activity
from sbmlsim.progress import current_reporter as current_progress_reporter
from sbmlsim.progress import reporter as progress_reporter
from sbmlsim.progress import resolve as resolve_progress

logger = logging.getLogger(__name__)

#: why a fit with `engine_fit=False` is refused
PYTHON_OPTIMIZER_REMOVED = (
    "the optimizer of python was removed: a fit runs in sbmlsim-core, whose "
    "optimizers are the ones of scipy which sbmlsim runs"
)


def resolve_n_cores(n_cores: int | None) -> int:
    """Resolve the number of threads of sbmlsim-core a fit runs on.

    Args:
        n_cores: requested number of threads, `None` uses all available cores
            but one.

    Returns:
        Number of threads, at least one and at most the number of available
        cores.
    """
    cpu_count = cgroup.available_cpus()
    if n_cores is None:
        return max(1, cpu_count - 1)
    if n_cores > cpu_count:
        logger.error(
            "More cores '%s' then cpus '%s' requested, reducing cores.",
            n_cores,
            cpu_count,
        )
        return max(1, cpu_count - 1)
    return max(1, n_cores)


def estimate_total_time(
    elapsed: float, completed: float, total: float, workers: int = 1
) -> float | None:
    """Estimate the total runtime from the runs which are done.

    The runs are handed to the workers in batches of `workers`, so the time of
    a batch is what the elapsed time measures: the estimate is the time per
    batch times the number of batches. With a single worker this is the mean
    time per run times the number of runs. The rate of the progress bar is
    not used, it is measured over a window of seconds and a run takes minutes.

    Args:
        elapsed: seconds since the start.
        completed: runs which are done.
        total: runs in total.
        workers: runs which are processed at once.

    Returns:
        The estimated total runtime in seconds, `None` before the first run
        is done.
    """
    left = remaining(completed=completed, total=total, elapsed=elapsed, workers=workers)
    return None if left is None else elapsed + left


@contextmanager
def optimization_progress(
    description: str,
    size: int,
    enabled: bool = True,
    unit: str = "runs",
    workers: int = 1,
    kind: str = "fit",
) -> Generator[Activity | None]:
    """Report the progress of the runs of a fit, see `sbmlsim.progress`.

    The activity is rendered by the reporter of the context, e.g. of the run
    layer; a fit which is asked for its progress and has no reporter renders
    its own: a bar on a terminal with the count, the elapsed time and the
    estimate of the time which is left, a line every 30 seconds without one.

    Args:
        description: what the runs are, the label of the activity.
        size: the runs in total.
        enabled: report the progress, a plain context without one if `False`.
        unit: what is counted, kept for the callers which name it.
        workers: runs which are processed at once, for the estimate.
        kind: what kind of activity it is, e.g. `fit`, `identifiability`.

    Yields:
        The activity, or `None` if it is disabled.
    """
    if not enabled:
        yield None
        return
    with ExitStack() as stack:
        if current_progress_reporter() is None:
            stack.enter_context(progress_reporter(resolve_progress("auto")))
        yield stack.enter_context(
            progress_activity(kind, description, total=size, workers=workers)
        )


def _advance(activity: Activity | None, advance: int = 1) -> None:
    """Advance the activity of a fit, if there is one."""
    if activity is not None:
        activity.advance(advance)


def run_optimization(
    problem: OptimizationProblem,
    settings: FitSettings | None = None,
    size: int = 5,
    algorithm: OptimizationAlgorithmType = OptimizationAlgorithmType.LEAST_SQUARE,
    seed: int | None = None,
    n_cores: int | None = 1,
    serial: bool = False,
    show_progress: bool = True,
    timeout: float | None = None,
    runs_dir: Path | None = None,
    sampling: SamplingType = SamplingType.LOGUNIFORM_LHS,
    provenance: FitProvenance | None = None,
    indices: Sequence[int] | None = None,
    engine_fit: bool | None = None,
    **kwargs: Any,
) -> OptimizationResult:
    """Run the optimization of the problem in sbmlsim-core.

    The runner executes the given `OptimizationProblem` `size` times, every
    repeat starting from its own sample of the parameters, and returns the
    `OptimizationResult` with the fitted parameters and the settings of the fit,
    see `OptimizationProblem.optimize`.

    Args:
        problem: problem to optimize; it does not have to be initialized,
            `run_optimization` initializes it to show the parameters and their
            coverage before the runs start.
        settings: settings of the fit, the defaults of `FitSettings` are used
            if none are given.
        size: number of optimizations.
        algorithm: optimization algorithm to use.
        seed: random seed of the start values and of the populations of
            differential evolution; `None` draws one.
        n_cores: the threads of sbmlsim-core the repeats and their
            evaluations run on, `None` uses all available cores but one. The
            result of a seed does not depend on the number of threads.
        serial: run the optimization on one thread, whatever `n_cores` says.
        show_progress: show the progress of the runs on the console.
        timeout: seconds a single optimization may run, no limit if `None`. A
            run which is out of time keeps the parameters it reached and does
            not converge.
        runs_dir: directory the single runs are written to while the fit runs,
            so a fit which is interrupted or crashes leaves the runs which
            finished; they are read back with
            `OptimizationResult.from_directory`.
        sampling: sampling of the start values, see `SamplingType`.
        provenance: what the fit runs with, see `sbmlsim.fit.provenance`; it is
            stored with every run and with the result.
        indices: the repeats which run, all `size` repeats if `None`. Every
            given repeat keeps its index, i.e. its start values, its stream of
            a differential evolution and its file `<opid>_run_<k>.json`, so the
            repeats of pieces of a fit are the repeats of the whole fit and
            `OptimizationResult.from_directory` merges them.
        engine_fit: `None` or `True`, the fit runs in sbmlsim-core; `False`,
            the optimizer of python, is refused: it was removed.
        kwargs: additional arguments for the optimizer, the arguments of
            `scipy.optimize.least_squares` or
            `scipy.optimize.differential_evolution` which sbmlsim-core runs,
            e.g. `xtol`, see `OptimizationProblem.check_optimizer_arguments`.

    Returns:
        OptimizationResult with the fits of the repeats. A repeat which failed
        is part of the result and carries its message, its file is written as
        the one of every repeat, and the other repeats go on; the failed
        repeats are logged, an error for a fit none of whose repeats reached a
        finite cost, see `report_failures`. A fit which is
        interrupted (Ctrl-C) after some repeats finished returns these and
        carries `interrupted`.

    Raises:
        ValueError: if a bound or a start value does not suit the scale of
            its parameter or the algorithm, if the indices are invalid, see
            `run_indices`, if an argument of the optimizer is none
            sbmlsim-core runs (naming it), or if `engine_fit` is `False`.
        KeyboardInterrupt: if the fit is interrupted (Ctrl-C) before a repeat
            finished, there is no result to keep.
    """
    if engine_fit is False:
        raise ValueError(f"'{problem.opid}': {PYTHON_OPTIMIZER_REMOVED}.")
    if settings is None:
        settings = FitSettings()
    # checked before anything runs, the pieces of a fit are its repeats
    selected = run_indices(size, indices)
    OptimizationProblem.check_optimizer_arguments(algorithm, kwargs)

    display.section("Optimization", icon=display.ICON_OPTIMIZATION)
    # initialized here so that the parameters and their coverage are shown,
    # and a versioned parameter which covers no simulation is warned about,
    # before the runs start
    problem.initialize(settings)
    # the bounds the algorithm needs are checked once, not in every run
    problem._validate_parameters(algorithm)
    display.print_parameters(
        problem.parameters,
        coverage=(
            problem.parameter_mapping.coverage()
            if problem.parameter_mapping is not None
            else None
        ),
        hooks=hook_summaries(problem.hybridizations),
    )
    threads = 1 if serial else resolve_n_cores(n_cores)
    display.key_values(
        {
            "runs": _runs_label(size, selected),
            "workers": f"{threads} (threads of sbmlsim-core)",
        }
    )

    fits: dict[int, OptimizeResult] = {}
    interrupted = False
    with optimization_progress(
        "optimizing", len(selected), show_progress, workers=threads
    ) as progress:

        def store(k: int, fit: OptimizeResult, trajectory: list[float]) -> None:
            """Keep a run which finished, store it and count it."""
            fits[k] = fit
            _store_run(
                problem=problem,
                settings=settings,
                runs_dir=runs_dir,
                fit=fit,
                trajectory=trajectory,
                sid=f"{problem.opid}_run_{k}",
                provenance=provenance,
                run=k,
                optimizer_of=RUN_IN_THE_ENGINE,
            )
            _advance(progress)

        try:
            problem.optimize(
                size=size,
                algorithm=algorithm,
                sampling=sampling,
                seed=seed,
                timeout=timeout,
                on_run_finished=store,
                indices=selected,
                threads=threads,
                **kwargs,
            )
        except KeyboardInterrupt:
            # the runs which finished are the fit
            if not fits:
                raise
            interrupted = True
            logger.warning(
                "'%s': the fit was interrupted, it keeps the %s of its %s repeats "
                "which finished.",
                problem.opid,
                len(fits),
                len(selected),
            )

    ordered = [fits[k] for k in sorted(fits)]
    opt_result = OptimizationResult(
        parameters=problem.parameters,
        fits=ordered,
        # the engine answers with the cost of every run and not with the cost
        # of its steps, so a run has no trace
        trajectories=[[] for _ in ordered],
        sid=problem.opid,
        opid=problem.opid,
        settings=settings,
        units=problem.parameter_units,
        provenance=provenance,
        prior_correlation=problem.prior_correlation,
        optimizer_of=RUN_IN_THE_ENGINE,
    )
    opt_result.interrupted = interrupted
    _print_summary(opt_result)
    report_failures(opt_result)
    return opt_result


def report_failures(opt_result: OptimizationResult) -> None:
    """Log the runs of a fit which failed, loudly.

    A fit none of whose runs reached a finite cost is an error naming the
    failures (`OptimizationResult.failure_message`), a fit some of whose runs
    failed a warning with their count and their messages. The result is kept
    either way, its runs carry their messages; a command line exits with the
    code of a failed analysis for a fit which failed, see `FitFailedError`.

    Args:
        opt_result: the result of the fit.
    """
    message = opt_result.failure_message()
    if message is None:
        return
    if opt_result.failed:
        logger.error("%s", message)
    else:
        logger.warning("%s", message)


def _runs_label(size: int, selected: Sequence[int]) -> str | int:
    """Get the runs of a fit for the console, the given ones of a piece."""
    if len(selected) == size:
        return size
    return f"{len(selected)} of {size} ({', '.join(str(k) for k in selected)})"


def _print_summary(opt_result: OptimizationResult) -> None:
    """Print the outcome of the optimization on the console."""
    successful = sum(1 for fit in opt_result.fits if fit.success)
    style = "green" if successful == opt_result.size else "orange3"
    info: dict[str, Any] = {
        "converged": f"[{style}]{successful}/{opt_result.size} runs[/{style}]"
    }
    failed = len(opt_result.failed_runs)
    if failed:
        info["failed"] = f"[red]{failed}/{opt_result.size} runs[/red]"
    if opt_result.size:
        info["best cost"] = f"{opt_result.df_fits.cost.iloc[0]:.6g}"
        # the sum over the runs, which is more than the wall time in parallel
        info["optimizer time"] = f"{opt_result.df_fits.duration.sum():.1f} s"
    display.key_values(info)


def _store_run(
    problem: OptimizationProblem,
    settings: FitSettings,
    runs_dir: Path | None,
    fit: OptimizeResult,
    trajectory: list[float],
    sid: str,
    provenance: FitProvenance | None = None,
    run: int | None = None,
    optimizer_of: str | None = None,
) -> None:
    """Store a finished repeat, which must never end the fit.

    Args:
        problem: problem of the fit.
        settings: settings of the fit.
        runs_dir: directory of the repeats, nothing is stored if `None`.
        fit: result of the repeat.
        trajectory: cost of every step of the repeat.
        sid: id of the repeat, the name of its file.
        provenance: what the fit runs with.
        run: index of the repeat, reported as the event `fit.repeat`.
        optimizer_of: where the optimizer of the repeat ran, see
            `sbmlsim.fit.options.RUN_IN_THE_ENGINE`.
    """
    emit("fit.repeat", opid=problem.opid, run=run)
    if runs_dir is None:
        return
    try:
        OptimizationResult.write_run(
            directory=Path(runs_dir),
            parameters=problem.parameters,
            fit=fit,
            trajectory=trajectory,
            sid=sid,
            opid=problem.opid,
            settings=settings,
            units=problem.parameter_units,
            provenance=provenance,
            prior_correlation=problem.prior_correlation,
            optimizer_of=optimizer_of,
        )
    except Exception as err:
        logger.error(
            "'%s': the run '%s' could not be stored: %s: %s",
            problem.opid,
            sid,
            type(err).__name__,
            err,
        )
