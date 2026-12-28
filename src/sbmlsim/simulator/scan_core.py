"""A scan of the engine core, planned by sbmlsim-core.

`Simulator.run` of the engine core hands the scan to
the planner of sbmlsim-core (`sbmlsim_core.scan`, the crate `sbmlsim-scan`):
`scan_request` writes the request `scan/1` (the scan as `Scan.definition()`,
the observables as `Observable.to_dict()`, `keep`, the grid `time`,
`on_error`, the block `points`, the settings of the requests `simulation/1`,
the selections of the model and the `seed` of the scan, as JSON types), `run_core` runs it on the threads of
the engine in this process and `sbmlsim.result.from_core.scan_result` wraps
its answer `scanresult/1` into the `ScanResult` of the run. The
planner compiles the plans, applies the values of the dimensions, folds the
formulas at the changes, simulates the points in batches of the engine,
evaluates the `Formula` and `PK` observables and interpolates onto the grid;
a `Custom` observable is a function of python, which the planner asks for
(`observe`) once the points of a batch ran. The numbers are the ones of the
python path of the engine core which the planner replaced, see
`tests/simulator/test_scan_core_switch.py` and the oracle fixtures of
`scripts/scan_fixtures.py`.

The changes of a model (`AbstractModel.changes`) are the defaults of the
pre-initialization of every simulation of the scan, as `Simulator.compile`
applies them to a plan: the request carries the changes of the model
of the run (`changes`), and the planner applies them. A scan with a
dimension of models hands the planner the loaded model of every key of
`Dimension.models` and the settings and changes of every model
(`model_settings`, `model_changes`), and the planner applies them per model.

The errors of the planner are the ones of sbmlsim: a request which does not
fit the model or a time or a value which cannot be converted is a
`ValueError`, a simulation the engine does not simulate an
`UnsupportedModelError`, and the failed point of a scan of
`on_error="raise"` the `ScanError` of `sbmlsim.simulator.simulator` with the
labels and values of the point.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Mapping, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from sbmlsim import cgroup, parallel
from sbmlsim.events import emit
from sbmlsim.progress import activity as progress_activity
from sbmlsim.progress import current_reporter as current_progress_reporter
from sbmlsim.progress import reporter as progress_reporter
from sbmlsim.progress import resolve as resolve_progress
from sbmlsim.result.from_core import scan_result
from sbmlsim.result.scan import ScanResult
from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.observables import Custom, Observable, ObservableKind
from sbmlsim.simulation.scan import Scan
from sbmlsim.simulator.observables import request_unit
from sbmlsim.simulator.plans import (
    CONTRACT,
    changes_of_models,
    jsonable,
    planner,
    scan_error,
    with_host_units,
)
from sbmlsim.units import _HOST_UNITS, Quantity

if TYPE_CHECKING:
    from sbmlsim.model.model_sbml import SBMLModel

_parents: ContextVar[Any] = ContextVar("equilibration_batch", default=None)


@contextlib.contextmanager
def equilibration_batch() -> Generator[None]:
    """Scope the native pre-dose states to the related scans of one experiment."""
    factory = getattr(planner(), "EquilibrationBatch", None)
    if factory is None:
        yield
        return
    token = _parents.set(factory())
    try:
        yield
    finally:
        _parents.reset(token)


#: the start of the error of a batch executor of sbmlsim-core which refuses
#: its number of threads
THREADS_REFUSED = "threads must be"

#: the request texts a simulator keeps per model, see `Simulator._request_of`
REQUEST_CACHE = 8


def request_text(request: Mapping[str, Any]) -> str:
    """Get the JSON text of a request `scan/1`, as the planner writes it.

    The text the planner would write of the request itself
    (`sbmlsim_core.scan.request_text`): its mappings in their order, arrays and
    numbers of numpy as their lists and numbers, and a number which is not
    finite as `"NaN"`, `"inf"` or `"-inf"`. The planner takes the text in place
    of the request, so a run which writes it keeps it (`Simulator._request_of`)
    and the planner writes it no second time.

    Args:
        request: the request.

    Returns:
        The text.
    """
    return planner().request_text(request)


def _time_key(time: ArrayLike | Quantity | None) -> Any:
    """Get the hashable content of the grid of a run, see `request_key`."""
    if time is None:
        return None
    if isinstance(time, Quantity):
        magnitude = np.asarray(time.magnitude)
        return (str(time.units), magnitude.shape, magnitude.tobytes())
    values = np.asarray(time, dtype=float)
    return (values.shape, values.tobytes())


def request_key(
    model: SBMLModel,
    scan: Scan | Simulation,
    observables: Sequence[Observable] | None = None,
    *,
    time: ArrayLike | Quantity | None = None,
    keep: Sequence[str] | None = None,
    on_error: str = "raise",
    points: range | None = None,
    models: Mapping[str, SBMLModel] | None = None,
) -> tuple[Any, ...] | None:
    """Get the key the request text of a run is kept under, see `REQUEST_CACHE`.

    Writing the request of a run is the record of its scan, the observables and
    the settings as JSON types and then their text, which is most of the time
    of a short run: a caller which runs the same scan again, e.g. an experiment,
    a check of a fit or a request of a panel, would write it again. The key is
    every argument of `scan_request` which the text depends on: the content of
    the arguments of the run, the settings of the integrator of the model
    (`SBMLModel.integrator_state`, which `request_settings` is derived from) and
    its changes, and the simulations of the scan by `plan_key`, their content,
    so a simulation changed in place is a key of its own. The scan itself and
    the observables and models are kept by their identity, which the cache holds
    a reference to, so no later object takes the key of one of them.

    Args:
        model: the model of the run, which the key is kept per.
        scan: the scan, a simulation is a scan without dimensions.
        observables: the observables of the run.
        time: the grid of times of the run.
        keep: the outputs of the result.
        on_error: `"raise"` or `"flag"`.
        points: the block of the run.
        models: the model of every key of a dimension of models.

    Returns:
        The key, or `None` for a run which holds a value that is not hashable,
        e.g. a simulation of an array; such a run writes its request every
        time rather than being refused.
    """
    from sbmlsim.simulator.simulator import plan_key

    try:
        simulations = Scan.of(scan).simulations()
        keys = [plan_key(simulation) for simulation in simulations]
        if any(one is None for one in keys):
            # a simulation which cannot be keyed, e.g. one which holds an array
            return None
        key = (
            id(scan),
            tuple(keys),
            Scan.of(scan).seed,
            tuple(id(observable) for observable in observables or ()),
            None if keep is None else tuple(keep),
            _time_key(time),
            on_error,
            None if points is None else (points.start, points.stop, points.step),
            model.integrator_state(),
            tuple(model.changes.items()),
            tuple(model.selections or ()),
            len(_HOST_UNITS),
            None
            if models is None
            else tuple(
                (
                    name,
                    id(other),
                    other.integrator_state(),
                    tuple(other.changes.items()),
                    tuple(other.selections or ()),
                )
                for name, other in models.items()
            ),
        )
        hash(key)
    except TypeError:
        return None
    return key


def encoded_time(time: ArrayLike | Quantity | None) -> Any:
    """Get the grid of a run as JSON types, a quantity as its value and unit."""
    if time is None:
        return None
    if isinstance(time, Quantity):
        return {"value": jsonable(np.asarray(time.magnitude)), "unit": str(time.units)}
    return jsonable(np.asarray(time, dtype=float))


def scan_request(
    model: SBMLModel,
    scan: Scan | Simulation,
    observables: Sequence[Observable] | None = None,
    *,
    time: ArrayLike | Quantity | None = None,
    keep: Sequence[str] | None = None,
    on_error: str = "raise",
    points: range | None = None,
    settings: Mapping[str, Any] | None = None,
    models: Mapping[str, SBMLModel] | None = None,
) -> dict[str, Any]:
    """Get the request `scan/1` of a run, as JSON types, see the module.

    The changes of the model of the run are `changes`; a scan with a
    dimension of models carries the settings of the requests of every model
    (`model_settings`, each with its own tolerance per state) and the changes
    of every model which has them (`model_changes`), by the keys of
    `Dimension.models`. The planner applies the changes as the defaults of
    the pre-initialization of the simulations of their model, see
    `changes_of_models`.

    Args:
        model: the model of the run, the first model of a dimension of
            models, which gives the settings of the requests of the engine
            and the selections.
        scan: the scan, a simulation is a scan without dimensions.
        observables: the observables of the run.
        time: the grid of times of the run, see `Simulator.run`.
        keep: the observables (or selections) of the result.
        on_error: `"raise"` or `"flag"`.
        points: the block of the run, `None` for the whole scan.
        settings: the settings of the requests of the engine,
            `model.request_settings()` by default.
        models: the model of every key of the dimension of models, `None`
            without one.

    Returns:
        The request.
    """
    request_settings = model.request_settings() if settings is None else settings
    scan = Scan.of(scan)
    request: dict[str, Any] = {
        "contract": CONTRACT,
        "scan": jsonable(scan.definition()),
        "observables": jsonable(
            [_observable_dict(o, model) for o in observables or ()]
        ),
        "keep": None if keep is None else jsonable(list(keep)),
        "time": encoded_time(time),
        "on_error": on_error,
        "points": None if points is None else [points.start, points.stop],
        "settings": jsonable(request_settings),
        "selections": list(model.selections or []),
    }
    if scan.seed is not None:
        # the point `i` draws from `child_seed(seed, i)` of sbmlsim-core
        request["seed"] = scan.seed
    if models:
        request["model_settings"] = {
            key: jsonable(m.request_settings()) for key, m in models.items()
        }
        request.update(changes_of_models(list(models.values()), list(models)))
    else:
        request.update(changes_of_models([model]))
    return with_host_units(request)


def core_threads(n_workers: int | None, n_points: int) -> int:
    """Get the number of threads the engine core runs the points of a run on.

    A number is taken as given and `1` runs the points on one thread. `None`
    is every CPU of the quota, at most one thread per point, for a run of any
    size: threads are no processes which have to be started, so the
    threshold of a pool (`parallel.POOL_THRESHOLD`) does not apply, and a
    batch of a few points of a model of the library earns them (a scan of
    100 points of the HCTZ model over its draws took 14.3 s on one thread).
    A run inside a worker of a pool, or of a process which runs it beside a
    pool of its own (`parallel.beside`), takes the share of its process of
    the CPUs (`parallel.worker_cores`, at most one thread per point), so the
    shares of the processes of a busy pool add up to the CPUs. A worker which
    runs the long experiment of a run is no longer held to one core
    (sbmlsim#664).

    Args:
        n_workers: the threads of the run, `None` for every CPU.
        n_points: the points of the run.

    Returns:
        The number of threads, at least one.

    Raises:
        ValueError: if `n_workers` is less than 1.
    """
    parallel.check_workers(n_workers)
    if parallel.shares_cpus():
        # a worker never takes more than its share, also when the run names
        # more threads: the shares of a busy pool add up to the CPUs
        share = parallel.worker_cores()
        wanted = share if n_workers is None else min(n_workers, share)
        return max(1, min(n_points, wanted))
    if n_workers is not None:
        return n_workers
    return max(1, min(n_points, cgroup.available_cpus()))


def run_core(
    model: SBMLModel,
    scan: Scan,
    observables: Sequence[Observable] | None,
    *,
    time: ArrayLike | Quantity | None,
    keep: Sequence[str] | None,
    on_error: str,
    points: range | None,
    n_points: int,
    n_workers: int | None,
    progress: bool | None,
    integrator_settings: Mapping[str, Any],
    models: Mapping[str, SBMLModel] | None = None,
    request: str | None = None,
    retain_from: tuple[float, str] | None = None,
) -> ScanResult:
    """Run a scan of the engine core through the planner of sbmlsim-core.

    The points run on the threads of `core_threads` in this process; a
    process of a pool counts itself among the ones which run threads while
    they run (`parallel.threads`). Every answered batch of points reports the
    event `scan.chunk` and advances the progress of the run, which is shown
    for a run on more than one thread unless `progress` says otherwise; a
    simulation is a scan of one point, which reports no progress.

    Args:
        model: the model of the run.
        scan: the scan; the changes of the model are the defaults of the
            pre-initialization of its simulations, see `scan_request`.
        observables: the observables of the run.
        time: the grid of times of the run.
        keep: the outputs of the result.
        on_error: `"raise"` or `"flag"`.
        points: the block of the run, `None` for the whole scan.
        n_points: the points the run runs, the ones of the block.
        n_workers: the threads of the run, see `core_threads`.
        progress: show a progress bar; `None` shows it for more than one
            thread.
        integrator_settings: the record of the integrator settings of the
            run, the attribute `integrator_settings` of the result.
        models: the model of every key of a dimension of models, whose first
            one is `model`, `None` without one; the planner runs the points
            of a model on a batch executor of its own.
        retain_from: optional start and unit of the shifted report interval.
        request: the text of the request of the run, which the caller wrote
            and keeps (`Simulator._request_of`); the run writes it from its
            arguments without one.

    Returns:
        The result.

    Raises:
        ValueError: for a request which does not fit the model.
        UnsupportedModelError: for a simulation the engine does not
            simulate.
        ScanError: for the first point which fails, with `on_error="raise"`.
    """
    scan_planner = planner()
    if request is None:
        request = request_text(
            scan_request(
                model,
                scan,
                observables,
                time=time,
                keep=keep,
                on_error=on_error,
                points=points,
                models=models,
            )
        )
    observe = observer(observables or ())
    with parallel.threads():
        threads = core_threads(n_workers, n_points)
        show = threads > 1 if progress is None else progress
        with contextlib.ExitStack() as stack:
            # `False` reports nothing, also to a reporter of the context, e.g.
            # of a run of experiments without progress; a scan which is asked
            # for its progress and has no reporter renders its own
            if progress is False:
                stack.enter_context(progress_reporter(None))
            elif show and current_progress_reporter() is None:
                stack.enter_context(progress_reporter(resolve_progress("auto")))
            scanned = (
                stack.enter_context(
                    progress_activity("scan", total=n_points, workers=threads)
                )
                if n_points > 1
                else None
            )
            last = 0

            def on_batch(done: int, total: int) -> None:
                nonlocal last
                if scanned is not None:
                    scanned.advance(done - last)
                emit("scan.chunk", points=done - last, done=done, total=total)
                last = done

            try:
                answer = scan_planner.run(
                    request,
                    None if models else model.loaded,
                    models={key: m.loaded for key, m in models.items()}
                    if models
                    else None,
                    threads=threads,
                    observe=observe,
                    on_batch=on_batch,
                    # the executor of the model, kept per number of threads
                    # (`SBMLModel.batch_executor`): its workers keep their
                    # instances of the engine across the runs, which a run
                    # that makes its own executor builds again, most of the
                    # time of a short run; a scan of a dimension of models
                    # runs on an executor of every one of its models
                    executor=None if models else model.batch_executor(threads),
                    **(
                        {"parents": parents}
                        if (parents := _parents.get()) is not None
                        else {}
                    ),
                    **(
                        {"retain_from": retain_from}
                        if retain_from is not None
                        and getattr(scan_planner, "SUPPORTS_REPORT_WINDOW", False)
                        else {}
                    ),
                )
            except scan_planner.ScanError as err:
                raise scan_error(err) from err
            except ValueError as err:
                # the executor of the batches refuses more threads than the
                # engine runs on, which `n_workers` of the simulator says
                if not str(err).startswith(THREADS_REFUSED):
                    raise
                raise ValueError(
                    f"The engine 'core' refused the batches of the scan on "
                    f"{threads} threads, the 'n_workers' of the run: {err}"
                ) from err
    return scan_result(
        answer,
        scan=scan,
        observables=observables or (),
        integrator_settings=integrator_settings,
    )


def _observable_dict(observable: Observable, model: SBMLModel) -> dict[str, Any]:
    """Get an observable as the request carries it, with the units of the model.

    A declared unit which is a unit id of the model is the name the registry
    gives it, which the request carries its definition for (`request_unit`).

    Args:
        observable: the observable of the run.
        model: the model the request is about.

    Returns:
        `Observable.to_dict()` with the unit of the request.
    """
    d = observable.to_dict()
    unit = request_unit(d.get("unit"), model.uinfo)
    if unit is not None:
        d["unit"] = unit
    return d


def observer(
    observables: Sequence[Observable],
) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """Get the `observe` of the `Custom` observables of a scan or of a fit.

    `None` without such an observable. The planner of a scan and the problem
    of a fit (`sbmlsim.fit.core_problem`) ask for them once the points of a batch ran: per point its
    finite time points and the columns of the symbols the functions read, and
    the symbols which are a value per simulation (`scalars`). A function is
    called once per point with the time and its symbols, in their order, a
    value per simulation as a float, and gives a float or a timecourse as the
    kind of its `Custom` says; a point whose function raises or returns a
    timecourse of another length fails alone.
    """
    customs = {o.id: o for o in observables if isinstance(o, Custom)}
    if not customs:
        return None

    def observe(question: dict[str, Any]) -> dict[str, Any]:
        scalars = set(question.get("scalars", ()))
        values: dict[str, list[Any]] = {}
        errors: list[dict[str, Any]] = []
        for oid in question["observables"]:
            custom = customs[oid]
            scalar = custom.kind is ObservableKind.SCALAR
            out: list[Any] = []
            for point in question["points"]:
                time = np.asarray(point["time"], dtype=float)
                columns = point["columns"]
                try:
                    arguments = {
                        symbol: float(np.asarray(columns[symbol])[0])
                        if symbol in scalars
                        else np.asarray(columns[symbol], dtype=float)
                        for symbol in custom.symbols
                    }
                    result = custom.function(time, arguments)
                    if scalar:
                        out.append(float(result))
                    else:
                        array = np.asarray(result, dtype=float)
                        if array.shape != time.shape:
                            raise ValueError(
                                f"the function returned the shape {array.shape} "
                                f"for {time.size} time points"
                            )
                        out.append(array)
                except Exception as err:
                    errors.append(
                        {
                            "observable": oid,
                            "index": point["index"],
                            "message": f"{type(err).__name__}: {err}",
                        }
                    )
                    out.append(float("nan") if scalar else np.full_like(time, np.nan))
            values[oid] = out
        return {"values": values, "errors": errors}

    return observe
