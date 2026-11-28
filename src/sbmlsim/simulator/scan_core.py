"""A scan of the engine core, planned by sbmlsim-core.

`Simulator.run` of the engine core hands the scan to
the planner of sbmlsim-core (`sbmlsim_core.scan`, the crate `sbmlsim-scan`):
`scan_request` writes the request `scan/1` (the scan as `Scan.to_dict()`, the
observables as `Observable.to_dict()`, `keep`, the grid `time`, `on_error`,
the block `points`, the settings of the requests `simulation/1` and the
selections of the model, as JSON types), `run_core` runs it on the threads of
the engine in this process and `sbmlsim.result.from_core.scan_result` wraps
its answer `scanresult/1` into the `ScanResult` every engine gives. The
planner compiles the plans, applies the values of the dimensions, folds the
formulas at the changes, simulates the points in batches of the engine,
evaluates the `Formula` and `PK` observables and interpolates onto the grid;
a `Custom` observable is a function of python, which the planner asks for
(`observe`) once the points of a batch ran. The numbers are the ones of the
python path of the engine core which the planner replaced, see
`tests/simulator/test_scan_core_switch.py` and the oracle fixtures of
`scripts/scan_fixtures.py`.

The changes of a model (`AbstractModel.changes`) are no part of the request:
they are the defaults of the pre-initialization of every simulation of the
scan, as `Simulator.compile` applies them for every engine. A scan with a
dimension of models hands the planner the loaded model of every key of
`Dimension.models` and the settings and changes of every model
(`model_settings`, `model_changes`), and the planner applies them per model.

The errors of the planner are the ones of sbmlsim: a request which does not
fit the model or a time or a value which cannot be converted is a
`ValueError`, a simulation the engine does not simulate as roadrunner does an
`UnsupportedModelError`, and the failed point of a scan of
`on_error="raise"` the `ScanError` of `sbmlsim.simulator.simulator` with the
labels and values of the point.
"""

from __future__ import annotations

import contextlib
import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from sbmlsim import cgroup, parallel
from sbmlsim.engine import UnsupportedModelError, import_core
from sbmlsim.events import emit
from sbmlsim.progress import activity as progress_activity
from sbmlsim.progress import current_reporter as current_progress_reporter
from sbmlsim.progress import reporter as progress_reporter
from sbmlsim.progress import resolve as resolve_progress
from sbmlsim.result.from_core import scan_result
from sbmlsim.result.scan import ScanResult
from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.observables import PK, Custom, Formula, Observable
from sbmlsim.simulation.scan import DimensionKind, Scan
from sbmlsim.units import Quantity

if TYPE_CHECKING:
    from sbmlsim.model.model_core import CoreSBMLModel

#: the contract of the request of a scan
CONTRACT = "scan/1"

#: the start of the error of a batch executor of sbmlsim-core which refuses
#: its number of threads
THREADS_REFUSED = "threads must be"


def jsonable(value: Any) -> Any:
    """Get a value as JSON types, the numbers as the planner reads them.

    A NaN is `None` and an infinity the string `"inf"` or `"-inf"`, which the
    planner reads as the numbers they are; the keys of a mapping keep their
    order, which is semantic in a request (the order of the
    pre-initialization, of the simulations of a dimension).

    Args:
        value: the value, numbers, strings, sequences, mappings and arrays.

    Returns:
        The value of JSON types.

    Raises:
        TypeError: for a value of another type.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return None
        if math.isinf(number):
            return "inf" if number > 0 else "-inf"
        return number
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    raise TypeError(f"No JSON type for {type(value).__name__}: {value!r}")


def encoded_time(time: ArrayLike | Quantity | None) -> Any:
    """Get the grid of a run as JSON types, a quantity as its value and unit."""
    if time is None:
        return None
    if isinstance(time, Quantity):
        return {"value": jsonable(np.asarray(time.magnitude)), "unit": str(time.units)}
    return jsonable(np.asarray(time, dtype=float))


def with_model_changes(scan: Scan, changes: Mapping[str, Any]) -> Scan:
    """Get a scan whose simulations take the changes of the model as defaults.

    A change of the model applies unless a simulation sets its target, see
    `Simulation.with_preinit_defaults`; the simulations of a dimension of
    simulations get them as the simulation of the scan does.
    """
    if not changes:
        return scan
    dimensions = [
        replace(
            d,
            simulations={
                label: s.with_preinit_defaults(changes)
                for label, s in d.simulations.items()
            },
        )
        if d.kind is DimensionKind.SIMULATIONS
        else d
        for d in scan.dimensions
    ]
    return Scan(scan.simulation.with_preinit_defaults(changes), dimensions)


def scan_request(
    model: CoreSBMLModel,
    scan: Scan | Simulation,
    observables: Sequence[Observable] | None = None,
    *,
    time: ArrayLike | Quantity | None = None,
    keep: Sequence[str] | None = None,
    on_error: str = "raise",
    points: range | None = None,
    settings: Mapping[str, Any] | None = None,
    models: Mapping[str, CoreSBMLModel] | None = None,
) -> dict[str, Any]:
    """Get the request `scan/1` of a run, as JSON types, see the module.

    A scan with a dimension of models carries the settings of the requests of
    every model (`model_settings`, each with its own tolerance per state) and
    the changes of every model which has them (`model_changes`), by the keys
    of `Dimension.models`, which the planner applies as the defaults of the
    pre-initialization of the points of that model.

    Args:
        model: the model of the run, the first model of a dimension of
            models, which gives the settings of the requests of the engine
            and the selections.
        scan: the scan, a simulation is a scan without dimensions; the changes
            of the model of a run without a dimension of models are applied
            by the caller, see `with_model_changes`.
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
    request: dict[str, Any] = {
        "contract": CONTRACT,
        "scan": jsonable(Scan.of(scan).to_dict()),
        "observables": jsonable([o.to_dict() for o in observables or ()]),
        "keep": None if keep is None else jsonable(list(keep)),
        "time": encoded_time(time),
        "on_error": on_error,
        "points": None if points is None else [points.start, points.stop],
        "settings": jsonable(request_settings),
        "selections": list(model.selections or []),
    }
    if models:
        request["model_settings"] = {
            key: jsonable(m.request_settings()) for key, m in models.items()
        }
        changes = {key: jsonable(dict(m.changes)) for key, m in models.items()}
        request["model_changes"] = {key: c for key, c in changes.items() if c}
    return request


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
    model: CoreSBMLModel,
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
    models: Mapping[str, CoreSBMLModel] | None = None,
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
        scan: the scan; the changes of the model are applied to its
            simulations, see `with_model_changes`.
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

    Returns:
        The result.

    Raises:
        ValueError: for a request which does not fit the model.
        UnsupportedModelError: for a simulation the engine does not simulate
            as roadrunner does.
        ScanError: for the first point which fails, with `on_error="raise"`.
    """
    planner = _planner()
    request = scan_request(
        model,
        scan if models else with_model_changes(scan, model.changes),
        observables,
        time=time,
        keep=keep,
        on_error=on_error,
        points=points,
        models=models,
    )
    observe = _observer(observables or ())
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
                answer = planner.run(
                    request,
                    None if models else model.loaded,
                    models={key: m.loaded for key, m in models.items()}
                    if models
                    else None,
                    threads=threads,
                    observe=observe,
                    on_batch=on_batch,
                )
            except planner.ScanError as err:
                raise _error_of(err) from err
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


def _planner() -> Any:
    """Get the module of the planner of the bindings, `sbmlsim_core.scan`."""
    core = import_core()
    return importlib.import_module(f"{core.__name__}.scan")


def _error_of(err: Exception) -> Exception:
    """Get the error of sbmlsim of an error of the planner, see the module."""
    from sbmlsim.simulator.simulator import ScanError

    kind = getattr(err, "kind", None)
    message = str(err)
    if kind == "point":
        return ScanError(message)
    if kind == "unsupported":
        return UnsupportedModelError(message)
    return ValueError(message)


def _observer(
    observables: Sequence[Observable],
) -> Callable[[dict[str, Any]], dict[str, Any]] | None:
    """Get the `observe` of the `Custom` observables of a run, `None` without one.

    The planner asks for them once the points of a batch ran: per point its
    finite time points and the columns of the symbols the functions read. A
    function is called once per point with the time and its symbols, in
    their order, a value per simulation as a float, as `Custom` says; a point
    whose function raises or returns a timecourse of another length fails
    alone.
    """
    customs = {o.id: o for o in observables if isinstance(o, Custom)}
    if not customs:
        return None
    scalars = _scalars(observables)

    def observe(question: dict[str, Any]) -> dict[str, Any]:
        values: dict[str, list[Any]] = {}
        errors: list[dict[str, Any]] = []
        for oid in question["observables"]:
            custom = customs[oid]
            out: list[Any] = []
            for point in question["points"]:
                time = np.asarray(point["time"], dtype=float)
                columns = point["columns"]
                try:
                    arguments = {
                        symbol: float(np.asarray(columns[symbol])[0])
                        if _is_scalar(symbol, scalars)
                        else np.asarray(columns[symbol], dtype=float)
                        for symbol in custom.symbols
                    }
                    result = custom.function(time, arguments)
                    if oid in scalars:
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
                    out.append(
                        float("nan") if oid in scalars else np.full_like(time, np.nan)
                    )
            values[oid] = out
        return {"values": values, "errors": errors}

    return observe


def _scalars(observables: Sequence[Observable]) -> set[str]:
    """Get the observables of a run which are a value per simulation.

    The kinds as `sbmlsim.simulator.observables.compile_observables` derives
    them: a `Custom` has its kind, every output of a `PK` is a value, and a
    `Formula` is a value when every symbol outside of its reductions is one;
    a selection is a timecourse. The observables are walked in the order of
    what they read (`_order`), so a formula of a value listed later counts.
    """
    from sbmlsim.simulation.observables import ObservableKind
    from sbmlsim.simulator.formula import reduce_formula
    from sbmlsim.simulator.observables import _order

    definitions = {o.id: o for o in observables}
    scalars: set[str] = set()
    for o in (definitions[name] for name in _order(definitions)):
        if isinstance(o, Custom):
            if o.kind is ObservableKind.SCALAR:
                scalars.add(o.id)
        elif isinstance(o, PK):
            scalars.add(o.id)
        elif isinstance(o, Formula):
            outer = reduce_formula(o.formula).outer_symbols
            if all(_is_scalar(s, scalars) for s in outer):
                scalars.add(o.id)
    return scalars


def _is_scalar(symbol: str, scalars: set[str]) -> bool:
    """Check whether a symbol is a value per simulation, a PK output `<id>.<p>`."""
    if symbol in scalars:
        return True
    head, dot, _ = symbol.partition(".")
    return bool(dot) and head in scalars
