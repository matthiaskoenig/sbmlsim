"""The simulator: simulations and scans of models on the engine core.

A scan is planned and run by sbmlsim-core, see
`sbmlsim.simulator.scan_core`: the request `scan/1` of the scan goes to the
planner of the bindings, which simulates its points on the threads of the
engine in this process (`scan_core.core_threads(n_workers, n_points)`, no
pool of processes), evaluates the observables and assembles the result, and
its answer becomes a `ScanResult`, see `sbmlsim.result.scan`. One simulation
runs on the executor of the engine, see `sbmlsim.simulator.executor_core`.

A run of a block of points (`points=range(start, stop)`) runs only these
points of the scan and gives a result over the dimension `_index` of their
flat indices in C order; `ScanResult.combine` combines the results of the
blocks of a scan to the result of the whole scan, bitwise, so a scan runs in
pieces, e.g. on several machines.

The result does not depend on the number of threads: the values of a scan are
fixed before the run. A run which raises raises the error of the first point
in the order of the scan which fails, and a run which flags the points which
fail keeps their errors in that order.

The integrator settings of a simulator apply to every model it runs: the model
of a run and every model of a dimension of models, each with its own tolerance
per state. A setting of a model which the simulator does not set stays.

sbmlsim simulates with the engine core alone; other simulators are compared
with it by sbmlsim-compare (`sbmlsim.engine.COMPARE`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Unpack, cast
from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import ArrayLike

from sbmlsim import parallel
from sbmlsim.engine import CORE, import_core
from sbmlsim.model import AbstractModel, SBMLModel, load_model
from sbmlsim.model.model_core import BACKENDS
from sbmlsim.model.model_sbml import (
    IntegratorSetting,
    IntegratorSettings,
    check_setting_names,
)
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.result.scan import TIME, ScanResult
from sbmlsim.result.timecourse import TimecourseResult, TimecourseSensitivities
from sbmlsim.simulation.definition import Change, Simulation, SteadyState
from sbmlsim.simulation.observables import Observable
from sbmlsim.simulation.scan import DimensionKind, Scan
from sbmlsim.simulator.observables import compile_observables
from sbmlsim.simulator.plan import Plan
from sbmlsim.simulator.plans import PlannedModel, compile_scan, simulation_plan
from sbmlsim.units import Quantity

#: what a run does about a point which fails: raise its error or flag it
OnError = Literal["raise", "flag"]

#: a model the simulator runs: a loaded model, its description or its path
ModelLike = SBMLModel | AbstractModel | str | Path

#: the compiled plans a simulator keeps per model, see `PlanCache`
PLAN_CACHE = 32


class ScanError(RuntimeError):
    """A point of a scan failed; the message names its labels and values."""


def _hashable(value: Any) -> Any:
    """Get a hashable form of a value of a simulation, by its content.

    A mapping becomes the tuple of its items in the order of its keys, a
    sequence the tuple of its items, a `Change` and a `SteadyState` the tuple
    of their fields; every other value stands for itself, so a number, a text
    and a quantity of a number are themselves and an object without a value
    hashes by its identity.

    Args:
        value: the value.

    Returns:
        The hashable form.
    """
    if isinstance(value, Mapping):
        return tuple((key, _hashable(value[key])) for key in sorted(value))
    if isinstance(value, Change):
        return (value.times, _hashable(value.declared()))
    if isinstance(value, SteadyState):
        return (
            _hashable(value.declared()),
            value.absolute_tolerance,
            value.relative_tolerance,
            value.max_time,
        )
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(item) for item in value)
    return value


def plan_key(simulation: Simulation) -> tuple[Any, ...] | None:
    """Get the key a compiled plan of a simulation is kept under, see `PLAN_CACHE`.

    The key is the content of every field the plan is compiled from, so two
    simulations share a plan exactly when they compile to the same one, and a
    field changed in place is a key of its own. `times` is the tuple of the
    simulation, whose hash python computes once, so the key of a simulation of
    many output times costs no more than one of a few.

    Args:
        simulation: the simulation.

    Returns:
        The key, or `None` for a simulation which holds a value that is not
        hashable, e.g. an array; such a simulation is compiled every time
        rather than refused.
    """
    try:
        key = (
            simulation.time_unit,
            simulation.start,
            simulation.end,
            simulation.steps,
            simulation.time_shift,
            simulation.times,
            _hashable(simulation._declared_preinit()),
            _hashable(simulation.changes),
            _hashable(simulation.presimulation),
        )
        hash(key)
    except TypeError:
        return None
    return key


class PlanCache:
    """Reuse compiled plans across simulations of the same loaded model.

    Each executor can own a cache. Keys include the simulation content and
    the model's preinitialization defaults. Models are held weakly and the
    least recently used plan is evicted at the per-model capacity. Model
    structure and units must remain fixed for the loaded model's lifetime.
    """

    def __init__(self, *, include_unit_contract: bool = True) -> None:
        """Create an empty cache.

        Args:
            include_unit_contract: keep unit checks on plans shared with other
                models. Disable only when executing on the model used to compile.
        """
        self._include_unit_contract = include_unit_contract
        self._plans: WeakKeyDictionary[PlannedModel, dict[tuple[Any, ...], Plan]] = (
            WeakKeyDictionary()
        )

    def get(self, model: PlannedModel, simulation: Simulation) -> Plan:
        """Get a plan, compiling afresh for inputs that cannot be cached.

        Args:
            model: the loaded model supplying symbols, units and defaults.
            simulation: the simulation to plan.

        Returns:
            A compiled plan. Execution and result collection stay with the caller.
        """
        key = plan_key(simulation)
        if key is not None:
            try:
                if model.changes:
                    key = (*key, _hashable(model.changes))
                    hash(key)
                plans = self._plans.setdefault(model, {})
            except TypeError:
                # A non-hashable default or a model that cannot be weakly keyed.
                key = None
        if key is None:
            return simulation_plan(
                model, simulation, include_unit_contract=self._include_unit_contract
            )
        plan = plans.pop(key, None)
        if plan is None:
            plan = simulation_plan(
                model, simulation, include_unit_contract=self._include_unit_contract
            )
            if len(plans) >= PLAN_CACHE:
                del plans[next(iter(plans))]
        plans[key] = plan
        return plan

    def count(self, model: PlannedModel) -> int:
        """Return the number of cached plans for a loaded model."""
        try:
            return len(self._plans.get(model, {}))
        except TypeError:
            return 0


class Simulator:
    """Runs simulations and scans of models, see the module.

    Attributes:
        n_workers: the threads of the engine core of a run, see
            `sbmlsim.simulator.scan_core.core_threads`.
        engine: the name of the engine which simulates every model, `"core"`.
        integrator_settings: the settings of the integrator of every model.
    """

    #: the name of the engine which simulates every model, sbmlsim-core
    engine: str = CORE

    def __init__(
        self,
        n_workers: int | None = None,
        *,
        backend: str | None = None,
        parameter_jacobian: bool | None = None,
        **integrator_settings: Unpack[IntegratorSettings],
    ) -> None:
        """Create a simulator.

        Args:
            n_workers: the threads of the engine core which run the points of
                a scan in this process, `1` one thread, `None` every CPU, see
                `sbmlsim.simulator.scan_core.core_threads`.
            backend: one of the native backends `BACKENDS` of
                `sbmlsim.model.model_core`; without one a model keeps its
                backend and a model of a path takes `BACKEND`, the JIT.
            parameter_jacobian: generate parameter derivatives at load time;
                when omitted, loaded models keep their compile options.
            **integrator_settings: the settings of the integrator by their
                names, see `IntegratorSettings`, e.g. `relative_tolerance`;
                `absolute_tolerance` is a float or an `AbsoluteTolerance`. A
                dictionary of settings is an `IntegratorSettings`. The
                defaults are `AbsoluteTolerance()` and
                `relative_tolerance=1e-10`.

        Raises:
            ValueError: if `n_workers` is less than 1 or a setting is no
                setting of the integrator, e.g. `engine` of a simulator of
                sbmlsim 0.60 or earlier.
            ImportError: without the bindings of sbmlsim-core, see
                `sbmlsim.engine.import_core`.
        """
        parallel.check_workers(n_workers)
        if backend is not None and backend not in BACKENDS:
            raise ValueError(f"Unknown core model backend '{backend}'")
        self.backend = backend
        self.parameter_jacobian = parameter_jacobian
        check_setting_names(integrator_settings)
        self.n_workers = n_workers
        import_core()
        self.integrator_settings: dict[str, IntegratorSetting] = {
            "absolute_tolerance": AbsoluteTolerance(),
            "relative_tolerance": 1e-10,
            # check_setting_names excluded extra keys of the open TypedDict.
            **cast(Mapping[str, IntegratorSetting], integrator_settings),
        }
        # These plans are always executed on the model used to compile.
        self._plans = PlanCache(include_unit_contract=False)
        #: the request texts per model with the objects of their keys, see
        #: `_request_of`
        self._requests: WeakKeyDictionary[
            SBMLModel, dict[tuple[Any, ...], tuple[str, Any]]
        ] = WeakKeyDictionary()

    def __repr__(self) -> str:
        """Get the representation."""
        return f"Simulator(n_workers={self.n_workers}, {self.integrator_settings})"

    def set_integrator_settings(self, **integrator_settings: IntegratorSetting) -> None:
        """Set settings of the integrator for every model run after.

        A dictionary `dict[str, IntegratorSetting]` is set here; a name the
        integrator does not have raises when a model is loaded, see
        `IntegratorSettings`.
        """
        self.integrator_settings.update(integrator_settings)

    def load(self, model: ModelLike) -> SBMLModel:
        """Get a model of the engine core with the integrator settings of the simulator.

        A model of the engine core is used as it is and gets the settings; an
        `AbstractModel`, with its selections, or a path is loaded, see
        `sbmlsim.model.model_sbml.load_model`.

        Raises:
            ValueError: if the model is of no supported type, or the
                integrator has no setting of a name.
        """
        if not isinstance(model, (AbstractModel, str, Path)):
            raise ValueError(f"Unsupported model type: {type(model)}")
        if isinstance(model, SBMLModel) and (
            (self.backend is not None and model.backend != self.backend)
            or (
                self.parameter_jacobian is not None
                and model.parameter_jacobian != self.parameter_jacobian
            )
        ):
            raise ValueError(
                "Loaded model backend or compile options differ from this simulator"
            )
        loaded = load_model(
            model, backend=self.backend, parameter_jacobian=self.parameter_jacobian
        )
        loaded.set_integrator_settings(**self.integrator_settings)
        return loaded

    def compile(self, model: SBMLModel, simulation: Simulation) -> Plan:
        """Compile a simulation against a model.

        The changes of the model are defaults of the pre-initialization
        changes, see `Simulation.with_preinit_defaults`: a change of the model
        applies unless the simulation sets the target.

        The plan is compiled by sbmlsim-core, see `sbmlsim.simulator.plans`.

        Raises:
            ValueError: if the simulation does not fit the model, e.g. a
                target which is no target of the model or a quantity which
                cannot be converted into the unit of its target.
            UnsupportedModelError: for a model sbmlsim-core cannot compile.
        """
        return simulation_plan(model, simulation)

    _default_compile = compile

    def output_units(
        self,
        model: ModelLike | None,
        scan: Scan | Simulation,
        observables: Sequence[Observable] | None = None,
        *,
        time: ArrayLike | Quantity | None = None,
        keep: Sequence[str] | None = None,
    ) -> dict[str, str]:
        """Get the units of the outputs of a run without running it.

        The scan is compiled against its models (`compile_scan`) and the
        observables against the plan of the first point of every simulation and
        model (`compile_observables`), as the planner of sbmlsim-core compiles
        them for a run.

        Args:
            model: the model of the run, see `run`.
            scan: the scan, a simulation is a scan without dimensions.
            observables: the observables of the run.
            time: the grid of times of the run, which changes no unit.
            keep: the observables of the result.

        Returns:
            Output -> its unit, the timecourses and the values per simulation
            of the result, `""` for no unit.

        Raises:
            ValueError: if the scan or an observable does not fit its models.
        """
        del time
        scan = Scan.of(scan)
        models, _ = self._models(model, scan)
        dimension = scan.dimension(DimensionKind.MODELS)
        compiled = compile_scan(
            scan, models, None if dimension is None else list(dimension.models)
        )
        # the plan of the first point of every simulation and model carries the
        # assignments of the values dimensions and of those with `at`, which
        # give the dose times of the PK observables, see `compile_pk`
        point_plans: list[Plan] = []
        for (s, m), plan in compiled.plans.items():
            values, timed = _values_of(
                scan,
                _first_position(scan, s, m),
                compiled.vectors[m],
                compiled.at_times[(s, m)],
                np.zeros(1, dtype=int),
            )
            point_plans.append(point_plan(plan, values, timed, 0))
        graph = compile_observables(
            observables, models[0], keep=keep, plans=point_plans
        )
        return {name: graph.units[name] for name in graph.keep}

    def plans(self, model: SBMLModel) -> int:
        """Get how many compiled plans the simulator keeps for a model."""
        return self._plans.count(model)

    def simulate(
        self, model: ModelLike, simulation: Simulation | Plan
    ) -> TimecourseResult:
        """Run one simulation with the selections of the model.

        The native solution of one simulation, which the fit and the test
        suites use; a scan is `run`. It runs on the executor of the engine
        core (`sbmlsim.simulator.executor_core.execute`), whose scans the
        planner of sbmlsim-core runs: the executor raises the error of its
        cause (a `RuntimeError`, a `SteadyStateError`, the deadline of the
        runtime) and keeps a later column `time` of a model with an entity
        `time` (case 01820), which the result of a scan has no column for.

        The draws of distrib of the model come from the seed of the
        simulation (`Simulation.seed`); a plan has no seed, so a model with
        draws is simulated from a `Simulation`.

        Raises:
            ValueError: if the simulation does not fit the model, or the
                model has draws of distrib and the simulation no seed.
            RuntimeError: if the engine fails to integrate.
            NotImplementedError: for a feature the engine does not simulate.
        """
        loaded = self.load(model)
        if isinstance(simulation, Plan):
            plan = simulation
        elif getattr(self.compile, "__func__", None) is Simulator._default_compile:
            # This plan is consumed here on the model used to compile it.
            plan = self._plans.get(loaded, simulation)
        else:
            plan = self.compile(loaded, simulation)
        plan.check_model(loaded.symbols, loaded.uinfo)
        check_draws_seed([loaded], _seed_of(simulation))
        from sbmlsim.simulator.executor_core import execute

        return execute(
            plan, loaded, loaded.selections or [TIME], seed=_seed_of(simulation)
        )

    def sensitivities(
        self,
        model: ModelLike,
        simulation: Simulation | Plan,
        parameters: Sequence[str],
        *,
        selections: Sequence[str] | None = None,
    ) -> TimecourseSensitivities:
        """Run one simulation with the forward sensitivities of the parameters.

        The derivatives of the columns of the simulation in the values the
        parameters have at its start, which sbmlsim-core integrates along
        with the states: one simulation answers what a central difference
        answers with two simulations per parameter, and to the tolerance of
        the integration instead of the step of a difference, which is what
        `sbmlsim.sensitivity.forward` reads. Only sbmlsim-core carries
        them.

        Args:
            model: the model, see `load`.
            simulation: the simulation or a plan of it; the seed of a
                simulation draws the draws of distrib of the model.
            parameters: the ids the derivatives are taken in, in their order:
                a parameter of the model, a compartment, or a species as its
                amount (`S`) or its concentration (`[S]`).
            selections: the columns of the result, the selections of the model
                by default.

        Returns:
            The result and the derivatives of its columns.

        Raises:
            ValueError: if the simulation does not fit the model, or no
                parameter is given.
            NotImplementedError: for a plan or a model whose sensitivities the
                engine does not carry (`UnsupportedModelError`).
            RuntimeError: if the engine fails to integrate.
        """
        from sbmlsim.simulator.executor_core import execute_sensitivities

        loaded = self.load(model)
        plan = (
            simulation
            if isinstance(simulation, Plan)
            else self.compile(loaded, simulation)
        )
        plan.check_model(loaded.symbols, loaded.uinfo)
        check_draws_seed([loaded], _seed_of(simulation))
        return execute_sensitivities(
            plan,
            loaded,
            selections if selections is not None else loaded.selections or [TIME],
            parameters,
            seed=_seed_of(simulation),
        )

    def run(
        self,
        model: ModelLike | None,
        scan: Scan | Simulation,
        observables: Sequence[Observable] | None = None,
        *,
        time: ArrayLike | Quantity | None = None,
        keep: Sequence[str] | None = None,
        on_error: OnError = "raise",
        progress: bool | None = None,
        points: range | None = None,
        retain_from: tuple[float, str] | None = None,
    ) -> ScanResult:
        """Run every point of a scan, or a block of its points, see the module.

        The variables of the result are the kept observables; without
        observables they are the selections of the model, of the first model of
        a dimension of models, each a timecourse of its own name.

        A block of points is a piece of the scan, e.g. a unit of work of a run
        on several machines: its result has the dimension `_index` of the flat
        indices of its points in C order instead of the dimensions of the scan,
        every coordinate of a dimension along `_index` and the attribute
        `block`, see `ScanResult.combine`, which combines the results of the
        blocks of a scan to the result of the whole scan, bitwise. The methods
        of a result over the dimensions of the scan, `dims`, `summary`,
        `interpolate`, `to` and `q`, are for the combined result: `summary`
        and `interpolate` raise for a block. A run of a block allocates per
        point of the block only, also for a scan of more points than fit
        into memory.

        A model with draws of distrib in its initial assignments draws them
        from the seed of the scan (`Scan.seed`, the seed of its simulation):
        the point of the flat index `i` from `child_seed(seed, i)` of
        sbmlsim-core, so a block draws what the whole scan draws. A model with
        draws refuses a scan without a seed, naming its draws.

        Args:
            model: the model of the run; `None` for a scan with a dimension
                of models, which gives the model of every point.
            scan: the scan, a simulation is a scan without dimensions.
            observables: what the run computes from every simulation, see
                `sbmlsim.simulation.observables`; they are evaluated on the
                native solution of every simulation, also with `time`.
            time: a grid of times every timecourse is interpolated onto,
                numbers in the time unit of the model or a quantity, see
                `sbmlsim.result.timecourse.grid_weights`; without it the
                result keeps the output times of the simulations, a time of
                a change twice, the states before and after it, a dimension
                `time` if they agree, up to the changes at them, and
                `_point` otherwise.
            keep: the observables of the result, every one by default; the id
                of a PK observable keeps all its parameters; without
                observables the selections of the result. The others are
                evaluated where a kept one needs them and dropped.
            on_error: `"raise"` raises a `ScanError` for the first point in
                the order of the scan which fails; `"flag"` sets every value of
                a point which fails to `NaN` and records it in the variable
                `status`. A failing point is reported by its error, not by a
                log of the engine. A feature the engine does not simulate is
                no failing point, it raises with either.
            progress: show a progress bar, see
                `sbmlsim.simulator.scan_core.run_core`.
            points: the flat indices of the points in C order which run, a
                `range` of step 1 inside `range(scan.size)` which is not empty;
                `None` runs the whole scan. A scan without dimensions has the
                point 0.
            retain_from: earliest shifted time and unit needed by a report.
                Only plain adaptive timecourses may be shortened. The engine
                keeps the preceding sample for interpolation and still runs
                every dose. Omit for complete results.

        Returns:
            The result, see `sbmlsim.result.scan`.

        Raises:
            ValueError: if the scan does not fit its models, the integrator
                has no setting of a name, the points are no block of the
                scan, or a model has draws of distrib and the scan no seed.
            ScanError: for a point which fails with `on_error="raise"`.
            UnsupportedModelError: for a model or a feature the engine does
                not simulate.
        """
        if on_error not in ("raise", "flag"):
            raise ValueError(f"'on_error' is 'raise' or 'flag', not '{on_error}'.")
        scan = Scan.of(scan)
        block = _block(points, scan.size)
        return self._run_core(
            model,
            scan,
            observables,
            time,
            keep,
            on_error,
            progress,
            block if points is not None else None,
            retain_from,
        )

    def _run_core(
        self,
        model: ModelLike | None,
        scan: Scan,
        observables: Sequence[Observable] | None,
        time: ArrayLike | Quantity | None,
        keep: Sequence[str] | None,
        on_error: OnError,
        progress: bool | None,
        points: range | None,
        retain_from: tuple[float, str] | None = None,
    ) -> ScanResult:
        """Run a scan of the engine core through the planner of sbmlsim-core.

        See `sbmlsim.simulator.scan_core.run_core`; the arguments are the ones
        of `run`, `points` checked.
        """
        from sbmlsim.simulator.scan_core import run_core

        models, _ = self._models(model, scan)
        check_draws_seed(models, scan.seed)
        dimension = scan.dimension(DimensionKind.MODELS)
        keyed = (
            None
            if dimension is None
            else dict(zip(dimension.models, models, strict=True))
        )
        return run_core(
            models[0],
            scan,
            observables,
            time=time,
            keep=keep,
            on_error=on_error,
            points=points,
            n_points=scan.size if points is None else len(points),
            n_workers=self.n_workers,
            progress=progress,
            integrator_settings=settings_record(self.integrator_settings),
            models=keyed,
            retain_from=retain_from,
            request=self._request_of(
                models[0],
                scan,
                observables,
                time=time,
                keep=keep,
                on_error=on_error,
                points=points,
                models=keyed,
            ),
        )

    def _request_of(
        self,
        model: SBMLModel,
        scan: Scan,
        observables: Sequence[Observable] | None,
        *,
        time: ArrayLike | Quantity | None,
        keep: Sequence[str] | None,
        on_error: str,
        points: range | None,
        models: Mapping[str, SBMLModel] | None,
    ) -> str:
        """Get the text of the request of a run, kept per simulator.

        Writing the request `scan/1` of a run is the record of its scan, the
        observables and the settings as JSON types and then their text, which
        is most of the time of a short run. The text is a function of the model
        and of the arguments of the run alone, so the simulator keeps it under
        `request_key`, per model (held weakly) and at most `REQUEST_CACHE` of
        them, the least recently used dropped; a run `request_key` cannot key
        writes its request every time.

        The text is immutable and the planner takes it in place of the request,
        so the request of a run is the one a fresh run writes, character for
        character.

        Args:
            model: the model of the run, the first of a dimension of models.
            scan: the scan.
            observables: the observables of the run.
            time: the grid of times of the run.
            keep: the outputs of the result.
            on_error: `"raise"` or `"flag"`.
            points: the block of the run.
            models: the model of every key of a dimension of models.

        Returns:
            The text of the request.
        """
        from sbmlsim.simulator.scan_core import (
            REQUEST_CACHE,
            request_key,
            request_text,
            scan_request,
        )

        def written() -> str:
            return request_text(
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

        key = request_key(
            model,
            scan,
            observables,
            time=time,
            keep=keep,
            on_error=on_error,
            points=points,
            models=models,
        )
        if key is None:
            return written()
        kept = self._requests.setdefault(model, {})
        entry = kept.pop(key, None)
        if entry is None:
            while len(kept) >= REQUEST_CACHE:
                del kept[next(iter(kept))]
            # the objects of the key are held, so no later object takes their
            # identity while the text is kept
            entry = (written(), (scan, observables, models))
        # the newest entry is the last one, so the first is the least recent
        kept[key] = entry
        return entry[0]

    def _models(
        self, model: ModelLike | None, scan: Scan
    ) -> tuple[list[SBMLModel], list[str]]:
        """Get the loaded models of a run and their labels.

        Raises:
            ValueError: if neither the run nor a dimension of models gives a
                model, or both do.
        """
        dimension = scan.dimension(DimensionKind.MODELS)
        if dimension is None:
            if model is None:
                raise ValueError(
                    "The run needs a model: give the model of the run or a "
                    "dimension of models."
                )
            return [self.load(model)], [""]
        if model is not None:
            raise ValueError(
                f"The dimension of models '{dimension.id}' replaces the model of "
                f"the run: give `None` as the model."
            )
        models = [self.load(m) for m in dimension.models.values()]
        return models, [str(label) for label in dimension.labels]


def check_draws_seed(models: Sequence[SBMLModel], seed: int | None) -> None:
    """Refuse a simulation without a seed of a model with draws of distrib.

    Args:
        models: the models of the simulation.
        seed: the seed of the simulation, see `Simulation.seed`.

    Raises:
        ValueError: if the seed is `None` and a model has draws of distrib in
            its initial assignments, naming them and the seed to give.
    """
    if seed is not None:
        return
    for model in models:
        if model.draws:
            raise ValueError(
                f"The model '{model.label}' draws {', '.join(model.draws)} of "
                f"distrib in its initial assignments, which are drawn from the "
                f"seed of the simulation: give the simulation a seed, "
                f"`Simulation(..., seed=...)`, an integer in [0, 2^64). The points "
                f"of a scan draw from the child seeds of the seed of its "
                f"simulation."
            )


def _seed_of(simulation: Simulation | Plan) -> int | None:
    """Get the seed of the draws of distrib of a simulation, `None` for a plan."""
    return None if isinstance(simulation, Plan) else simulation.seed


def scan_point_plans(
    scan: Scan, model: SBMLModel, plan: Plan, positions: np.ndarray
) -> list[Plan]:
    """Get the plans of points of a scan of value dimensions on a compiled plan.

    The plan of a point is the plan with the values and times of the point,
    `scan_point_values`, applied by `point_plan`, as the planner of sbmlsim-core
    applies them in a run. The fit computes the values once per simulation group
    and applies them to the plan of every evaluation, which carries the fitted
    values first, so the values of a dimension win over a fitted value of the
    same target, as in a run of the scan.

    Args:
        scan: the scan, whose dimensions all set values.
        model: the loaded model, whose units the values are converted to.
        plan: the compiled plan of `scan.simulation` on the model, with any
            values applied already.
        positions: the index of every point along every dimension, a row per
            point; the one point of a scan without dimensions is a row of
            length 0.

    Returns:
        The plan of every point, in the order of `positions`.

    Raises:
        ValueError: for a dimension of simulations or models, values which do
            not fit the model, a time of a dimension with `at` outside of the
            simulation, or two dimensions which set one target at one time.
    """
    rows = _point_rows(scan, positions)
    values, timed = scan_point_values(scan, model, rows)
    return [point_plan(plan, values, timed, k) for k in range(len(rows))]


def scan_point_values(
    scan: Scan, model: SBMLModel, positions: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[float, dict[str, np.ndarray]]]:
    """Get the values and times of points of a scan of value dimensions.

    The values are in the units of the model and the times in its time unit,
    computed as a run of the scan computes them. `point_plan(plan, values,
    timed, k)` applies them to a plan, see `scan_point_plans`; the fit computes
    them once per simulation group and applies them to the plan of every
    evaluation.

    Args:
        scan: the scan, whose dimensions all set values.
        model: the loaded model, whose units the values are converted to;
            the times of the dimensions with `at` must lie in the time span of
            the simulation of the scan on it.
        positions: the index of every point along every dimension, a row per
            point; the one point of a scan without dimensions is a row of
            length 0.

    Returns:
        target -> the value of every point, and time -> target -> the value of
        every point for the dimensions with `at`.

    Raises:
        ValueError: for a dimension of simulations or models, values which do
            not fit the model, a time of a dimension with `at` outside of the
            simulation, or two dimensions which set one target at one time.
    """
    for dimension in scan.dimensions:
        if dimension.kind is not DimensionKind.VALUES:
            raise ValueError(
                f"The dimension '{dimension.id}' of the scan is a dimension of "
                f"{dimension.kind.value}; the points of a fit come from a scan whose "
                f"dimensions all set values."
            )
    rows = _point_rows(scan, positions)
    # the planner refuses a time of a dimension with `at` outside of the
    # simulation, in the time unit of the model
    compiled = compile_scan(scan, [model], model_changes=False)
    at_times = compiled.at_times[(0, 0)]
    return _values_of(scan, rows, compiled.vectors[0], at_times, np.arange(len(rows)))


def point_plan(
    plan: Plan,
    values: Mapping[str, np.ndarray],
    timed: Mapping[float, Mapping[str, np.ndarray]],
    k: int,
) -> Plan:
    """Get the plan of the `k`-th point of values.

    The values of the dimensions without a time are applied first, then the
    changes of the dimensions with one in time order, so a target in both has
    the value of the change at its time.

    Args:
        plan: the plan of the points.
        values: target -> value of every point.
        timed: time -> target -> value of every point.
        k: the point.

    Returns:
        The plan with the values of the point.
    """
    plan = plan.with_values({t: float(v[k]) for t, v in values.items()})
    for at in sorted(timed):
        changes = timed[at]
        plan = plan.with_values({t: float(v[k]) for t, v in changes.items()}, at=at)
    return plan


def _point_rows(scan: Scan, positions: np.ndarray) -> np.ndarray:
    """Get positions of points as a row per point and a column per dimension."""
    positions = np.asarray(positions, dtype=int)
    if positions.ndim == 2:
        return positions.reshape(len(positions), len(scan.dimensions))
    return positions.reshape(-1, len(scan.dimensions))


def _first_position(scan: Scan, s: int, m: int) -> np.ndarray:
    """Get the position of the first point of a simulation and a model, a row.

    The first point in C order of the plan of the simulation `s` and the model
    `m` is at the index 0 along every other dimension.
    """
    position = np.zeros((1, len(scan.dimensions)), dtype=int)
    sim_axis = _axis(scan, DimensionKind.SIMULATIONS)
    model_axis = _axis(scan, DimensionKind.MODELS)
    if sim_axis is not None:
        position[0, sim_axis] = s
    if model_axis is not None:
        position[0, model_axis] = m
    return position


def _axis(scan: Scan, kind: DimensionKind) -> int | None:
    """Get the position of the dimension of a kind, `None` without one."""
    return next((k for k, d in enumerate(scan.dimensions) if d.kind is kind), None)


def _values_of(
    scan: Scan,
    positions: np.ndarray,
    vectors: Sequence[Mapping[str, np.ndarray]],
    at_times: Sequence[float | None],
    part: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[float, dict[str, np.ndarray]]]:
    """Get the values of points: target -> values, and time -> target -> values.

    Args:
        scan: the scan.
        positions: the index of points along every dimension, a row per point.
        vectors: dimension -> target -> the values of the dimension.
        at_times: dimension -> the time of its values, `None` without `at`.
        part: the rows of `positions` of the points.
    """
    values: dict[str, np.ndarray] = {}
    timed: dict[float, dict[str, np.ndarray]] = {}
    for i in range(len(scan.dimensions)):
        at = at_times[i]
        for target, vector in vectors[i].items():
            point_values = vector[positions[part, i]]
            if at is None:
                values[target] = point_values
            else:
                timed.setdefault(at, {})[target] = point_values
    return values, timed


def _block(points: range | None, size: int) -> range:
    """Get the points of a run, every point of the scan for `None`.

    Args:
        points: the flat indices of the points, see `Simulator.run`.
        size: the number of points of the scan.

    Raises:
        ValueError: if the points are no `range` of step 1 inside
            `range(size)`, or empty.
    """
    if points is None:
        return range(size)
    if not isinstance(points, range):
        raise ValueError(
            f"The points of a run are a range of flat indices, not "
            f"{type(points).__name__}."
        )
    if points.step != 1:
        raise ValueError(f"The points {points} of a run have the step 1.")
    if len(points) == 0:
        raise ValueError(f"The points {points} of a run are empty.")
    if points.start < 0 or points.stop > size:
        raise ValueError(
            f"The points {points} of a run lie in the points range(0, {size}) "
            f"of the scan."
        )
    return points


def settings_record(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Get the integrator settings as JSON types, the provenance of a result."""
    return {
        key: value.to_dict() if isinstance(value, AbsoluteTolerance) else value
        for key, value in settings.items()
    }
