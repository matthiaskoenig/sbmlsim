"""The executor of sbmlsim-core runs a plan on a model of sbmlsim-core.

A plan is one request of the contract `simulation/1` (`request_of`) which one
call of the engine simulates: the engine initializes the model with the values
of the request, reaches the steady state of a presimulation, integrates in
absolute time from the start in the segments between the changes, fires the
events of the model and answers with the table of the selections, see
`sbmlsim.model.model_core` and the documentation of sbmlsim-core. The executor
therefore holds no loop over the segments and no semantics of its own; the
table becomes a `TimecourseResult` with `output_columns` and `output_time`.

The semantics are the ones of PEtab v2: the values before the initialization,
which the initial assignments see, the pre-equilibration of a steady state
from the time 0 whatever the start, the changes (the values of a change set at
once, a compartment which keeps the concentrations of its species, the events
a change triggers fired with it) and the output of the steps of the integrator
or of the given times, with two rows at the time of a change after the start,
the state before the change and the state after it. A steady state after the
end of a simulation, the output at the time `inf` of
`Plan.steady_state_output`, is the field `steady_state_after` of the same
request (`_steady_state_after`): the engine continues from the state the
timecourse of that request ended in, with the triggers of its events as the
timecourse left them, so an event which fired during the timecourse does not
fire again, and its row is the last of the output, at the time `inf`. Its
`from`, the time the integration to it starts at, is the end of the timecourse
for a model whose math reads the time or whose events have a delay
(`ModelSymbols.time_dependent`), and 0 for every other one.

A simulation which fails raises the error of its cause and not one of the
bindings (`_failed`): a simulation the engine does not support is an
`UnsupportedModelError`, which a run raises for the whole scan, a
presimulation which reaches no steady state a `SteadyStateError`, and every
other failure of the engine a `RuntimeError` with its message, so a point of a
scan is flagged and an evaluation of a fit is infinite. A scan does not run
here, the planner of sbmlsim-core plans and runs it
(`sbmlsim.simulator.scan_core`), and neither does a fit, which sbmlsim-core
plans from its document (`sbmlsim.fit.core_problem`); this executor runs a
single simulation (`Simulator.simulate`) and the forward sensitivities. A
point of a fold which fails is reported by the error of its cause as well
(`point_error`, the same mapping of the errors).

The edges of the integrator and the one refusal:

1. A change which sets a state exactly to the threshold of a strict
   comparison of a trigger fires its event right after the change.
2. A change may set the variable of an assignment rule which has no math: the
   engine ignores such a rule. A plan never carries such a change, since
   `ModelSymbols.kind` refuses the variable of an assignment rule as a
   target, so only a request built by hand reaches it.
3. A change of an entity named `time` sets that entity.
4. Events which accumulate end the simulation with an error of the
   integration (`CV_TOO_MUCH_WORK`), e.g. the bouncing ball at its
   accumulation point: the executions of the events within the relative
   tolerance of the last root share the budget of `maximum_num_steps` steps
   towards one output time.
5. The roots of a condition which chatters share that budget as well, so a
   model which chatters for millions of steps may end with `CV_TOO_MUCH_WORK`.
6. The engine evaluates ordered linear forms at the change itself. If any
   assignment at that time needs a different operation, the executor folds
   the whole change so every assignment reads the same state.

   Such a formula is folded with the state of the model at the time of
   the change, which the executor reads as the outputs of the segment which
   ends there: a request of its own, the one of the plan with its end at the
   time of the change and the symbols of the formula among its selections,
   whose last row is that state (`_state_at`). A formula reads the outputs of
   the engine, a parameter, a compartment, an amount `S` or a concentration
   `[S]`. The probe of a model with events carries `before_events`, so the
   engine integrates to the time of the change and does not fire the events
   there, which makes the last row of its output the state the change is
   applied to before the events of its time fire (`probe_before_events`);
   only a symbol which is no output of the engine is refused
   (`_check_change`), which only a plan built by hand reaches, since the
   compiler of the plans refuses a symbol the model has not.

   The folded value is the state of a request which ends at the change, where
   the integrator stops, and not of the request of the plan, which integrates
   past it: the two differ by the error of the integration, 1.8e-8 of the
   value at the default tolerances and 4.5e-12 at the relative tolerance
   1e-12 and the absolute 1e-10, measured on a change in the middle of the
   probe model of `tests.simulator.models`, which is the size of that error
   on that model and no bound of it.

   The fold is a chain where the executor can set the whole state of the
   model with a change (`_state_targets`) and a request which starts there
   continues exactly as the request from the start does past the change
   (`SBMLModel.resumes_exactly`: no event, delay, algebraic rule or driven
   species, whose state no change carries; the state handed over as the
   values the engine stores, the concentration `[S]` of a species which
   stores it, so a resume is the state bit for bit, and the guard of the
   engine against roots which chatter carried across the requests,
   `fresh_root_guard`): every segment starts at the time of the change
   before it, sets the state there and runs neither the pre-equilibration of
   the plan again nor the interval before it, and the request of the plan
   resumes from the state after the last formula as well and its output
   follows the rows of the segments, so the plan is integrated once, with
   the rows of the request from the start bitwise (`_Fold`). Every other
   fold integrates every segment from the start of the plan, which costs one
   pass per change and gives a formula the state of the plan's own
   simulation: a model of events, delays, algebraic rules or driven species,
   whose triggers, pending executions and events at the time of a change
   (which fire after it), history, consistent initialization or paths no
   change sets (a segment of a model of events which resumed lost an event
   at the time of the change before it, sbmlsim-core#258), a model with a
   state the executor cannot set, e.g. a species reference which is not
   constant, and an output of times which a segment does not give as the
   request from the start does (`_chains`). Measured on the HCTZ model with
   a dose a day as a formula (`PODOSE_hctz + 10`) and 200 output times
   (sbmlsim-core 0.51.1, one core of an i7-12700), 3, 30 and 100 doses cost
   2.7, 20 and 63 ms with the chain and 2.1, 16 and 57 ms with the doses as
   numbers; without the resume a hundred doses cost about twenty times as
   much as with it (#548). A fold which is no chain asks a segment for the
   symbols of its formula alone, since nothing resumes from it.

   A formula before the initialization is folded where the executor
   evaluates it without the model: a formula of a parameter whose symbols
   are the values of the model as loaded or the numbers the same
   pre-initialization sets, see `_preinit_value`. The model of the engine is
   stateless, so the executor cannot set the values of a pre-initialization
   on it and read what a formula reads, and no request answers them either,
   since they are set before the initialization of the simulation the
   request is. The target of the formula may be any entity: the fold gives
   the number and the engine applies it with the bookkeeping of the volumes
   and the amounts of its initialization, so a formula of a compartment or of
   a species is folded as one of a parameter is (#607, which a PEtab v2
   condition that estimates a concentration needs).
7. The engine integrates with an absolute tolerance per state
   (`SBMLModel.request_settings`, see `sbmlsim.model.tolerances`) and its
   own build of CVODE, which chooses its own steps; how its results agree
   with other simulators is measured by sbmlsim-compare.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from sbmlsim.engine import UnsupportedModelError, import_core
from sbmlsim.model.symbols import ModelSymbols, TargetKind
from sbmlsim.result.timecourse import TimecourseResult, TimecourseSensitivities
from sbmlsim.simulator.formula import compile_formula, form_constant_value, linear_forms
from sbmlsim.simulator.plan import (
    Assignment,
    OutputMode,
    Plan,
    PlanEvent,
    SteadyStatePlan,
    preinit_targets,
    time_tolerance,
)

if TYPE_CHECKING:
    from sbmlsim.model.model_sbml import SBMLModel

#: the contract of a request of the engine
CONTRACT: Final[str] = "simulation/1"

#: the output of the steps of the integrator, a variant of the output of the
#: contract without fields, which is its name and no object
INTEGRATOR_STEPS: Final[str] = "integrator_steps"

#: the output of the given times, the variant which carries them
TIMES: Final[str] = "times"

#: the clock of a simulation, the symbol of the time in a formula and the
#: first column of every output of the engine
TIME: Final[str] = "time"

#: the flag of an integration which did not reach a steady state, the
#: `STEADY_STATE_FLAG` of the engine, which is no flag of CVODE: the engine
#: reports a presimulation which runs out of time as an error of its
#: integration, where the other executors raise a `SteadyStateError`
STEADY_STATE_FLAG: Final[int] = -1004

#: a simulation the engine does not support, the `kind` of a `PointError` of
#: a batch and the `UnsupportedError` of a simulation
UNSUPPORTED: Final[str] = "unsupported"

#: a failure of the engine itself, the `kind` of a `PointError` and the
#: `InternalError` of a simulation
INTERNAL: Final[str] = "internal"

#: an integration which failed, the `kind` of a `PointError` and the
#: `IntegrationError` of a simulation, whose `flag` is the one of CVODE
INTEGRATION: Final[str] = "integration"

#: a request the engine refuses, the `kind` of a `PointError` and the
#: `RequestError` of a simulation
REQUEST: Final[str] = "request"


class SteadyStateError(RuntimeError):
    """A presimulation did not reach a steady state."""


def output_columns(selections: Sequence[str]) -> list[str]:
    """Get the columns of the output of a plan, the time of the simulation first.

    A model may have an entity named `time` as well, which a later column
    `time` is (case 01820); else a later column `time` is the time of the
    simulation again, see `output_time`.

    Args:
        selections: the selections of the output.

    Returns:
        The columns, `time` added as the first one if it is not.
    """
    columns = list(selections)
    if not columns or columns[0] != "time":
        columns = ["time", *columns]
    return columns


def output_time(
    values: np.ndarray, columns: Sequence[str], plan: Plan, symbols: ModelSymbols
) -> np.ndarray:
    """Give the columns of the time of an output the time of the simulation.

    The first column is shifted by `plan.time_shift`. A later column `time`
    is a copy of it, the time of the row: an engine reads it in its own time,
    which is the local time of a segment or misses the shift, and the state
    after a change is no row of the engine. A later column `time` of a model
    with an entity named `time` is the value of that entity.

    Args:
        values: the output, a column per entry of `columns`; changed in place.
        columns: the columns, see `output_columns`.
        plan: the plan.
        symbols: the symbols of the model.

    Returns:
        The output.
    """
    if plan.time_shift != 0.0:
        values[:, 0] += plan.time_shift
    entity = (
        "time" in symbols.parameters
        or "time" in symbols.compartments
        or "time" in symbols.species
    )
    if not entity:
        for k, column in enumerate(columns[1:], start=1):
            if column == "time":
                values[:, k] = values[:, 0]
    return values


def execute(
    plan: Plan,
    model: SBMLModel,
    selections: Sequence[str],
    *,
    seed: int | None = None,
) -> TimecourseResult:
    """Run a plan on a model of sbmlsim-core.

    The contract of `execute`: the output has two
    rows at the time of a change after the start, the state before the change
    and the state after it, and the steps of the integrator have two at an
    event of the model, see the module.

    Args:
        plan: the plan, compiled against the model.
        model: the model.
        selections: the columns of the result, `time` is added as the first
            column if it is missing.
        seed: the seed of the draws of distrib of the model, the `seed` of
            the request, `None` without; a model with draws needs one, see
            `sbmlsim.simulation.definition`.

    Returns:
        The result, with the time shifted by `plan.time_shift`.

    Raises:
        UnsupportedModelError: for a plan or a simulation the engine does not
            support, see `check_supported`, which `request_of` calls.
        SteadyStateError: if a presimulation does not reach a steady state.
        RuntimeError: if the engine fails to simulate the request, with its
            message, e.g. an integration which fails, see `_failed`.
    """
    core = import_core()
    columns = output_columns(selections)
    fold = _folded(plan, model, columns, seed=seed)
    request = fold.planned()
    # the engine is stateless, the request carries every value of the
    # simulation
    try:
        output = model.instance().simulate(request)
    except core.SimulationError as err:
        raise _failed(err, model, core) from err
    # the time is shifted in the array the bindings own, which `output.values`
    # gives out again by every access: the output is read once here and
    # dropped with this call, and a caller which keeps several outputs, e.g.
    # of a batch of points, reads the values of each of them once as well
    values = output_time(fold.output(output.values), columns, plan, model.symbols)
    return TimecourseResult(columns=tuple(columns), values=values)


def execute_sensitivities(
    plan: Plan,
    model: SBMLModel,
    selections: Sequence[str],
    parameters: Sequence[str],
    *,
    seed: int | None = None,
) -> TimecourseSensitivities:
    """Run a plan with the forward sensitivities of the parameters.

    `execute` with the `sensitivities` of the request of `simulation/1`: the
    engine integrates one sensitivity vector per parameter along with the
    states (CVODES, `CV_STAGGERED`), so one run of `k` parameters answers what
    the `2 k + 1` runs of a central difference answer, and to the tolerance of
    the integration instead of the step of a difference. The states of such a
    run are the ones of the same run without it, the sensitivities being no
    part of the error test of a step.

    The engine integrates them only for a run it carries them for: a plan with
    a change, with a presimulation or of a model with events is refused by the
    engine, whose message the error names.

    Args:
        plan: the plan, compiled against the model.
        model: the model.
        selections: the columns of the result, `time` is added as the first
            column if it is missing.
        parameters: the ids the derivatives are taken in, in their order: a
            parameter of the model, a compartment, or a species as its amount
            (`S`) or its concentration (`[S]`).
        seed: the seed of the draws of distrib of the model, the `seed` of
            the request, `None` without; a model with draws needs one, see
            `sbmlsim.simulation.definition`.

    Returns:
        The result and the derivatives of its columns.

    Raises:
        ValueError: if no parameter is given, or one is named twice.
        UnsupportedModelError: for a plan, a simulation or a request of
            sensitivities the engine does not carry.
        SteadyStateError: if a presimulation does not reach a steady state.
        RuntimeError: if the engine fails to simulate the request.
    """
    ids = list(parameters)
    if not ids:
        raise ValueError("The forward sensitivities need at least one parameter.")
    if len(set(ids)) != len(ids):
        raise ValueError(f"The parameters of the sensitivities repeat: {ids}.")
    core = import_core()
    columns = output_columns(selections)
    request = _folded(plan, model, columns, chain=False, seed=seed).planned()
    request["sensitivities"] = ids
    try:
        output = model.sensitivity_instance().simulate(request)
    except core.SimulationError as err:
        raise _failed(err, model, core) from err
    sensitivities = output.sensitivities
    values = output_time(output.values, columns, plan, model.symbols)
    return TimecourseSensitivities(
        result=TimecourseResult(columns=tuple(columns), values=values),
        parameters=tuple(ids),
        # the array of the bindings, as the values of the result are, read once
        values=sensitivities.values,
    )


def request_of(
    plan: Plan,
    model: SBMLModel,
    selections: Sequence[str],
    settings: dict[str, object] | None = None,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Get the request of the contract `simulation/1` of a plan.

    The request carries the whole simulation, since the engine holds no state
    of its own: the interval, the values before the initialization, the steady
    state before the start, the changes at their absolute times, the output,
    the settings of the integrator and the seed of the simulation, which a
    plan has none of. The seed draws the draws of distrib of the model and
    orders simultaneous events of equal priority; without one the engine
    orders them with the default of the contract and refuses a model with
    draws.

    A value of the request is a number, so every formula of the plan is folded
    here and a plan which one request cannot carry is refused
    (`check_supported`, which every request goes through): a request of the
    engine is always the one of a plan it simulates with the semantics of the plan.

    A formula outside the ordered linear forms needs a separate simulation
    of the state at the time of the change: the executor asks the engine
    for the symbols the formula reads over the segment which ends at the
    change, one request per such change, each carrying the changes before it
    already folded and, in a chain, resuming from the state of the segment
    before it, see `_Fold`: the segments run one after the other, on an
    instance of the model, as the simulation of the plan does. A plan whose changes are numbers and
    formulas of the time or ordered linear forms simulates nothing here.

    For a fold which is a chain (see `_Fold`) the request is the one of the
    end of the plan: it resumes from the state after the last formula and its
    output is only the rows after it, which `execute` puts behind the rows of
    the segments (`_Fold.output`). A caller which needs the request of the
    whole plan from its start, e.g. to send it elsewhere, builds the fold with
    `_folded(..., chain=False)`.

    Args:
        plan: the plan, compiled against the model.
        model: the model, which gives the settings of the integrator, the
            values a formula before the initialization reads and the state a
            formula at a change reads.
        selections: the columns of the result, `time` is added as the first
            column if it is missing.
        settings: the settings of the request, `model.request_settings()` by
            default, which computes the absolute tolerance of every state once
            per call: a caller which builds the requests of the points of a
            scan computes them once and passes them here.
        seed: the seed of the draws of distrib of the model, the `seed` of
            the request, `None` without; a model with draws needs one, see
            `sbmlsim.simulation.definition`.

    Returns:
        The request, a dictionary of the fields of the contract.

    Raises:
        UnsupportedModelError: for a plan the engine does not simulate, see
            `check_supported`.
        SteadyStateError: if the presimulation of a segment which a formula at
            a change is folded with reaches no steady state.
        RuntimeError: if the engine fails to simulate such a segment, see
            `_failed`.
    """
    return _folded(plan, model, selections, settings, seed=seed).planned()


def _folded(
    plan: Plan,
    model: SBMLModel,
    selections: Sequence[str],
    settings: dict[str, object] | None = None,
    *,
    chain: bool = True,
    seed: int | None = None,
) -> _Fold:
    """Get the fold of a plan with every segment it asks for simulated, see `request_of`.

    Args:
        plan: the plan, compiled against the model.
        model: the model.
        selections: the columns of the result.
        settings: the settings of the request, see `request_of`.
        chain: whether the fold may be a chain, see `_Fold`; a request of the
            forward sensitivities is none, which the engine integrates from
            the start of the simulation only.
        seed: the seed of the request and of every segment, see
            `request_of`.

    Returns:
        The fold, whose `planned` is the request of the plan.

    Raises:
        UnsupportedModelError: for a plan the engine does not simulate, see
            `check_supported`.
    """
    request_settings = model.request_settings() if settings is None else settings
    fold = _fold_of(
        plan,
        model,
        output_columns(selections),
        request_settings,
        chain=chain,
        seed=seed,
    )
    simulate = _segment_simulator(model)
    while (segment := fold.step()) is not None:
        fold.take(simulate(segment))
    return fold


def _segment_simulator(model: SBMLModel) -> Callable[[dict[str, Any]], Any]:
    """Get what simulates a segment of the fold of a plan, see `request_of`.

    Args:
        model: the model the segments run on.

    Returns:
        A function of the request of a segment, which answers with its output
        or with the error which failed it (the error of its cause, see
        `_failed`), which the fold keeps as the failure of the plan.
    """
    core = import_core()

    def simulate(request: dict[str, Any]) -> Any:
        try:
            return model.instance().simulate(request)
        except core.SimulationError as err:
            failure = _failed(err, model, core)
            failure.__cause__ = err
            return failure

    return simulate


def _fold_of(
    plan: Plan,
    model: SBMLModel,
    columns: Sequence[str],
    settings: dict[str, object],
    *,
    chain: bool = True,
    seed: int | None = None,
) -> _Fold:
    """Get the fold of the changes of a plan, its request without them.

    Args:
        plan: the plan, compiled against the model.
        model: the model.
        columns: the columns of the result of the point.
        settings: the settings of the request.
        chain: whether the fold may be a chain, see `_Fold`.
        seed: the seed of the request, see `request_of`; the request of
            every segment of the fold carries it too, so a segment draws what
            the simulation draws.

    Returns:
        The fold, whose request is every field of the contract but the
        changes.

    Raises:
        UnsupportedModelError: for a plan the engine does not simulate, see
            `check_supported`.
        ValueError: for a formula before the initialization which the
            executor cannot evaluate, see `_preinit_value`.
    """
    check_supported(plan, model)
    output: Any = (
        INTEGRATOR_STEPS
        if plan.output is OutputMode.INTEGRATOR
        else {TIMES: list(plan.times)}
    )
    plain = _plain_values(preinit_targets(plan))
    request: dict[str, Any] = {
        "contract": CONTRACT,
        "start": plan.start,
        "end": plan.end,
        "output": output,
        "preinit": _preinit_values(plan.preinit, plain, model),
        "changes": [],
        "steady_state": _steady_state(plan.steady_state, plain, model),
        "steady_state_after": _steady_state_after(plan),
        "selections": output_columns(columns),
        "settings": settings,
    }
    if seed is not None:
        request["seed"] = seed
    return _Fold(plan=plan, model=model, request=request, chain=chain)


class _Fold:
    """The changes of one plan, folded into the numbers of its request.

    For a formula outside the ordered linear forms of the engine,
    the executor reads the state of the model as the
    outputs of the segment which ends at the change, with a request of its own, and
    sends the number. The changes are folded in their order, the one of their times, so
    the request of a segment carries the changes before it, already folded.

    The fold is a step at a time (`request_of`): `step` gives the request of
    the next segment, which the caller simulates, `take` folds the change that
    segment was simulated for, and `result` is the request of the plan once
    `step` answers with nothing. Every change whose values are numbers or
    formulas of the time is folded by `step` itself, so a plan without a
    formula of an entity asks for no segment at all.

    A failure of the fold is kept (`error`) and is the error `result` answers
    with; a feature the engine does not support is raised at once.

    The fold is a chain where a request which resumes from the state after a
    change continues exactly as the request from the start does past it
    (`SBMLModel.resumes_exactly`): every segment resumes from the state after
    the change before it and selects the columns of the result as well, the
    request of the plan resumes from the state after its last formula and
    runs only the rest of the simulation, and the result is the rows of the
    segments followed by its own (`output`). The plan is
    then integrated once, not once to every formula and once more from the
    start, and its rows are the ones of the request from the start, bitwise:
    CVODE starts again at a change from the state after it whether the
    request started earlier or starts there, and the output times of a
    segment are the ones of the plan inside it and the change. An output of
    times with a time within the resolution before a formula, which a segment
    leaves out, or with a formula after its last time, where the request from
    the start ends early, keeps the request from the start (`_chains`). Every
    segment of a fold which is no chain starts at the start of the plan, see
    `_resumed`. The planner of sbmlsim-core folds the plans of a scan with
    the same chain (`crate::fold` of `sbmlsim-scan`).
    """

    def __init__(
        self,
        plan: Plan,
        model: SBMLModel,
        request: dict[str, Any],
        chain: bool = True,
    ):
        """Create the fold of the changes of a plan.

        Args:
            plan: the plan, whose events are sorted by their time.
            model: the model, which the engine reads the state of.
            request: the request which is built, whose fields the request of a
                segment takes, its changes excluded.
            chain: whether the fold may be a chain, see the class.
        """
        self.plan = plan
        self.model = model
        self.request = request
        #: the symbols of the model every change reads, by the position of
        #: its event: the state of the model is read only where a formula
        #: reads it
        self.direct = [_direct_change(event, plan.symbols) for event in plan.events]
        self.reads = [
            _change_symbols(event) if direct is None else []
            for event, direct in zip(plan.events, self.direct, strict=True)
        ]
        #: the targets a segment resumes from, `None` for a model whose state
        #: the executor cannot hand to the engine, whose segments start at
        #: `plan.start`
        self.targets = _state_targets(model)
        #: the changes which are folded, in their order
        self.changes: list[dict[str, Any]] = []
        #: the event which is folded, the one the pending segment ends at
        self.index = 0
        #: the time of the last segment which was simulated and the state
        #: after the change at that time, which the next segment resumes from
        self.resume: tuple[float, list[list[Any]]] | None = None
        #: the selections of the pending segment
        self.columns: list[str] = []
        #: what failed the point, if anything
        self.error: Exception | None = None
        #: whether the fold is a chain, see the class
        self.chain = (
            chain
            and self.targets is not None
            and model.resumes_exactly()
            and _chains(plan, self.reads)
        )
        #: the rows of the result the segments of a chain gave, the columns of
        #: the request of the plan
        self.rows: list[np.ndarray] = []
        #: whether a request of the fold carries the state of the guard of the
        #: engine against roots which chatter: a model with discontinuities of
        #: its math
        self.guarded = bool(model.description["n_discontinuity_roots"])
        #: the state of the guard which the next request of a chain starts
        #: with, the one the segment before it reported at its end; a segment
        #: from the start of the plan starts with the state at the start of
        #: the simulation, as the request of the plan from its start does, see
        #: `fresh_root_guard`
        self.guard: dict[str, Any] | None = (
            fresh_root_guard(plan.start, plan.end) if self.guarded else None
        )

    def step(self) -> dict[str, Any] | None:
        """Get the request of the next segment of the fold, or nothing.

        Every change until the next one which reads the model is folded here,
        a change of numbers and of formulas of the time among them.

        Returns:
            The request of the segment which ends at the next change which
            reads the state of the model, `None` if the fold has no such
            change left or failed.

        Raises:
            NotImplementedError: for a feature the engine does not support.
        """
        if self.error is not None:
            return None
        try:
            return self._segment()
        except NotImplementedError:
            raise
        except Exception as err:
            self.error = err
            return None

    def take(self, output: Any) -> None:
        """Fold the change the segment of `step` was simulated for.

        Args:
            output: the output of the segment, or the error which failed it
                (a `PointError` of the engine or an exception).

        Raises:
            NotImplementedError: for a feature the engine does not support.
        """
        try:
            self._consume(output)
        except NotImplementedError:
            raise
        except Exception as err:
            self.error = err

    def result(self) -> dict[str, Any] | Exception:
        """Get the request of the plan, or the error which failed its point.

        The request of a chain resumes from the state after its last formula
        and runs the rest of the plan, whose output follows the rows of the
        segments (`output`).
        """
        if self.error is not None:
            return self.error
        if self.chain and self.resume is not None:
            at, state = self.resume
            request = {
                **self.request,
                "start": at,
                "output": (
                    INTEGRATOR_STEPS
                    if self.plan.output is OutputMode.INTEGRATOR
                    else {TIMES: [t for t in self.plan.times if t >= at]}
                ),
            }
            _resume_from(request, self.request, at, state, self.changes)
            if self.guard is not None:
                request["root_guard"] = self.guard
            return request
        self.request["changes"] = self.changes
        return self.request

    def planned(self) -> dict[str, Any]:
        """Get the request of the plan, see `result`.

        Raises:
            Exception: the error which failed the point.
        """
        request = self.result()
        if isinstance(request, Exception):
            raise request
        return request

    def output(self, values: np.ndarray) -> np.ndarray:
        """Get the output of the plan from the output of its request.

        Args:
            values: the values of the output of the request of the plan.

        Returns:
            The rows of the segments of a chain followed by `values`, `values`
            itself for a fold which is no chain.
        """
        if not self.rows:
            return values
        return np.concatenate([*self.rows, values])

    def _segment(self) -> dict[str, Any] | None:
        """Fold the changes of numbers and build the request of the next segment."""
        while self.index < len(self.plan.events):
            event = self.plan.events[self.index]
            symbols = self.reads[self.index]
            if symbols:
                read = sorted({*symbols, *(self._resumed() or ())})
                if self.chain:
                    # the columns of the result first, so a segment gives its
                    # rows, then what the fold reads which they lack
                    given = list(self.request["selections"])
                    known = set(given)
                    self.columns = [*given, *(s for s in read if s not in known)]
                else:
                    self.columns = output_columns(read)
                segment = _segment_request(
                    self.plan,
                    self.request,
                    self.changes,
                    self.resume,
                    event.time,
                    self.columns,
                )
                if self.resume is not None:
                    if self.guard is not None:
                        segment["root_guard"] = self.guard
                elif self.guarded:
                    segment["root_guard"] = fresh_root_guard(
                        self.plan.start, self.plan.end
                    )
                return segment
            direct = self.direct[self.index]
            self.changes.append(
                direct
                if direct is not None
                else {"time": event.time, "values": _change_values(event, {})}
            )
            self.index += 1
        return None

    def _consume(self, output: Any) -> None:
        """Read the state of the segment and fold the change at its end."""
        core = import_core()
        if isinstance(output, core.PointError):
            raise point_error(output, self.model)
        if isinstance(output, BaseException):
            raise output
        event = self.plan.events[self.index]
        start = self.plan.start if self.resume is None else self.resume[0]
        state = _state_of(output, self.columns, event.time, start)
        values = _change_values(event, state)
        if self.guard is not None:
            self.guard = output.root_guard
        if self.chain:
            self._keep_rows(output, event.time, start)
        self.changes.append({"time": event.time, "values": values})
        resumed = self._resumed()
        if resumed is not None:
            self.resume = (
                event.time,
                _resume_values(resumed, self.model, state, values),
            )
        self.index += 1

    def _resumed(self) -> list[str] | None:
        """Get the targets the next segment resumes from, or nothing.

        A segment resumes only in a chain, where it continues as the request
        of the plan from its start does; the segments of every other fold
        start at the start of the plan, so a fold which is no chain reads the
        symbols of its formulas alone. A segment of a model of events, delays,
        algebraic rules or driven species which resumed lost what no change
        sets: the triggers of the events, their pending executions and the
        events which fire at the time of a change after it, the history of a
        delay, so a later formula read the state of another simulation than
        the plan's (sbmlsim-core#258); and a segment which resumed across an
        output time within the resolution before a change, which the request
        from the start stops at, ended in another state in the last bits.
        """
        return self.targets if self.chain else None

    def _keep_rows(self, output: Any, time: float, start: float) -> None:
        """Keep the rows of a segment of a chain which are rows of the result.

        The columns of the result of every row but the state before the change
        at its end where the result has none: a change at the start of the plan,
        whose state before it is no row, and a change at no output time of the
        plan.

        Args:
            output: the output of the segment, whose first columns are the ones
                of the result.
            time: the time of the change, the end of the segment.
            start: the start of the segment.
        """
        width = len(self.request["selections"])
        before = time > start and (
            self.plan.output is OutputMode.INTEGRATOR or time in self.plan.times
        )
        values = output.values
        self.rows.append(np.array(values[: len(values) - (not before), :width]))


def check_supported(plan: Plan, model: SBMLModel) -> None:
    """Refuse a plan the engine does not simulate with its semantics.

    `request_of` checks every plan, and `Simulator.run` the plan of the first
    point of every simulation and model before it runs a point, see
    `check_supported`, so a plan the engine refuses fails
    the whole scan whatever `on_error` says, which is what a plan one request
    cannot carry deserves: it fails every point of the scan alike.

    A value of a request is a number, so a formula the executor cannot fold
    is refused, see the module and `_preinit_value`. The check is
    the one of the plan alone and simulates nothing: a formula at a change is
    folded with the state of the model at its time, which `request_of` reads
    with a request of the segment which ends there (`_state_at`), and only the
    symbols of such a formula are checked here, against the outputs of the
    engine (`_check_change`).

    Args:
        plan: the plan, compiled against the model, with the values of a
            point.
        model: the model, which gives the values a formula before the
            initialization reads and the outputs a formula at a change may
            read.

    Raises:
        UnsupportedModelError: a `NotImplementedError`, for a formula the
            executor cannot fold into a number.
    """
    # the values before the initialization the request carries, folded here
    # and discarded: a formula the executor cannot fold raises, see
    # `_preinit_values`
    plain = _plain_values(preinit_targets(plan))
    _preinit_values(plan.preinit, plain, model)
    if plan.steady_state is not None:
        _preinit_values(plan.steady_state.preinit, plain, model)
    for event in plan.events:
        _check_change(event, model)


def point_error(point: Any, model: SBMLModel) -> Exception:
    """Get the error of a failed point of a batch as the error of an executor.

    A batch of the engine answers with a `PointError` instead of raising, so
    that one point never ends the batch: its `kind` is the error a single
    simulation would raise and its `message` is the message of that error, so
    a point of a batch and a point of its own fail alike, see `_failed`,
    which this shares the mapping with.

    Args:
        point: the `PointError` of the bindings, with its `kind`, `message`
            and the `flag` of an integration which failed.
        model: the model which was simulated.

    Returns:
        The error to raise or to record as the failure of the point.
    """
    return _error_of(point.kind, point.message, point.flag, model)


def _failed(err: Exception, model: SBMLModel, core: ModuleType) -> Exception:
    """Get the error of a simulation of the engine as the error of an executor.

    The error of its cause, so that a caller handles it as the error of a run
    and no error of the bindings reaches it, as none reaches a caller of
    `load_model`, see `sbmlsim.model.model_core`. The four errors of a
    simulation of the engine map onto the three a run tells apart:

    - a simulation the engine does not support is an `UnsupportedModelError`
      which names the feature with the message of the engine. It is a
      `NotImplementedError`, the one error a run raises instead of flagging
      the point which hit it (a run), which is
      what a feature the engine does not simulate deserves: it fails every
      point of the scan alike.
    - a presimulation which found no steady state is a `SteadyStateError`, the
      integration which reports the `STEADY_STATE_FLAG`.
    - every other integration which failed is a `RuntimeError`, a point a run
      flags.
    - a request the engine refuses is a `RuntimeError` as well, so the point is
      flagged: a value which is not finite reaches the engine as such a
      request, so the point of a scan whose dimension carries one is flagged
      as well (`on_error="flag"`).
    - an internal error of the engine, a trap of it or of the model, is a
      `RuntimeError` which says so, so the point is flagged without hiding
      what failed.

    Args:
        err: the `SimulationError` of the engine, whose `flag` is the one of
            the integration which failed.
        model: the model which was simulated.
        core: the bindings of sbmlsim-core, whose errors are told apart.

    Returns:
        The error to raise.
    """
    kind, flag = REQUEST, None
    if isinstance(err, core.UnsupportedError):
        kind = UNSUPPORTED
    elif isinstance(err, core.InternalError):
        kind = INTERNAL
    elif isinstance(err, core.IntegrationError):
        kind, flag = INTEGRATION, err.flag
    return _error_of(kind, str(err), flag, model)


def _error_of(kind: str, message: str, flag: int | None, model: SBMLModel) -> Exception:
    """Get the error of a failed simulation of its kind, see `_failed`.

    Args:
        kind: what failed, `unsupported`, `internal`, `integration` or
            `request`, the kinds of a `PointError` of a batch, which are the
            errors of a single simulation.
        message: the message of the engine.
        flag: the flag of CVODE of an integration which failed, `None`
            otherwise.
        model: the model which was simulated, which the error names.

    Returns:
        The error to raise.
    """
    label = f"the model '{model.label}'"
    if kind == UNSUPPORTED:
        return UnsupportedModelError(
            f"The engine 'core' does not simulate {label}: {message}"
        )
    if kind == INTERNAL:
        from sbmlsim.model import model_core

        # the wall clock deadline of the runtime fired, which only a caller
        # which set it has, see `sbmlsim.model.model_core.TIMEOUT_MS` (#581)
        interrupted = model_core.deadline_error(model.label, message)
        if interrupted is not None:
            return interrupted
        return RuntimeError(
            f"The engine 'core' failed internally on {label}, see the bindings of "
            f"sbmlsim-core: {message}"
        )
    text = f"The engine 'core' failed to simulate {label}: {message}"
    if kind == INTEGRATION and flag == STEADY_STATE_FLAG:
        return SteadyStateError(text)
    return RuntimeError(text)


def _steady_state(
    steady_state: SteadyStatePlan | None,
    plain: Mapping[str, Assignment],
    model: SBMLModel,
) -> dict[str, Any] | None:
    """Get the steady state of a request, `None` without a presimulation.

    Args:
        steady_state: the presimulation of the plan.
        plain: the pre-initialization assignments of a number, see
            `_plain_values`.
        model: the model, which gives the values a formula reads.

    Returns:
        The steady state of the contract: its values before the
        initialization, which the engine sets together with the ones of the
        request, and the tolerances and the longest time of its criterion.

    Raises:
        UnsupportedModelError: for a formula the executor cannot fold, see
            `_preinit_value`.
    """
    if steady_state is None:
        return None
    return {
        "preinit": _preinit_values(steady_state.preinit, plain, model),
        "absolute_tolerance": steady_state.absolute_tolerance,
        "relative_tolerance": steady_state.relative_tolerance,
        "max_time": steady_state.max_time,
    }


def _steady_state_after(plan: Plan) -> dict[str, Any] | None:
    """Get the steady state after the end of a request, `None` without one.

    The output of a plan at the time `inf` is the state the model reaches
    once its timecourse is over, PEtab v2's measurement at steady state,
    which the field `steady_state_after` of `simulation/1` carries (sbmlsim-core
    0.18.0, sbmlsim-core#60): the engine continues from the state the
    timecourse of the same request ended in, with the triggers of its events
    as that timecourse left them, and its row is the last of the output, at
    the time `inf`.

    `from` is the time the integration to the steady state starts at, which
    is the end of the timecourse for a model whose math reads the time or
    whose events have a delay (`ModelSymbols.time_dependent`), which
    continues at the clock of the model, and 0 for every other one, which is
    integrated in local time.

    Args:
        plan: the plan, whose `steady_state_output` is the criterion and whose
            symbols say whether the model reads the time.

    Returns:
        The steady state after the end of the contract, `None` for a plan
        without an output at the time `inf`.
    """
    steady = plan.steady_state_output
    if steady is None:
        return None
    return {
        "from": plan.end if plan.symbols.time_dependent else 0.0,
        "absolute_tolerance": steady.absolute_tolerance,
        "relative_tolerance": steady.relative_tolerance,
        "max_time": steady.max_time,
    }


def _plain_values(assignments: Sequence[Assignment]) -> dict[str, Assignment]:
    """Get the assignments of a number by their target.

    Args:
        assignments: the pre-initialization assignments of a plan and of its
            steady state, which every executor applies as one
            pre-initialization, see `preinit_targets`.

    Returns:
        The assignments which carry a number, by their target.
    """
    return {a.target: a for a in assignments if a.value is not None}


def _preinit_values(
    assignments: Sequence[Assignment],
    plain: Mapping[str, Assignment],
    model: SBMLModel,
) -> list[list[Any]]:
    """Get pre-initialization assignments as the `(id, value)` pairs of the contract.

    Args:
        assignments: the assignments of the plan or of its steady state.
        plain: the pre-initialization assignments of a number, see
            `_plain_values`.
        model: the model, which gives the values a formula reads.

    Returns:
        A pair of the target and its value per assignment, in their order.

    Raises:
        UnsupportedModelError: for a formula the executor cannot fold, see
            `_preinit_value`.
    """
    return [
        [a.target, a.value if a.value is not None else _preinit_value(a, plain, model)]
        for a in assignments
    ]


def _state_targets(model: SBMLModel) -> list[str] | None:
    """Get the targets a segment of the fold resumes from, or `None`.

    `SBMLModel.resume_targets`, which computes them once per model and
    selections: they are the same for every point of a scan, which called
    this for each of them. It stays a function of this module because it is
    the seam the tests replace to run the fold without resuming.

    Args:
        model: the model.

    Returns:
        The targets, sorted, or `None`, see `SBMLModel.resume_targets`.
    """
    return model.resume_targets()


def _resume_values(
    targets: Sequence[str],
    model: SBMLModel,
    state: Mapping[str, float],
    values: Sequence[Sequence[Any]],
) -> list[list[Any]]:
    """Get the values the next segment resumes from, the state after a change.

    The state at the time of the change for every target the change does not
    set, and the values of the change for the ones it does: the change is
    applied by the segment which resumes, so its own targets carry its values.
    A target of the change is matched by its entity, so a change of the
    concentration `[S]` replaces the amount `S` of the state and the segment
    sets the concentration, as the change of the plan does.

    A value of a request is a number, so a target whose value is not a number
    is left out where it is no state of the model: it is then no value of the
    simulation but one of the model, which the initialization of the segment
    computes again from the pre-initialization the segment keeps (the three
    compartments of the HCTZ model whose size is `NaN`). The value of a state
    is kept whatever it is, so a simulation whose state is not finite reaches
    the engine as a request it refuses and its point is flagged, as every
    value which is not finite does, instead of being hidden here.

    Args:
        targets: the targets of the state, see `_state_targets`.
        model: the model, whose states are told from its other targets.
        state: the values at the time of the change, which carry every target.
        values: the `(id, value)` pairs of the change, already folded.

    Returns:
        The `(id, value)` pairs of the change at the start of the next
        segment.
    """
    assigned = {ModelSymbols.entity(str(target)) for target, _ in values}
    states = set(model.state_ids())
    # a segment resumes from every target of the model, hundreds of them, at
    # every change of every simulation, so their entities are kept
    kept = [
        [t, state[t]]
        for t, entity in _entities(tuple(targets))
        if entity not in assigned and (entity in states or isfinite(state[t]))
    ]
    return [*kept, *(list(v) for v in values)]


@functools.lru_cache(maxsize=64)
def _entities(targets: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """Get every target with its entity, see `ModelSymbols.entity`."""
    return tuple((t, ModelSymbols.entity(t)) for t in targets)


def _direct_change(event: PlanEvent, symbols: ModelSymbols) -> dict[str, Any] | None:
    """Encode the entire change without probing or reordering its arithmetic."""
    values = []
    forms = []
    for assignment in event.assignments:
        if assignment.value is not None:
            values.append([assignment.target, assignment.value])
            continue
        try:
            (form,) = linear_forms(str(assignment.formula), (), event.time)
        except ValueError:
            return None
        constant = form_constant_value(form.constant, {})
        if not form.terms:
            values.append([assignment.target, constant])
            continue
        # A hand-built plan can also read a reaction rate. Only entities
        # of the model are valid terms of a simulation/1 form.
        for name, _ in form.terms:
            if not (
                name in symbols.parameters
                or name in symbols.compartments
                or name.strip("[]") in symbols.species
            ):
                return None
        forms.append(
            {
                "target": assignment.target,
                "constant": constant,
                "terms": [
                    [name, form_constant_value(factor, {})]
                    for name, factor in form.terms
                ],
            }
        )
    change: dict[str, Any] = {"time": event.time, "values": values}
    if forms:
        change["forms"] = forms
    return change


def _change_symbols(event: PlanEvent) -> list[str]:
    """Get the symbols of the model which the formulas of a change read, sorted.

    Args:
        event: the assignments at one time.

    Returns:
        Every symbol but `time`, which is the time of the change and no value
        of the model, as `apply_changes` reads it.
    """
    symbols: set[str] = set()
    for a in event.assignments:
        if a.value is None:
            symbols |= set(compile_formula(str(a.formula)).symbols)
    return sorted(symbols - {TIME})


def _change_values(event: PlanEvent, state: Mapping[str, float]) -> list[list[Any]]:
    """Get the values of a change as the `(id, value)` pairs of the contract.

    Every formula is evaluated with the state at the time of the change and
    `time` is that time (PEtab v2): a value of a change is evaluated before
    any of them is set, so the formulas of one
    change read the state before it.

    Args:
        event: the assignments at one time.
        state: the values of the symbols the formulas read, see `_state_at`,
            empty for a change without a formula of the model.

    Returns:
        A pair of the target and its value per assignment, in their order.
    """
    values: list[list[Any]] = []
    for a in event.assignments:
        if a.value is not None:
            values.append([a.target, a.value])
            continue
        formula = compile_formula(str(a.formula))
        values.append(
            [
                a.target,
                formula.evaluate(
                    [event.time if s == TIME else state[s] for s in formula.symbols]
                ),
            ]
        )
    return values


def probe_before_events(plan: Plan) -> bool:
    """Whether the probe of a change asks for the state before the events of its time.

    The formulas of a change read the state of the model **before** the
    events of its time have fired: a change is applied before the events of
    its time fire.

    A request answers the end of its interval with the state after the events
    of that time, so the probe of a model with events asks for the other one,
    the field `before_events` of `simulation/1`: the engine integrates to the
    time of the change and does not fire the events there, so the last row of
    the output is the state the change is applied to. A model without events
    has no such state to tell apart and its request carries the field as
    false.

    The field replaced a probe which ended one unit in the last place before
    the time of the change: the engine fires an event of a time for an end
    within about 1e-9 of it, far wider than the unit in the last place CVODE
    resolves, so such a probe could not tell the two states apart and a
    formula which reads a target an event of the model moves was refused.

    Args:
        plan: the plan, whose model gives the events.

    Returns:
        Whether the probe asks for the state before the events of the time.
    """
    return bool(plan.symbols.events)


def _segment_request(
    plan: Plan,
    request: Mapping[str, Any],
    changes: Sequence[dict[str, Any]],
    resume: tuple[float, list[list[Any]]] | None,
    time: float,
    selections: Sequence[str],
) -> dict[str, Any]:
    """Get the request which reads the state of the model at the time of a change.

    The engine hands out no state of a model, only the outputs of a request,
    so the executor asks it for the values a formula reads over the segment
    which ends at the change, with a request of its own. The state at the
    change is the last row of its output, see `_state_of`, and its selections
    are the executor's own and no column of the result of the caller.

    A segment carries no steady state after the end: it ends at the time of
    its change, which is where the state it reads is, and the steady state of
    the plan is the work of the request of the plan alone.

    A segment of a chain resumes from the state of the segment before it
    (`_Fold`): its request starts at the time of that change, sets the state
    there with a change of its own (`_resume_values`), carries the changes
    between the two times and neither the pre-initialization nor the
    presimulation of the plan, which that state already holds. The fold then
    integrates the simulation once over all its changes instead of once from
    the start per change; the first segment, and every segment of a fold
    which is no chain, starts at the start of the plan with its
    pre-initialization and its presimulation.

    The outputs are the selections, `S` the amount of a species, `[S]` its concentration
    and the id of a parameter or a compartment. A symbol which is no output of the
    engine is refused before the request is built, see `_check_change`.

    Args:
        plan: the plan, which gives the output of the segment.
        request: the request which is built, whose fields the one of the
            segment takes, its `start`, `end`, `output`, `preinit`,
            `steady_state`, `changes` and `selections` excluded.
        changes: the changes before the time, folded into numbers.
        resume: the time of the segment before this one and the state after
            its change, `None` for the first segment and for a fold which is
            no chain.
        time: the time of the change.
        selections: the values to read, the symbols the formulas of the change
            read and the state a later segment resumes from.

    Returns:
        The request of the segment.
    """
    start = plan.start if resume is None else resume[0]
    segment = {
        **request,
        "start": start,
        "end": time,
        "output": _segment_output(plan, start, time),
        "selections": output_columns(selections),
        "before_events": probe_before_events(plan),
        # a segment reads the state at the time of its change and ends there,
        # so the steady state after the end of the plan is none of its work
        "steady_state_after": None,
    }
    if resume is None:
        segment["changes"] = list(changes)
    else:
        _resume_from(segment, request, start, resume[1], changes)
    return segment


def fresh_root_guard(start: float, end: float) -> dict[str, Any]:
    """Get the state of the guard against roots which chatter at the start of a simulation.

    The guard of the engine counts the roots of a discontinuity close to the
    last one it applied and the stops close to each other, and keeps both
    across a change of a request (`root_guard` of `simulation/1`,
    `RootGuardState::fresh` of sbmlsim-core): the first request of a chain
    starts with this state of the whole simulation, every later one with the
    state the request before it reported (`SimulationOutput.root_guard`), so
    the guard continues across the requests as across the changes of the
    request from the start.

    Args:
        start: the start of the simulation.
        end: the end of the simulation, whose time scale the resolution of the
            guard is.

    Returns:
        The fields of the state.
    """
    return {
        "scale": [start, end],
        "last": start,
        "restarted_at": float("nan"),
        "root_at": float("nan"),
        "root_far": False,
        "stop_at": start,
        "close_stops": 0,
    }


def _resume_from(
    resumed: dict[str, Any],
    request: Mapping[str, Any],
    at: float,
    state: list[list[Any]],
    changes: Sequence[dict[str, Any]],
) -> None:
    """Make a request resume from the state after the change at a time.

    The change at the start of the request sets the state, so the
    presimulation is not run again; the pre-initialization is kept, with the
    one of the presimulation, which every executor applies as one
    (`preinit_targets`), so that the initialization of the request gives every
    value which is no state what it has in the plan.

    Args:
        resumed: the request which resumes, whose `preinit`, `steady_state` and
            `changes` are set.
        request: the request of the plan without its changes.
        at: the time of the change, the start of `resumed`.
        state: the `(id, value)` pairs of the state after the change, see
            `_resume_values`.
        changes: the changes of the plan, folded, of which the ones after the
            time follow.
    """
    steady = request["steady_state"]
    resumed["preinit"] = [
        *request["preinit"],
        *([] if steady is None else steady["preinit"]),
    ]
    resumed["steady_state"] = None
    resumed["changes"] = [
        {"time": at, "values": state},
        *(c for c in changes if c["time"] > at),
    ]


def _chains(plan: Plan, reads: Sequence[Sequence[str]]) -> bool:
    """Whether the fold of a plan can be a chain, see `_Fold`.

    Args:
        plan: the plan.
        reads: the symbols of the model every change reads, by the position of
            its event.

    Returns:
        Whether the plan has a formula which reads the model and its rows are
        the ones of the request from the start: for an output of times every
        such formula is at most at the last output time (the request from the
        start ends there) and has no output time within the resolution before
        it (which a segment leaves out).
    """
    folded = [e.time for e, r in zip(plan.events, reads, strict=True) if r]
    if not folded:
        return False
    if plan.output is OutputMode.INTEGRATOR:
        return True
    tolerance = time_tolerance(plan.start, plan.end)
    last = max(plan.times, default=-np.inf)
    return all(
        time <= last and not any(time - tolerance <= t < time for t in plan.times)
        for time in folded
    )


def _state_of(
    output: Any, columns: Sequence[str], time: float, start: float
) -> dict[str, float]:
    """Get the state of the model at the time of a change from the output of a segment.

    The last row of the output of the segment, the one the engine integrates
    up to before it applies a change there, the first row for a change at the
    start of the segment, whose interval is empty.

    Args:
        output: the output of the segment, see `_segment_request`.
        columns: the selections of the segment, the columns of its output.
        time: the time of the change, the end of the segment.
        start: the start of the segment.

    Returns:
        The value of every selection at the time of the change.
    """
    row = output.values[-1 if time > start else 0]
    # the values as floats of python, the row at once: a state has hundreds
    return dict(zip(columns, map(float, row.tolist()), strict=True))


def _segment_output(plan: Plan, start: float, time: float) -> Any:
    """Get the output of the segment of a change, from a start to its time.

    The output of the plan over the interval of the segment: the steps of the
    integrator, or the output times of the plan inside it and its end, so that
    the integrator of the segment is given the output times of the plan and
    stops at the change. An output time within the resolution of the time of
    the change (`time_tolerance`) is the time of the change itself and is left
    out, so no two output times are a few units in the last place apart.

    Args:
        plan: the plan.
        start: the start of the segment, the start of the plan or the time of
            the change it resumes from.
        time: the time of the change, the end of the segment.

    Returns:
        The `output` of the request of the segment.
    """
    if plan.output is OutputMode.INTEGRATOR:
        return INTEGRATOR_STEPS
    tolerance = time_tolerance(plan.start, plan.end)
    times = [t for t in plan.times if start <= t < time - tolerance]
    return {TIMES: [*times, time]}


def _check_change(event: PlanEvent, model: SBMLModel) -> None:
    """Refuse a change whose formula the executor cannot fold.

    A formula is folded with the state at the time of the change, which the
    executor reads as the outputs of the engine (`_state_at`), so a symbol
    which is no output of the compiled model, neither a parameter nor a
    compartment nor an amount or a concentration of a species, has no value
    the executor could read. The compiler of the plans refuses such a formula
    already, so only a plan built by hand carries one.

    A model with events of its own is no refusal: the probe of such a model
    carries `before_events`, so the engine does not fire the events of the
    time of the change and the last row of its output is the state before
    them, the state the change is applied to (`probe_before_events`).

    Args:
        event: the assignments at one time.
        model: the model, whose outputs the symbols are checked against.

    Raises:
        UnsupportedModelError: for a formula which reads a symbol the engine
            has no output of.
    """
    for a in event.assignments:
        if a.value is not None:
            continue
        formula = compile_formula(str(a.formula))
        symbols = [s for s in formula.symbols if s != TIME]
        unknown = sorted(s for s in symbols if not model.has_selection(s))
        if unknown:
            raise _no_fold(
                a,
                model,
                f"at the time {event.time}",
                f"it reads {unknown}, which the engine has no output of, so the "
                f"executor cannot read the state of the model at the time of the "
                f"change",
            )


def _preinit_value(
    assignment: Assignment, plain: Mapping[str, Assignment], model: SBMLModel
) -> float:
    """Get the value of a formula before the initialization, or refuse it.

    The formulas of the pre-initialization of a plan and of its steady state
    read the model with the values of that pre-initialization, every formula
    evaluated before the result of any of them is set. The model of the
    engine is stateless, so the executor cannot set the values
    and read what a formula reads: it folds the two cases whose symbols are
    known without the model and refuses the others.

    - the pre-initialization sets no number, only formulas: no value was set
      before the formulas are evaluated, so every symbol is the value of the
      model as loaded (`SBMLModel.loaded_value`, the assignment rules of the
      model included).
    - every symbol of the formula is a target which the same
      pre-initialization sets to a number: the symbol is that number.

    - the symbol is a constant parameter of the model, the variable of no
      initial assignment and of no rule (`_constant_parameter`): nothing the
      pre-initialization sets can move it, so the value of the model as
      loaded is its value there whatever else is set. The
      parameters of a PEtab problem are such parameters, which is what a
      condition like `[A] = initial_A1 + initial_A2` reads.

    Everything else is refused: a symbol which the pre-initialization does not
    set and which is no constant parameter follows the values it sets
    wherever an assignment rule or an initial assignment of the model relates
    them, e.g. the rule `kk := 3*f` of a pre-initialization which sets `f`, so
    the value of the model as loaded would be the wrong one.

    A formula of any target is folded, a parameter, a compartment and the
    amount or the concentration of a species alike: the fold computes the
    number the formula has, and the engine then applies that number to the
    target with the bookkeeping of the volumes and the amounts of its
    initialization, exactly as it applies a number the pre-initialization
    states for the same target (#607). Only a number of a parameter is read as
    the value of a symbol, though: a pre-initialization which sets the
    concentration `[S]` does not give the amount `S` that number, the
    bookkeeping of the initialization does, so a formula which reads a symbol
    the pre-initialization sets as anything but a parameter is refused.

    The symbol `time` is the value of an entity of that name in the model as
    loaded (a model with a parameter `time`, case 01820 of the SBML Test
    Suite), and otherwise the clock, 0 before the
    initialization in both cases, since the pre-initialization does not set
    it. A compiled plan carries the clock in no such
    formula: a formula before the initialization reads parameters only
    (PEtab v2).

    Args:
        assignment: the assignment of the formula, whose `formula` is set.
        plain: the pre-initialization assignments of a number, see
            `_plain_values`.
        model: the model, which gives the values of the symbols as loaded.

    Returns:
        The value of the formula.

    Raises:
        UnsupportedModelError: for a formula of another target, with another
            symbol or of a mixed pre-initialization, see above.
    """
    where = "before the initialization"
    formula = compile_formula(str(assignment.formula))
    values: list[float] = []
    for symbol in formula.symbols:
        assigned = plain.get(symbol)
        if assigned is not None:
            if assigned.kind is not TargetKind.PARAMETER:
                raise _no_fold(
                    assignment,
                    model,
                    where,
                    f"it reads '{symbol}', which the pre-initialization sets as a "
                    f"{assigned.kind}",
                )
            values.append(float(assigned.value))  # ty: ignore[invalid-argument-type]
            continue
        try:
            loaded = model.loaded_value(symbol)
        except KeyError:
            if symbol != TIME:
                raise _no_fold(
                    assignment,
                    model,
                    where,
                    f"it reads '{symbol}', which the model has no value of before "
                    f"the initialization",
                ) from None
            # the clock of the simulation, 0 before
            # the initialization whatever the pre-initialization sets, so it
            # is folded in both cases
            values.append(0.0)
            continue
        if plain and not _constant_parameter(model, symbol):
            raise _no_fold(
                assignment,
                model,
                where,
                f"it reads '{symbol}', which the pre-initialization does not set "
                f"to a number and which is no constant parameter of the model, so "
                f"the values it sets could move it and they are not on the model "
                f"when the formula is evaluated",
            )
        values.append(loaded)
    return formula.evaluate(values)


def _constant_parameter(model: SBMLModel, symbol: str) -> bool:
    """Whether a symbol is a constant parameter of the model.

    Such a parameter is the variable of no initial assignment and of no rule,
    so its value is the one its SBML states and nothing a pre-initialization
    sets can move it: the value of the model as loaded is its value when a
    formula of the pre-initialization is evaluated, whatever
    else that pre-initialization sets (`_preinit_value`). The parameters of a
    PEtab problem are such parameters, which is why a condition like
    `[A] = initial_A1 + initial_A2` is folded.

    Args:
        model: the model.
        symbol: the symbol of the formula.

    Returns:
        Whether the symbol is a constant parameter.
    """
    symbols = model.symbols
    return (
        symbol in symbols.parameters
        and symbol not in symbols.initial_assignments
        and symbol not in symbols.assignment_rules
        and symbol not in symbols.rate_rules
    )


def _no_fold(
    assignment: Assignment, model: SBMLModel, where: str, reason: str
) -> UnsupportedModelError:
    """Get the error of a formula the executor cannot fold into a number.

    Args:
        assignment: the assignment of the formula.
        model: the model.
        where: where the formula is, `before the initialization` or at a time.
        reason: why the executor cannot fold it.

    Returns:
        The error to raise.
    """
    return UnsupportedModelError(
        f"The engine 'core' does not simulate the formula "
        f"'{assignment.formula}' of '{assignment.target}' {where} of the model "
        f"'{model.label}': {reason}. A value of a request of the engine is a "
        f"number, see `sbmlsim.simulator.executor_core`."
    )
