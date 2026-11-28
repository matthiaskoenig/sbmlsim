"""A simulation compiled against a model: the plan the executor runs.

sbmlsim-core compiles a simulation against a model, everything which does
not depend on the values a scan or a fit sets: every time in the time unit of
the model and every quantity in the unit of its target, the kind of every
target, the changes merged into one event per time, every formula checked and
the output times, see `sbmlsim.simulator.plans`; `Plan.from_dict` reads its
plans `plan/1`. A `Plan` holds numbers, strings and the symbols of the model,
no quantity and no libsbml object, so it is pickled for the workers of a fit
and an evaluation never touches pint; the values of a point, of a fit or of
a subject replace the values of its targets as numbers in the units of the
model (`with_values`, `scaled`), which needs no compiler.

A formula stays a string in the plan; the executor compiles it once per
process, see `sbmlsim.simulator.formula`.
"""

from __future__ import annotations

import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from tokenize import TokenError
from typing import Any

import numpy as np
from pint import UnitRegistry
from pint.errors import PintError

from sbmlsim.model.symbols import ModelSymbols, TargetKind
from sbmlsim.simulation.definition import SteadyState
from sbmlsim.units import UnitsInformation

#: the unit of every entity of a model as `(id, base unit, scale)`, sorted by
#: id, see `model_units`: the base unit and the scale of the unit to it, the
#: unit itself without a scale for a unit pint does not normalize, and `None`
#: twice for an entity without a unit
UnitsContract = tuple[tuple[str, str | None, float | None], ...]

#: registry -> unit -> its base unit and scale, see `_base_unit`; the units of
#: a registry are released with the registry
_BASE_UNITS: weakref.WeakKeyDictionary[
    UnitRegistry, dict[str, tuple[str, float | None]]
] = weakref.WeakKeyDictionary()


def _base_unit(registry: UnitRegistry, unit: str) -> tuple[str, float | None]:
    """Get the base unit of a unit and its scale to it, once per registry.

    The unit is parsed as an expression, so a factor of the unit, e.g. the year
    in seconds of `item/(31557600.0*s)`, is part of its scale. A unit which
    pint does not normalize is its own base unit, without a scale.

    Args:
        registry: the registry of the unit.
        unit: the unit.

    Returns:
        The base unit and the scale of the unit to it.
    """
    units = _BASE_UNITS.setdefault(registry, {})
    if unit not in units:
        try:
            quantity = registry.Quantity(registry.parse_expression(unit))
            base = quantity.to_base_units()
            units[unit] = (str(base.units), float(base.magnitude))
        except PintError, TokenError, ArithmeticError, ValueError:
            units[unit] = (unit, None)
    return units[unit]


@dataclass(frozen=True)
class _Contract:
    """The units contract of a units information and what it was computed from."""

    registry: UnitRegistry
    udict: dict[str, str]
    contract: UnitsContract


#: id of a units information -> its contract, removed with the units
#: information, see `model_units`
_CONTRACTS: dict[int, _Contract] = {}


def model_units(uinfo: UnitsInformation) -> UnitsContract:
    """Get the base unit and the scale of the unit of every entity of a model.

    The contract keeps no registry, so a plan which carries it pickles. It is
    computed once per units information and again when its units or its
    registry changed, since every compile and every check of a plan asks for
    it (0.1 ms for the 270 entities of a model of the size of midazolam,
    against 0.002 ms for the comparison with the units it was computed from).

    Args:
        uinfo: the units of the model.

    Returns:
        The units of the model, see `UnitsContract`.
    """
    uid = id(uinfo)
    cached = _CONTRACTS.get(uid)
    if (
        cached is not None
        and cached.registry is uinfo.ureg
        and cached.udict == uinfo.udict
    ):
        return cached.contract
    contract = tuple(
        (str(key), None, None)
        if unit is None
        else (str(key), *_base_unit(uinfo.ureg, unit))
        for key, unit in sorted(uinfo.items())
    )
    if cached is None:
        weakref.finalize(uinfo, _CONTRACTS.pop, uid, None).atexit = False
    _CONTRACTS[uid] = _Contract(uinfo.ureg, dict(uinfo.udict), contract)
    return contract


#: the tolerances of the steady state of an output at the time `inf`
STEADY_STATE = SteadyState()

TIME_RTOL = 1e-9
"""Output times closer than `TIME_RTOL` times the time scale are one output time."""


def time_tolerance(start: float, end: float) -> float:
    """Get the resolution of the time of a simulation.

    Two times which differ by less are one time: output times are merged
    (`merge_times`) and a time is at the time of a change
    (`Plan.at_change`).

    Args:
        start: The start of the simulation in the time of the plan.
        end: The end of the simulation in the time of the plan.

    Returns:
        `TIME_RTOL * max(abs(start), abs(end), end - start)`.
    """
    return TIME_RTOL * max(abs(start), abs(end), end - start)


def merge_times(
    times: Sequence[float] | np.ndarray, start: float, end: float
) -> tuple[np.ndarray, np.ndarray]:
    """Merge output times which differ by less than the resolution of the time.

    Two times which differ by floating point noise (digitized data, a conversion
    of the time unit) are one output time. The tolerance is `time_tolerance`
    in the time of the plan, and a cluster of times whose consecutive distances
    are within it becomes its smallest time inside `[start, end]`, else its
    smallest time. A time at `inf` stays a time of its own.

    Args:
        times: The output times in the time of the plan.
        start: The start of the simulation in the time of the plan.
        end: The end of the simulation in the time of the plan.

    Returns:
        The merged, sorted output times and, for every given time, the index of
        its merged time.
    """
    values = np.asarray(times, dtype=float)
    if values.size == 0:
        return values, np.zeros(0, dtype=int)
    tolerance = time_tolerance(start, end)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    # inf - inf is nan, which is not within the tolerance: only the first of
    # several times at inf starts a cluster, the others have no distance
    with np.errstate(invalid="ignore"):
        gaps = np.diff(ordered)
    gaps[np.isnan(gaps)] = 0.0
    new = np.concatenate([[True], gaps > tolerance])
    cluster = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    # the smallest time of a cluster which lies in the simulation, else its
    # smallest time: noise at the start or the end must not leave the interval
    position = np.arange(ordered.size)
    inside = (ordered >= start) & (ordered <= end)
    first = np.minimum.reduceat(np.where(inside, position, ordered.size), starts)
    merged = ordered[np.where(first < ordered.size, first, starts)]
    index = np.empty(values.size, dtype=int)
    index[order] = cluster
    return merged, index


@dataclass(frozen=True)
class Assignment:
    """The value of one target, a number in the unit of the model or a formula.

    Attributes:
        target: the target, `S`, `[S]` or the id of a parameter or compartment.
        kind: the kind of the target.
        value: the value, `None` for a formula.
        formula: the formula, `None` for a value.
    """

    target: str
    kind: TargetKind
    value: float | None = None
    formula: str | None = None


class PlaceKind(StrEnum):
    """What a place of a plan is, the question its readers ask of it.

    A fit of the engine treats the places of a plan differently, and this is
    what it reads instead of the path: the parameters of a condition override
    the pre-initialization of the plan and nothing else, and a request
    carries the formulas of a change as forms, which the engine evaluates
    from its own state. `OTHER` is the answer for every other place, which is
    the conservative one, so a place a later change gives `Plan` keeps the
    gaps of a fit until it is given a rule of its own (#629).
    """

    #: the pre-initialization of the plan itself
    PREINIT = "preinit"
    #: the assignments of one change
    CHANGE = "change"
    #: any other place, e.g. the pre-initialization of a steady state
    OTHER = "other"


@dataclass(frozen=True)
class Place:
    """One place of a plan which carries assignments, see `Plan.places`.

    Attributes:
        path: the attribute path of the field which holds them, e.g.
            `preinit`, `steady_state.preinit` or `events[0].assignments`.
        where: the place in the words of a message to a user, e.g. `before
            the initialization`.
        assignments: the assignments of the place, in their order.
        kind: what the place is, `OTHER` for a place without a rule of its
            own.
    """

    path: str
    where: str
    assignments: tuple[Assignment, ...]
    kind: PlaceKind = PlaceKind.OTHER


@dataclass(frozen=True)
class PlanEvent:
    """The assignments at one time.

    Attributes:
        time: the time in the time unit of the model.
        assignments: the assignments, evaluated together and then applied.
    """

    time: float
    assignments: tuple[Assignment, ...]


class OutputMode(StrEnum):
    """The output of a simulation."""

    #: the steps of the integrator
    INTEGRATOR = "integrator"
    #: exact output times
    TIMES = "times"


@dataclass(frozen=True)
class SteadyStatePlan:
    """A pre-equilibration of a plan, see `sbmlsim.simulation.SteadyState`.

    Attributes:
        preinit: the pre-initialization assignments of the steady state.
        absolute_tolerance: absolute tolerance of the rates of change.
        relative_tolerance: relative tolerance of the rates of change.
        max_time: the longest pre-equilibration, in the time unit of the
            model.
    """

    preinit: tuple[Assignment, ...]
    absolute_tolerance: float
    relative_tolerance: float
    max_time: float


@dataclass(frozen=True)
class Plan:
    """A simulation compiled against a model, see the module.

    Attributes:
        start: start of the simulation, in the time unit of the model.
        end: end of the simulation.
        preinit: the assignments before the initialization, values only.
        events: the assignments at times in `[start, end]`, sorted by time.
        steady_state: the pre-equilibration, `None` without one.
        output: the output of the simulation.
        times: the output times of `OutputMode.TIMES`, empty otherwise.
        steady_state_output: the steady state after the end of the simulation,
            the output at the time `inf`, `None` without one.
        time_shift: added to the time of the result.
        symbols: the symbols of the model, which resolve a target `with_values`
            adds.
    """

    start: float
    end: float
    preinit: tuple[Assignment, ...]
    events: tuple[PlanEvent, ...]
    steady_state: SteadyStatePlan | None
    output: OutputMode
    times: tuple[float, ...]
    time_shift: float
    symbols: ModelSymbols = field(repr=False, compare=False)
    steady_state_output: SteadyStatePlan | None = None
    units: UnitsContract | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Reject a steady state after the end which carries a pre-initialization.

        The steady state after the end continues from the state the timecourse
        ended in, so no executor applies a pre-initialization of it: it is the
        criterion and the horizon alone, for roadrunner, COPASI, AMICI and the
        field `steady_state_after` of a request of the engine alike. Nothing
        builds one with assignments, and one which carried them would be
        dropped without a word by every engine, so it is refused here instead
        of being a place the walkers of a plan have to know about (#629).

        Raises:
            ValueError: if `steady_state_output` carries assignments.
        """
        if self.steady_state_output is not None and self.steady_state_output.preinit:
            raise ValueError(
                "The steady state after the end of a simulation carries the "
                f"pre-initialization {list(self.steady_state_output.preinit)}, "
                "which no executor applies: it continues from the state the "
                "timecourse ended in."
            )

    @classmethod
    def from_dict(
        cls,
        d: Mapping[str, Any],
        symbols: ModelSymbols,
        units: UnitsContract | None = None,
    ) -> Plan:
        """Get the plan of a plan of the contract `plan/1` of sbmlsim-core.

        The plan of one simulation on one model, as `sbmlsim_core.scan.compile_plans`
        gives it (the field `plan` of every one of its entries), see
        `sbmlsim.simulator.plans`: its numbers are the numbers of JSON, `None`
        for `NaN` and `"inf"` and `"-inf"` for the infinities, which are read
        back as the doubles they are.

        Args:
            d: the plan.
            symbols: the symbols of the model, which resolve a target
                `with_values` adds and which `check_model` compares.
            units: the units of the model, see `model_units`, which
                `check_model` compares.

        Returns:
            The plan.

        Raises:
            ValueError: for a plan which is none of `plan/1`.
        """

        def assignments(items: Sequence[Mapping[str, Any]]) -> tuple[Assignment, ...]:
            return tuple(_assignment(item) for item in items)

        def steady(item: Mapping[str, Any] | None) -> SteadyStatePlan | None:
            if item is None:
                return None
            return SteadyStatePlan(
                preinit=assignments(item["preinit"]),
                absolute_tolerance=number(item["absolute_tolerance"]),
                relative_tolerance=number(item["relative_tolerance"]),
                max_time=number(item["max_time"]),
            )

        return cls(
            start=number(d["start"]),
            end=number(d["end"]),
            preinit=assignments(d["preinit"]),
            events=tuple(
                PlanEvent(number(e["time"]), assignments(e["assignments"]))
                for e in d["events"]
            ),
            steady_state=steady(d["steady_state"]),
            output=OutputMode(d["output"]),
            times=tuple(number(t) for t in d["times"]),
            time_shift=number(d["time_shift"]),
            symbols=symbols,
            steady_state_output=steady(d["steady_state_output"]),
            units=units,
        )

    @property
    def places(self) -> tuple[Place, ...]:
        """Get every place of the plan which carries assignments, in their order.

        This is the one enumeration of the places of a plan which carry a
        value. `assigned` reads it, and so do the two walkers of
        `sbmlsim.fit.fit_core` which decide whether a fit runs in the engine
        (`_held_values` and `_plan_formulas`): a place added to `Plan`
        reaches all of them at once instead of reaching one and leaving the
        others quiet, which is an objective that is wrong without saying so
        (#629). `tests/simulator/test_plan.py` derives the places from the
        annotations of `Plan` and of the types it holds, so a new field which
        carries assignments and is not enumerated here fails the suite. What
        those walkers read of a place is its `PlaceKind`, which a new place
        does not name and which is `OTHER` for it.

        `steady_state_output` is no place: it carries no assignments, see
        `__post_init__`.

        Returns:
            The places, the pre-initialization of the plan first, then the
            one of its steady state and then the assignments of every event
            in the order of their times.
        """
        places = [
            Place(
                "preinit",
                "before the initialization",
                self.preinit,
                PlaceKind.PREINIT,
            )
        ]
        if self.steady_state is not None:
            places.append(
                Place(
                    "steady_state.preinit",
                    "before the initialization of its steady state",
                    self.steady_state.preinit,
                )
            )
        places += [
            Place(
                f"events[{k}].assignments",
                f"at the time {event.time}",
                event.assignments,
                PlaceKind.CHANGE,
            )
            for k, event in enumerate(self.events)
        ]
        return tuple(places)

    def check_model(self, symbols: ModelSymbols, uinfo: UnitsInformation) -> None:
        """Reject execution against different symbols or numerical units.

        A manually constructed plan without a unit contract still checks its
        symbols. Plans returned by compilation always check both.

        Args:
            symbols: the symbols of the model which runs the plan.
            uinfo: the units of the model which runs the plan.

        Raises:
            ValueError: if the plan was compiled for other symbols or units.
        """
        if self.symbols != symbols:
            raise ValueError(
                "The plan was compiled for different model symbols; "
                "compile the simulation against the model being executed."
            )
        if self.units is not None and self.units != model_units(uinfo):
            raise ValueError(
                "The plan was compiled for different model units; "
                "compile the simulation against the model being executed."
            )

    @property
    def assigned(self) -> frozenset[str]:
        """Get the targets the plan assigns, before the initialization, in the steady state or at a time."""
        return frozenset(a.target for place in self.places for a in place.assignments)

    @property
    def change_times(self) -> tuple[float, ...]:
        """Get the times of the changes after the start, sorted.

        A change at the start is the initial condition of the simulation and
        no change of its output; a change at the end is one.
        """
        return tuple(event.time for event in self.events if event.time > self.start)

    @property
    def output_change_times(self) -> np.ndarray:
        """Get the times of the changes after the start in the time of the output.

        The `change_times` shifted by `time_shift`, the times of the states
        before and after a change in the result of the executor.
        """
        return np.asarray(self.change_times, dtype=float) + self.time_shift

    def at_change(self, times: Sequence[float] | np.ndarray) -> np.ndarray:
        """Get the change after the start which every time is at.

        A time is at the time of a change if they differ by at most the
        resolution of the time (`time_tolerance`), so a time which differs
        from it by floating point noise, on either side, is at the change.

        Args:
            times: times in the time of the plan, i.e. without `time_shift`.

        Returns:
            For every time the index of its change in `change_times`, `-1`
            for a time which is at no change.
        """
        values = np.asarray(times, dtype=float)
        changes = np.asarray(self.change_times, dtype=float)
        index = np.full(values.shape, -1, dtype=int)
        if changes.size == 0 or values.size == 0:
            return index
        tolerance = time_tolerance(self.start, self.end)
        # the first change which is not before the time by more than the
        # tolerance, which the time is at if it is not after it by more
        first = np.searchsorted(changes, values - tolerance, side="left")
        inside = first < changes.size
        near = np.zeros(values.shape, dtype=bool)
        near[inside] = changes[first[inside]] <= values[inside] + tolerance
        index[near] = first[near]
        return index

    def with_values(self, values: Mapping[str, float], at: float | None = None) -> Plan:
        """Get the plan with other values of targets.

        A value replaces the assignment of its target wherever the plan has
        one, i.e. before the initialization, in the steady state and at every
        time, and is added to the assignments before the initialization of a
        target which the plan does not set. This is the rule of
        `Simulation.with_values` on numbers in the units of the model, which
        is what a fit and a scan set.

        With `at` the values are a change at that time instead: they join the
        event of that time, where they replace the assignment of a target the
        event already has, or are a new event. This is a dimension of a scan
        with `at`.

        Args:
            values: target -> value in the unit of the target in the model.
            at: the time of the change in the time unit of the model, `None`
                for the rule above.

        Returns:
            The new plan, this one is not changed.

        Raises:
            ValueError: if a target is not a target of the model, or `at` is
                outside of the simulation.
        """
        if not values:
            return self
        if at is not None:
            return self._with_change(values, at)

        def replaced(assignments: tuple[Assignment, ...]) -> tuple[Assignment, ...]:
            return tuple(
                Assignment(a.target, a.kind, value=float(values[a.target]))
                if a.target in values
                else a
                for a in assignments
            )

        events = tuple(
            PlanEvent(event.time, replaced(event.assignments)) for event in self.events
        )
        steady_state = self.steady_state
        if steady_state is not None:
            steady_state = replace(steady_state, preinit=replaced(steady_state.preinit))
        set_targets = self.assigned
        preinit = list(replaced(self.preinit))
        for target, value in values.items():
            if target in set_targets:
                continue
            preinit.append(
                Assignment(target, self.symbols.kind(target), value=float(value))
            )
        return replace(
            self, preinit=tuple(preinit), events=events, steady_state=steady_state
        )

    def scaled(
        self, factors: Mapping[str, float], defaults: Mapping[str, float]
    ) -> Plan:
        """Get the plan with the values of targets multiplied by factors.

        Every value the plan assigns to a target, before the initialization,
        in the steady state and at every time, is multiplied by the factor of
        the target, so a subject of a variability keeps the inputs of its
        simulation relative to each other; a target which the plan does not
        set gets its default times the factor before the initialization.

        Args:
            factors: target -> its factor.
            defaults: target -> its value in the unit of the model, the value
                of the model, for every target of `factors` which the plan
                does not set.

        Returns:
            The new plan, this one is not changed.

        Raises:
            ValueError: if the plan sets a target of `factors` by a formula,
                which has no value to scale, a target the plan does not set
                has no default, or a target is not a target of the model.
        """
        if not factors:
            return self

        def scaled(assignments: tuple[Assignment, ...]) -> tuple[Assignment, ...]:
            result: list[Assignment] = []
            for a in assignments:
                if a.target not in factors:
                    result.append(a)
                    continue
                if a.value is None:
                    raise ValueError(
                        f"The plan sets '{a.target}' by the formula '{a.formula}', "
                        f"which has no value to scale by its factor."
                    )
                result.append(replace(a, value=a.value * float(factors[a.target])))
            return tuple(result)

        events = tuple(
            PlanEvent(event.time, scaled(event.assignments)) for event in self.events
        )
        steady_state = self.steady_state
        if steady_state is not None:
            steady_state = replace(steady_state, preinit=scaled(steady_state.preinit))
        set_targets = self.assigned
        preinit = list(scaled(self.preinit))
        for target, factor in factors.items():
            if target in set_targets:
                continue
            if target not in defaults:
                raise ValueError(
                    f"The plan does not set '{target}' and has no default of it "
                    f"to scale by its factor."
                )
            preinit.append(
                Assignment(
                    target,
                    self.symbols.kind(target),
                    value=float(defaults[target]) * float(factor),
                )
            )
        return replace(
            self, preinit=tuple(preinit), events=events, steady_state=steady_state
        )

    def until(self, time: float) -> Plan:
        """Get the plan which ends at a time, without the changes after it.

        The output of a plan of output times at a time does not depend on what
        happens after it, so a plan whose last output time is before its end
        is simulated to its last output time: roadrunner integrates every
        output time exactly, and the rows are the ones of the plan, bitwise.
        The changes after the time are dropped, so the values of a fit, of
        the point of a scan and of a subject are applied before, see
        `OptimizationProblem.evaluated_plan`. A model with events is not
        ended earlier, since the executor stops its segments just before
        their end and treats an event at the end of the simulation apart, see
        `sbmlsim.simulator.executor`.

        Args:
            time: the new end, at least the last output time of the plan.

        Returns:
            The new plan, this one if it ends at the time already.

        Raises:
            ValueError: if the plan has no output times, an output after the
                time, a steady state after its end, the model has events or
                the time is outside of the simulation.
        """
        if time == self.end:
            return self
        if (
            self.output is not OutputMode.TIMES
            or self.steady_state_output is not None
            or self.symbols.events
        ):
            raise ValueError(
                "Only a plan of output times without a steady state after its end "
                "of a model without events ends before its end."
            )
        if not self.start <= time <= self.end or any(t > time for t in self.times):
            raise ValueError(
                f"The plan of the simulation [{self.start}, {self.end}] with the "
                f"last output time {max(self.times, default=self.start)} cannot end "
                f"at {time}."
            )
        return replace(
            self,
            end=time,
            events=tuple(event for event in self.events if event.time <= time),
        )

    def _with_change(self, values: Mapping[str, float], at: float) -> Plan:
        """Get the plan with the values as a change at a time, see `with_values`."""
        if not self.start <= at <= self.end:
            raise ValueError(
                f"The change of {sorted(values)} at the time {at} is outside of "
                f"the simulation [{self.start}, {self.end}] in the time unit of "
                f"the model."
            )
        added = tuple(
            Assignment(target, self.symbols.kind(target), value=float(value))
            for target, value in values.items()
        )
        events: list[PlanEvent] = []
        merged = False
        for event in self.events:
            if event.time == at:
                kept = tuple(a for a in event.assignments if a.target not in values)
                events.append(PlanEvent(at, kept + added))
                merged = True
            else:
                events.append(event)
        if not merged:
            events.append(PlanEvent(at, added))
            events.sort(key=lambda event: event.time)
        return replace(self, events=tuple(events))

    def output_times(self, changes: Iterable[float] = ()) -> tuple[float, ...] | None:
        """Get the times of the result of the plan.

        An output time at a change after the start appears twice, the state
        before the change and the state after it.

        Args:
            changes: the times of further changes, e.g. of a dimension of a
                scan with `at`, in the time of the plan.

        Returns:
            The output times shifted by `time_shift`, with `inf` last for the
            steady state after the end; `None` for the steps of the
            integrator, which differ between the values of a scan.
        """
        if self.output is not OutputMode.TIMES:
            return None
        at = {*self.change_times, *(t for t in changes if t > self.start)}
        times = tuple(
            t + self.time_shift
            for time in self.times
            for t in ((time, time) if time in at else (time,))
        )
        if self.steady_state_output is not None:
            times = (*times, float(np.inf))
        return times


def number(value: Any) -> float:
    """Get a number of `plan/1`.

    A number, `None` for `NaN` (as `plan/1` writes it), `"NaN"` (as a request
    writes it, which `plan/1` reads as well), `"inf"` or `"-inf"`.

    Raises:
        ValueError: for a text which is no such number.
    """
    if value is None:
        return float("nan")
    if isinstance(value, str):
        if value not in ("inf", "-inf", "NaN"):
            raise ValueError(f"{value!r} is no number of a plan.")
        return float(value)
    return float(value)


def _assignment(item: Mapping[str, Any]) -> Assignment:
    """Get an assignment of `plan/1`, of a `value` or of a `formula`."""
    kind = TargetKind(item["kind"])
    if "formula" in item:
        return Assignment(item["target"], kind, formula=str(item["formula"]))
    return Assignment(item["target"], kind, value=number(item["value"]))


def preinit_targets(plan: Plan) -> Sequence[Assignment]:
    """Get the pre-initialization assignments of a plan and of its steady state."""
    if plan.steady_state is None:
        return plan.preinit
    return plan.preinit + plan.steady_state.preinit
