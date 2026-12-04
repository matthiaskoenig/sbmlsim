"""A simulation is compiled against a model into a plan without units."""

import dataclasses
import json
import pickle
import types
import typing
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import sbmlsim.simulator.plan as plan_module
from sbmlsim import Q
from sbmlsim.model.symbols import ModelSymbols, TargetKind
from sbmlsim.simulation import Change, Simulation, SteadyState
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.plan import (
    TIME_RTOL,
    Assignment,
    OutputMode,
    Plan,
    merge_times,
    time_tolerance,
)
from sbmlsim.simulator.plans import SBMLPlanned, planner, simulation_plan
from sbmlsim.units import UnitsInformation
from tests.simulator.models import sbml, sbml_minutes


def _planned(s: str) -> SBMLPlanned:
    """Get a model of an SBML which plans are compiled against."""
    return SBMLPlanned(s, ModelSymbols.from_sbml(s), UnitsInformation.from_sbml(s))


@pytest.fixture(scope="module")
def probe() -> SBMLPlanned:
    """Get the probe model."""
    return _planned(sbml())


@pytest.fixture(scope="module")
def minutes() -> SBMLPlanned:
    """Get the probe model in minutes."""
    return _planned(sbml_minutes())


def test_events_are_sorted_and_merged(probe) -> None:
    """The changes become events sorted by time, one per time."""
    model = probe
    plan = simulation_plan(
        model,
        Simulation(
            start=-10,
            end=10,
            changes=[
                Change([0, -10], {"k1": 1.0}),
                Change(0, {"[A]": "[A] + 1"}),
            ],
        ),
        model_changes=False,
    )
    assert [e.time for e in plan.events] == [-10.0, 0.0]
    assert {a.target for a in plan.events[1].assignments} == {"k1", "[A]"}
    formula = next(a for a in plan.events[1].assignments if a.target == "[A]")
    assert formula.kind is TargetKind.SPECIES_CONCENTRATION
    assert formula.formula == "[A] + 1"
    assert formula.value is None
    assert plan.output is OutputMode.INTEGRATOR
    assert plan.start == -10.0


def test_two_values_for_one_target_at_one_time_raise(probe) -> None:
    """Two values of one target at one time are ambiguous."""
    model = probe
    with pytest.raises(ValueError, match=r"'k1'.*0"):
        simulation_plan(
            model,
            Simulation(end=1, changes=[Change(0, {"k1": 1.0}), Change(0, {"k1": 2.0})]),
            model_changes=False,
        )


def test_change_outside_of_the_interval_raises(probe) -> None:
    """A change after the end is never applied, which is an error."""
    model = probe
    with pytest.raises(ValueError, match="outside"):
        simulation_plan(
            model,
            Simulation(end=1, changes=[Change(2, {"k1": 1.0})]),
            model_changes=False,
        )


def test_output_time_outside_of_the_interval_raises(probe) -> None:
    """An output time after the end is an error."""
    model = probe
    with pytest.raises(ValueError, match="outside"):
        simulation_plan(model, Simulation(end=1, times=[0, 2]), model_changes=False)


def test_steps_are_output_times(probe) -> None:
    """An equidistant grid is a set of exact output times."""
    model = probe
    plan = simulation_plan(model, Simulation(end=4, steps=4), model_changes=False)
    assert plan.output is OutputMode.TIMES
    assert plan.times == (0.0, 1.0, 2.0, 3.0, 4.0)


def test_unknown_target_and_rule_target_raise(probe) -> None:
    """A target the model does not have, or a rule sets, is an error."""
    model = probe
    with pytest.raises(ValueError, match="'nope'"):
        simulation_plan(
            model, Simulation(end=1, preinit_changes={"nope": 1.0}), model_changes=False
        )
    with pytest.raises(ValueError, match="'kk'"):
        simulation_plan(
            model, Simulation(end=1, preinit_changes={"kk": 1.0}), model_changes=False
        )


def test_formula_of_unknown_symbol_raises(probe) -> None:
    """A formula reads entities of the model and the time."""
    model = probe
    with pytest.raises(ValueError, match="'nope'"):
        simulation_plan(
            model,
            Simulation(end=1, changes=[Change(0.5, {"k1": "nope + 1"})]),
            model_changes=False,
        )
    plan = simulation_plan(
        model,
        Simulation(end=1, changes=[Change(0.5, {"k1": "kk + time + [A]"})]),
        model_changes=False,
    )
    assert plan.events[0].assignments[0].formula == "kk + time + [A]"


def test_time_unit_and_quantities(minutes) -> None:
    """Times are converted into the time unit of the model, values into theirs."""
    model = minutes
    plan = simulation_plan(
        model,
        Simulation(
            time_unit="hr",
            start=-1,
            end=2,
            preinit_changes={"f": Q(1, "g")},
            changes=[Change(Q(30, "min"), {"f": Q(2, "g")}), Change([1], {"k1": 2.0})],
            times=[0, 2],
        ),
        model_changes=False,
    )
    assert plan.start == -60.0
    assert plan.end == 120.0
    assert plan.times == (0.0, 120.0)
    assert [e.time for e in plan.events] == [30.0, 60.0]
    assert plan.preinit[0].value == pytest.approx(1000.0)
    assert plan.events[0].assignments[0].value == pytest.approx(2000.0)


def test_a_unit_of_define_unit_converts_as_it_is_defined(minutes) -> None:
    """A unit of `define_unit` is given to the planner, whose registry has it not.

    The international unit of a substance is a unit of a study, defined in the
    registry of the package; the registry of sbmlsim-core reads it from the
    `units` of the request, the prefixed `milli` form included.
    """
    from sbmlsim.units import define_unit, host_units

    name = define_unit("IU_sbmlsim_test_plan = 0.5 * mg")
    assert host_units(f"m{name}") == {name: "0.5 * mg"}
    assert host_units("mg") == {}
    plan = simulation_plan(
        minutes,
        Simulation(
            end=2,
            preinit_changes={"f": Q(4, f"milli{name}")},
            changes=[Change(1, {"f": Q(2, name)})],
        ),
        model_changes=False,
    )
    # f is in mg: 4 mIU of 0.5 mg and 2 IU of 0.5 mg
    assert plan.preinit[0].value == pytest.approx(2e-3)
    assert plan.events[0].assignments[0].value == pytest.approx(1.0)


def test_planner_receives_encoded_times_and_host_units(
    minutes: SBMLPlanned, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sbmlsim.units import define_unit

    unit = define_unit("U_sbmlsim_plan_time = 30 * second")
    bindings = planner()
    compile_plans = bindings.compile_plans
    seen = []

    def record(text: str, *args: Any, **kwargs: Any) -> Any:
        assert isinstance(text, str)
        seen.append(json.loads(text))
        return compile_plans(text, *args, **kwargs)

    monkeypatch.setattr(bindings, "compile_plans", record)
    for end_time in (1.0, np.inf):
        simulation_plan(minutes, Simulation(end=1, times=[0.0, Q(1, unit), end_time]))

    assert [r["scan"]["simulation"]["times"][-1] for r in seen] == [1.0, "inf"]
    assert all(r["units"][unit] == "30 * second" for r in seen)


def test_planner_normalizes_numpy_units_and_mapping_keys() -> None:
    from sbmlsim.units import define_unit

    unit = define_unit("U_sbmlsim_plan_numpy = 3 * second")
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml_minutes().replace("k1", "True").replace("k2", "None"))
    model.set_selections(["time", "True", "None"])
    # The historic planner input converts NumPy scalars and stringifies keys.
    options: dict[str, Any] = {
        "time_unit": np.array(unit),
        "preinit_changes": {True: 0.13, None: 0.27},
    }
    result = simulator.simulate(model, Simulation(end=2, steps=1, **options))
    np.testing.assert_allclose(result.values, [[0, 0.13, 0.27], [0.1, 0.13, 0.27]])


def test_a_request_carries_the_units_it_names_and_no_other() -> None:
    """`host_units` matches whole identifiers, prefixed ones and dependencies."""
    from sbmlsim.units import define_unit, host_units

    short = define_unit("U_sbmlsim_hu = 2 * mg")
    long = define_unit("U_sbmlsim_hu_x = 3 * U_sbmlsim_hu")
    other = define_unit("V_sbmlsim_hu = 5 * mg")
    # the longer name and the definition it names, not the unrelated one
    assert host_units(f'{{"unit": "{long} / min"}}') == {
        short: "2 * mg",
        long: "3 * U_sbmlsim_hu",
    }
    # a prefix of pint names the unit, a word which only contains it does not
    assert host_units(f"micro{short}") == {short: "2 * mg"}
    assert host_units(f"x{short}") == {}
    assert other not in host_units(f"{long}")


def test_a_request_carries_the_units_of_its_units_and_not_of_its_ids() -> None:
    """A unit is used where a request names it as a unit, not as an id or a text.

    A unit a model defined earlier in the process, e.g. `two`, is no unit of a
    request whose problem, selection or description is named `two`, so the
    request does not depend on the models the process loaded before.
    """
    from sbmlsim.units import define_unit, host_units

    name = define_unit("W_sbmlsim_hu = 7 * mg")
    request = {
        "id": name,
        "description": f"the {name} of a study",
        "selections": [name, f"[{name}]"],
        "observables": [{"id": "o", "formula": f"{name} * 2", "unit": "mg"}],
    }
    assert host_units(json.dumps(request)) == host_units(request) == {}
    # the keys of units: `unit`, `units` and `*_unit(s)`, at any depth below
    for used in (
        {"unit": f"m{name}"},
        {"time_unit": name},
        {"scan": {"dose_units": [f"{name}/min"]}},
        {"units": {"cp": f"{name}/l"}},
        {"units": {"cp": {"expression": name}}},
    ):
        assert host_units(json.dumps(used)) == host_units(used) == {name: "7 * mg"}, (
            used
        )
    # a unit given as it is, also as the argument of a call
    assert host_units(json.dumps([{"low": 1}, name])) == {name: "7 * mg"}
    assert host_units(json.dumps(name)) == {name: "7 * mg"}


def test_time_unit_of_the_wrong_dimension_raises(minutes) -> None:
    """A time unit which is not a time is an error."""
    model = minutes
    with pytest.raises(ValueError, match="'mg'"):
        simulation_plan(model, Simulation(time_unit="mg", end=2), model_changes=False)


def test_value_of_the_wrong_dimension_raises(minutes) -> None:
    """A quantity which cannot be converted into the unit of its target is an error."""
    model = minutes
    with pytest.raises(ValueError, match="'f'"):
        simulation_plan(
            model,
            Simulation(end=2, preinit_changes={"f": Q(1, "mol")}),
            model_changes=False,
        )


def test_steady_state(probe) -> None:
    """The presimulation keeps its own pre-initialization and tolerances."""
    model = probe
    plan = simulation_plan(
        model,
        Simulation(
            end=1,
            presimulation=SteadyState(preinit_changes={"k1": 0.1}, max_time=50),
        ),
        model_changes=False,
    )
    assert plan.steady_state is not None
    assert plan.steady_state.preinit[0].target == "k1"
    assert plan.steady_state.max_time == 50


def test_plan_is_picklable_and_takes_values(probe) -> None:
    """A plan is pickled for the workers and takes the values of a fit."""
    model = probe
    plan = simulation_plan(
        model,
        Simulation(
            end=1, preinit_changes={"k1": 1.0}, changes=[Change([0, 0.5], {"f": 3.0})]
        ),
        model_changes=False,
    )
    again = pickle.loads(pickle.dumps(plan))
    assert again == plan
    overridden = plan.with_values({"f": 4.0, "k2": 0.1})
    assert all(a.value == 4.0 for e in overridden.events for a in e.assignments)
    assert {a.target: a.value for a in overridden.preinit} == {"k1": 1.0, "k2": 0.1}
    assert {a.target: a.value for a in plan.preinit} == {"k1": 1.0}
    with pytest.raises(ValueError, match="'nope'"):
        plan.with_values({"nope": 1.0})


def test_with_values_replaces_a_target_of_the_steady_state(probe) -> None:
    """A value of a target of the presimulation replaces it, it is not added."""
    model = probe
    plan = simulation_plan(
        model,
        Simulation(end=1, presimulation=SteadyState(preinit_changes={"k1": 0.2})),
        model_changes=False,
    )
    changed = plan.with_values({"k1": 5.0})
    assert changed.preinit == ()
    assert changed.steady_state is not None
    assert [(a.target, a.value) for a in changed.steady_state.preinit] == [("k1", 5.0)]


def test_near_identical_output_times_are_one_time(minutes) -> None:
    """Times which differ by noise after the conversion are one output time."""
    model = minutes
    plan = simulation_plan(
        model,
        Simulation(time_unit="hr", end=5, times=[0, 3.99999999999999, 4.0, 5]),
        model_changes=False,
    )
    assert plan.times == (pytest.approx(0.0), pytest.approx(240.0), 300.0)


def test_merge_times() -> None:
    """A cluster becomes its smallest time and every time knows its index."""
    merged, index = merge_times([5.0, 1.0, 1.0 + 1e-12, 1.0 + 2e-12, 3.0], 0.0, 10.0)
    assert merged.tolist() == [1.0, 3.0, 5.0]
    assert index.tolist() == [2, 0, 0, 0, 1]
    # distances are consecutive and relative to the time scale of the plan
    merged, _ = merge_times([0.0, 1e-3], 0.0, 1e3)
    assert merged.tolist() == [0.0, 1e-3]
    merged, _ = merge_times([0.0, 1e-7], 0.0, 1e3)
    assert merged.tolist() == [0.0]
    # a negative start and the steady state
    merged, index = merge_times([-5.0, -5.0 + 1e-12, np.inf, np.inf], -5.0, 5.0)
    assert merged.tolist() == [-5.0, np.inf]
    assert index.tolist() == [0, 0, 1, 1]
    merged, index = merge_times([], 0.0, 1.0)
    assert merged.size == 0 and index.size == 0


def test_merge_times_at_the_edges_and_at_a_change() -> None:
    """A cluster is represented inside the interval, and not anchored to changes."""
    merged, index = merge_times([-1e-12, 0.0, 5.0, 10.0, 10.0 + 1e-12], 0.0, 10.0)
    assert merged.tolist() == [0.0, 5.0, 10.0]
    assert index.tolist() == [0, 0, 1, 2, 2]
    # entirely outside: the smallest time, which the range check reports
    merged, _ = merge_times([10.0 + 1e-12, 10.0 + 2e-12], 0.0, 10.0)
    assert merged.tolist() == [10.0 + 1e-12]
    # a cluster around a change time at 4 keeps its smallest member, before it
    merged, _ = merge_times([4.0 - 1e-12, 4.0 + 1e-12], 0.0, 10.0)
    assert merged.tolist() == [4.0 - 1e-12]


def test_the_times_at_the_changes_after_the_start(probe) -> None:
    """A time is at a change after the start within the resolution of the time."""
    model = probe
    plan = simulation_plan(
        model,
        Simulation(
            start=-10,
            end=10,
            changes=[Change([-10, 0, 10], {"k1": 1.0})],
        ),
        model_changes=False,
    )
    # the change at the start is the initial condition, the one at the end is one
    assert plan.change_times == (0.0, 10.0)
    tolerance = time_tolerance(plan.start, plan.end)
    assert tolerance == pytest.approx(TIME_RTOL * 20)
    times = [-10.0, -0.5 * tolerance, 0.0, 0.5 * tolerance, 2 * tolerance, 5.0, 10.0]
    assert plan.at_change(times).tolist() == [-1, 0, 0, 0, -1, -1, 1]
    assert plan.at_change([]).size == 0


def _paths_of(annotation: Any, prefix: str, seen: frozenset[type]) -> set[str]:
    """Get the attribute paths under an annotation which can hold assignments."""
    origin = typing.get_origin(annotation)
    arguments = typing.get_args(annotation)
    if origin in (types.UnionType, typing.Union):
        return {
            path
            for argument in arguments
            if argument is not type(None)
            for path in _paths_of(argument, prefix, seen)
        }
    if origin is tuple:
        item = arguments[0] if arguments else None
        if item is Assignment:
            return {prefix}
        if item is not None and dataclasses.is_dataclass(item):
            return _paths_in(item, f"{prefix}[].", seen)
        return set()
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type):
        return _paths_in(annotation, f"{prefix}.", seen)
    return set()


def _paths_in(cls: Any, prefix: str, seen: frozenset[type]) -> set[str]:
    """Get every attribute path of a dataclass which can hold assignments.

    The paths are derived from the annotations of the class and of the
    dataclasses it holds, so they are what `Plan` declares and no second
    hand-written list of its places (#629).
    """
    if cls in seen:
        return set()
    seen = seen | {cls}
    hints = typing.get_type_hints(cls)
    paths: set[str] = set()
    for item in dataclasses.fields(cls):
        paths |= _paths_of(hints[item.name], f"{prefix}{item.name}", seen)
    return paths


def full_plan(probe) -> Plan:
    """Get a plan with assignments at every place it has (#629)."""
    model = probe
    return simulation_plan(
        model,
        Simulation(
            end=1,
            preinit_changes={"k1": 1.0},
            changes=[Change(0.5, {"f": 3.0}), Change(1.0, {"f": 4.0})],
            presimulation=SteadyState(preinit_changes={"k2": 0.2}),
            times=[0.0, 0.5, 1.0, np.inf],
        ),
        model_changes=False,
    )


def test_every_field_of_a_plan_which_carries_assignments_is_assigned(probe) -> None:
    """`Plan.assigned` is every target of a place of a plan which carries a value (#629).

    The places are derived from the annotations of `Plan` and of the
    dataclasses it holds, not from a second hand-written list, so a field
    which can carry assignments and which `assigned` does not read fails here.
    """
    plan = full_plan(probe)

    places = _paths_in(Plan, "", frozenset())
    assert places == {
        "preinit",
        "steady_state.preinit",
        "events[].assignments",
        "steady_state_output.preinit",
    }
    assert plan.assigned == frozenset({"k1", "k2", "f"})

    # the one field which can hold assignments and is no place: the steady
    # state after the end continues from the state the timecourse ended in,
    # and the constructor keeps it empty
    assert plan.steady_state_output is not None
    with pytest.raises(ValueError, match="no executor applies"):
        replace(
            plan,
            steady_state_output=replace(
                plan.steady_state_output,
                preinit=(Assignment("k1", TargetKind.PARAMETER, value=1.0),),
            ),
        )


def test_a_simulation_checks_the_units_of_its_model_from_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml())
    plan = simulator.compile(model, Simulation(end=1, steps=1))
    calls: list[str] = []
    base_unit = plan_module._base_unit
    monkeypatch.setattr(
        plan_module,
        "_base_unit",
        lambda registry, unit: calls.append(unit) or base_unit(registry, unit),
    )
    simulator.simulate(model, plan)
    simulator.simulate(model, Simulation(end=1, steps=1))
    assert calls == []
