"""The compiled plans a simulator keeps, see `PlanCache`."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import numpy as np
import pytest

from sbmlsim.resources import DEMO_SBML, REPRESSILATOR_SBML
from sbmlsim.simulation.definition import Change, Simulation, SteadyState
from sbmlsim.simulator import PlanCache
from sbmlsim.simulator import simulator as simulator_module
from sbmlsim.simulator.plan import Plan
from sbmlsim.simulator.simulator import PLAN_CACHE, Simulator, plan_key


@pytest.fixture
def simulator() -> Simulator:
    """A serial simulator."""
    return Simulator(n_workers=1)


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the plans the simulator compiles."""
    calls: list[int] = []
    original = simulator_module.simulation_plan

    def counting(*args: Any, **kwargs: Any) -> Plan:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(simulator_module, "simulation_plan", counting)
    return calls


def _simulation(end: float = 10.0) -> Simulation:
    """A simulation of the repressilator."""
    return Simulation(start=0.0, end=end, steps=10)


def test_the_same_simulation_is_compiled_once(
    simulator: Simulator, counted: list[int]
) -> None:
    """A simulation which runs twice compiles its plan once, with the same numbers."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    simulation = _simulation()
    first = simulator.simulate(model, simulation)
    second = simulator.simulate(model, simulation)
    assert len(counted) == 1
    assert first.values.tobytes() == second.values.tobytes()


def test_an_equal_simulation_hits_the_cache(
    simulator: Simulator, counted: list[int]
) -> None:
    """Two simulations of equal content share one plan."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    simulator.simulate(model, _simulation())
    simulator.simulate(model, _simulation())
    assert len(counted) == 1


def test_another_simulation_is_compiled_again(
    simulator: Simulator, counted: list[int]
) -> None:
    """A simulation of other content compiles a plan of its own."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    simulator.simulate(model, _simulation())
    simulator.simulate(model, _simulation(end=20.0))
    assert len(counted) == 2


def test_a_change_of_the_content_is_seen(
    simulator: Simulator, counted: list[int]
) -> None:
    """The key holds the content, so a field changed in place is no hit."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    simulation = _simulation()
    simulator.simulate(model, simulation)
    assert len(counted) == 1
    # `preinit_changes` is a dict of the simulation, changed in place
    simulation.preinit_changes["X"] = 2.0
    simulator.simulate(model, simulation)
    assert len(counted) == 2
    simulation.changes.append(Change(5.0, {"X": 3.0}))
    simulator.simulate(model, simulation)
    assert len(counted) == 3


def test_another_model_is_compiled_again(
    simulator: Simulator, counted: list[int]
) -> None:
    """One simulation against two models compiles a plan per model."""
    repressilator = simulator.load(str(REPRESSILATOR_SBML))
    demo = simulator.load(str(DEMO_SBML))
    simulator.simulate(repressilator, _simulation())
    simulator.simulate(demo, _simulation())
    assert len(counted) == 2


def test_a_plan_is_used_as_it_is(simulator: Simulator, counted: list[int]) -> None:
    """A caller which passes a plan compiles nothing."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    plan = simulator.compile(model, _simulation())
    counted.clear()
    simulator.simulate(model, plan)
    assert counted == []


def test_the_cache_is_bounded(simulator: Simulator, counted: list[int]) -> None:
    """The cache keeps `PLAN_CACHE` plans per model, the least recent dropped."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    ends = [10.0 + k for k in range(PLAN_CACHE + 1)]
    for end in ends:
        simulator.simulate(model, _simulation(end=end))
    assert len(counted) == len(ends)
    # the newest is still there
    simulator.simulate(model, _simulation(end=ends[-1]))
    assert len(counted) == len(ends)
    # the least recently used one was dropped
    simulator.simulate(model, _simulation(end=ends[0]))
    assert len(counted) == len(ends) + 1


def test_the_cache_of_a_simulator_is_its_own() -> None:
    """Two simulators keep their own plans."""
    first = Simulator(n_workers=1)
    second = Simulator(n_workers=1)
    model = first.load(str(REPRESSILATOR_SBML))
    first.simulate(model, _simulation())
    assert first.plans(model) == 1
    assert second.plans(model) == 0


def test_the_key_of_a_simulation_holds_its_content() -> None:
    """Equal simulations have one key, and the key sees every field."""
    assert plan_key(_simulation()) == plan_key(_simulation())
    assert plan_key(_simulation()) != plan_key(_simulation(end=11.0))
    with_change = _simulation()
    with_change.changes.append(Change(1.0, {"X": 1.0}))
    assert plan_key(with_change) != plan_key(_simulation())
    other_value = _simulation()
    other_value.changes.append(Change(1.0, {"X": 2.0}))
    assert plan_key(with_change) != plan_key(other_value)
    steady = _simulation()
    steady.presimulation = SteadyState(preinit_changes={"X": 1.0})
    assert plan_key(steady) != plan_key(_simulation())
    other_steady = _simulation()
    other_steady.presimulation = SteadyState(preinit_changes={"X": 2.0})
    assert plan_key(steady) != plan_key(other_steady)


def test_a_simulation_which_cannot_be_keyed_has_no_key(
    simulator: Simulator, counted: list[int]
) -> None:
    """A field which is no hashable value gives no key, so nothing is cached."""
    simulation = _simulation()
    simulation.preinit_changes["X"] = {"a": [1.0]}  # ty: ignore[invalid-assignment]
    assert plan_key(simulation) is not None  # a mapping is keyed by its items
    # an array is no hashable value
    simulation.preinit_changes["X"] = np.array([1.0, 2.0])  # ty: ignore[invalid-assignment]
    assert plan_key(simulation) is None
    # such a simulation is compiled every time instead of being refused
    model = simulator.load(str(REPRESSILATOR_SBML))
    simulation.preinit_changes.pop("X")
    simulation.times = (np.array([1.0]),)  # ty: ignore[invalid-assignment]
    assert plan_key(simulation) is None
    simulation.times = None
    simulator.simulate(model, simulation)
    simulator.simulate(model, simulation)
    assert len(counted) == 1  # keyable again


def test_a_cached_plan_gives_the_numbers_of_a_fresh_one(
    simulator: Simulator,
) -> None:
    """Every call of a cached plan is the simulation of a plan compiled again."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    simulation = Simulation(start=0.0, end=20.0, steps=40)
    cached = [simulator.simulate(model, simulation).values.tobytes() for _ in range(3)]
    fresh = Simulator(n_workers=1)
    plan = fresh.compile(fresh.load(str(REPRESSILATOR_SBML)), simulation)
    expected = fresh.simulate(fresh.load(str(REPRESSILATOR_SBML)), plan)
    assert set(cached) == {expected.values.tobytes()}


def test_changed_model_defaults_match_a_fresh_compilation(simulator: Simulator) -> None:
    """Changing a parameter after a warm simulation must affect the result."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    simulation = _simulation()
    before = simulator.simulate(model, simulation)
    model.changes["n"] = 3.1
    after = simulator.simulate(model, simulation)
    fresh = simulator.simulate(model, simulator.compile(model, simulation))
    assert not np.array_equal(before.values, after.values)
    np.testing.assert_array_equal(after.values, fresh.values)
    model.changes.clear()
    np.testing.assert_array_equal(
        simulator.simulate(model, simulation).values, before.values
    )


def test_external_plan_cache(simulator: Simulator) -> None:
    """A shared cache respects defaults and releases discarded models."""
    cache = PlanCache()
    model = simulator.load(str(REPRESSILATOR_SBML))
    first = cache.get(model, _simulation())
    assert first.units is not None
    assert cache.get(model, _simulation()) is first
    model.changes["n"] = 3.1
    second = cache.get(model, _simulation())
    assert second is not first
    assert cache.get(model, _simulation()) is second
    assert cache.count(model) == 2
    assert (
        cache.get(simulator.load(str(REPRESSILATOR_SBML)), _simulation()) is not first
    )
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None


def test_unhashable_defaults_bypass_cache(
    simulator: Simulator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Let the planner decide whether an unhashable value is supported."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    cache = PlanCache()
    fresh = simulator.compile(model, _simulation())
    calls = []

    def compile_plan(*args: Any, **kwargs: Any) -> Plan:
        calls.append(args)
        return fresh

    monkeypatch.setattr(simulator_module, "simulation_plan", compile_plan)
    model.changes["n"] = np.array([3.1])  # ty: ignore[invalid-assignment]
    for _ in range(2):
        assert cache.get(model, _simulation()) is fresh
    assert len(calls) == 2
    assert cache.count(model) == 0
