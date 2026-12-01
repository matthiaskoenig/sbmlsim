"""The fold of formulas at changes of a model with events or delays (sbmlsim-core#258).

A formula at a change is evaluated with the state of the simulation just
before its change, every event of an earlier time fired: an event at the time
of a change fires after the change (`docs/simulation.md`, The semantics). The
oracle is the engine's own simulation of the plan in one request whose
formulas are forms of `simulation/1`, which the engine evaluates from its own
state at the change: `(1 - 0.5)*[A] + 0.5*A_fresh` is the form
`5 + 0.5 * [A]` to the bit, since `0.5 * [A]` is exact.

A segment of such a model which resumed from the state after the change
before it lost what no change sets: the event at the time of that change,
which fires after it, a pending execution of a delayed event, the history of
a delay. Both folds, the executor's (`Simulator.simulate`) and the planner's
of sbmlsim-core (`Simulator.run`), integrate every segment of such a model
from the start of the plan.
"""

import copy
from typing import Any, Final

import numpy as np
import pytest
from packaging.version import Version

pytest.importorskip("sbmlsim_core")

from sbmlsim.engine import import_core
from sbmlsim.model import AbstractModel, SBMLModel
from sbmlsim.simulation import Change, Scan, Simulation
from sbmlsim.simulator import Simulator, executor_core
from sbmlsim.simulator.plans import simulation_plan
from tests.simulator.models import sbml

#: the model of the issue: `A -> B` at `k1 A`, an event at 29.9 doubles `k1`
#: (its trigger false before the start), an event at 60 adds 1 to `B`
EVENTS: Final[str] = """
model events_toy
  compartment V = 1
  species A in V = 10; species B in V = 0
  k1 = 0.1; k2 = 0.05; A_fresh = 10; tev = 29.9
  conversion: A -> B; k1 * A * V
  degradation: B -> ; k2 * B * V
  faster: at (time >= tev), t0=false, fromTrigger=true, persistent=true: k1 = 2 * k1
  bolus: at (time >= 60), t0=false, fromTrigger=true, persistent=true: B = B + 1
end
"""

#: the model with the trigger of `faster` true before the start
EVENTS_TRUE_AT_THE_START: Final[str] = EVENTS.replace(
    "at (time >= tev), t0=false", "at (time >= tev), t0=true"
)

#: the model whose `faster` triggers at 20 and executes 15 later, at 35
DELAYED: Final[str] = EVENTS.replace(
    "at (time >= tev), t0=false", "at 15 after (time >= 20), t0=false"
)

#: `A -> B` at `k1 delay(A, 5)`, no event
DELAY: Final[str] = """
model delay_toy
  compartment V = 1
  species A in V = 10; species B in V = 0
  k1 = 0.1; k2 = 0.05; A_fresh = 10
  conversion: A -> B; k1 * delay(A, 5) * V
  degradation: B -> ; k2 * B * V
end
"""

#: the formula of every change
FORMULA: Final[str] = "(1 - 0.5)*[A] + 0.5*A_fresh"

#: the selections of the results
SELECTIONS: Final[list[str]] = ["time", "[A]", "[B]", "k1"]


def _simulation(at: tuple[float, ...], times: bool) -> Simulation:
    """Get the simulation of the formula at the times `at`.

    The output is the times 0, 1, ..., 100 and 29.9, or the steps of the
    integrator.
    """
    changes = [Change(t, {"[A]": FORMULA}) for t in at]
    if times:
        grid = sorted({*range(101), 29.9})
        return Simulation(end=100, times=[float(t) for t in grid], changes=changes)
    return Simulation(end=100, changes=changes)


def _formed(request: dict[str, Any]) -> dict[str, Any]:
    """Get the request with every folded `[A]` as the form of the formula."""
    formed = copy.deepcopy(request)
    for change in formed["changes"]:
        values = [v for v in change["values"] if v[0] != "[A]"]
        if len(values) != len(change["values"]):
            change["values"] = values
            change["forms"] = [
                {"target": "[A]", "constant": 5.0, "terms": [["[A]", 0.5]]}
            ]
    return formed


def _bits(values: Any) -> np.ndarray:
    """Get the bits of the doubles of a result."""
    return np.ascontiguousarray(np.asarray(values, dtype=float)).view(np.uint64)


#: the cases by their id: the model, the times of the formulas and whether a
#: segment which resumed lost an event or a history (sbmlsim-core#258)
CASES: Final[dict[str, tuple[str, tuple[float, ...], bool]]] = {
    "at an event, then another formula": (EVENTS, (29.9, 60.0), True),
    "right after an event": (EVENTS, (30.0,), False),
    "at an event": (EVENTS, (29.9,), False),
    "after an event, at the other": (EVENTS, (30.0, 60.0), False),
    "five formulas": (EVENTS, (20.0, 29.9, 45.0, 60.0, 80.0), True),
    "trigger true at start": (EVENTS_TRUE_AT_THE_START, (29.9, 60.0), True),
    "an execution pending": (DELAYED, (25.0, 60.0), True),
    "a delay": (DELAY, (25.0, 60.0), True),
}

#: the planner of sbmlsim-core resumed such a segment before 0.58.0
LOST_BY_THE_PLANNER: Final = pytest.mark.xfail(
    Version(import_core().__version__) < Version("0.58.0"),
    strict=True,
    reason="sbmlsim-core#258: the planner resumed a segment of a model of events "
    "or delays before sbmlsim-core 0.58.0",
)


def _cases(planner: bool) -> list[Any]:
    """Get the cases as parameters, the ones the planner lost marked for it."""
    return [
        pytest.param(
            model,
            at,
            id=case,
            marks=[LOST_BY_THE_PLANNER] if planner and lost else [],
        )
        for case, (model, at, lost) in CASES.items()
    ]


def _expected(
    model: str, at: tuple[float, ...], times: bool
) -> tuple[Simulator, SBMLModel, Simulation, Any]:
    """Get the simulator, the model, the simulation and the output of the forms."""
    simulator = Simulator()
    loaded = simulator.load(AbstractModel(sbml(model), selections=SELECTIONS))
    assert isinstance(loaded, SBMLModel)
    assert not loaded.resumes_exactly()
    simulation = _simulation(at, times)
    plan = simulation_plan(loaded, simulation, model_changes=False)
    request = executor_core.request_of(plan, loaded, SELECTIONS)
    expected = loaded.instance().simulate(_formed(request))
    return simulator, loaded, simulation, expected


@pytest.mark.parametrize("times", [True, False], ids=["times", "steps"])
@pytest.mark.parametrize(("model", "at"), _cases(planner=False))
def test_the_fold_of_the_executor_is_the_simulation_of_the_forms(
    model: str, at: tuple[float, ...], times: bool
) -> None:
    """`Simulator.simulate` gives the engine's own simulation of the forms, bitwise."""
    simulator, loaded, simulation, expected = _expected(model, at, times)
    plan = simulation_plan(loaded, simulation, model_changes=False)
    fold = executor_core._folded(plan, loaded, SELECTIONS)
    assert fold.planned()["start"] == plan.start
    assert fold.resume is None, "no segment resumes"
    result = simulator.simulate(loaded, simulation)
    assert list(result.columns) == list(expected.columns)
    assert np.array_equal(_bits(result.values), _bits(expected.values))


@pytest.mark.parametrize("times", [True, False], ids=["times", "steps"])
@pytest.mark.parametrize(("model", "at"), _cases(planner=True))
def test_the_fold_of_the_planner_is_the_simulation_of_the_forms(
    model: str, at: tuple[float, ...], times: bool
) -> None:
    """`Simulator.run` gives the engine's own simulation of the forms, bitwise."""
    simulator, loaded, simulation, expected = _expected(model, at, times)
    scan = simulator.run(loaded, Scan(simulation, []), progress=False)
    values = np.column_stack(
        [np.asarray(scan.ds[c].values, dtype=float).ravel() for c in expected.columns]
    )
    assert np.array_equal(_bits(values), _bits(expected.values))


def test_the_value_of_the_issue() -> None:
    """The formula at 60 reads `[A]` with `k1` doubled at 29.9 (sbmlsim-core#258)."""
    simulator = Simulator()
    loaded = simulator.load(AbstractModel(sbml(EVENTS), selections=SELECTIONS))
    result = simulator.simulate(loaded, _simulation((29.9, 60.0), times=True))
    values = np.asarray(result.values)
    rows = np.flatnonzero(values[:, 0] == 60.0)
    before, after = values[rows[0]], values[rows[-1]]
    a = SELECTIONS.index("[A]")
    assert before[SELECTIONS.index("k1")] == 0.2
    assert after[a] == 5.0 + 0.5 * before[a]
