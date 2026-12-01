"""The fold of formulas at changes of a model which is no chain (sbmlsim-core#258).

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
a delay; a segment of a model of an algebraic rule which resumed set its
unknown, which the engine refuses. A driven species, the fourth kind the
chain refuses, is a model of a kernel of sbmlsim-core, which sbmlsim does not
compile (`crates/scan/tests/fold_events.rs` tests it). Both folds, the executor's (`Simulator.simulate`) and the planner's
of sbmlsim-core (`Simulator.run`), integrate every segment of such a model
from the start of the plan.
"""

import copy
from dataclasses import dataclass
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

#: the model of `delay_toy` with an algebraic rule instead of the delay: `C`
#: follows `0 = A + B + C - 20` and drives the conversion
ALGEBRAIC: Final[str] = """
model algebraic_toy
  compartment V = 1
  species A in V = 10; species B in V = 0
  k1 = 0.1; k2 = 0.05; A_fresh = 10
  var C = 10
  conversion: A -> B; k1 * A * C * V / 10
  degradation: B -> ; k2 * B * V
  0 = A + B + C - 20
end
"""

#: the model of the issue whose `faster` is an event of the state, `[A] < 4`
STATE_TRIGGER: Final[str] = EVENTS.replace(
    "at (time >= tev), t0=false", "at (A < 4), t0=false"
)


@dataclass(frozen=True)
class Formula:
    """A formula of a change and the form of `simulation/1` of it.

    The form is the formula to the bit: the engine evaluates
    `constant + sum(factor * value)` from its own state at the change.
    """

    target: str
    text: str
    constant: float
    terms: tuple[tuple[str, float], ...]

    def form(self) -> dict[str, Any]:
        """Get the form of the formula."""
        return {
            "target": self.target,
            "constant": self.constant,
            "terms": [list(term) for term in self.terms],
        }


#: the formula of the models of `A`: `0.5 * [A]` is exact, so the form
#: `5 + 0.5 * [A]` is `(1 - 0.5)*[A] + 0.5*A_fresh` to the bit
FRESH: Final = Formula("[A]", "(1 - 0.5)*[A] + 0.5*A_fresh", 5.0, (("[A]", 0.5),))


@dataclass(frozen=True)
class Case:
    """A model, the times of its formula and the output of its simulation.

    `lost` says whether a segment which resumed lost an event, a pending
    execution or a history, or failed (sbmlsim-core#258), which the planner
    of sbmlsim-core did before 0.58.0.
    """

    model: str
    at: tuple[float, ...]
    lost: bool
    formula: Formula = FRESH
    selections: tuple[str, ...] = ("time", "[A]", "[B]", "k1")
    end: float = 100.0
    #: the number of equal intervals of the output of times and its extra times
    times: tuple[int, tuple[float, ...]] = (100, (29.9,))

    def simulation(self, times: bool) -> Simulation:
        """Get the simulation: the output of times, or the steps of the integrator."""
        changes = [Change(t, {self.formula.target: self.formula.text}) for t in self.at]
        if times:
            n, extra = self.times
            grid = sorted({*(self.end * k / n for k in range(n + 1)), *extra})
            return Simulation(end=self.end, times=grid, changes=changes)
        return Simulation(end=self.end, changes=changes)


def _formed(request: dict[str, Any], formula: Formula) -> dict[str, Any]:
    """Get the request with every folded value of the formula as its form."""
    formed = copy.deepcopy(request)
    for change in formed["changes"]:
        values = [v for v in change["values"] if v[0] != formula.target]
        if len(values) != len(change["values"]):
            change["values"] = values
            change["forms"] = [formula.form()]
    return formed


def _bits(values: Any) -> np.ndarray:
    """Get the bits of the doubles of a result."""
    return np.ascontiguousarray(np.asarray(values, dtype=float)).view(np.uint64)


#: the cases by their id
CASES: Final[dict[str, Case]] = {
    "at an event, then another formula": Case(EVENTS, (29.9, 60.0), lost=True),
    "right after an event": Case(EVENTS, (30.0,), lost=False),
    "at an event": Case(EVENTS, (29.9,), lost=False),
    "after an event, at the other": Case(EVENTS, (30.0, 60.0), lost=False),
    "five formulas": Case(EVENTS, (20.0, 29.9, 45.0, 60.0, 80.0), lost=True),
    "trigger true at start": Case(EVENTS_TRUE_AT_THE_START, (29.9, 60.0), lost=True),
    "a trigger of the state": Case(STATE_TRIGGER, (20.0, 60.0), lost=False),
    "an execution pending": Case(DELAYED, (25.0, 60.0), lost=True),
    "a delay": Case(DELAY, (25.0, 60.0), lost=True),
    "an algebraic rule": Case(
        ALGEBRAIC,
        (25.0, 60.0),
        # the resume set the algebraic unknown `C`, which the engine refused
        lost=True,
        selections=("time", "[A]", "[B]", "C"),
    ),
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
            case,
            id=name,
            marks=[LOST_BY_THE_PLANNER] if planner and case.lost else [],
        )
        for name, case in CASES.items()
    ]


def _expected(case: Case, times: bool) -> tuple[Simulator, SBMLModel, Simulation, Any]:
    """Get the simulator, the model, the simulation and the output of the forms."""
    simulator = Simulator()
    loaded = simulator.load(
        AbstractModel(sbml(case.model), selections=list(case.selections))
    )
    assert isinstance(loaded, SBMLModel)
    assert not loaded.resumes_exactly()
    simulation = case.simulation(times)
    plan = simulation_plan(loaded, simulation, model_changes=False)
    request = executor_core.request_of(plan, loaded, list(case.selections))
    expected = loaded.instance().simulate(_formed(request, case.formula))
    return simulator, loaded, simulation, expected


@pytest.mark.parametrize("times", [True, False], ids=["times", "steps"])
@pytest.mark.parametrize("case", _cases(planner=False))
def test_the_fold_of_the_executor_is_the_simulation_of_the_forms(
    case: Case, times: bool
) -> None:
    """`Simulator.simulate` gives the engine's own simulation of the forms, bitwise."""
    simulator, loaded, simulation, expected = _expected(case, times)
    plan = simulation_plan(loaded, simulation, model_changes=False)
    fold = executor_core._folded(plan, loaded, list(case.selections))
    assert fold.planned()["start"] == plan.start
    assert fold.resume is None, "no segment resumes"
    result = simulator.simulate(loaded, simulation)
    assert list(result.columns) == list(expected.columns)
    assert np.array_equal(_bits(result.values), _bits(expected.values))


@pytest.mark.parametrize("times", [True, False], ids=["times", "steps"])
@pytest.mark.parametrize("case", _cases(planner=True))
def test_the_fold_of_the_planner_is_the_simulation_of_the_forms(
    case: Case, times: bool
) -> None:
    """`Simulator.run` gives the engine's own simulation of the forms, bitwise."""
    simulator, loaded, simulation, expected = _expected(case, times)
    scan = simulator.run(loaded, Scan(simulation, []), progress=False)
    values = np.column_stack(
        [np.asarray(scan.ds[c].values, dtype=float).ravel() for c in expected.columns]
    )
    assert np.array_equal(_bits(values), _bits(expected.values))


def test_the_value_of_the_issue() -> None:
    """The formula at 60 reads `[A]` with `k1` doubled at 29.9 (sbmlsim-core#258)."""
    simulator = Simulator()
    case = CASES["at an event, then another formula"]
    selections = list(case.selections)
    loaded = simulator.load(AbstractModel(sbml(EVENTS), selections=selections))
    result = simulator.simulate(loaded, case.simulation(times=True))
    values = np.asarray(result.values)
    rows = np.flatnonzero(values[:, 0] == 60.0)
    before, after = values[rows[0]], values[rows[-1]]
    a = selections.index("[A]")
    assert before[selections.index("k1")] == 0.2
    assert after[a] == 5.0 + 0.5 * before[a]
