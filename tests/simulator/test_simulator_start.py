"""The semantics of a simulation of the engine core: the start of a simulation.

The tests of every engine of sbmlsim up to 0.60 which hold for the engine core
without a reference: the formulas of the pre-initialization, the events of
the start and of the pre-initialization (#439), a later column `time` (#445) and a trigger of the time at the
horizons of a steady state (#444). Their comparisons of the engines with
roadrunner moved to sbmlsim-compare.
"""

from pathlib import Path

import numpy as np
import pytest

from sbmlsim.model import AbstractModel
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.result.scan import ScanResult
from sbmlsim.simulation import Change, Dimension, Scan, Simulation, SteadyState
from sbmlsim.simulator import Simulator, UnsupportedModelError
from tests.simulator.models import PREINIT_FORMULAS, sbml


def test_engine_attribute_survives_netcdf(tmp_path: Path) -> None:
    """A result names the engine core, also read back and converted."""
    doses = Simulator(n_workers=1).run(
        HCTZ_SBML,
        Scan(
            Simulation(start=0, end=100, times=np.linspace(0, 100, 51).tolist()),
            dimensions=[Dimension("dose", values={"PODOSE_hctz": [10, 25, 50]})],
        ),
    )
    assert doses.ds.attrs["engine"] == "core"
    path = tmp_path / "engine.nc"
    doses.to_netcdf(path)
    assert ScanResult.from_netcdf(path).ds.attrs["engine"] == "core"
    assert doses.to({"time": "hr"}).ds.attrs["engine"] == "core"


#: what sbmlsim-core says when it refuses a formula before the
#: initialization: a value of a request is a number and the model of the engine
#: is stateless, so the executor folds only a symbol whose value it knows
#: without the model, one the same pre-initialization sets to a number and one
#: which is a constant parameter of the model, the variable of no rule and of
#: no initial assignment, which nothing the pre-initialization sets can move;
#: a known difference of `sbmlsim.simulator.executor_core` which
#: `tests.simulator.test_simulator_core` pins
PREINIT_FORMULA_REFUSED: str = (
    "does not simulate the formula .* before the initialization"
)


@pytest.mark.parametrize(
    ("formula", "folded"),
    [
        pytest.param("q", 5.0, id="a target"),
        pytest.param("p", None, id="a dependent of a target"),
        pytest.param("u", 7.0, id="an unrelated parameter"),
        pytest.param("q + u", 12.0, id="a target and an unrelated parameter"),
        pytest.param("rq", None, id="a rule of a target"),
        pytest.param("rp", None, id="a rule of a dependent of a target"),
        pytest.param("rc + ra", None, id="rules of a species in a set compartment"),
        pytest.param("2 * q + p - u", None, id="several parameters"),
    ],
)
def test_preinit_formulas_read_the_values_set_and_as_loaded(
    formula: str, folded: float | None
) -> None:
    """A formula reads the values set and as loaded (PEtab v2), or is refused.

    `folded` is the value of the formula where sbmlsim-core can fold it, i.e.
    knows the value of every symbol of it without the model: one the same
    pre-initialization sets to a number, and a constant parameter of the
    model, whose value nothing the pre-initialization sets can move. It
    refuses the others, see `PREINIT_FORMULA_REFUSED`. A folded formula
    simulates as its number, which roadrunner computed in sbmlsim 0.59.
    """
    simulation = Simulation(
        end=10, times=[0, 5, 10], preinit_changes={"q": 5, "c": 2, "y": formula}
    )
    source = sbml(PREINIT_FORMULAS)
    if folded is None:
        with pytest.raises(UnsupportedModelError, match=PREINIT_FORMULA_REFUSED):
            Simulator().simulate(source, simulation)
        return
    result = Simulator().simulate(source, simulation)
    number = Simulator().simulate(
        source,
        Simulation(
            end=10, times=[0, 5, 10], preinit_changes={"q": 5, "c": 2, "y": folded}
        ),
    )
    assert result.columns == number.columns
    np.testing.assert_array_equal(result.values, number.values)
    np.testing.assert_array_equal(result["y"], folded)


@pytest.mark.parametrize("formula", ["S", "[S]"], ids=["an amount", "a concentration"])
def test_a_preinit_formula_reading_a_species_raises(
    formula: str,
) -> None:
    """Nothing but a parameter has a value before the initialization."""
    simulation = Simulation(end=10, preinit_changes={"q": 5, "y": formula})
    with pytest.raises(ValueError, match="which is not a parameter"):
        Simulator().simulate(sbml(PREINIT_FORMULAS), simulation)


#: a dose by an event whose trigger is false before the time 0, which a
#: pre-initialization of `dose` makes true; `RESET` is the assignment of
#: `dose` back to 0, which sets the trigger to its threshold, `n` counts the
#: executions of the event across a presimulation
DOSE_EVENT = """
model dose_event
  dose = 0
  n = 0
  total = 0
  total' = -0.1 * total
  E: at (dose > 0), t0=false: total = total + 10, n = n + 1 RESET
end
"""


#: an event of the start, `time >= tn` true at the start and false before it;
#: `RESET` moves `tn`, which the trigger reads
TIME_EVENT = """
model time_event
  tn = 0
  n = 0
  total = 0
  total' = -0.1 * total
  E: at (time >= tn), t0=false: total = total + 10, n = n + 1 RESET
end
"""


#: the simulations of the start: from 0, after a presimulation, from a
#: negative start and with the steady state after the end (output times only)
STARTS: dict[str, dict] = {
    "start": {"end": 2},
    "presimulation": {"end": 2, "presimulation": SteadyState()},
    "negative start": {"start": -1, "end": 2},
    "steady state after the end": {"end": 2},
}


#: the cases of `STARTS` with output times and with the steps of the
#: integrator, the steady state after the end with output times only, it is
#: an output time
START_CASES = [
    (case, times)
    for case in STARTS
    for times in (True, False)
    if times or case != "steady state after the end"
]


#: the ids of `START_CASES`
START_IDS = [f"{case}-{'times' if times else 'steps'}" for case, times in START_CASES]


def _start_simulation(
    case: str, times: bool, preinit_changes: dict[str, float] | None = None
) -> Simulation:
    """Get a simulation of `STARTS` with output times or the steps of the integrator."""
    kwargs = dict(STARTS[case])
    if case == "steady state after the end":
        assert times, "the steady state after the end is an output time"
        kwargs["times"] = [0, 1, 2, float("inf")]
    elif times:
        start = kwargs.get("start", 0)
        kwargs["times"] = [start, *(t for t in (0, 1, 2) if t > start)]
    return Simulation(preinit_changes=preinit_changes or {}, **kwargs)


def _engine_run(model: str, simulation: Simulation) -> ScanResult:
    """Run a simulation of an antimony model, serially."""
    simulator = Simulator(n_workers=1)
    return simulator.run(simulator.load(AbstractModel(source=sbml(model))), simulation)


def _first_row(result: ScanResult) -> dict[str, float]:
    """Get the state at the start, which must be one row."""
    time = result.ds["time"].values
    assert np.count_nonzero(time == time[0]) == 1
    return {name: float(result.ds[name].values[0]) for name in ("total", "n")}


@pytest.mark.parametrize(("case", "times"), START_CASES, ids=START_IDS)
@pytest.mark.parametrize("reset", ["", ", dose = 0"], ids=["kept", "reset"])
def test_an_event_a_pre_initialization_makes_true_fires_at_the_start(
    reset: str, case: str, times: bool
) -> None:
    """A dose of the pre-initialization fires at the start, its row has the state after it.

    The engine core fires it as raw libroadrunner after `resetAll` and the
    SBML Test Suite do, with a presimulation at its start, the time 0 (#439).
    """
    model = DOSE_EVENT.replace("RESET", reset)
    simulation = _start_simulation(case, times, {"dose": 10})
    res = _engine_run(model, simulation)
    first = _first_row(res)
    assert first["n"] == 1.0
    assert res.ds["n"].values[-1] == 1.0
    time = res.ds["time"].values
    total = res.ds["total"].values
    if case == "presimulation":
        # the dose decays to the steady state before the start
        np.testing.assert_allclose(total, 0.0, atol=1e-6)
    else:
        finite = np.isfinite(time)
        expected = 10.0 * np.exp(-0.1 * (time[finite] - time[0]))
        assert first["total"] == 10.0
        np.testing.assert_allclose(total[finite], expected, rtol=1e-5)
        if not np.all(finite):
            assert total[-1] == pytest.approx(0.0, abs=1e-6)


#: a dose every `tau` from `tn`, of the amount `dose`
PERIODIC_DOSE = """
model periodic_dose
  tn = 0
  tau = 5
  dose = 100
  n = 0
  total = 0
  total' = -0.1 * total
  E: at (time >= tn), t0=false: total = total + dose, tn = tn + tau, n = n + 1
end
"""


@pytest.mark.parametrize("times", [True, False], ids=["times", "steps"])
def test_a_pre_initialization_moves_an_event_of_the_start(
    times: bool,
) -> None:
    """An event of the start fires with the values of the pre-initialization.

    roadrunner fired the events of the time 0 with the values as loaded
    before the pre-initialization was set, i.e. the first dose at 0 instead
    of at the moved time (#439).
    """
    res = _engine_run(PERIODIC_DOSE, _start_simulation("start", times, {"tn": 1}))
    assert _first_row(res) == {"total": 0.0, "n": 0.0}
    time = res.ds["time"].values
    n = res.ds["n"].values
    assert n[-1] == 1.0
    # the rows of the event at 1 aside
    np.testing.assert_array_equal(n[time < 1 - 1e-6], 0.0)
    after = time > 1 + 1e-6
    np.testing.assert_allclose(
        res.ds["total"].values[after],
        100.0 * np.exp(-0.1 * (time[after] - 1)),
        rtol=1e-5,
    )


def test_an_event_of_the_start_assigns_the_values_of_the_pre_initialization() -> None:
    """The dose of an event of the start is the one of the pre-initialization (#439)."""
    res = _engine_run(
        PERIODIC_DOSE,
        _start_simulation("presimulation", True, {"dose": 0}),
    )
    np.testing.assert_array_equal(res.ds["n"].values, 1.0)
    np.testing.assert_allclose(res.ds["total"].values, 0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("reset", "case", "times"),
    [
        pytest.param(reset, case, times, id=f"{name}-{label}")
        for reset, name in (("", "kept"), (", tn = tn + 5", "moved"))
        for (case, times), label in zip(START_CASES, START_IDS, strict=True)
        # a dose every 5 time units has no steady state
        if not reset or case not in ("presimulation", "steady state after the end")
    ],
)
def test_an_event_at_the_start_has_the_state_after_it_at_the_start(
    reset: str, case: str, times: bool
) -> None:
    """An event of the start without a pre-initialization has the state after it at the start.

    From a negative start the event fires when the time reaches 0.
    """
    model = TIME_EVENT.replace("RESET", reset)
    simulation = _start_simulation(case, times)
    res = _engine_run(model, simulation)
    first = _first_row(res)
    time = res.ds["time"].values
    if case == "negative start":
        assert first == {"total": 0.0, "n": 0.0}
        assert res.ds["n"].values[-1] == 1.0
        # after the event at 0, whose state before it the steps have at 0 too
        finite = time > 0
        np.testing.assert_allclose(
            res.ds["total"].values[finite],
            10.0 * np.exp(-0.1 * time[finite]),
            rtol=1e-5,
        )
        return
    assert first["n"] == 1.0
    if case == "presimulation":
        # the dose of the start of the presimulation decays to its steady state
        np.testing.assert_allclose(res.ds["total"].values, 0.0, atol=1e-6)
        assert res.ds["n"].values[-1] == 1.0
        return
    assert first["total"] == 10.0
    finite = np.isfinite(time)
    n = res.ds["n"].values[finite]
    # a moved trigger doses again every 5, the end at 2 is before the next
    assert n[-1] == 1.0
    np.testing.assert_allclose(
        res.ds["total"].values[finite], 10.0 * np.exp(-0.1 * time[finite]), rtol=1e-5
    )
    if not np.all(finite):
        assert res.ds["total"].values[-1] == pytest.approx(0.0, abs=1e-6)


#: a simulation with changes after the start and at the end, from a negative
#: start, with a time shift and the steady state after the end
LATER_TIME = Simulation(
    start=-1, end=3, changes=[Change([1.5, 3], {"k1": 2.0})], time_shift=10.0
)


@pytest.mark.parametrize("times", [None, [-1, 0, 1.5, 3, float("inf")]])
def test_a_later_time_column_is_the_time_of_the_rows(
    times: list[float] | None,
) -> None:
    """A selection `time` after the first column is the time of every row (#445)."""
    model = AbstractModel(source=sbml(), selections=["A", "time"])
    simulation = (
        LATER_TIME
        if times is None
        else Simulation(
            start=-1,
            end=3,
            changes=list(LATER_TIME.changes),
            time_shift=10.0,
            times=times,
        )
    )
    # the last of the given times is the steady state after the end, which the
    # sbmlsim-core continues from the state the timecourse ended in
    result = Simulator().simulate(model, simulation)
    assert result.columns == ("time", "A", "time")
    assert np.count_nonzero(result.time == 11.5) == 2
    np.testing.assert_array_equal(result.values[:, 2], result.time)
    if times is not None:
        # the given times shifted, the changes after the start twice
        np.testing.assert_array_equal(
            result.time, [9.0, 10.0, 11.5, 11.5, 13.0, 13.0, np.inf]
        )


#: an event of the time at `T` which counts its firings, `OPERATOR` the
#: comparison of its trigger
TIME_TRIGGER = """
model time_trigger
  X = 1
  X' = -0.1*X
  n = 0
  T = 1
  E: at (time OPERATOR T), t0=false: n = n + 1
end
"""


#: the start of the steady state of a simulation in roadrunner of 0.59: a
#: presimulation from 0, and the steady state after the end of a simulation
#: from 0 to 1 from the resolution of the time after the end
HORIZON_STARTS = {"presimulation": 0.0, "steady state after the end": 1.0 + 1e-9}


@pytest.mark.parametrize("operator", [">", ">="])
@pytest.mark.parametrize("output", HORIZON_STARTS)
def test_a_trigger_of_the_time_at_the_horizons_of_a_steady_state_fires_once(
    output: str, operator: str
) -> None:
    """A trigger of the time at or a little after the end of a horizon fires once (#444).

    The horizons of a steady state of roadrunner ended at 1, 10 and 100 after
    its start.
    """
    model = AbstractModel(
        source=sbml(TIME_TRIGGER.replace("OPERATOR", operator)),
        selections=["time", "n", "X"],
    )
    for after in (0.0, 1e-3, 0.1):
        time = HORIZON_STARTS[output] + 10.0 + after
        if output == "presimulation":
            simulation = Simulation(
                end=0.5, presimulation=SteadyState(), preinit_changes={"T": time}
            )
        else:
            simulation = Simulation(
                end=1, times=[0, 1, float("inf")], preinit_changes={"T": time}
            )
        result = Simulator().simulate(model, simulation)
        assert result["n"][-1] == 1.0, after
        assert result["X"][-1] == pytest.approx(0.0, abs=1e-6)
