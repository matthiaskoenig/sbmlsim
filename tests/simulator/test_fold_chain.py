"""The fold of the engine core is a chain: its segments resume up to the end.

A plan whose formulas at changes read the state of the model is folded by the
executor of the engine core (`_Fold` of `sbmlsim.simulator.executor_core`) and
by the planner of sbmlsim-core: a segment per such change reads the state the
formula is evaluated with. Where a request which resumes from the state after
a change continues exactly as the request from the start does past it
(`SBMLModel.resumes_exactly`), the request of the plan resumes from the
state after the last formula as well and the output is the rows of the
segments followed by its own, so the plan is integrated once instead of once
to every formula and once more from the start.

The result is the one of the simulation from the start bitwise: every case is
simulated with the chain, with the fold which is no chain (whose segments
start at the start of the plan, sbmlsim-core#258) and from the start (no
segment resumes, every one integrated from the start of the plan), and
against `tests/data/fold_chain_record.json`, the results from the start
(written by `scripts/fold_chain_record.py` with `record`, which simulates
from the start and never with a chain, compared by the rule of
`tests/native.py`). A case of a model of discontinuities of the math (the
piecewise model, the machine perfusion model) chains as well, its requests
carry the guard of the engine against roots which chatter.
"""

import gzip
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

pytest.importorskip("sbmlsim_core")

from sbmlsim.model import AbstractModel, SBMLModel, load_model
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import Change, Scan, Simulation, SteadyState
from sbmlsim.simulator import IntegratorSettings, Simulator, executor_core
from sbmlsim.simulator.plans import simulation_plan
from scripts import native_oracles
from tests.native import GLIBC, NATIVE_RTOL, native_close
from tests.simulator import hctz_controls
from tests.simulator.models import sbml

DATA: Final[Path] = Path(__file__).parents[1] / "data"
#: the record of the results before the chain
RECORD: Final[Path] = DATA / "fold_chain_record.json"
#: the model of the fold fixtures of the scans, `C -> T` at the rate `k C c`
FOLD: Final[Path] = DATA / "models" / "scan_fold.xml"
#: the machine perfusion model of pkdb_models, 919 states, compressed
MACHINE_PERFUSION: Final[Path] = DATA / "models" / "machine_perfusion_liver_flat.xml.gz"
#: the groups of the flow study of the machine perfusion model with one and
#: with two medium changes, the formulas `(1 - f)*[X_res] + f*X_fresh` of the
#: reservoir, and the selections of the experiment
FLOW: Final[dict[str, Any]] = json.loads(
    (DATA / "fold_chain_mp.json").read_text(encoding="utf-8")
)
#: the columns of the machine perfusion model the record keeps, of the 125 of
#: the experiment; the record has the sha256 of all of them
MACHINE_PERFUSION_COLUMNS: Final[list[str]] = [
    "time",
    "[glc_res]",
    "[hco3_res]",
    "[k_res]",
    "pH_res",
    "[atp_z10_cell]",
]
#: the tolerances of the machine perfusion model
MACHINE_PERFUSION_SETTINGS: Final[IntegratorSettings] = {
    "relative_tolerance": 1e-10,
    "absolute_tolerance": 1e-10,
}

#: the fold model whose rate doubles at `time >= 4`, a discontinuity of the
#: math (a root of a `piecewise`) at the time of a change
PIECEWISE: Final[str] = """
model piecewise_rate
  compartment c = 2
  species C in c = 4
  species T in c = 0
  k = 0.2
  J: C -> T; c * k * C * piecewise(1, time < 4, 2)
end
"""

#: the counterexample of the review of the chain: a species of a concentration
#: with a rate rule stores its concentration, `[S] * 3 / 3` is not `[S]`, so a
#: resume through its amount moved the state by a unit in the last place
CONCENTRATION_RATE_RULE: Final[str] = """
model concentration_rate_rule
  compartment c = 3
  species S in c = 0.7
  k = 0.37
  S' = -k * S
end
"""

#: two species which store their concentration, the steps of the integrator
#: moved with the state one unit in the last place off
TWO_CONCENTRATION_RATE_RULES: Final[str] = """
model two_concentration_rate_rules
  compartment c = 3
  species S in c = 0.7
  species S2 in c = 1.3
  k = 0.37
  S' = -k * S
  S2' = -k * S2
end
"""

#: the kinds of state the resume hands over, each with `X -> T` at `kx X c`
KINDS: Final[dict[str, str]] = {
    # a rate rule of a parameter
    "kind_parameter_rate_rule": """
model parameter_rate_rule
  compartment c = 3
  species X in c = 1; species T in c = 0
  kx = 0.3; p = 0.9
  J: X -> T; kx * X * c
  p' = -kx * p
end
""",
    # a rate rule of a compartment, its species of amounts in a compartment of
    # a variable size
    "kind_compartment_rate_rule": """
model compartment_rate_rule
  compartment c = 3
  species X in c = 1; species T in c = 0
  kx = 0.3
  J: X -> T; kx * X * c
  c' = 0.01 * c
end
""",
    # a species which stores its concentration in a compartment of a variable
    # size
    "kind_variable_concentration": """
model variable_concentration
  compartment c = 3
  species X in c = 1; species T in c = 0; species S in c = 0.7
  kx = 0.3
  J: X -> T; kx * X * c
  c' = 0.01 * c
  S' = -kx * S
end
""",
    # an initial assignment of a target, which the initialization of a
    # resumed request computes again and the change of the state sets
    "kind_initial_assignment": """
model initial_assignment
  compartment c = 3
  species X in c = 1; species T in c = 0
  kx = 0.3
  q = 3 * kx
  J: X -> T; kx * X * c
  q' = -0.1 * q
end
""",
}

#: the formulas of the cases of the kinds of state, at 2 and at 4
KIND_FORMULAS: Final[list[Change]] = [
    Change(2, {"kx": "kx * 1.5 + [X]"}),
    Change(4, {"T": "T + 0.5 * X"}),
]

#: an event of the time, which no change of the state carries
EVENT: Final[str] = """
model event_rate
  compartment c = 2
  species C in c = 4
  species T in c = 0
  k = 0.2
  J: C -> T; c * k * C
  E1: at (time >= 3), t0=false: k = 0.4
end
"""

#: the formulas of the fold fixture `fold_nonlinear`, at 2 and at 4
FORMULAS: Final[list[Change]] = [
    Change(2, {"C": "[C] * [C] / 4"}),
    Change(4, {"T": "T * [C]"}),
]

#: a formula at the start, numbers before and after the last formula at 3
MIXED: Final[list[Change]] = [
    Change(0, {"C": "2 * [C]"}),
    Change([1, 5], {"k": 0.4}),
    Change(3, {"T": "T + [C]"}),
]

#: the selections of the record of the HCTZ model, of the 190 of the model
HCTZ_SELECTIONS: Final[list[str]] = [
    "time",
    "PODOSE_hctz",
    "[Cve_hctz]",
    "Aurine_hctz",
    "Afeces_hctz",
]


def _source(name: str) -> tuple[str | Path, list[str] | None]:
    """Get the source and the selections of the model of a case."""
    if name.startswith("mp_"):
        sbml_text = gzip.decompress(MACHINE_PERFUSION.read_bytes()).decode("utf-8")
        return sbml_text, list(FLOW["selections"])
    if name.startswith("hctz"):
        return HCTZ_SBML, HCTZ_SELECTIONS
    if name.startswith("piecewise"):
        return sbml(PIECEWISE), None
    if name.startswith("kind_"):
        return sbml(KINDS[name.rsplit("_", 1)[0]]), None
    if name.startswith("rate_rule_two"):
        return sbml(TWO_CONCENTRATION_RATE_RULES), None
    if name.startswith("rate_rule"):
        return sbml(CONCENTRATION_RATE_RULE), None
    return FOLD, None


#: the simulations of the cases
CASES: Final[dict[str, Callable[[], Simulation]]] = {
    "fold_steps": lambda: Simulation(end=6, changes=FORMULAS),
    "fold_times_at_changes": lambda: Simulation(end=6, steps=6, changes=FORMULAS),
    "fold_times_between_changes": lambda: Simulation(end=6, steps=4, changes=FORMULAS),
    "fold_mixed_steps": lambda: Simulation(end=6, changes=MIXED),
    "fold_mixed_times": lambda: Simulation(end=6, steps=12, changes=MIXED),
    "fold_presimulation": lambda: Simulation(
        end=6,
        steps=6,
        changes=FORMULAS,
        presimulation=SteadyState(preinit_changes={"k": 0.1}),
    ),
    "fold_steady_state_after": lambda: Simulation(
        end=6, times=[0, 2, 3, 4, 6, float("inf")], changes=FORMULAS
    ),
    "piecewise_steps": lambda: Simulation(end=6, changes=FORMULAS),
    "piecewise_times": lambda: Simulation(end=6, steps=12, changes=FORMULAS),
    "hctz_doses": lambda: Simulation(
        end=3 * 24 * 60,
        steps=200,
        changes=[Change([0, 1440, 2880], {"PODOSE_hctz": "PODOSE_hctz + 10"})],
    ),
    "rate_rule_c3": lambda: Simulation(
        end=6, steps=12, changes=[Change(1.5, {"k": "k * 1.3"})]
    ),
    "rate_rule_two_steps": lambda: Simulation(
        end=6,
        changes=[Change(1.5, {"k": "k * 1.3"}), Change(3.7, {"S2": "S2 + [S]"})],
    ),
    **{
        f"{name}_{output}": (
            lambda output=output: Simulation(
                end=6,
                steps=12 if output == "times" else None,
                changes=KIND_FORMULAS,
            )
        )
        for name in KINDS
        for output in ("steps", "times")
    },
    "mp_q3_mc1": lambda: Simulation.from_dict(FLOW["simulations"]["q3_mc1"]),
    "mp_q3_mc2": lambda: Simulation.from_dict(FLOW["simulations"]["q3_mc2"]),
}

#: Small folds on a prescribed output grid. The first step changed in 0.94.0.
GRID_CASES = tuple(
    name
    for name in CASES
    if name.startswith("fold_times_")
    or name.endswith("_times")
    or name in {"fold_presimulation", "fold_steady_state_after", "rate_rule_c3"}
)

#: the cases of the machine perfusion model, a second each
SLOW: Final[set[str]] = {"mp_q3_mc1", "mp_q3_mc2"}


def _cases() -> list[Any]:
    """Get the names of the cases as parameters, the slow ones marked."""
    return [
        pytest.param(name, marks=pytest.mark.slow) if name in SLOW else name
        for name in CASES
    ]


def _simulator(name: str) -> Simulator:
    """Get the simulator of a case."""
    if name.startswith("mp_"):
        return Simulator(**MACHINE_PERFUSION_SETTINGS)
    return Simulator()


#: how a case is simulated: with the chain where the fold is one, with the fold
#: which is no chain, and from the start (the executor cannot hand over the
#: state of the model, each segment integrated from the start of the plan).
#: Since sbmlsim-core#258 the segments of a fold which is no chain start at the
#: start of the plan as well, so `fold` and `start` take the same path and the
#: two differ only in the targets a chain would resume with
HOW: Final[tuple[str, ...]] = ("chain", "fold", "start")


def simulate(name: str, how: str = "chain") -> Any:
    """Simulate a case with the engine core, see `HOW`."""
    assert how in HOW
    source, selections = _source(name)
    simulator = _simulator(name)
    model = simulator.load(AbstractModel(source, selections=selections))
    with pytest.MonkeyPatch.context() as patch:
        if how == "start":
            patch.setattr(executor_core, "_direct_change", lambda event, symbols: None)
        if how != "chain":
            patch.setattr(SBMLModel, "resumes_exactly", lambda self: False)
        if how == "start":
            patch.setattr(executor_core, "_state_targets", lambda model: None)
        return simulator.simulate(model, CASES[name]())


def _sha256(values: np.ndarray) -> str:
    """Get the sha256 of the bytes of the doubles of an array, little endian."""
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").tobytes()
    ).hexdigest()


def _recorded(name: str, columns: list[str], values: np.ndarray) -> dict[str, Any]:
    """Get the record of a result: the columns it keeps, their values and the sha256."""
    kept = columns if not name.startswith("mp_") else MACHINE_PERFUSION_COLUMNS
    index = [columns.index(c) for c in kept]
    return {
        "columns": kept,
        "values": values[:, index].tolist(),
        "shape": list(values.shape),
        "sha256": _sha256(values),
    }


def record_case(name: str) -> dict[str, Any]:
    """Record the independent integration from the start for one fold."""
    result = simulate(name, "start")
    return _recorded(name, list(result.columns), np.asarray(result.values))


def record() -> dict[str, Any]:
    """Get the record of the cases from the start, see `_recorded`.

    The record is the result from the start, every segment of a fold
    integrated from the start of the plan and none resumed, so it never holds
    what a chain or a resume gives (`simulate(name, "start")`).
    """
    return {name: record_case(name) for name in CASES}


def _folded(name: str) -> Any:
    """Get the fold of the plan of a case, every segment simulated."""
    source, selections = _source(name)
    model = load_model(AbstractModel(source, selections=selections))
    assert isinstance(model, SBMLModel)
    plan = simulation_plan(model, CASES[name](), model_changes=False)
    return plan, executor_core._folded(plan, model, model.selections or ["time"])


def _bits(values: Any) -> np.ndarray:
    """Get the bits of the doubles of a result."""
    return np.ascontiguousarray(np.asarray(values, dtype=float)).view(np.uint64)


@pytest.mark.parametrize("name", _cases())
def test_a_chain_is_the_simulation_from_the_start_bitwise(name: str) -> None:
    """The result of the chain and of the fold is the one from the start, bitwise."""
    plan, fold = _folded(name)
    if any(fold.reads):
        assert fold.chain
        last = max(e.time for e, r in zip(plan.events, fold.reads, strict=True) if r)
        assert fold.planned()["start"] == last
    else:
        assert fold.planned()["start"] == plan.start
        assert any(change.get("forms") for change in fold.planned()["changes"])
    start = _bits(simulate(name, "start").values)
    for how in ("chain", "fold"):
        values = _bits(simulate(name, how).values)
        assert values.shape == start.shape, how
        assert np.array_equal(values, start), how


def test_a_species_which_stores_its_concentration_is_handed_over_as_it() -> None:
    """The resume sets the concentration of such a species, which it stores."""
    model = load_model(AbstractModel(sbml(CONCENTRATION_RATE_RULE)))
    assert isinstance(model, SBMLModel)
    assert model.stored_concentrations() == {"S"}
    targets = model.resume_targets()
    assert targets is not None
    assert "[S]" in targets
    assert "S" not in targets


@pytest.mark.parametrize("at", [k / 20 for k in range(10, 111)])
def test_the_counterexample_of_the_review_is_the_simulation_from_the_start(
    at: float,
) -> None:
    """A change of `k` at every 0.05 from 0.5 to 5.5 in the compartment of size 3.

    Resumed through the amount of `S`, the state after the change was one unit
    in the last place off at 2 of the 21 times of 0.25 apart (the review of
    the chain, ce3.py).
    """
    simulation = Simulation(end=6, steps=12, changes=[Change(at, {"k": "k * 1.3"})])
    simulator = Simulator()
    model = simulator.load(AbstractModel(sbml(CONCENTRATION_RATE_RULE)))
    chained = _bits(simulator.simulate(model, simulation).values)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SBMLModel, "resumes_exactly", lambda self: False)
        patch.setattr(executor_core, "_state_targets", lambda model: None)
        start = _bits(simulator.simulate(model, simulation).values)
    assert np.array_equal(chained, start)


def _check_record(name: str, columns: list[str], values: np.ndarray) -> None:
    """Check a result against the record of its case, see `tests/native.py`."""
    recorded = json.loads(RECORD.read_text(encoding="utf-8"))[name]
    if name in {"hctz_doses", "mp_q3_mc1", "mp_q3_mc2"}:
        native = native_oracles.read(f"fold_{name}")
        assert native["shape"] == recorded["shape"]
        assert native["columns"] == recorded["columns"]
        historical = np.asarray(recorded["values"])
        expected = np.asarray(native["values"])
        assert np.array_equal(
            expected[:, native["columns"].index("time")],
            historical[:, recorded["columns"].index("time")],
        )
        # A depleted oral dose approaches zero. Compare the
        # archives with one ULP of each column's scale at zero, while the
        # native hash below still checks every bit of every integrated value.
        floor = np.spacing(np.max(np.abs(historical), axis=0))
        if name == "hctz_doses":
            # the model of HCTZ takes the sparse solver, whose own steps
            # (sbmlsim-core 0.87.0, in place of KLU) keep every state within
            # its absolute tolerance of the historical record
            hctz = json.loads(
                (DATA / "scan_fixtures/multiple_dosing.json").read_text(
                    encoding="utf-8"
                )
            )
            floor = floor + np.array(
                [hctz_controls.state_atol(hctz, c) for c in recorded["columns"]]
            )
        assert np.all(
            np.abs(expected - historical) <= floor + NATIVE_RTOL * np.abs(historical)
        )
        recorded = native
    if name in GRID_CASES:
        # Check the historical trajectory at all requested times and, on
        # glibc, every bit against the C integration from the start.
        assert columns == recorded["columns"]
        historical = np.asarray(recorded["values"])
        np.testing.assert_array_equal(
            values[:, columns.index("time")], historical[:, columns.index("time")]
        )
        np.testing.assert_allclose(values, historical, rtol=NATIVE_RTOL, atol=1e-10)
        if GLIBC:
            assert _sha256(values) == native_oracles.read("fold_grid")[name]
        return
    assert list(values.shape) == recorded["shape"]
    if GLIBC:
        assert _sha256(values) == recorded["sha256"]
    index = [columns.index(c) for c in recorded["columns"]]
    if not GLIBC and name == "hctz_doses":
        hctz = json.loads(
            (DATA / "scan_fixtures/multiple_dosing.json").read_text(encoding="utf-8")
        )
        model = _simulator(name).load(AbstractModel(HCTZ_SBML))
        assert isinstance(model, SBMLModel)
        assert (
            model._request_tolerance()
            == hctz["request"]["settings"]["absolute_tolerance"]
        )
        expected = np.asarray(recorded["values"])
        for j, column in enumerate(recorded["columns"]):
            if column == "time":
                np.testing.assert_array_equal(values[:, index[j]], expected[:, j])
            else:
                np.testing.assert_allclose(
                    values[:, index[j]],
                    expected[:, j],
                    rtol=NATIVE_RTOL,
                    atol=hctz_controls.state_atol(hctz, column),
                )
        return
    assert native_close(values[:, index], np.asarray(recorded["values"], dtype=float))


@pytest.mark.parametrize("name", _cases())
def test_a_chain_is_the_record_before_it(name: str) -> None:
    """The result of the chain is the recorded result from the start."""
    result = simulate(name)
    _check_record(name, list(result.columns), np.asarray(result.values))


@pytest.mark.parametrize("name", _cases())
def test_the_scan_of_the_planner_is_the_record_before_the_chain(name: str) -> None:
    """A scan of the case, which the planner of sbmlsim-core folds, is the record.

    The planner folds a plan with the chain since sbmlsim-core#231 and
    integrated it from the start before: both are the record.
    """
    source, selections = _source(name)
    simulator = _simulator(name)
    model = simulator.load(AbstractModel(source, selections=selections))
    result = simulator.run(model, Scan(CASES[name](), []), progress=False)
    columns = list(simulate(name).columns)
    values = np.column_stack(
        [np.asarray(result.ds[c].values, dtype=float).ravel() for c in columns]
    )
    _check_record(name, columns, values)


@pytest.mark.parametrize(
    ("source", "simulation"),
    [
        # an event, whose trigger no change of the state carries
        (sbml(EVENT), Simulation(end=6, steps=6, changes=FORMULAS)),
        # a formula after the last output time, where the request from the
        # start ends
        (FOLD, Simulation(end=6, times=[0, 1, 2, 3], changes=FORMULAS)),
        # an output time within the resolution before a formula, which a
        # segment leaves out
        (FOLD, Simulation(end=6, times=[0, 2 - 1e-13, 3, 6], changes=FORMULAS)),
    ],
)
def test_a_fold_which_does_not_resume_exactly_is_no_chain(
    source: str | Path, simulation: Simulation
) -> None:
    """Such a fold integrates its plan and every segment from the start.

    A segment which resumed across an output time within the resolution
    before a formula ended a few units in the last place off the simulation
    from the start (sbmlsim-core#258), so the result is the one of the fold
    whose executor cannot hand over the state, bitwise.
    """
    model = load_model(AbstractModel(source))
    assert isinstance(model, SBMLModel)
    plan = simulation_plan(model, simulation, model_changes=False)
    fold = executor_core._folded(plan, model, model.selections or ["time"])
    assert not fold.chain
    assert fold.planned()["start"] == plan.start
    assert fold.resume is None
    simulator = Simulator()
    loaded = simulator.load(AbstractModel(source))
    result = _bits(simulator.simulate(loaded, simulation).values)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(executor_core, "_state_targets", lambda model: None)
        start = _bits(simulator.simulate(loaded, simulation).values)
    assert np.array_equal(result, start)


def test_the_forward_sensitivities_take_no_chain() -> None:
    """A request of the sensitivities is the one of the plan, which the engine refuses."""
    model = load_model(AbstractModel(FOLD))
    assert isinstance(model, SBMLModel)
    plan = simulation_plan(
        model, Simulation(end=6, changes=FORMULAS), model_changes=False
    )
    fold = executor_core._folded(plan, model, ["time", "C"], chain=False)
    assert not fold.chain
    assert fold.planned()["start"] == plan.start
