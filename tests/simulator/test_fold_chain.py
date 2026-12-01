"""The fold of the engine core is a chain: its segments resume up to the end.

A plan whose formulas at changes read the state of the model is folded by the
executor of the engine core (`_Fold` of `sbmlsim.simulator.executor_core`) and
by the planner of sbmlsim-core: a segment per such change reads the state the
formula is evaluated with. Where a request which resumes from the state after
a change continues exactly as the request from the start does past it
(`CoreSBMLModel.resumes_exactly`), the request of the plan resumes from the
state after the last formula as well and the output is the rows of the
segments followed by its own, so the plan is integrated once instead of once
to every formula and once more from the start.

The result is the one of the fold before the chain bitwise: every case is
simulated with the chain and without it (the model reported as one which does
not resume), and against `tests/data/fold_chain_record.json`, the results of
the cases recorded by sbmlsim 0.59.7 before the chain (written by
`scripts/fold_chain_record.py`, compared by the rule of `tests/native.py`).
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

pytest.importorskip("sbmlsim_core")

from sbmlsim.engine import Engine
from sbmlsim.model import AbstractModel, load_model
from sbmlsim.model.model_core import CoreSBMLModel
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import Change, Scan, Simulation, SteadyState
from sbmlsim.simulator import IntegratorSettings, Simulator, executor_core
from sbmlsim.simulator.plans import simulation_plan
from tests.native import GLIBC, native_close
from tests.simulator.models import sbml

DATA: Final[Path] = Path(__file__).parents[1] / "data"
#: the record of the results before the chain
RECORD: Final[Path] = DATA / "fold_chain_record.json"
#: the model of the fold fixtures of the scans, `C -> T` at the rate `k C c`
FOLD: Final[Path] = DATA / "models" / "scan_fold.xml"
#: the machine perfusion model of pkdb_models of the benchmark, 919 states
MACHINE_PERFUSION: Final[Path] = (
    Path(__file__).parents[2]
    / "benchmarks"
    / "models"
    / "machine_perfusion_liver_flat.xml"
)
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
        return MACHINE_PERFUSION, list(FLOW["selections"])
    if name.startswith("hctz"):
        return HCTZ_SBML, HCTZ_SELECTIONS
    if name.startswith("piecewise"):
        return sbml(PIECEWISE), None
    return FOLD, None


#: the simulations of the cases, which every fold resumes up to its end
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
    "mp_q3_mc1": lambda: Simulation.from_dict(FLOW["simulations"]["q3_mc1"]),
    "mp_q3_mc2": lambda: Simulation.from_dict(FLOW["simulations"]["q3_mc2"]),
}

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
        return Simulator(engine="core", **MACHINE_PERFUSION_SETTINGS)
    return Simulator(engine="core")


def simulate(name: str, *, chain: bool = True) -> Any:
    """Simulate a case with the engine core, without the chain for `chain=False`."""
    source, selections = _source(name)
    simulator = _simulator(name)
    model = simulator.load(AbstractModel(source, selections=selections))
    if not chain:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(CoreSBMLModel, "resumes_exactly", lambda self: False)
            return simulator.simulate(model, CASES[name]())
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


def record() -> dict[str, Any]:
    """Get the record of the cases, see `_recorded`."""
    out: dict[str, Any] = {}
    for name in CASES:
        result = simulate(name)
        out[name] = _recorded(name, list(result.columns), np.asarray(result.values))
    return out


def _folded(name: str) -> Any:
    """Get the fold of the plan of a case, every segment simulated."""
    source, selections = _source(name)
    model = load_model(AbstractModel(source, selections=selections), Engine.CORE)
    assert isinstance(model, CoreSBMLModel)
    plan = simulation_plan(model, CASES[name](), model_changes=False)
    return plan, executor_core._folded(plan, model, model.selections or ["time"])


@pytest.mark.parametrize("name", _cases())
def test_a_chain_is_the_fold_before_it_bitwise(name: str) -> None:
    """The result of the chain is the one of the fold from the start, bitwise."""
    plan, fold = _folded(name)
    assert fold.chain
    last = max(e.time for e, r in zip(plan.events, fold.reads, strict=True) if r)
    assert fold.planned()["start"] == last
    chained = np.asarray(simulate(name).values)
    folded = np.asarray(simulate(name, chain=False).values)
    assert chained.shape == folded.shape
    assert np.array_equal(chained.view(np.uint64), folded.view(np.uint64))


def _check_record(name: str, columns: list[str], values: np.ndarray) -> None:
    """Check a result against the record of its case, see `tests/native.py`."""
    recorded = json.loads(RECORD.read_text(encoding="utf-8"))[name]
    assert list(values.shape) == recorded["shape"]
    if GLIBC:
        assert _sha256(values) == recorded["sha256"]
    index = [columns.index(c) for c in recorded["columns"]]
    assert native_close(values[:, index], np.asarray(recorded["values"], dtype=float))


@pytest.mark.parametrize("name", _cases())
def test_a_chain_is_the_record_before_it(name: str) -> None:
    """The result of the chain is the recorded result of sbmlsim before it."""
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
    """Such a fold integrates its plan from the start, as before the chain."""
    model = load_model(AbstractModel(source), Engine.CORE)
    assert isinstance(model, CoreSBMLModel)
    plan = simulation_plan(model, simulation, model_changes=False)
    fold = executor_core._folded(plan, model, model.selections or ["time"])
    assert not fold.chain
    assert fold.planned()["start"] == plan.start


def test_the_forward_sensitivities_take_no_chain() -> None:
    """A request of the sensitivities is the one of the plan, which the engine refuses."""
    model = load_model(AbstractModel(FOLD), Engine.CORE)
    assert isinstance(model, CoreSBMLModel)
    plan = simulation_plan(
        model, Simulation(end=6, changes=FORMULAS), model_changes=False
    )
    fold = executor_core._folded(plan, model, ["time", "C"], chain=False)
    assert not fold.chain
    assert fold.planned()["start"] == plan.start
