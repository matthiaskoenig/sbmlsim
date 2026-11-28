"""The plans sbmlsim-core compiles are the plans of the compiler of sbmlsim.

Every engine runs the plans `sbmlsim_core.scan.compile_plans` compiles, see
`sbmlsim.simulator.plans`. sbmlsim compiled them in python before
(`compile_simulation` of `sbmlsim.simulator.plan`, deleted when the planner of
sbmlsim-core replaced it); the plans that compiler gave for the cases of this
module are recorded in `tests/data/plans/python_plans.json` (every number by
its bits), the frozen oracle the plans of sbmlsim-core are compared with,
field by field. The cases are every fixture of the scans of the engine core
(`scripts/scan_fixtures.py`) on roadrunner and a set of simulations of every
packaged model (output steps and times, changes, quantities in other units, a
steady state before the start and after the end, a shift of the time, a
negative start), as plans, values of dimensions and times of dimensions with
`at`. The recording is never written again from sbmlsim-core.
"""

from __future__ import annotations

import functools
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim import Q
from sbmlsim.model.model_sbml import SBMLModel, load_model
from sbmlsim.resources import DEMO_SBML, HCTZ_SBML, MIDAZOLAM_SBML, REPRESSILATOR_SBML
from sbmlsim.simulation import Change, Dimension, Scan, Simulation, SteadyState
from sbmlsim.simulator.plan import Assignment, Plan, SteadyStatePlan
from sbmlsim.simulator.plans import CompiledScan, compile_scan

pytest.importorskip("sbmlsim_core")

RECORDED = Path(__file__).parents[1] / "data" / "plans" / "python_plans.json"

#: the packaged models
MODELS = {
    "repressilator": REPRESSILATOR_SBML,
    "demo": DEMO_SBML,
    "midazolam": MIDAZOLAM_SBML,
    "hctz": HCTZ_SBML,
}


def bits(x: float) -> str:
    """Get the bits of a double as hex, so `-0.0`, `NaN` and the last bit count."""
    return struct.pack("<d", float(x)).hex()


def assignment_key(a: Assignment) -> list[Any]:
    """Get an assignment with its number by its bits."""
    return [
        a.target,
        str(a.kind),
        None if a.value is None else bits(a.value),
        a.formula,
    ]


def steady_key(s: SteadyStatePlan | None) -> list[Any] | None:
    """Get a steady state with its numbers by their bits."""
    if s is None:
        return None
    return [
        [assignment_key(a) for a in s.preinit],
        bits(s.absolute_tolerance),
        bits(s.relative_tolerance),
        bits(s.max_time),
    ]


def plan_key(p: Plan) -> dict[str, Any]:
    """Get every field of a plan with its numbers by their bits."""
    return {
        "start": bits(p.start),
        "end": bits(p.end),
        "time_shift": bits(p.time_shift),
        "preinit": [assignment_key(a) for a in p.preinit],
        "events": [
            [bits(e.time), [assignment_key(a) for a in e.assignments]] for e in p.events
        ],
        "steady_state": steady_key(p.steady_state),
        "output": str(p.output),
        "times": [bits(t) for t in p.times],
        "steady_state_output": steady_key(p.steady_state_output),
    }


def compiled_key(
    plans: dict[tuple[int, int], Plan],
    vectors: list[list[dict[str, np.ndarray]]],
    at_times: dict[tuple[int, int], list[float | None]],
) -> dict[str, Any]:
    """Get a compiled scan with its numbers by their bits."""
    return {
        "plans": {f"{s},{m}": plan_key(plan) for (s, m), plan in plans.items()},
        "vectors": [
            [
                {
                    target: [bits(v) for v in np.asarray(values)]
                    for target, values in d.items()
                }
                for d in of_model
            ]
            for of_model in vectors
        ],
        "at": {
            f"{s},{m}": [None if t is None else bits(t) for t in times]
            for (s, m), times in at_times.items()
        },
    }


def _settable(model: SBMLModel, ids: list[str], with_unit: bool) -> str | None:
    """Get the first id a change sets, with a unit if asked for."""
    for target in ids:
        try:
            model.symbols.kind(target)
        except ValueError:
            continue
        if with_unit and not model.uinfo.get(target):
            continue
        return target
    return None


def model_cases(name: str) -> list[tuple[str, Scan]]:
    """Get the simulations and scans of a packaged model."""
    model = load_model(MODELS[name], "roadrunner")
    symbols = model.symbols
    parameter = _settable(model, sorted(symbols.parameters), with_unit=False)
    species = _settable(model, sorted(symbols.species), with_unit=False)
    compartment = _settable(model, sorted(symbols.compartments), with_unit=False)
    assert parameter and species and compartment
    unit = model.uinfo.get(f"[{species}]")
    time_unit = model.uinfo.get("time") or None
    cases: list[tuple[str, Scan]] = [
        ("steps", Scan(Simulation(end=100.0, steps=7))),
        (
            "times",
            Scan(
                Simulation(
                    end=10.0, times=[0.0, 1.0, 1.0 + 1e-12, 3.3, 10.0, float("inf")]
                )
            ),
        ),
        (
            "changes",
            Scan(
                Simulation(
                    end=50.0,
                    preinit_changes={parameter: 2.5, f"[{species}]": 0.25},
                    changes=[
                        Change(times=[0.0, 10.0, 20.0], values={species: 1.0}),
                        Change(times=10.0, values={compartment: f"{compartment} * 2"}),
                        Change(times=35.5, values={f"[{species}]": f"{parameter} + 1"}),
                    ],
                    steps=10,
                )
            ),
        ),
        (
            "steady_state",
            Scan(
                Simulation(
                    start=-5.0,
                    end=5.0,
                    presimulation=SteadyState(
                        preinit_changes={parameter: 0.5}, max_time=1e4
                    ),
                    times=[-5.0, 0.0, 5.0],
                    time_shift=2.0,
                )
            ),
        ),
        (
            "nan",
            Scan(Simulation(end=1.0, preinit_changes={parameter: float("nan")})),
        ),
        (
            "infinite",
            Scan(
                Simulation(
                    end=10.0,
                    steps=2,
                    preinit_changes={parameter: float("inf")},
                    changes=[
                        Change(5.0, {parameter: float("-inf")}),
                        Change(7.5, {parameter: float("nan")}),
                    ],
                )
            ),
        ),
        (
            "values",
            Scan(
                Simulation(end=20.0, steps=4),
                [
                    Dimension("a", values={parameter: [0.5, 1.0, 2.0]}),
                    Dimension("b", values={species: [0.0, 3.0]}, at=10.0),
                ],
            ),
        ),
    ]
    if time_unit is not None and unit:
        cases.append(
            (
                "quantities",
                Scan(
                    Simulation(
                        time_unit="s",
                        end=Q(2.0, "hr"),
                        preinit_changes={
                            f"[{species}]": Q(3.0, unit).to_base_units() * 1000
                        },
                        changes=[
                            Change(
                                times=[Q(30.0, "min"), 600.0],
                                values={f"[{species}]": Q(1.5, unit)},
                            )
                        ],
                        times=[Q(0.5, "hr"), 600.0, 7200.0],
                    ),
                    [
                        Dimension(
                            "d",
                            values={
                                f"[{species}]": Q(
                                    np.array([1.0, 2.0, 1 / 3]), unit
                                ).to_base_units()
                            },
                            at=Q(10.0, "min"),
                        )
                    ],
                ),
            )
        )
    return cases


def fixture_cases() -> list[tuple[str, Path, Scan, list[str] | None]]:
    """Get the scans of the fixtures of the engine core."""
    from scripts import scan_fixtures

    out = []
    for case in scan_fixtures.cases():
        scan, _ = case.build()
        out.append((case.name, case.model, Scan.of(scan), case.selections))
    return out


@functools.cache
def _fixture_cases() -> dict[str, tuple[Path, Scan, list[str] | None]]:
    """Get the fixture cases by their name."""
    return {name: (path, scan, sel) for name, path, scan, sel in fixture_cases()}


@functools.cache
def _model_cases(model: str) -> dict[str, Scan]:
    """Get the cases of a packaged model by their name."""
    return dict(model_cases(model))


def case_ids() -> list[str]:
    """Get the id of every case, which loads every model."""
    return [f"fixture/{name}" for name in _fixture_cases()] + [
        f"{model}/{name}" for model in MODELS for name in _model_cases(model)
    ]


def case_of(case: str) -> tuple[SBMLModel, Scan]:
    """Get the model and the scan of a case by its id."""
    kind, name = case.split("/", 1)
    if kind == "fixture":
        path, scan, selections = _fixture_cases()[name]
        if selections is None:
            return load_model(path, "roadrunner"), scan
        return _with_selections(path, selections), scan
    return load_model(MODELS[kind], "roadrunner"), _model_cases(kind)[name]


def _with_selections(path: Path, selections: list[str]) -> SBMLModel:
    """Load a model with selections."""
    from sbmlsim.model import AbstractModel

    return load_model(AbstractModel(path, selections=selections), "roadrunner")


def rust_key(model: SBMLModel, scan: Scan) -> dict[str, Any]:
    """Get the plans of sbmlsim-core of a case."""
    compiled: CompiledScan = compile_scan(scan, [model])
    return compiled_key(compiled.plans, compiled.vectors, compiled.at_times)


@functools.cache
def recorded() -> dict[str, Any]:
    """Get the recorded plans of the compiler of sbmlsim."""
    return json.loads(RECORDED.read_text(encoding="utf-8"))


def test_every_case_is_recorded() -> None:
    assert sorted(recorded()) == sorted(case_ids())


#: the ids of the recorded cases, read at collection without loading a model
RECORDED_IDS = sorted(json.loads(RECORDED.read_text(encoding="utf-8")))


@pytest.mark.parametrize("case", RECORDED_IDS, ids=RECORDED_IDS)
def test_rust_plans_equal_python_plans(case: str) -> None:
    model, scan = case_of(case)
    assert rust_key(model, scan) == recorded()[case]


def test_a_model_sbmlsim_core_refuses_names_the_engine_of_the_run() -> None:
    """A model the compiler of sbmlsim-core refuses runs on no engine.

    roadrunner loads a model which draws from a distribution of `distrib`, but
    sbmlsim-core compiles the plans of every engine and refuses it, which the
    error says with the engine whose run needed the plan.
    """
    from sbmlsim.engine import UnsupportedModelError
    from sbmlsim.model import AbstractModel
    from sbmlsim.simulator import Simulator
    from tests.model.test_model_core import DRAWN

    simulator = Simulator(engine="roadrunner")
    model = simulator.load(AbstractModel(source=DRAWN))
    message = (
        r"^roadrunner cannot run the model 'drawn': sbmlsim-core, which compiles the "
        r"plans of every engine, refuses the model: .*distrib/normal"
    )
    with pytest.raises(UnsupportedModelError, match=message):
        simulator.simulate(model, Simulation(end=1, steps=2))
    with pytest.raises(UnsupportedModelError, match=message):
        simulator.run(model, Scan(Simulation(end=1, steps=2)))
