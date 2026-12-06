"""Write the oracle fixtures of the scans of the engine core.

    uv run python scripts/scan_fixtures.py --out /tmp/scan_fixtures

The planning of a scan (a `Simulation` or a `Scan` with observables to the
requests of the engine and back to a `ScanResult`) moved from python into the
crates of sbmlsim-core. The committed fixtures (`tests/data/scan_fixtures`,
`tests/data/units_corpus.json`, `tests/data/model_units` and their copies in
`testdata` of sbmlsim-core) are the frozen record of the python path of the
engine core which the planner replaced, the oracle the planner is tested
against: they are never written again. The script writes the fixtures of the
current code into `--out`, which `tests/simulator/test_scan_fixtures.py`
compares with the committed record by meaning. Every case below runs
`Simulator(engine="core", n_workers=1).run(...)` while the requests of
`simulation/1` which reach the engine are recorded, and writes one JSON file
per case into `--out`:

- `case`, `model` (the file name of the SBML in `models/`), `core_version` (the
  version of sbmlsim-core which wrote it) and `description`, the description
  `model/2` of the compiled model;
- `request`, the request `scan/1` which the planner reproduces: the scan
  (`Scan.to_dict()`), the observables (`to_dict()` of each), `keep`, the grid
  `time`, `on_error`, the block `points` (`[start, stop]`), the settings of the
  requests of `simulation/1` and the selections of the model;
- `engine_rounds`, every call of the engine in its order, one list of requests
  per call: a call of `simulate_many` of a batch executor of the model
  (`SBMLModel.batch_executor`) is one round with its requests, a call of
  `simulate` of an instance (`SBMLModel.instance`) a round of one;
- `result`, the arrays of the `ScanResult`: `sizes` (the dimensions of the
  dataset with their sizes, in their order), `dims` (the dimensions of the
  scan), `coords` and `variables` (each with its dimensions, its unit, and
  for a variable its shape and its values flattened in C order), `order`
  (the names of the coordinates and of the variables in the order of the
  dataset) and `attrs`; `null` for a
  case whose run raises;
- `error`, the type and the message of the error of a case whose run raises,
  else `null`;
- `repr`, the text of `repr(result)`, and for the case `tutorial_scan`
  `pandas`, the text of `result["pk.cmax"].round(1).to_pandas()`.

The JSON round trips every float exactly (the shortest repr of python), a NaN
is written as `null` and an infinity as the string `"inf"` or `"-inf"`; the
keys of every mapping are in the order python built it, since the order of
the mappings of a request is semantic (the targets of `preinit_changes` give
the order of the pre-initialization of the requests of the engine, the
simulations of a dimension the order of its points), the files end with a
newline and carry no time and no
absolute path, so a run writes the same bytes again (`tests/simulator/
test_scan_fixtures.py`). The SBML of every model is copied into `models/`.

The units corpus (the committed record `tests/data/units_corpus.json`) is the
factor of every unit expression sbmlsim uses to the root units of pint and its
dimensions, the root dimensions of pint with their exponents, computed by
`sbmlsim.units.ureg`: the units of the packaged and the test models, every
unit string of `docs/*.md` and `tests/` given to `Q(`, `.to(` or `unit=` which pint
reads, every unit of the requests and results of the fixtures (the long forms
of pint, `milligram`, `mole / meter ** 3`), and the forms of PK-DB and the
long names. A unit with an offset
(`degC`) converts no value by a factor and is left out, and so is a string
pint does not read, e.g. a unit id of a model. A numeric factor of an
expression (`ml/min/(1.73*m^2)`) is part of its factor.

The model units (the committed record `tests/data/model_units`) are the
units sbmlsim gives the entities of models, which the description `model/2` of
sbmlsim-core carries: one file `<model>.json` per model, its units
information as `RoadrunnerSBMLModel(...).uinfo` has it (`UnitsInformation.from_sbml_doc`
of the SBML the engine gets, a model below level 3 converted and a hierarchical
one flattened), `{entity: unit}` in its order with the key `time`, the
concentrations `[S]` and the empty unit of an entity without one. The models
are the packaged ones, every SBML of `tests/` and of `examples/` which the
model loads, each once by its content and in this order, at most
`MAX_MODEL_UNITS` (a file the model does not load is left out with a warning);
a model is named by the stem of its file, by its directory and its stem where
two models share a stem (`model_units_sources`). The order of the models is part
of the result: a unit definition whose expression is no unit of pint is named
by `UnitsInformation._define`, which defines it in the registry of the process,
so a model read after another one with a unit definition of the same id and
another unit names it `<id>_<n>`; sbmlsim-core names it as in a new process and
its test (`units_of_sbmlsim.rs`) pins the number of models.

The corpus and the model units are written into `--out` by default
(`units_corpus.json`, `model_units/`), into the file `--units` and the
directory `--model-units` where they are given, and only by a run of every
case, not by one of named cases. With `--core-testdata DIR` the fixtures and the models are
copied into `DIR` (`testdata/scan` of sbmlsim-core), the corpus into its
parent and the model units into `model_units/` of its parent, each with
`<model>.xml`, the SBML the engine gets; that was how the record was made, and
it is not made again.

The run is pinned to one worker: the requests do not depend on the threads of
the engine. Since the planner of sbmlsim-core runs the scans of the engine
core (`sbmlsim.simulator.scan_core`), the request is the one the package
builds (`scan_request`) and the rounds of the engine are the batches the
planner asks for (`recording`), so a fixture written again is a record of the
planner, which the fixtures of the python path it replaced pinned.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import re
import shutil
import sys
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from sbmlsim.simulator.scan_core import jsonable

if TYPE_CHECKING:
    from sbmlsim.simulator.simulator import OnError

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
#: the test models of the fixtures, the event model and the model of the folds
TEST_MODELS = ROOT / "tests" / "data" / "models"
#: the committed corpus, the frozen record
UNITS_CORPUS = ROOT / "tests" / "data" / "units_corpus.json"
#: the committed model units, the frozen record
MODEL_UNITS = ROOT / "tests" / "data" / "model_units"
#: the most models of the model units
MAX_MODEL_UNITS = 60
#: the selections of the HCTZ model in the cases without observables, which
#: keep the fixtures small
HCTZ_SELECTIONS = ["time", "[Cve_hctz]", "Aurine_hctz", "PODOSE_hctz"]
#: the unit expressions of the corpus besides the ones it collects
EXTRA_UNITS = (
    "ml/min/(1.73*m^2)",
    "micromol/(0.5*hr)",
    "milligram",
    "micromolar",
    "µM",
    "uM",
    "percent",
    "item",
    "none",
    "dimensionless",
)
#: a unit given to `Q(...)`, `.to(...)` or `unit=` in the docs and the tests
_UNIT_STRING = re.compile(
    r"""\bQ\([^"'\n]*?,\s*(["'])(?P<q>[^"'\n]+)\1\s*\)"""
    r"""|\.to\(\s*(["'])(?P<to>[^"'\n]+)\3"""
    r"""|\bunit=\s*(["'])(?P<unit>[^"'\n]+)\5"""
)


def auc_of_c(time: np.ndarray, values: dict[str, Any]) -> float:
    """Get the trapezoidal area under `[C]`, a custom value per simulation.

    Args:
        time: the time points of the simulation.
        values: the symbols of the observable to their values.

    Returns:
        The area.
    """
    return float(np.trapezoid(values["[C]"], time))


def doubled_c(time: np.ndarray, values: dict[str, Any]) -> np.ndarray:
    """Get twice `[C]`, a custom timecourse.

    Args:
        time: the time points of the simulation.
        values: the symbols of the observable to their values.

    Returns:
        The timecourse.
    """
    return 2.0 * np.asarray(values["[C]"])


@dataclass
class Case:
    """A case of the fixtures.

    Attributes:
        name: the name, the stem of its file.
        model: the SBML of the model.
        build: what gives the scan and the observables of the case.
        selections: the selections of the model, its own without.
        keep: the `keep` of the run.
        time: the grid of the run.
        on_error: the `on_error` of the run.
        points: the block of the run.
        fails: whether the run raises, whose error is the fixture then.
        extra: further keys of the fixture to what gives their value from the
            result of the run, e.g. the text of a table of pandas.
    """

    name: str
    model: Path
    build: Callable[[], tuple[Any, list[Any]]]
    selections: list[str] | None = None
    keep: list[str] | None = None
    time: Any = None
    on_error: OnError = "raise"
    points: range | None = None
    fails: bool = False
    extra: dict[str, Callable[[Any], Any]] = field(default_factory=dict)


def cases() -> list[Case]:
    """Get the cases of the fixtures."""
    from sbmlsim import Q
    from sbmlsim.resources import DEMO_SBML, HCTZ_SBML, REPRESSILATOR_SBML
    from sbmlsim.simulation import (
        PK,
        Change,
        Custom,
        Dimension,
        Formula,
        ObservableKind,
        Scan,
        Simulation,
        SteadyState,
    )

    events = TEST_MODELS / "scan_events.xml"
    fold = TEST_MODELS / "scan_fold.xml"

    def plain(simulation: Simulation, observables: Sequence[Any] = ()) -> Callable:
        return lambda: (simulation, list(observables))

    def hctz_dose() -> Simulation:
        return Simulation(
            time_unit="hr",
            end=24,
            changes=[Change(0, {"PODOSE_hctz": Q(25, "mg")})],
        )

    def hctz_observables() -> list[Any]:
        return [
            Formula("cp", "[Cve_hctz] * Mr_hctz", unit="ng/ml"),
            PK("pk", "cp", dose="PODOSE_hctz", route="oral"),
        ]

    def demo_scan() -> Scan:
        return Scan(
            Simulation(end=10, steps=10),
            [
                Dimension("vmax", values={"Vmax_bA": [1.0, 2.0, 5.0]}),
                Dimension(
                    "km",
                    values={"Km_A": Q([0.5, 1.0], "mol/m^3")},
                    labels=["low", "high"],
                ),
            ],
        )

    def tutorial() -> tuple[Any, list[Any]]:
        scan = Scan(
            hctz_dose(),
            [
                Dimension(
                    "dose",
                    values={"PODOSE_hctz": Q([12.5, 25, 50, 100], "mg")},
                    labels=["12.5 mg", "25 mg", "50 mg", "100 mg"],
                ),
                Dimension(
                    "renal",
                    values={"f_renal_function": [1.0, 0.5, 0.25]},
                    labels=["normal", "mild", "severe"],
                ),
            ],
        )
        return scan, hctz_observables()

    def pk_oral() -> tuple[Any, list[Any]]:
        scan = Scan(
            hctz_dose(),
            [Dimension("dose", values={"PODOSE_hctz": Q([10, 40], "mg")})],
        )
        observables = [
            *hctz_observables(),
            PK(
                "pkf",
                "[Cve_hctz]",
                dose=Q(25, "mg"),
                route="oral",
                parameters=["cmax", "tmax", "auc_inf_obs"],
            ),
        ]
        return scan, observables

    def failing() -> tuple[Any, list[Any]]:
        scan = Scan(
            Simulation(end=2, steps=10),
            [Dimension("blowup", values={"kb": [0.0, 2.0, 0.1]})],
        )
        return scan, []

    return [
        Case("steps_plain", REPRESSILATOR_SBML, plain(Simulation(end=10))),
        Case(
            "times_output",
            DEMO_SBML,
            plain(
                Simulation(
                    end=20,
                    times=[0, 1, 2.5, 5, 10, 20],
                    changes=[Change(5, {"Vmax_bA": 2.0})],
                )
            ),
        ),
        Case(
            "time_unit_hr_quantities",
            HCTZ_SBML,
            plain(
                Simulation(
                    time_unit="hr",
                    end=12,
                    times=Q([0, 30, 60, 120, 240, 480, 720], "min"),
                    preinit_changes={"BW": Q(70000, "g")},
                    changes=[Change(Q(0.5, "hr"), {"PODOSE_hctz": Q(25000, "µg")})],
                )
            ),
            selections=HCTZ_SELECTIONS,
        ),
        Case(
            "multiple_dosing",
            HCTZ_SBML,
            plain(
                Simulation(
                    time_unit="hr",
                    end=72,
                    changes=[Change([0, 24, 48], {"PODOSE_hctz": Q(25, "mg")})],
                )
            ),
            selections=HCTZ_SELECTIONS,
        ),
        Case(
            "preinit",
            DEMO_SBML,
            plain(
                Simulation(
                    end=10,
                    steps=10,
                    preinit_changes={
                        "Vmax_bA": 3.0,
                        "Vmax_bB": "2 * Vmax_bA",
                        "Km_A": Q(2, "mmol/l"),
                        "[e__A]": 2.0,
                    },
                )
            ),
        ),
        Case(
            "presimulation_steady_state",
            DEMO_SBML,
            plain(
                Simulation(
                    end=10,
                    steps=10,
                    presimulation=SteadyState(preinit_changes={"Vmax_bA": 2.0}),
                    changes=[Change(0, {"Vmax_bA": 5.0})],
                )
            ),
        ),
        Case(
            "steady_state_output",
            DEMO_SBML,
            plain(Simulation(end=10, times=[0, 5, 10, math.inf])),
        ),
        Case(
            "time_shift",
            DEMO_SBML,
            plain(Simulation(end=10, steps=10, time_shift=100)),
        ),
        Case(
            "negative_start",
            DEMO_SBML,
            plain(Simulation(start=-5, end=5, changes=[Change(0, {"Vmax_bA": 4.0})])),
        ),
        Case("scan_2d_values", DEMO_SBML, lambda: (demo_scan(), [])),
        Case(
            "scan_at",
            DEMO_SBML,
            lambda: (
                Scan(
                    Simulation(end=10),
                    [Dimension("pulse", values={"Vmax_bA": [1.0, 10.0]}, at=5)],
                ),
                [],
            ),
        ),
        Case(
            "scan_simulations",
            DEMO_SBML,
            lambda: (
                Scan(
                    Simulation(end=10, steps=10),
                    [
                        Dimension(
                            "protocol",
                            simulations={
                                "short": Simulation(end=5, steps=5),
                                "long": Simulation(
                                    end=10,
                                    steps=10,
                                    changes=[Change(5, {"Vmax_bA": 3.0})],
                                ),
                            },
                        )
                    ],
                ),
                [],
            ),
        ),
        Case(
            "fold_linear_form",
            DEMO_SBML,
            plain(
                Simulation(
                    end=10,
                    steps=10,
                    changes=[
                        Change([3, 6], {"Vmax_bA": "Vmax_bA + 1"}),
                        Change(6, {"[e__A]": "2 * [e__A]"}),
                    ],
                )
            ),
        ),
        Case(
            "fold_nonlinear",
            fold,
            lambda: (
                Scan(
                    Simulation(
                        end=6,
                        changes=[
                            Change(2, {"C": "[C] * [C] / 4"}),
                            Change(4, {"T": "T * [C]"}),
                        ],
                    ),
                    [Dimension("rate", values={"k": [0.1, 0.3]})],
                ),
                [],
            ),
        ),
        Case(
            "events_steps",
            events,
            plain(Simulation(end=10, changes=[Change(3, {"S": "[S] * [S] / 10"})])),
        ),
        Case(
            "events_times",
            events,
            plain(
                Simulation(
                    end=10,
                    times=np.linspace(0, 10, 21).tolist(),
                    changes=[
                        Change(5, {"dose": 8.0}),
                        Change(7, {"k": "k * [P] / 10"}),
                    ],
                )
            ),
        ),
        Case(
            "formula_reductions",
            DEMO_SBML,
            lambda: (
                Scan(
                    Simulation(end=10),
                    [Dimension("vmax", values={"Vmax_bA": [1.0, 2.0, 5.0]})],
                ),
                [
                    Formula("a_max", "max([e__A])", unit="mmol/l"),
                    Formula("a_mean", "mean([c__A])"),
                    Formula("b_at", "at([e__B], 5)"),
                    Formula("a_min", "min([c__A])"),
                    Formula("total", "[e__A] + [e__B]", unit="mol/m^3"),
                    Formula("ratio", "a_max / a_mean"),
                ],
            ),
        ),
        Case("pk_oral", HCTZ_SBML, pk_oral),
        Case(
            "keep_selections",
            DEMO_SBML,
            plain(Simulation(end=10, steps=10)),
            keep=["[e__A]", "v1"],
        ),
        Case(
            "time_grid",
            DEMO_SBML,
            lambda: (
                Scan(
                    Simulation(end=10, changes=[Change(5, {"Vmax_bA": 3.0})]),
                    [Dimension("vmax", values={"Vmax_bB": [1.0, 4.0]})],
                ),
                [],
            ),
            time=np.linspace(0, 10, 21),
        ),
        Case("failing_point", fold, failing, on_error="flag"),
        Case("failing_point_raise", fold, failing, fails=True),
        Case(
            "points_block",
            DEMO_SBML,
            lambda: (demo_scan(), []),
            points=range(1, 4),
        ),
        Case(
            "custom_observable",
            fold,
            lambda: (
                Scan(
                    Simulation(end=5, steps=10),
                    [Dimension("rate", values={"k": [0.1, 0.3]})],
                ),
                [
                    Custom("auc", auc_of_c, "dimensionless", symbols=["[C]"]),
                    Custom(
                        "twice",
                        doubled_c,
                        "dimensionless",
                        symbols=["[C]"],
                        kind=ObservableKind.TIMECOURSE,
                    ),
                ],
            ),
        ),
        Case(
            "tutorial_scan",
            HCTZ_SBML,
            tutorial,
            extra={
                "pandas": lambda result: {
                    "pk.cmax": str(result["pk.cmax"].round(1).to_pandas())
                }
            },
        ),
    ]


@contextmanager
def recording() -> Generator[list[list[Any]]]:
    """Record the requests which reach the engine, see the module.

    The run of the planner (`sbmlsim_core.scan.run`) is replaced by the same
    loop over the rounds of its planner (`sbmlsim_core.scan.Scan`) on a batch
    executor of the model, whose rounds of simulations are recorded.

    Yields:
        The rounds, one list of requests per batch of the engine.
    """
    from sbmlsim.simulator import plans

    planner = plans.planner()
    run = planner.run
    rounds: list[list[Any]] = []

    def recorded(
        request: dict[str, Any],
        model: Any,
        *,
        models: dict[str, Any] | None = None,
        threads: int | None = None,
        observe: Callable[[dict[str, Any]], Any] | None = None,
        on_batch: Callable[[int, int], None] | None = None,
        executor: Any | None = None,
    ) -> Any:
        if models:
            raise ValueError("The fixtures record no dimension of models.")
        scan = planner.Scan(request, model)
        # the executor of the caller, which it keeps, is used as it is and not
        # closed, as the run of the planner does
        with contextlib.ExitStack() as stack:
            batches = (
                stack.enter_context(model.batch_executor(threads=threads))
                if executor is None
                else executor
            )
            while True:
                kind, question = scan.ask()
                if kind == "simulate":
                    rounds.append(jsonable(list(question)))
                    scan.tell(batches.simulate_many(question))
                    if on_batch is not None:
                        on_batch(*scan.progress)
                elif kind == "observe":
                    if observe is None:
                        raise ValueError("The scan has observables of the host.")
                    scan.tell_observed(observe(question))
                else:
                    break
        return scan.result()

    planner.run = recorded
    try:
        yield rounds
    finally:
        planner.run = run


def result_dict(result: Any) -> dict[str, Any]:
    """Get the arrays of a `ScanResult` as JSON types, see the module.

    Args:
        result: the result.

    Returns:
        The sizes, dimensions, coordinates, variables, order and attributes.
    """
    ds = result.ds
    units = ds.attrs.get("units", {})
    return {
        "sizes": [[str(dim), int(size)] for dim, size in ds.sizes.items()],
        "dims": list(result.dims),
        "coords": {
            str(name): {
                "dims": [str(d) for d in coord.dims],
                "values": jsonable(coord.values.ravel()),
                "unit": units.get(str(name)),
            }
            for name, coord in ds.coords.items()
        },
        "variables": {
            str(name): {
                "dims": [str(d) for d in variable.dims],
                "shape": [int(n) for n in variable.shape],
                "unit": units.get(str(name)),
                "values": jsonable(np.asarray(variable.values, dtype=float).ravel()),
            }
            for name, variable in ds.data_vars.items()
        },
        "order": {
            "coords": [str(name) for name in ds.coords],
            "variables": [str(name) for name in ds.data_vars],
        },
        "attrs": jsonable(dict(ds.attrs)),
    }


def run_case(case: Case) -> tuple[dict[str, Any], Path]:
    """Run a case and get its fixture.

    Args:
        case: the case.

    Returns:
        The fixture and the SBML of its model.
    """
    from sbmlsim.engine import import_core
    from sbmlsim.model import AbstractModel
    from sbmlsim.simulator import Simulator
    from sbmlsim.simulator.scan_core import scan_request

    core = import_core()
    simulator = Simulator(n_workers=1)
    model: Any = simulator.load(AbstractModel(case.model, selections=case.selections))
    scan, observables = case.build()
    with recording() as rounds:
        try:
            result = simulator.run(
                model,
                scan,
                observables,
                time=case.time,
                keep=case.keep,
                on_error=case.on_error,
                progress=False,
                points=case.points,
            )
            error = None
        except Exception as err:
            if not case.fails:
                raise
            # the error of a failing case is its fixture
            result = None
            error = {"type": type(err).__name__, "message": str(err)}
    fixture: dict[str, Any] = {
        "case": case.name,
        "model": case.model.name,
        "core_version": core.__version__,
        "description": jsonable(model.description),
        "request": scan_request(
            model,
            scan,
            observables,
            time=case.time,
            keep=case.keep,
            on_error=case.on_error,
            points=case.points,
        ),
        "engine_rounds": rounds,
        "result": None if result is None else result_dict(result),
        "error": error,
        "repr": None if result is None else repr(result),
    }
    for key, extra in case.extra.items():
        fixture[key] = None if result is None else extra(result)
    return fixture, case.model


def dumps(data: Any) -> str:
    """Get the text of a JSON file of the fixtures, see the module."""
    return json.dumps(data, indent=1, allow_nan=False) + "\n"


def _unit_strings() -> set[str]:
    """Get the unit strings of `Q(`, `.to(` and `unit=` in the docs and the tests."""
    paths = [
        *sorted((ROOT / "docs").glob("*.md")),
        *sorted((ROOT / "tests").rglob("*.py")),
    ]
    found: set[str] = set()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        found.update(
            match.group("q") or match.group("to") or match.group("unit")
            for match in _UNIT_STRING.finditer(text)
        )
    return found


def _model_units(paths: Sequence[Path]) -> set[str]:
    """Get the unit expressions of models, see `UnitsInformation.from_sbml`."""
    from sbmlsim.units import UnitsInformation

    found: set[str] = set()
    for path in paths:
        uinfo = UnitsInformation.from_sbml(path)
        found.update(str(unit) for unit in uinfo.values() if unit)
        found.update(unit for unit in uinfo.unit_ids.values() if unit)
    return found


def fixture_units(value: Any) -> set[str]:
    """Get the unit strings of a fixture, the units of pint the planner reads.

    Args:
        value: the fixture, or a part of it.

    Returns:
        Every string of a key `unit` and every unit of the attribute `units`
        of its result, e.g. the long forms of pint of the values of a scan
        (`milligram`, `mole / meter ** 3`).
    """
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "unit" and isinstance(item, str) and item:
                found.add(item)
            elif key == "units" and isinstance(item, dict):
                found.update(u for u in item.values() if isinstance(u, str) and u)
            else:
                found |= fixture_units(item)
    elif isinstance(value, list):
        for item in value:
            found |= fixture_units(item)
    return found


def units_corpus(
    models: Sequence[Path], extra: set[str] | frozenset[str] = frozenset()
) -> list[dict[str, Any]]:
    """Get the units corpus, see the module.

    Args:
        models: the SBML of the models whose units the corpus has.
        extra: further unit strings, the ones of the fixtures.

    Returns:
        The entries, sorted by their expression.
    """
    from sbmlsim.units import ureg

    expressions = _model_units(models) | _unit_strings() | set(EXTRA_UNITS) | extra
    corpus: list[dict[str, Any]] = []
    for expression in sorted(expressions):
        try:
            try:
                quantity = ureg.Quantity(1, expression)
            except ValueError:
                # a numeric factor, the forms of PK-DB, is an expression of pint
                quantity = ureg(expression)
            if not quantity._is_multiplicative:
                # a unit with an offset converts no value by a factor
                continue
            root = quantity.to_root_units()
        except Exception:  # not a unit of pint, e.g. a unit id of a model
            continue
        corpus.append(
            {
                "expression": expression,
                "factor_to_root": jsonable(float(root.magnitude)),
                "dimensions": {
                    str(name): float(cast("float", exponent))
                    for name, exponent in sorted(root.dimensionality.items())
                },
            }
        )
    return corpus


def model_units_sources() -> list[Path]:
    """Get the SBML files of the model units, see the module."""
    from sbmlsim.resources import (
        DEMO_SBML,
        HCTZ_SBML,
        MIDAZOLAM_SBML,
        REPRESSILATOR_SBML,
    )

    # the models of the sampling and the fit fixtures and of the records of
    # roadrunner before the switch came after the record, which they are no
    # part of (`scripts/sampling_fixtures.py`, `scripts/fit_fixtures.py`,
    # `tests/data/before_switch`); the ICG models of the comparison of the
    # engines left the repository with the engines, and their records with them
    later = [
        ROOT / "tests" / "data" / "sampling_fixtures",
        ROOT / "tests" / "data" / "fit_fixtures",
        ROOT / "tests" / "data" / "before_switch",
    ]
    return [
        DEMO_SBML,
        HCTZ_SBML,
        MIDAZOLAM_SBML,
        REPRESSILATOR_SBML,
        *sorted(
            p
            for p in (ROOT / "tests").rglob("*.xml")
            if not any(p.is_relative_to(directory) for directory in later)
        ),
        *sorted((ROOT / "examples").rglob("*.xml")),
    ]


def model_units() -> dict[str, tuple[dict[str, str], str]]:
    """Get the model units, see the module.

    Returns:
        The name of every model to its units and the SBML the engine gets, in
        the order of `model_units_sources`.

    Raises:
        ValueError: for more models than `MAX_MODEL_UNITS`.
    """
    from sbmlsim.model import SBMLModel

    loaded: list[tuple[Path, dict[str, str], str]] = []
    seen: set[str] = set()
    for path in model_units_sources():
        content = path.read_text(encoding="utf-8")
        if content in seen:
            continue
        seen.add(content)
        # a file which is no model the simulator loads has no units; the messages of
        # its load are silenced, the reason it is left out is logged
        level = logging.getLogger().level
        logging.getLogger().setLevel(logging.CRITICAL)
        try:
            model: Any = SBMLModel(source=path)
        except Exception as err:
            model = err
        finally:
            logging.getLogger().setLevel(level)
        if isinstance(model, Exception):
            logger.warning(
                "The model units leave out '%s', which the model does not load: %s",
                path.relative_to(ROOT),
                model,
            )
            continue
        loaded.append((path, dict(model.uinfo.items()), model.sbml))
    if len(loaded) > MAX_MODEL_UNITS:
        raise ValueError(
            f"{len(loaded)} models have units, at most {MAX_MODEL_UNITS} are written."
        )
    stems: dict[str, int] = {}
    for path, _, _ in loaded:
        stems[path.stem] = stems.get(path.stem, 0) + 1
    written: dict[str, tuple[dict[str, str], str]] = {}
    for path, units, sbml in loaded:
        name = path.stem if stems[path.stem] == 1 else f"{path.parent.name}_{path.stem}"
        written[name] = (units, sbml)
    return written


def write_model_units(
    directory: Path, core_directory: Path | None = None
) -> list[Path]:
    """Write the model units into a directory, see the module.

    Args:
        directory: the directory, which gets `<model>.json` per model.
        core_directory: a directory which gets a copy of every file and
            `<model>.xml`, the SBML of the model the engine gets.

    Returns:
        The files written into `directory`.
    """
    directory.mkdir(parents=True, exist_ok=True)
    if core_directory is not None:
        core_directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, (units, sbml) in model_units().items():
        path = directory / f"{name}.json"
        path.write_text(dumps(units), encoding="utf-8")
        written.append(path)
        if core_directory is not None:
            shutil.copyfile(path, core_directory / path.name)
            (core_directory / f"{name}.xml").write_text(sbml, encoding="utf-8")
    return written


def write(
    out: Path,
    units: Path,
    core_testdata: Path | None = None,
    names: Sequence[str] | None = None,
    model_units_dir: Path | None = None,
) -> list[Path]:
    """Write the fixtures, the models, the units corpus and the model units.

    See the module.

    Args:
        out: the directory of the fixtures.
        units: the file of the units corpus.
        core_testdata: the directory of the fixtures of sbmlsim-core, which
            gets a copy of every file, the corpus in its parent and the model
            units with their SBML in `model_units/` of its parent.
        names: the cases to write, every case by default.
        model_units_dir: the directory of the model units, written only for
            every case, not at all without.

    Returns:
        The files written into `out`, the corpus and the model units.

    Raises:
        ValueError: for a name which is no case.
    """
    selected = [c for c in cases() if names is None or c.name in names]
    unknown = sorted(set(names or ()) - {c.name for c in selected})
    if unknown:
        raise ValueError(
            f"No cases {unknown}, the cases are {[c.name for c in cases()]}."
        )
    models_dir = out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    models: dict[str, Path] = {}
    units_of_fixtures: set[str] = set()
    for case in selected:
        fixture, model = run_case(case)
        units_of_fixtures |= fixture_units(fixture)
        path = out / f"{case.name}.json"
        path.write_text(dumps(fixture), encoding="utf-8")
        written.append(path)
        models[model.name] = model
    for name, source in sorted(models.items()):
        target = models_dir / name
        shutil.copyfile(source, target)
        written.append(target)
    if names is None:
        from sbmlsim.resources import (
            DEMO_SBML,
            HCTZ_SBML,
            MIDAZOLAM_SBML,
            REPRESSILATOR_SBML,
        )

        sbml = [DEMO_SBML, HCTZ_SBML, MIDAZOLAM_SBML, REPRESSILATOR_SBML]
        sbml += sorted(TEST_MODELS.glob("*.xml"))
        units.parent.mkdir(parents=True, exist_ok=True)
        corpus = units_corpus(sbml, units_of_fixtures)
        units.write_text(dumps(corpus), encoding="utf-8")
        written.append(units)
    unit_files: list[Path] = []
    if names is None and model_units_dir is not None:
        unit_files = write_model_units(
            model_units_dir,
            None if core_testdata is None else core_testdata.parent / "model_units",
        )
    if core_testdata is not None:
        (core_testdata / "models").mkdir(parents=True, exist_ok=True)
        for path in written:
            if path == units:
                shutil.copyfile(path, core_testdata.parent / units.name)
            else:
                shutil.copyfile(path, core_testdata / path.relative_to(out))
    return written + unit_files


def main(argv: Sequence[str] | None = None) -> int:
    """Write the fixtures, see the module.

    Args:
        argv: the arguments, the ones of the command line by default.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--units", type=Path, default=None)
    parser.add_argument("--model-units", type=Path, default=None)
    parser.add_argument("--core-testdata", type=Path, default=None)
    parser.add_argument("cases", nargs="*", help="the cases, every case without")
    args = parser.parse_args(argv)
    written = write(
        args.out,
        args.out / UNITS_CORPUS.name if args.units is None else args.units,
        None if args.core_testdata is None else args.core_testdata.expanduser(),
        args.cases or None,
        args.out / MODEL_UNITS.name if args.model_units is None else args.model_units,
    )
    for path in written:
        print(f"{path.stat().st_size:>9}  {path}")
    return 0


if __name__ == "__main__":
    # the functions of the custom observables are named by their module, which
    # is `scripts.scan_fixtures` and not `__main__` however the script runs
    sys.path.insert(0, str(ROOT))
    from scripts import scan_fixtures

    sys.exit(scan_fixtures.main())
