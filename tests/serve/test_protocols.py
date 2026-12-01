"""Changes of formulas, protocols of changes and converted readouts of a panel.

The demo `examples.panels.protocols` is the toy lobule with the medium changes
of a protocol a reader picks: changes of a formula over the state and a knob
(`PanelChange.formula`), changes of a state of a choice knob
(`PanelChange.at`), a readout of a map in a converted unit
(`MapReadout.conversion`) and the live figure of an experiment whose
simulations change the medium by formulas.

The recipe of the bundle is run here as a page runs it, with the requests of
the contract `simulation/1` of the engine core (`_engine_curves`), the forms of
the changes of formulas evaluated by the engine from its state, so the tests
show that the browser path answers the service to the bit.
"""

import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from examples.panels.protocols import (
    FRACTION,
    MEDIUM,
    PROJECT,
    PROTOCOL_MAP,
    ZONES_PANEL,
)
from sbmlsim.data import to_quantity
from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.panel import (
    LinearConversion,
    PanelChange,
    PanelCurve,
    PanelSimulation,
    live_from_payload,
    panel_from_payload,
    panel_payload,
)
from sbmlsim.serve.app import create_app
from sbmlsim.serve.export import BUNDLE_FILE, export_bundles
from sbmlsim.serve.runner import ModelEntry, ModelRegistry, PanelRunner, point_changes
from sbmlsim.simulation import Change, Scan, Simulation
from tests.serve.recipes import binding_values

#: the routes of the demo
BASE = "/api/models/protocols"
PANEL = f"{BASE}/panels/medium_zones"
MAP = f"{BASE}/maps/medium_map"
FIGURE = f"{BASE}/figures/medium_figure"


def _registry(project: Any = PROJECT) -> ModelRegistry:
    """Get the registry of the model `protocols` of a project."""
    return ModelRegistry(
        {"protocols": ModelEntry(id="protocols", project=project, title=project.title)}
    )


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Get a client of the service of the demo."""
    with TestClient(create_app(ModelRegistry.of({"protocols": _REFERENCE}))) as client:
        yield client


#: the reference of the demo
_REFERENCE = "examples.panels.protocols:PROJECT"


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get the directory of the bundle of the demo."""
    out = tmp_path_factory.mktemp("bundle")
    export_bundles(ModelRegistry.of({"protocols": _REFERENCE}), out)
    return out / "protocols"


@pytest.fixture(scope="module")
def bundle(exported: Path) -> dict[str, Any]:
    """Get the content of the bundle of the demo."""
    return json.loads((exported / BUNDLE_FILE).read_text(encoding="utf-8"))


def test_a_change_of_a_formula_round_trips_through_its_payload() -> None:
    """A change of a formula and of a state dumps its fields, one of a number its old ones."""
    payload = panel_payload(ZONES_PANEL)
    changes = payload["simulation"]["changes"]
    assert changes[0] == {
        "time": 60.0,
        "target": "[O2_z1]",
        "formula": "(1 - fraction)*[O2_z1] + fraction*O2_in",
        "at": {"medium": 1.0},
    }
    assert panel_from_payload(payload) == ZONES_PANEL
    plain = PanelChange(time=1.0, target="k", value=2.0)
    assert plain.model_dump(mode="json") == {"time": 1.0, "target": "k", "value": 2.0}


def test_a_change_has_a_value_or_a_formula() -> None:
    with pytest.raises(ValueError, match="no value and no formula"):
        PanelChange(time=1.0, target="k")
    with pytest.raises(ValueError, match="both a value and a formula"):
        PanelChange(time=1.0, target="k", value=1.0, formula="k + 1")


def test_two_changes_of_one_target_and_time_belong_to_different_states() -> None:
    """Two changes of one target at one time are refused unless no state runs both."""
    first = PanelChange(time=1.0, target="k", value=1.0, at={"m": 1.0})
    PanelSimulation(
        end=2.0, changes=(first, first.model_copy(update={"at": {"m": 2.0}}))
    )
    for other in (None, {"m": 1.0}, {"n": 1.0}):
        with pytest.raises(ValueError, match=r"twice at the time 1\.0"):
            PanelSimulation(
                end=2.0, changes=(first, first.model_copy(update={"at": other}))
            )


def test_a_change_belongs_to_a_state_of_a_choice_of_the_panel() -> None:
    """The state of a change is a choice of a knob of the panel, as the one of a series."""
    change = PanelChange(time=60.0, target="Q", value=1e-3, at={"medium": 3.0})
    with pytest.raises(ValueError, match="none of its choices"):
        _with_changes(change).model_validate(_with_changes(change).model_dump())
    other = change.model_copy(update={"at": {"x": 1.0}})
    with pytest.raises(ValueError, match="does not declare"):
        _with_changes(other).model_validate(_with_changes(other).model_dump())
    flow = change.model_copy(update={"at": {"flow": 1.0}})
    with pytest.raises(ValueError, match="without stops"):
        _with_changes(flow).model_validate(_with_changes(flow).model_dump())


def test_a_state_runs_its_changes_with_its_knobs_as_numbers() -> None:
    """The changes of a state are the ones of its choice, a knob in a formula its number."""
    state = {"flow": 1.0, "medium": 2.0, "fraction": 0.75}
    changes = point_changes(ZONES_PANEL, state)
    assert sorted({time for time, _, _ in changes}) == [40.0, 80.0]
    assert changes[0] == (40.0, "[O2_z1]", "(1 - (0.75))*[O2_z1] + (0.75)*O2_in")
    assert point_changes(ZONES_PANEL, {**state, "medium": 0.0}) == ()


def test_a_change_of_a_formula_is_the_change_of_the_experiment(
    client: TestClient,
) -> None:
    """A protocol of a panel runs as a simulation of its formulas runs, to the bit."""
    served = client.post(
        f"{PANEL}/simulate", json={"values": {"medium": 1.0, "fraction": 0.5}}
    ).json()
    simulator = PROJECT.simulator.simulator(n_workers=1)
    model = simulator.load(PROJECT.variant_path("lobule"))
    values = {f"[O2_z{k}]": f"(1 - 0.5)*[O2_z{k}] + 0.5*O2_in" for k in range(1, 21)}
    times = sorted({*np.linspace(0.0, 120.0, 121).tolist(), 40.0, 60.0, 80.0})
    result = simulator.run(
        model,
        Scan(
            Simulation(
                end=120.0,
                preinit_changes={"Q": 1e-3},
                changes=[Change(times=60.0, values=values)],
                times=times,
            )
        ),
        keep=["[O2_z20]"],
        progress=False,
    )
    expected = np.asarray(result.ds["[O2_z20]"].values, dtype=float)
    served_values = np.asarray(served["curves"]["[O2_z20]"][0], dtype=float)
    # the times of the other protocols are rows of the panel, each twice: the
    # row of a time without a change of the state is its two rows
    x = served["x"]
    assert [time for time in x if x.count(time) == 2] == [40.0] * 2 + [60.0] * 2 + [
        80.0
    ] * 2
    single = [
        k for k, time in enumerate(x) if time not in (40.0, 80.0) or x[k - 1] != time
    ]
    assert np.array_equal(served_values[single], expected)


def test_a_scan_of_the_protocol_answers_every_protocol_alone(
    client: TestClient,
) -> None:
    """A grid over the choices of the protocol is the requests of its choices, to the bit."""
    grid = client.post(
        f"{PANEL}/simulate", json={"values": {}, "grid": {"medium": [0.0, 1.0, 2.0]}}
    ).json()
    for k, choice in enumerate((0.0, 1.0, 2.0)):
        alone = client.post(
            f"{PANEL}/simulate", json={"values": {"medium": choice}}
        ).json()
        assert alone["x"] == grid["x"]
        for curve, rows in alone["curves"].items():
            assert rows[0] == grid["curves"][curve][k]
    # at 60 min only the protocol of one change changes the oxygen
    sixty = [k for k, time in enumerate(grid["x"]) if time == 60.0]
    pairs = [[grid["curves"]["[O2_z20]"][p][k] for k in sixty] for p in range(3)]
    assert pairs[0][0] == pairs[0][1]
    assert pairs[1][1] > 10 * pairs[1][0]
    assert pairs[2][0] == pairs[2][1]


def test_a_converted_readout_is_delivered_in_its_unit(client: TestClient) -> None:
    """The ATP loss is `100 * (1 - [ATP] / 2 mM)` in `%`, its zone curves alike."""
    served = client.post(f"{MAP}/simulate", json={"values": {}}).json()
    assert served["units"]["[ATP_z1]"] == "%"
    # the ATP starts at 2 mM, no loss
    assert served["curves"]["[ATP_z20]"][0][0] == 0.0
    raw = client.post(f"{PANEL}/simulate", json={"values": {}}).json()
    assert raw["x"] == served["x"]
    zone = PROTOCOL_MAP.zone_curves("z20")
    atp = next(curve for curve in zone if curve.id == "[ATP_z20]")
    assert atp.conversion == LinearConversion(factor=-50.0, offset=100.0, unit="mmol/l")
    assert atp.unit == "%"


def test_a_conversion_needs_the_unit_it_delivers() -> None:
    with pytest.raises(ValueError, match="declares no unit"):
        PanelCurve(id="x", label="x", conversion=LinearConversion(factor=2.0))


def test_a_live_figure_of_formulas_draws_the_curves_of_its_experiment(
    client: TestClient,
) -> None:
    """At its defaults a live figure of medium changes is its static figure, to the bit.

    Its simulations change the medium by formulas over the state, which the
    service folds as the run of the experiment folds them, and their steps of
    the integrator are the ones of the experiment with two rows at every
    change.
    """
    figure = live_from_payload(client.get(FIGURE).json())
    body = client.post(f"{FIGURE}/simulate", json={}).json()
    assert body["status"]["ok"]
    simulator = PROJECT.simulator.simulator(n_workers=1)
    runner = PROJECT.experiment_runner(
        PROJECT.experiment_classes(["MediumChanges"]), simulator=simulator
    )
    experiment = runner.experiments["MediumChanges"]
    experiment.run(simulator, keep_results=True)
    result = experiment.results["task_protocols"]
    # a line per protocol of each plot: the oxygen, and the two functions of
    # task data, `1 - last / first` in % and `log10(last / first)`
    assert len(figure.bindings) == 9
    assert [binding.y for binding in figure.bindings[3::3]] == [
        "1 - ([O2_z20]) / ([O2_z1])",
        "log10(([O2_z20]) / ([O2_z1]))",
    ]
    assert figure.bindings[3].reads == ("[O2_z20]", "[O2_z1]")
    assert figure.bindings[3].unit == "percent"
    changes = {
        key: sum(change.formula is not None for change in simulation.changes)
        for key, simulation in figure.simulations.items()
    }
    assert sorted(changes.values()) == [0, 20, 40]
    plots = experiment._figures["medium"].plots
    for i, binding in enumerate(figure.bindings):
        k = int(binding.simulation.split("[")[1].rstrip("]"))
        curve = body["elements"][binding.element]
        times = result.q["time"].to("min").magnitude[k]
        drawn = np.isfinite(times)
        # the curve of the static figure: the function on quantities, in the
        # unit of its axis
        data = plots[i // 3].curves[0].y.get_data(experiment=experiment)
        static = to_quantity(data)
        if binding.unit is not None:
            static = static.to(binding.unit)
        values = np.asarray(static.magnitude, dtype=float)[k]
        assert curve["x"] == times[drawn].tolist()
        assert curve["y"] == values[drawn].tolist(), binding.y


def test_a_formula_of_a_symbol_which_is_no_knob_and_no_entity_is_refused() -> None:
    """A formula reads knobs and entities of the model, which the startup checks."""
    for formula, problem in (
        ("2*nothing", "no knobs of the panel and no entities"),
        ("2*(", "no math of PEtab"),
    ):
        bad = _with_changes(PanelChange(time=10.0, target="[O2_z1]", formula=formula))
        with pytest.raises(ValueError, match=problem):
            ModelRegistry.of_projects(
                {"protocols": PROJECT.replace(panels={bad.id: bad}, app=None)}
            )


def test_a_symbol_of_a_knob_and_an_entity_is_refused() -> None:
    knob = FRACTION.model_copy(update={"id": "O2_in"})
    bad = ZONES_PANEL.model_copy(
        update={
            "knobs": (*ZONES_PANEL.knobs, knob),
            "simulation": ZONES_PANEL.simulation.model_copy(
                update={
                    "changes": (
                        PanelChange(time=10.0, target="[O2_z1]", formula="0.5*O2_in"),
                    )
                }
            ),
        }
    )
    with pytest.raises(ValueError, match="knobs of the panel and entities"):
        ModelRegistry.of_projects(
            {"protocols": PROJECT.replace(panels={bad.id: bad}, app=None)}
        )


def _with_changes(*changes: PanelChange) -> Any:
    """Get the panel of the zones with other changes."""
    return ZONES_PANEL.model_copy(
        update={
            "simulation": ZONES_PANEL.simulation.model_copy(update={"changes": changes})
        }
    )


def test_a_formula_which_is_no_linear_form_is_no_bundle(tmp_path: Path) -> None:
    """A page evaluates a linear form, a formula of another shape is refused by the export."""
    bad = _with_changes(
        PanelChange(time=10.0, target="[O2_z1]", formula="[O2_z1]*[O2_z1]")
    )
    project = PROJECT.replace(panels={bad.id: bad}, maps={}, live_figures={}, app=None)
    with pytest.raises(ValueError, match=r"is no bundle.*no linear form"):
        export_bundles(_registry(project), tmp_path)


def test_the_bundle_carries_the_forms_and_the_conversion(
    bundle: dict[str, Any],
) -> None:
    run = bundle["answers"][""]["panels"]["medium_zones"]["run"]
    assert run["changes"] == []
    assert len(run["forms"]) == 60
    form = run["forms"][0]
    assert form == {
        "time": 60.0,
        "target": "[O2_z1]",
        "constant": 0.0,
        "terms": [
            ["[O2_z1]", ["-", 1.0, ["knob", "fraction"]]],
            ["O2_in", ["knob", "fraction"]],
        ],
        "at": {"medium": 1.0},
    }
    curves = bundle["answers"][""]["maps"]["medium_map"]["run"]["curves"]
    assert curves["[ATP_z1]"]["conversion"] == {"factor": -50.0, "offset": 100.0}
    assert "conversion" not in curves["[O2_z1]"]


@pytest.mark.parametrize(
    ("route", "values", "grid"),
    [
        ("panels", {"medium": 1.0, "fraction": 0.75}, {}),
        ("panels", {"medium": 0.0}, {}),
        ("panels", {}, {"medium": [0.0, 1.0, 2.0]}),
        ("panels", {"medium": 2.0}, {"fraction": [0.25, 1.0]}),
        ("maps", {"medium": 2.0, "fraction": 1.0}, {}),
    ],
)
def test_the_recipe_runs_the_forms_as_the_service(
    client: TestClient,
    exported: Path,
    bundle: dict[str, Any],
    route: str,
    values: dict[str, float],
    grid: dict[str, list[float]],
) -> None:
    """The engine evaluates the forms of a recipe as the service folds its formulas, to the bit."""
    part = "medium_zones" if route == "panels" else "medium_map"
    served = client.post(
        f"{BASE}/{route}/{part}/simulate", json={"values": values, "grid": grid}
    ).json()
    answer = bundle["answers"][""][route][part]
    run = answer["run"]
    assert run["x"] == served["x"]
    knobs = {knob["id"]: knob for knob in answer["declaration"]["axes"]}
    gridded = [k for k in knobs if k in grid]
    points = [dict(zip(gridded, one, strict=True)) for one in _product(grid, gridded)]
    model = _bundle_model(exported, bundle, run)
    for p, point in enumerate(points):
        state = {
            k: float(point.get(k, values.get(k, knob["default"])))
            for k, knob in knobs.items()
        }
        curves = _engine_curves(model, run, state)
        for curve, rows in curves.items():
            assert np.array_equal(
                rows, np.asarray(served["curves"][curve][p], dtype=float)
            ), curve


def test_the_recipe_of_the_live_figure_runs_its_formulas_as_the_service(
    client: TestClient, exported: Path, bundle: dict[str, Any]
) -> None:
    served = client.post(f"{FIGURE}/simulate", json={"values": {}}).json()
    figure = bundle["answers"][""]["figures"]["medium_figure"]
    for binding in figure["declaration"]["bindings"]:
        run = figure["runs"][binding["simulation"]]
        assert run["output"] == "steps"
        assert len(run.get("forms", [])) in (0, 20, 40)
        model = _bundle_model(exported, bundle, run)
        curves = _engine_curves(model, run, {"flow": 1.0})
        element = served["elements"][binding["element"]]
        recipe = figure["bindings"][binding["element"]]["y"]
        rows = len(next(iter(curves.values())))
        assert np.array_equal(
            binding_values(recipe, curves, {"flow": 1.0}, rows),
            np.asarray(element["y"], dtype=float),
        )


def _product(
    grid: Mapping[str, list[float]], ids: list[str]
) -> list[tuple[float, ...]]:
    """Get the points of a grid of values in C order."""
    import itertools

    return list(itertools.product(*(grid[k] for k in ids)))


def _bundle_model(
    directory: Path, bundle: Mapping[str, Any], run: Mapping[str, Any]
) -> SBMLModel:
    """Load the model of a run of a bundle as the service loads it."""
    del directory, bundle
    runner = PanelRunner(_registry())
    entry = ModelEntry(id="protocols", project=PROJECT, title=PROJECT.title)
    return runner.model(entry, run["variant"])


def _constant(value: Any, state: Mapping[str, float]) -> float:
    """Compute a constant of a form at the numbers of the knobs, as a page does."""
    if isinstance(value, (int, float)):
        return float(value)
    operator, *operands = value
    if operator == "knob":
        return float(state[operands[0]])
    if operator == "neg":
        return -_constant(operands[0], state)
    a, b = (_constant(one, state) for one in operands)
    return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[operator]


def _engine_curves(
    model: SBMLModel, run: Mapping[str, Any], state: Mapping[str, float]
) -> dict[str, np.ndarray]:
    """Run a recipe at a state of its knobs with one request of the engine core.

    The request is the one a page sends: the pre-initialization of the run and
    of the knobs, the changes of the run and the forms of the state, the
    output of the run; the rows of a time of a change of another state are the
    one row of that time twice, and a curve is its selection times its factor,
    then its conversion.
    """
    preinit = dict(run["preinit"])
    for knob_id, spec in run["knobs"].items():
        if spec["target"] is not None:
            value = state[knob_id] * spec["factor"]
            preinit[spec["target"]] = (
                value if not spec["offset"] else value + spec["offset"]
            )
        if spec["parameter"] is not None:
            preinit[spec["parameter"]] = state[knob_id]
    timed: dict[float, dict[str, Any]] = {}

    def at(time: float) -> dict[str, Any]:
        return timed.setdefault(time, {"time": time, "values": [], "forms": []})

    for time, target, value in run["changes"]:
        at(time)["values"].append([target, value])
    every = {time for time, _, _ in run["changes"]}
    active: set[float] = set(every)
    for form in run.get("forms", []):
        every.add(form["time"])
        if all(state[k] == v for k, v in form["at"].items()):
            active.add(form["time"])
            at(form["time"])["forms"].append(
                {
                    "target": form["target"],
                    "constant": _constant(form["constant"], state),
                    "terms": [[s, _constant(f, state)] for s, f in form["terms"]],
                }
            )
    start = run["start"]
    if run["output"] == "steps":
        output: Any = "integrator_steps"
        times = None
    elif run["output"] == "times":
        times = list(run["times"])
        output = {"times": times}
    else:
        grid = np.linspace(start, run["end"], run["points"] + 1).tolist()
        times = sorted({*grid, *(t for t in every if t > start)})
        output = {"times": times}
    selections = ["time", *sorted({c["selection"] for c in run["curves"].values()})]
    request = {
        "contract": "simulation/1",
        "start": start,
        "end": run["end"],
        "output": output,
        "preinit": sorted(preinit.items()),
        "changes": [timed[t] for t in sorted(timed)],
        "steady_state": None,
        "selections": selections,
        "settings": model.request_settings(),
    }
    out = model.instance().simulate(request)
    values = np.asarray(out.values, dtype=float)
    columns = list(out.columns)
    rows = list(range(values.shape[0]))
    if times is not None:
        doubled = {t for t in every if t > start and t in times}
        rows, r = [], 0
        for time in times:
            if time in doubled and time not in active:
                rows += [r, r]
                r += 1
            elif time in doubled:
                rows += [r, r + 1]
                r += 2
            else:
                rows.append(r)
                r += 1
        assert r == values.shape[0]
    curves = {}
    for curve_id, spec in run["curves"].items():
        column = values[rows, columns.index(spec["selection"])] * spec["factor"]
        conversion = spec.get("conversion")
        if conversion is not None:
            column = column * conversion["factor"]
            if conversion["offset"] != 0.0:
                column = column + conversion["offset"]
        curves[curve_id] = column
    return curves


def test_the_demo_knobs_are_choices_and_ranges() -> None:
    assert MEDIUM.kind == "choice"
    assert FRACTION.target is None
    assert math.isclose(FRACTION.default, 0.5)


def test_a_knob_of_the_id_of_an_entity_a_formula_of_a_live_figure_reads_is_refused() -> (
    None
):
    """A live figure reads the formulas of its experiment as entities, never as knobs."""
    from sbmlsim.live import live_figures
    from sbmlsim.panel import ContractError, Knob

    simulator = PROJECT.simulator.simulator(n_workers=1)
    runner = PROJECT.experiment_runner(
        PROJECT.experiment_classes(["MediumChanges"]), simulator=simulator
    )
    experiment = runner.experiments["MediumChanges"]
    experiment.run(simulator, keep_results=True)
    knob = Knob(
        id="O2_in", label="inflow oxygen", target="O2_in", min=0.1, max=0.4, default=0.2
    )
    with pytest.raises(ContractError, match=r"reads \['O2_in'\] of the model"):
        live_figures(experiment, knobs=[knob])


def test_a_change_of_an_empty_state_is_a_change_of_every_state() -> None:
    change = PanelChange(time=1.0, target="k", value=2.0, at={})
    assert change.at is None
    assert change.model_dump(mode="json") == {"time": 1.0, "target": "k", "value": 2.0}


def test_a_zone_curve_of_another_selection_of_a_converted_readout_declares_its_unit() -> (
    None
):
    """The `%` of a converted readout is no unit of another selection of its zone."""
    template = PanelCurve(id="J_{target}", label="{readout} flux, {zone}")
    with pytest.raises(ValueError, match=r"converted readout 'atp_loss'"):
        PROTOCOL_MAP.model_copy(update={"curves_of_zone": (template,)}).model_validate(
            {
                **PROTOCOL_MAP.model_dump(),
                "curves_of_zone": [template.model_dump()],
            }
        )


def test_a_form_of_a_number_which_is_not_finite_is_refused() -> None:
    from sbmlsim.simulator.formula import formula_tree, linear_form

    for formula in ("inf", "x + inf", "x + 1e400", "2*x - nan"):
        with pytest.raises(ValueError, match=r"not finite|not valid math"):
            linear_form(formula, [], 0.0)
        with pytest.raises(ValueError, match=r"not finite|not valid math"):
            formula_tree(formula, [])


def test_a_readout_of_two_conversions_is_no_panel(tmp_path: Path) -> None:
    from examples.panels.lobule_model import MODEL_PATH
    from sbmlsim.panel_sbml import read_panels, write_panels

    out = tmp_path / "lobule.xml"
    write_panels(MODEL_PATH, out, [PROTOCOL_MAP])
    text = out.read_text(encoding="utf-8")
    conversion = '<conversion factor="-50.0" offset="100.0" unit="mmol/l"/>'
    out.write_text(text.replace(conversion, conversion * 2), encoding="utf-8")
    read = read_panels(out)
    assert PROTOCOL_MAP.id not in read.maps
    assert "2 'conversion' children" in str(read.problems)


@pytest.mark.parametrize(
    "choice",
    [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        pytest.param(
            5.0,
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "sbmlsim-core#258: the fold of a formula change after a change "
                    "at the time of an event reads a state which lost the event"
                ),
            ),
        ),
    ],
)
def test_formula_changes_at_events_of_the_model_run_as_the_service(
    choice: float,
) -> None:
    """A formula change at the time of an event and right after one, through the forms.

    The service folds the formula with the state of a segment which a model of
    events stops before its end; the page evaluates the form in its one
    request. Both answer the same curves, to the bit: a change right after an
    event, at the time of one, at the time of the other and after the one and
    at the other. A change at the time of an event followed by another formula
    change is folded by the planner with a state which lost the event
    (sbmlsim-core#258), where the page computes the formula with the state of
    the rows both answer.
    """
    from tests.serve.events_toy import PROJECT as EVENTS

    registry = ModelRegistry.of_projects({"events": EVENTS})
    route = "/api/models/events/panels/events/simulate"
    with TestClient(create_app(registry)) as client:
        served = client.post(route, json={"values": {"protocol": choice}}).json()
    from sbmlsim.serve.export import build_bundle

    answer = build_bundle(registry, "events").content["answers"][""]["panels"]["events"]
    run = answer["run"]
    assert run["x"] == served["x"]
    entry = ModelEntry(id="events", project=EVENTS, title=EVENTS.title)
    model = PanelRunner(_registry(EVENTS)).model(entry, run["variant"])
    curves = _engine_curves(model, run, {"protocol": choice})
    for curve, rows in curves.items():
        assert np.array_equal(rows, np.asarray(served["curves"][curve][0], dtype=float))
