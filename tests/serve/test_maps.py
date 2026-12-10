"""The map panels, the knob regions and the live figures of the service.

The tests serve the toy lobule of `examples.panels.lobule`: the map panel
`lobule` of the oxygen and the ATP of 20 zones, the drawing of the perfusion
whose pump and oxygenator open knobs, and the live figure `flow_figure` of the
experiment `LobuleFlow`, a scan of the flow with study data under it.

A map runs as the panel of its targets (`MapPanel.run_panel`) and a simulation
of a live figure as the panel of its bound curves (`LiveFigure.run_panel`), so
the service answers both with the machinery of a panel, and a bundle carries
the recipe of every such run, which the key test simulates with the recipe
alone and compares with the answer of the service, as `test_export.py` does
for the panels.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, override

import numpy as np
import pytest

from examples.panels.lobule import (
    FLOW,
    LOBULE_MAP,
    O2_IN,
    PROJECT,
    ZONES_PANEL,
    LobuleFlow,
)
from sbmlsim.data import Data
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.panel import (
    LIVE_CONTRACT,
    MAP_CONTRACT,
    App,
    AppFigure,
    AppPage,
    ContractError,
    ExperimentFigure,
    live_from_payload,
    map_from_payload,
    map_payload,
)
from sbmlsim.plot import Axis, Figure
from sbmlsim.project import Project
from sbmlsim.serve.export import BUNDLE_FILE, export_bundles
from sbmlsim.serve.runner import ModelEntry, ModelRegistry
from sbmlsim.simulation import Change, Scan, Simulation, SteadyState
from sbmlsim.simulator import Simulator
from tests.serve.recipes import binding_values, constant_value

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from sbmlsim.serve.app import MAP_NO_DRAWS, create_app

#: the routes of the map and of the live figure of the lobule
MAP = "/api/models/lobule/maps/lobule"
FIGURE = "/api/models/lobule/figures/flow_figure"

#: the tolerance of a curve of the recipe of a bundle against the service,
#: relative to the peak of the curve, see `test_export.RTOL`
RTOL = 1e-9


def _registry() -> ModelRegistry:
    """Get the registry of the lobule, without the checks of a service."""
    return ModelRegistry(
        {"lobule": ModelEntry(id="lobule", project=PROJECT, title=PROJECT.title)}
    )


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    """The registry of the lobule, checked as a service checks it."""
    return ModelRegistry.of({"lobule": "examples.panels.lobule:PROJECT"})


@pytest.fixture
def client(registry: ModelRegistry) -> Iterator[TestClient]:
    with TestClient(create_app(registry)) as client:
        yield client


def test_the_service_answers_a_map_panel(client: TestClient) -> None:
    declared = client.get(MAP)
    assert declared.status_code == 200
    assert declared.json()["contract"] == MAP_CONTRACT
    assert map_from_payload(declared.json()) == LOBULE_MAP
    response = client.post(f"{MAP}/simulate", json={"values": {"flow": 0.5}})
    assert response.status_code == 200
    body = response.json()
    # the curve of every target of every readout, of the points of the map
    targets = [t for readout in LOBULE_MAP.readouts for t in readout.targets]
    assert sorted(body["curves"]) == sorted(targets)
    assert len(body["x"]) == LOBULE_MAP.simulation.points + 1
    assert body["units"]["[O2_z1]"] == "mmol/l"
    assert body["provenance"]["panel"] == "lobule"
    first = np.asarray(body["curves"]["[O2_z1]"][0], dtype=float)
    last = np.asarray(body["curves"]["[O2_z20]"][0], dtype=float)
    # the oxygen falls along the zones, which the colours of the map show
    assert first[-1] > 10 * last[-1]
    # the same state is the same run, whichever way it is asked for
    again = client.post(f"{MAP}/simulate", json={"values": {"flow": 0.5}})
    assert again.json()["spec_hash"] == body["spec_hash"]


def test_a_map_runs_a_grid_and_no_draws(client: TestClient) -> None:
    """A map runs the states of a scan of its page as one grid, a row per point."""
    grid = client.post(f"{MAP}/simulate", json={"grid": {"flow": [0.5, 2.0]}})
    assert grid.status_code == 200
    body = grid.json()
    assert body["dims"][0]["values"] == [0.5, 2.0]
    assert body["status"]["points"] == 2
    for index, flow in enumerate((0.5, 2.0)):
        alone = client.post(f"{MAP}/simulate", json={"values": {"flow": flow}}).json()
        for target in ("[O2_z1]", "[O2_z20]"):
            assert body["curves"][target][index] == alone["curves"][target][0]
    draws = client.post(f"{MAP}/simulate", json={"draws": 2})
    assert draws.status_code == 422
    assert draws.json()["detail"] == MAP_NO_DRAWS
    unknown = client.post(f"{MAP}/simulate", json={"values": {"nope": 1.0}})
    assert unknown.status_code == 422
    assert "nope" in unknown.json()["detail"]
    outside = client.post(f"{MAP}/simulate", json={"values": {"flow": 99.0}})
    assert outside.status_code == 422
    missing = client.get("/api/models/lobule/maps/nope")
    assert missing.status_code == 404


def test_the_service_answers_a_live_figure(client: TestClient) -> None:
    declared = client.get(FIGURE)
    assert declared.status_code == 200
    payload = declared.json()
    assert payload["contract"] == LIVE_CONTRACT
    figure = live_from_payload(payload)
    assert figure.id == "flow_figure"
    assert figure.title == "Flow and oxygen"
    assert {s.variant for s in figure.simulations.values()} == {"lobule"}
    # the bound elements carry no curve of a run, which a page fills
    bound = {binding.element for binding in figure.bindings}
    elements = [e for plot in figure.spec["plots"] for e in plot["elements"]]
    assert all(e["x"] == [] == e["y"] for e in elements if e["id"] in bound)
    assert all(e["x"] for e in elements if e["id"] not in bound)
    response = client.post(f"{FIGURE}/simulate", json={"values": {}})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == {"ok": True, "simulations": 3, "failed": []}
    assert sorted(body["elements"]) == sorted(bound)
    # at the defaults of its knobs the live figure draws the curves the
    # experiment drew, the steps of the integrator in the units of the axes
    result = _lobule_result()
    for binding in figure.bindings:
        curve = body["elements"][binding.element]
        assert curve["x_unit"] == "min"
        assert curve["unit"] == "μmol/l"
        k = int(binding.simulations[0].split("[")[1].rstrip("]"))
        times = result.q["time"].to("min").magnitude[k]
        values = result.q[binding.y].to("µM").magnitude[k]
        drawn = np.isfinite(times)
        assert curve["x"] == times[drawn].tolist()
        assert curve["y"] == values[drawn].tolist()
        # the change of the uptake at 60 min is two rows, before and after
        assert curve["x"].count(60.0) == 2
    raised = client.post(f"{FIGURE}/simulate", json={"values": {"o2_in": 0.4}})
    higher = raised.json()["elements"]
    assert all(higher[one]["y"][-1] > body["elements"][one]["y"][-1] for one in higher)
    assert client.post(f"{FIGURE}/simulate", json={"draws": 4}).status_code == 422
    assert client.get("/api/models/lobule/figures/nope").status_code == 404


def _lobule_result() -> Any:
    """The result of the scan of the experiment of the live figure of the lobule."""
    from examples.panels.lobule import LobuleFlow

    simulator = PROJECT.simulator.simulator(n_workers=1)
    runner = PROJECT.experiment_runner([LobuleFlow], simulator=simulator)
    experiment = runner.experiments["LobuleFlow"]
    experiment.run(simulator, keep_results=True)
    return experiment.results["task_flows"]


def test_a_live_figure_which_cannot_be_derived_refuses_the_startup() -> None:
    from examples.panels.lobule import FLOW, FLOW_FIGURE

    broken = FLOW_FIGURE.model_copy(update={"knobs": (FLOW,)})
    project = PROJECT.replace(live_figures={broken.id: broken})
    with pytest.raises(ContractError, match=r"live figure 'flow_figure'.*knob 'flow'"):
        ModelRegistry.of_projects({"lobule": project})


def test_a_registry_of_its_own_derives_a_figure_on_its_first_request() -> None:
    with TestClient(create_app(_registry())) as client:
        assert client.get(FIGURE).status_code == 200


def test_the_app_names_the_kinds_and_the_regions_of_knobs(client: TestClient) -> None:
    body = client.get("/api/models/lobule/app").json()
    kinds = {
        page: [(head["id"], head["kind"]) for head in heads]
        for page, heads in body["heads"].items()
    }
    assert kinds == {
        "map": [("lobule", "map"), ("zones", "panel")],
        "setup": [("lobule", "map"), ("zones", "panel")],
        "figures": [("flow_figure", "figure")],
    }
    # the head of a live figure carries the columns of its plots, the heads of
    # a panel and a map panel carry `null`
    figure = client.get(FIGURE).json()
    (head,) = body["heads"]["figures"]
    assert head["columns"] == figure["spec"]["grid"]["columns"]
    assert all(one["columns"] is None for one in body["heads"]["map"])
    assert body["figure"]["knobs"] == {"pump": ["flow"], "oxygenator": ["o2_in"]}
    assert body["figure"]["values"] == {"pump": "flow", "oxygenator": "o2_in"}
    # a knob a region opens is a knob the shell of a page of the figure owns
    setup = {one["knob"]["id"]: one for one in body["shared"]["setup"]}
    assert set(setup) == {"flow", "o2_in"}
    assert [panel["id"] for panel in setup["flow"]["panels"]] == ["lobule", "zones"]


def test_a_region_of_a_knob_no_page_declares_is_refused() -> None:
    app = PROJECT.load_app()
    assert app is not None and app.figure is not None
    figure = app.figure.model_copy(update={"knobs": {"pump": ("pressure",)}})
    broken = PROJECT.replace(app=app.model_copy(update={"figure": figure}))
    with pytest.raises(ValueError, match="names the knob 'pressure'"):
        ModelRegistry.of_projects({"lobule": broken})


def test_a_page_may_name_a_map_and_a_live_figure() -> None:
    app = App(
        title="t",
        pages=(AppPage(id="one", title="one", panels=("lobule", "flow_figure")),),
        figure=AppFigure(svg="<svg/>", title="t", panels={}, knobs={"x": ("flow",)}),
    )
    # a figure whose page is none of the pages which show it opens nothing
    ModelRegistry.of_projects({"lobule": PROJECT.replace(app=app)})
    unknown = App(title="t", pages=(AppPage(id="one", title="one", panels=("x",)),))
    with pytest.raises(ValueError, match="shows the panels \\['x'\\]"):
        ModelRegistry.of_projects({"lobule": PROJECT.replace(app=unknown)})


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The bundle of the lobule."""
    out = tmp_path_factory.mktemp("bundles")
    export_bundles(_registry(), out)
    return out / "lobule"


@pytest.fixture(scope="module")
def bundle(exported: Path) -> dict[str, Any]:
    return json.loads((exported / BUNDLE_FILE).read_text(encoding="utf-8"))


def test_the_bundle_carries_maps_and_live_figures(bundle: dict[str, Any]) -> None:
    answers = bundle["answers"][bundle["variant"]]
    assert answers["maps"]["lobule"]["declaration"] == map_payload(LOBULE_MAP)
    run = answers["maps"]["lobule"]["run"]
    assert sorted(run["curves"]) == sorted(
        t for readout in LOBULE_MAP.readouts for t in readout.targets
    )
    assert run["changes"] == []
    assert run["start"] == 0.0
    figure = answers["figures"]["flow_figure"]
    # nothing a simulation computed: the bound elements carry no data
    bound = {b["element"] for b in figure["declaration"]["bindings"]}
    spec = figure["declaration"]["spec"]
    for element in (e for plot in spec["plots"] for e in plot["elements"]):
        if element["id"] in bound:
            assert element["x"] == [] == element["y"]
    # the output of the experiment, the steps of the integrator
    assert {run["output"] for run in figure["runs"].values()} == {"steps"}
    assert {run["x"] is None for run in figure["runs"].values()} == {True}
    # the change of the experiment, in the units of the model
    changes = [one for run_of in figure["runs"].values() for one in run_of["changes"]]
    assert changes == [[60.0, "vmax", pytest.approx(2.4e-5)]] * 3
    assert figure["declaration"]["contract"] == LIVE_CONTRACT
    assert sorted(figure["runs"]) == sorted(figure["declaration"]["simulations"])
    assert {key: list(one["curves"]) for key, one in figure["runs"].items()} == {
        key: ["[O2_z1]", "[O2_z20]"] for key in figure["runs"]
    }


def test_the_recipe_of_a_map_reproduces_the_service(
    exported: Path, bundle: dict[str, Any]
) -> None:
    values = {"flow": 0.75, "o2_in": 0.3}
    with TestClient(create_app(_registry())) as client:
        served = client.post(f"{MAP}/simulate", json={"values": values}).json()
    run = bundle["answers"][bundle["variant"]]["maps"]["lobule"]["run"]
    assert run["x"] == served["x"]
    assert run["units"] == served["units"]
    _, curves = _recipe_curves(exported, bundle, run, values, (FLOW, O2_IN))
    for curve_id, values_of in curves.items():
        _assert_close(values_of, served["curves"][curve_id][0])


def test_one_unit_is_one_text_of_a_map_and_a_panel_and_the_bundle(
    tmp_path: Path,
) -> None:
    """The model gives the oxygen and the ATP in `mmol/l`.

    The first readout declares `mM`, the second `mmol/l` and the curves of a
    zone declare none, so every unit of the map is `mM`, the text of the first
    declaration, and the readouts share one colour bar of a renderer which
    groups them by their text; the first curve of the panel declares `mM` and
    the others none, so its axis keeps one unit. The colour bar of a map and
    the axis of a panel name the declaration, in the short form of pint, also
    where no value has to be converted (the machine perfusion app showed
    `mmol/l` for its `mM`).
    """
    readouts = tuple(
        readout.model_copy(update={"unit": unit})
        for readout, unit in zip(LOBULE_MAP.readouts, ("mM", "mmol/l"), strict=True)
    )
    zone_curves = tuple(
        curve.model_copy(update={"unit": None}) for curve in LOBULE_MAP.curves_of_zone
    )
    mapped = LOBULE_MAP.model_copy(
        update={"readouts": readouts, "curves_of_zone": zone_curves}
    )
    zones = ZONES_PANEL.model_copy(
        update={
            "curves": tuple(
                curve.model_copy(update={"unit": "mM" if k == 0 else None})
                for k, curve in enumerate(ZONES_PANEL.curves)
            )
        }
    )
    project = PROJECT.replace(maps={mapped.id: mapped}, panels={zones.id: zones})
    registry = ModelRegistry(
        {"lobule": ModelEntry(id="lobule", project=project, title=project.title)}
    )
    targets = [t for readout in readouts for t in readout.targets]
    with TestClient(create_app(registry)) as client:
        mapped_body = client.post(f"{MAP}/simulate", json={"values": {}}).json()
        zones_body = client.post(
            "/api/models/lobule/panels/zones/simulate", json={"values": {}}
        ).json()
    assert {mapped_body["units"][target] for target in targets} == {"mM"}
    assert {unit for key, unit in mapped_body["units"].items() if key != "x"} == {"mM"}
    assert {zones_body["units"][curve.id] for curve in zones.curves} == {"mM"}
    export_bundles(registry, tmp_path)
    content = json.loads(
        (tmp_path / "lobule" / BUNDLE_FILE).read_text(encoding="utf-8")
    )
    answers = content["answers"][content["variant"]]
    assert answers["maps"]["lobule"]["run"]["units"] == mapped_body["units"]
    assert answers["panels"]["zones"]["run"]["units"] == zones_body["units"]


def test_a_grid_time_of_a_change_is_two_rows(tmp_path: Path) -> None:
    """A map of a change at a time of its grid outputs the state before and after it."""
    from sbmlsim.panel import PanelChange

    changed = LOBULE_MAP.model_copy(
        update={
            "simulation": LOBULE_MAP.simulation.model_copy(
                update={
                    "changes": (
                        PanelChange(time=60.0, target="O2_in", value=0.05),
                        PanelChange(time=90.5, target="O2_in", value=0.3),
                    )
                }
            )
        }
    )
    project = PROJECT.replace(maps={changed.id: changed})
    registry = ModelRegistry(
        {"lobule": ModelEntry(id="lobule", project=project, title=project.title)}
    )
    export_bundles(registry, tmp_path)
    content = json.loads(
        (tmp_path / "lobule" / BUNDLE_FILE).read_text(encoding="utf-8")
    )
    run = content["answers"][content["variant"]]["maps"]["lobule"]["run"]
    # 121 times of the grid, the change at 90.5 off the grid added, and the
    # times of both changes twice, the rows before and after them
    assert len(run["x"]) == 121 + 1 + 2
    assert run["x"].count(60.0) == 2
    assert run["x"].count(90.5) == 2
    with TestClient(create_app(registry)) as client:
        served = client.post(f"{MAP}/simulate", json={"values": {}}).json()
    assert served["x"] == run["x"]
    rows, curves = _recipe_curves(tmp_path / "lobule", content, run, {}, (FLOW, O2_IN))
    assert rows.tolist() == run["x"]
    for curve_id, values_of in curves.items():
        _assert_close(values_of, served["curves"][curve_id][0])
    before, after = (k for k, x in enumerate(run["x"]) if x == 60.0)
    first = served["curves"]["[O2_z1]"][0]
    # the inflow oxygen falls at the change, the oxygen of zone 1 with it
    assert first[before] == pytest.approx(first[after], rel=1e-9)
    assert served["curves"]["[O2_z1]"][0][after + 5] < first[before]


def test_the_recipe_of_a_live_figure_reproduces_the_service(
    exported: Path, bundle: dict[str, Any]
) -> None:
    values = {"o2_in": 0.1}
    with TestClient(create_app(_registry())) as client:
        served = client.post(f"{FIGURE}/simulate", json={"values": values}).json()
    figure = bundle["answers"][bundle["variant"]]["figures"]["flow_figure"]
    for binding in figure["declaration"]["bindings"]:
        run = figure["runs"][binding["simulation"]]
        element = served["elements"][binding["element"]]
        assert run["units"]["x"] == element["x_unit"]
        # the run keeps the selections in the units of the model, the binding
        # converts them into the unit of its axis
        assert run["units"][binding["y"]] == "mmol/l"
        assert element["unit"] == "μmol/l"
        rows, curves = _recipe_curves(exported, bundle, run, values, (O2_IN,))
        # the steps of the integrator, the time unit of the model is the x
        assert rows.tolist() == element["x"]
        recipe = figure["bindings"][binding["element"]]["y"]
        _assert_close(binding_values(recipe, curves, values, len(rows)), element["y"])


class LobuleFlowHours(LobuleFlow):
    """The figure of `LobuleFlow` drawn over hours, of a model of minutes."""

    @override
    def figures(self) -> dict[str, Figure]:
        figure = Figure(experiment=self, sid="flow", num_cols=1)
        (plot,) = figure.create_plots(
            xaxis=Axis("time", unit="hr"), yaxis=Axis("oxygen", unit="µM")
        )
        plot.curve(
            x=Data("time", task="task_flows"),
            y=Data("[O2_z20]", task="task_flows"),
            over="flow",
        )
        return {"flow": figure}


def test_the_recipe_of_the_steps_in_another_time_unit_reproduces_the_service(
    tmp_path: Path,
) -> None:
    """The steps of the integrator of a live figure over hours of a model of minutes.

    Their times are the ones of the integration, which a reader multiplies by
    the `x_factor` of the recipe, the factor from the minutes of the model to
    the hours of the axis.
    """
    hours = ExperimentFigure(
        id="flow_hours",
        title="Flow and oxygen over hours",
        experiment="LobuleFlowHours",
        figure="flow",
        knobs=(O2_IN,),
    )
    project = PROJECT.replace(
        experiments=[LobuleFlowHours],
        live_figures={hours.id: hours},
        app=None,
    )
    registry = ModelRegistry(
        {"lobule": ModelEntry(id="lobule", project=project, title=project.title)}
    )
    export_bundles(registry, tmp_path)
    content = json.loads(
        (tmp_path / "lobule" / BUNDLE_FILE).read_text(encoding="utf-8")
    )
    figure = content["answers"][content["variant"]]["figures"]["flow_hours"]
    values = {"o2_in": 0.15}
    with TestClient(create_app(registry)) as client:
        served = client.post(
            "/api/models/lobule/figures/flow_hours/simulate", json={"values": values}
        ).json()
    for binding in figure["declaration"]["bindings"]:
        run = figure["runs"][binding["simulation"]]
        element = served["elements"][binding["element"]]
        assert run["output"] == "steps"
        assert run["x"] is None
        assert run["x_factor"] == pytest.approx(1 / 60)
        assert run["units"]["x"] == element["x_unit"]
        rows, curves = _recipe_curves(
            tmp_path / "lobule", content, run, values, (O2_IN,)
        )
        # the times of the integration in minutes, times the factor, are the hours served
        np.testing.assert_allclose(rows * run["x_factor"], element["x"], rtol=1e-12)
        recipe = figure["bindings"][binding["element"]]["y"]
        _assert_close(binding_values(recipe, curves, values, len(rows)), element["y"])


def test_the_recipe_of_a_steady_state_and_a_shift_reproduces_the_service(
    tmp_path: Path,
) -> None:
    """A simulation of sbmlsim of the recipe of an equilibrated and shifted run.

    The run starts from the steady state of the condition of its knob and its
    time is shifted, which a `Simulation` of the recipe declares as a
    presimulation and a time shift.
    """
    from examples.panels.equilibrium import F_RENAL
    from examples.panels.equilibrium import PROJECT as EQUILIBRIUM

    registry = ModelRegistry.of_projects({"equilibrium": EQUILIBRIUM})
    export_bundles(registry, tmp_path)
    content = json.loads(
        (tmp_path / "equilibrium" / BUNDLE_FILE).read_text(encoding="utf-8")
    )
    figure = content["answers"][content["variant"]]["figures"]["timecourse"]
    values = {"f_renal": 0.5}
    with TestClient(create_app(registry)) as client:
        served = client.post(
            "/api/models/equilibrium/figures/timecourse/simulate",
            json={"values": values},
        ).json()
    for binding in figure["declaration"]["bindings"]:
        run = figure["runs"][binding["simulation"]]
        assert run["steady_state"] is not None
        assert run["x_shift"] == -120.0
        element = served["elements"][binding["element"]]
        rows, curves = _recipe_curves(
            tmp_path / "equilibrium", content, run, values, (F_RENAL,)
        )
        assert rows.tolist() == element["x"]
        recipe = figure["bindings"][binding["element"]]["y"]
        assert (
            binding_values(recipe, curves, values, len(rows)).tolist() == (element["y"])
        )


def test_the_recipe_of_a_shifted_interpolated_grid_reproduces_the_service(
    tmp_path: Path,
) -> None:
    """A grid without changes of an equilibrated and shifted panel.

    The result of the simulation of the recipe is interpolated onto the grid in
    its shifted time, as the service interpolates it.
    """
    from examples.panels.equilibrium import EQUILIBRIUM_PANEL, F_RENAL
    from examples.panels.equilibrium import PROJECT as EQUILIBRIUM

    simulation = EQUILIBRIUM_PANEL.simulation.model_copy(
        update={"output": "grid", "points": 72, "changes": ()}
    )
    panel = EQUILIBRIUM_PANEL.model_copy(update={"simulation": simulation})
    project = EQUILIBRIUM.replace(panels={panel.id: panel}, app=None)
    registry = ModelRegistry.of_projects({"equilibrium": project})
    export_bundles(registry, tmp_path)
    content = json.loads(
        (tmp_path / "equilibrium" / BUNDLE_FILE).read_text(encoding="utf-8")
    )
    run = content["answers"][content["variant"]]["panels"]["equilibrium"]["run"]
    values = {"f_renal": 2.0}
    with TestClient(create_app(registry)) as client:
        served = client.post(
            "/api/models/equilibrium/panels/equilibrium/simulate",
            json={"values": values},
        ).json()
    rows, curves = _recipe_curves(
        tmp_path / "equilibrium", content, run, values, (F_RENAL,)
    )
    assert rows.tolist() == run["x"] == served["x"]
    assert rows[0] == run["x_shift"]
    for curve_id, values_of in curves.items():
        assert values_of.tolist() == served["curves"][curve_id][0]


def _assert_close(recipe: np.ndarray, served: list[float | None]) -> None:
    """Assert a curve of a recipe and of the service agree, see `RTOL`."""
    expected = np.asarray([np.nan if v is None else v for v in served], dtype=float)
    assert recipe.shape == expected.shape
    peak = np.max(np.abs(expected))
    np.testing.assert_allclose(recipe, expected, rtol=RTOL, atol=RTOL * peak)


def _recipe_curves(
    directory: Path,
    bundle: Mapping[str, Any],
    run: Mapping[str, Any],
    values: Mapping[str, float],
    knobs: tuple[Any, ...],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Simulate a run of a bundle with its recipe alone, at a point of its knobs.

    A knob sets its target to `v * factor` over the `preinit` of the run, the
    changes of the run and the forms of the state of the knobs set their
    targets at their times, the exported SBML
    runs with the settings and the tolerances of its model, and a curve is its
    selection times its factor. The output is the one the recipe states: the
    grid of a run without changes interpolated, every other run its times
    exactly (the grid with the times of the changes, the `times`, the steps of
    the integrator), a time of a change after the start two rows. A run
    starts from the steady state of its condition where it carries one, and
    the time of its result is shifted by its `x_shift`.

    Returns:
        The times of the rows in the time unit of the model, with the shift,
        and the curves.
    """
    model_of = bundle["models"][run["model"]]
    settings = model_of["settings"]
    scalar = settings["absolute_tolerance"]["scalar"]
    simulator = Simulator(
        n_workers=1,
        relative_tolerance=settings["relative_tolerance"],
        absolute_tolerance=AbsoluteTolerance(
            amount=scalar,
            concentration=scalar,
            other=scalar,
            ids=model_of["absolute_tolerances"],
        ),
        maximum_num_steps=settings["maximum_num_steps"],
        maximum_time_step=settings["maximum_time_step"],
        initial_time_step=settings["initial_time_step"],
        stiff=settings["stiff"],
    )
    model = simulator.load(directory / model_of["sbml"])
    preinit: dict[str, float] = dict(run["preinit"])
    for knob in knobs:
        recipe = run["knobs"][knob.id]
        if recipe["target"] is not None:
            preinit[recipe["target"]] = (
                float(values.get(knob.id, knob.default)) * recipe["factor"]
            )
    timed: dict[float, dict[str, float | str]] = {}
    for time, target, value in run["changes"]:
        timed.setdefault(time, {})[target] = value
    state = {knob.id: float(values.get(knob.id, knob.default)) for knob in knobs}
    for form in run.get("forms", []):
        if all(state[k] == v for k, v in form["at"].items()):
            # the form as the formula of its operations, which sbmlsim folds
            # into the same form
            terms = [
                f"{constant_value(factor, state)!r} * {selection}"
                for selection, factor in form["terms"]
            ]
            constant = constant_value(form["constant"], state)
            timed.setdefault(form["time"], {})[form["target"]] = " + ".join(
                [repr(constant), *terms]
            )
    grid = np.linspace(run["start"], run["end"], run["points"] + 1)
    after = {time for time in timed if time > run["start"]}
    times: list[float] | None
    interpolated: np.ndarray | None = None
    if run["output"] == "steps":
        times = None
    elif run["output"] == "times":
        times = list(run["times"])
    elif not timed:
        # the result is interpolated onto the grid in its shifted time
        shift = run["x_shift"]
        times, interpolated = grid.tolist(), grid + shift if shift != 0.0 else grid
    else:
        times = sorted({*grid.tolist(), *after})
    steady = run["steady_state"]
    simulation = Simulation(
        start=run["start"],
        end=run["end"],
        preinit_changes=dict(sorted(preinit.items())),
        changes=[Change(times=t, values=v) for t, v in sorted(timed.items())],
        times=times,
        presimulation=None if steady is None else SteadyState(**steady),
        time_shift=run["x_shift"],
    )
    result = simulator.run(
        model,
        Scan(simulation),
        time=interpolated,
        keep=model_of["selections"],
        progress=False,
    )
    rows = np.asarray(result.ds["time"].values, dtype=float).reshape(-1)
    curves = {
        curve_id: np.asarray(result.ds[curve["selection"]].values, dtype=float).reshape(
            -1
        )
        * curve["factor"]
        for curve_id, curve in run["curves"].items()
    }
    drawn = np.isfinite(rows)
    return rows[drawn], {key: one[drawn] for key, one in curves.items()}


def test_the_map_of_a_project_overrides_the_annotation(tmp_path: Path) -> None:
    from examples.panels.lobule_model import MODEL_PATH

    renamed = LOBULE_MAP.model_copy(update={"title": "Renamed"})
    project = Project(
        name="lobule",
        root=tmp_path,
        variants={"lobule": MODEL_PATH},
        maps={renamed.id: renamed},
    )
    assert project.maps_of() == {renamed.id: renamed}
    with pytest.raises(ValueError, match="keys panels by another id"):
        Project(
            name="lobule",
            root=tmp_path,
            variants={"lobule": MODEL_PATH},
            maps={"other": renamed},
        )


def test_the_model_of_the_demo_is_the_one_its_module_writes() -> None:
    from examples.panels.lobule_model import MODEL_PATH, model_sbml

    assert MODEL_PATH.read_text(encoding="utf-8") == model_sbml()


def test_a_map_of_the_id_of_a_panel_is_refused() -> None:
    twin = LOBULE_MAP.model_copy(update={"id": "zones"})
    broken = PROJECT.replace(maps={"zones": twin}, app=None)
    with pytest.raises(ValueError, match="declares the ids \\['zones'\\]"):
        ModelRegistry.of_projects({"lobule": broken})


def test_the_web_app_carries_the_map_and_the_live_figure() -> None:
    from sbmlsim.webapp.page import build_app

    bundle = build_app(PROJECT)
    answers = bundle.content["answers"][bundle.content["variant"]]
    assert list(answers["maps"]) == ["lobule"]
    assert list(answers["figures"]) == ["flow_figure"]
    assert "created" not in bundle.content


def test_the_web_app_does_not_carry_the_curves_of_a_run(tmp_path: Path) -> None:
    """The page of a model is the same whatever its simulations compute."""
    from sbmlsim.webapp.page import build_app

    first = build_app(PROJECT).content
    figure = first["answers"][first["variant"]]["figures"]["flow_figure"]["declaration"]
    bound = {binding["element"] for binding in figure["bindings"]}
    spec = figure["spec"]
    assert all(
        e["x"] == [] == e["y"]
        for plot in spec["plots"]
        for e in plot["elements"]
        if e["id"] in bound
    )
    # a run of other numbers, e.g. of another engine, gives the same bundle
    other = PROJECT.replace(
        simulator=PROJECT.simulator.model_copy(update={"relative_tolerance": 1e-4})
    )
    second = build_app(other).content
    assert (
        second["answers"][second["variant"]]["figures"]["flow_figure"]["declaration"][
            "spec"
        ]
        == spec
    )


def test_a_live_figure_of_doses_draws_the_curves_of_its_experiment() -> None:
    """The figure of the eleven doses of Weir 1998 at its defaults is the static one.

    The simulation outputs the 7501 times of the experiment from -120 h with
    two rows at every dose after the start, and every bound curve of the live
    figure is the curve of the experiment, bitwise.
    """
    from examples.panels.hctz import PROJECT as HCTZ
    from sbmlsim.panel import ExperimentFigure

    weir = ExperimentFigure(
        id="weir", title="Weir 1998", experiment="Weir1998", figure="Fig2_Fig3_Tab4"
    )
    project = HCTZ.replace(live_figures={weir.id: weir}, app=None)
    registry = ModelRegistry.of_projects({"hctz": project})
    with TestClient(create_app(registry)) as client:
        figure = live_from_payload(client.get("/api/models/hctz/figures/weir").json())
        body = client.post("/api/models/hctz/figures/weir/simulate", json={}).json()
    (simulation,) = figure.simulations.values()
    assert (simulation.start, simulation.output, len(simulation.times)) == (
        -7200.0,
        "times",
        7501,
    )
    simulator = project.simulator.simulator(n_workers=1)
    runner = project.experiment_runner(
        project.experiment_classes(["Weir1998"]), simulator=simulator
    )
    experiment = runner.experiments["Weir1998"]
    experiment.run(simulator, keep_results=True)
    result = experiment.results["task_hctz25"]
    assert len(figure.bindings) == 3
    for binding in figure.bindings:
        curve = body["elements"][binding.element]
        times = result.q["time"].to("hr").magnitude.reshape(-1)
        values = result.q[binding.y].to(binding.unit).magnitude.reshape(-1)
        assert curve["x"] == times.tolist()
        assert curve["y"] == values.tolist()
        # a dose after the start is two rows, before and after it
        assert curve["x"].count(0.0) == 2


def test_a_panel_of_the_steps_of_the_integrator_runs_no_grid() -> None:
    from examples.panels.lobule import ZONES_PANEL
    from sbmlsim.serve.runner import PanelRunner, StepsGridError

    steps = ZONES_PANEL.model_copy(
        update={
            "id": "steps",
            "simulation": ZONES_PANEL.simulation.model_copy(update={"output": "steps"}),
        }
    )
    project = PROJECT.replace(panels={**PROJECT.load_panels(), steps.id: steps})
    registry = ModelRegistry.of_projects({"lobule": project})
    route = "/api/models/lobule/panels/steps/simulate"
    with TestClient(create_app(registry)) as client:
        refused = client.post(route, json={"grid": {"flow": 3}})
        assert refused.status_code == 422
        assert "'steps' outputs the steps of the integrator" in refused.json()["detail"]
        single = client.post(route, json={"values": {"flow": 0.5}})
    assert single.status_code == 200
    body = single.json()
    assert len(body["curves"]["[O2_z1]"]) == 1
    assert len(body["curves"]["[O2_z1]"][0]) == len(body["x"])
    with pytest.raises(StepsGridError, match="no grid over \\['flow'\\]"):
        PanelRunner(registry).run("lobule", steps, {}, {"flow": 2})


@pytest.mark.parametrize("route", [MAP, FIGURE])
def test_the_hash_of_a_map_and_a_live_figure_covers_the_versions(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """An answer of another version of the engine has another hash.

    `GET /api/sim/{spec_hash}` serves a body as immutable, so a fix of the
    engine must not be served from a cache under the hash of the body before it.
    """
    import sbmlsim.serve.app as app_module

    with TestClient(create_app(registry)) as client:
        before = client.post(f"{route}/simulate", json={"values": {}}).json()
    versions = {**app_module.VERSIONS, "sbmlsim-core": "0.0.0"}
    monkeypatch.setattr(app_module, "VERSIONS", versions)
    with TestClient(create_app(registry)) as client:
        after = client.post(f"{route}/simulate", json={"values": {}}).json()
    assert after["spec_hash"] != before["spec_hash"]


def test_the_columns_of_a_live_figure_are_the_ones_of_its_grid(
    registry: ModelRegistry,
) -> None:
    """A spec without a grid or of a count which is no positive integer is one column."""
    figure = registry.entry("lobule").lives()["flow_figure"]
    grid = figure.spec["grid"]
    assert figure.columns == grid["columns"]
    for spec, columns in (
        ({**figure.spec, "grid": {**grid, "columns": 3}}, 3),
        ({key: value for key, value in figure.spec.items() if key != "grid"}, 1),
        ({**figure.spec, "grid": {**grid, "columns": True}}, 1),
        ({**figure.spec, "grid": {**grid, "columns": 0}}, 1),
        ({**figure.spec, "grid": {**grid, "columns": 2.0}}, 1),
    ):
        assert figure.model_copy(update={"spec": spec}).columns == columns
