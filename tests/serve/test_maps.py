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
from typing import Any

import numpy as np
import pytest

from examples.panels.lobule import FLOW, LOBULE_MAP, O2_IN, PROJECT
from sbmlsim.engine import Engine
from sbmlsim.model.model_sbml import load_model
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.panel import (
    LIVE_CONTRACT,
    MAP_CONTRACT,
    App,
    AppFigure,
    AppPage,
    live_from_payload,
    map_from_payload,
    map_payload,
)
from sbmlsim.project import Project
from sbmlsim.serve.export import BUNDLE_FILE, export_bundles
from sbmlsim.serve.runner import ModelEntry, ModelRegistry
from sbmlsim.simulation import Change, Scan, Simulation
from sbmlsim.simulator import Simulator

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from sbmlsim.serve.app import ONE_STATE, create_app

#: the routes of the map and of the live figure of the lobule
MAP = "/api/models/lobule/maps/lobule"
FIGURE = "/api/models/lobule/figures/flow_figure"

#: the tolerance of a curve of the recipe of a bundle against the service,
#: relative to the peak of the curve, see `test_export.RTOL`
RTOL = 1e-9


def _registry(engine: Engine | None = None) -> ModelRegistry:
    """Get the registry of the lobule, of the engine the project names without."""
    project = PROJECT
    if engine is not None:
        project = project.replace(
            simulator=project.simulator.model_copy(update={"engine": engine})
        )
    return ModelRegistry(
        {"lobule": ModelEntry(id="lobule", project=project, title=project.title)}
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


def test_a_map_runs_one_state_of_its_knobs(client: TestClient) -> None:
    grid = client.post(f"{MAP}/simulate", json={"grid": {"flow": 3}})
    assert grid.status_code == 422
    assert grid.json()["detail"] == ONE_STATE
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
    response = client.post(f"{FIGURE}/simulate", json={"values": {}})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == {"ok": True, "simulations": 3, "failed": []}
    assert sorted(body["elements"]) == sorted(b.element for b in figure.bindings)
    spec = {
        element["id"]: element
        for plot in figure.spec["plots"]
        for element in plot["elements"]
    }
    for element_id, curve in body["elements"].items():
        assert curve["x_unit"] == "min"
        assert curve["unit"] == "μM"
        assert len(curve["x"]) == len(curve["y"]) == 241
        # at the knobs of the experiment, the end of the live curve is the end
        # of the curve of the static figure, in the units of its axes
        static = spec[element_id]
        assert curve["x"][-1] == pytest.approx(static["x"][-1])
        assert curve["y"][-1] == pytest.approx(static["y"][-1], rel=1e-6, abs=1e-9)
    raised = client.post(f"{FIGURE}/simulate", json={"values": {"o2_in": 0.4}})
    higher = raised.json()["elements"]
    assert all(higher[one]["y"][-1] > body["elements"][one]["y"][-1] for one in higher)
    assert client.post(f"{FIGURE}/simulate", json={"draws": 4}).status_code == 422
    assert client.get("/api/models/lobule/figures/nope").status_code == 404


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
    assert body["figure"]["knobs"] == {"pump": ["flow"], "oxygenator": ["o2_in"]}
    assert body["figure"]["values"] == {"pump": "flow", "oxygenator": "o2_in"}
    # a knob a region opens is a knob the shell of a page of the figure owns
    setup = {one["knob"]["id"]: one for one in body["shared"]["setup"]}
    assert set(setup) == {"flow", "o2_in"}
    assert [panel["id"] for panel in setup["flow"]["panels"]] == ["lobule", "zones"]


def test_a_region_of_a_knob_no_page_declares_is_refused() -> None:
    app = PROJECT.app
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
    """The bundle of the lobule, of the engine roadrunner its recipe runs on."""
    out = tmp_path_factory.mktemp("bundles")
    export_bundles(_registry(Engine.ROADRUNNER), out)
    return out / "lobule"


@pytest.fixture(scope="module")
def bundle(exported: Path) -> dict[str, Any]:
    return json.loads((exported / BUNDLE_FILE).read_text(encoding="utf-8"))


def test_the_bundle_carries_maps_and_live_figures(bundle: dict[str, Any]) -> None:
    answers = bundle["answers"][""]
    assert answers["maps"]["lobule"]["declaration"] == map_payload(LOBULE_MAP)
    run = answers["maps"]["lobule"]["run"]
    assert sorted(run["curves"]) == sorted(
        t for readout in LOBULE_MAP.readouts for t in readout.targets
    )
    assert run["changes"] == []
    assert run["start"] == 0.0
    figure = answers["figures"]["flow_figure"]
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
    with TestClient(create_app(_registry(Engine.ROADRUNNER))) as client:
        served = client.post(f"{MAP}/simulate", json={"values": values}).json()
    run = bundle["answers"][""]["maps"]["lobule"]["run"]
    assert run["x"] == served["x"]
    assert run["units"] == served["units"]
    curves = _recipe_curves(exported, bundle, run, values, (FLOW, O2_IN))
    for curve_id, values_of in curves.items():
        _assert_close(values_of, served["curves"][curve_id][0])


def test_the_recipe_of_a_live_figure_reproduces_the_service(
    exported: Path, bundle: dict[str, Any]
) -> None:
    values = {"o2_in": 0.1}
    with TestClient(create_app(_registry(Engine.ROADRUNNER))) as client:
        served = client.post(f"{FIGURE}/simulate", json={"values": values}).json()
    figure = bundle["answers"][""]["figures"]["flow_figure"]
    for binding in figure["declaration"]["bindings"]:
        run = figure["runs"][binding["simulation"]]
        element = served["elements"][binding["element"]]
        assert run["x"] == element["x"]
        assert run["units"]["x"] == element["x_unit"]
        assert run["units"][binding["y"]] == element["unit"]
        curves = _recipe_curves(exported, bundle, run, values, (O2_IN,))
        _assert_close(curves[binding["y"]], element["y"])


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
) -> dict[str, np.ndarray]:
    """Simulate a run of a bundle with its recipe alone, at a point of its knobs.

    A knob sets its target to `v * factor` over the `preinit` of the run, the
    changes of the run set their targets at their times, the exported SBML
    runs with the settings and the tolerances of its model on the output times
    of the run, and a curve is its selection times its factor.
    """
    model_of = bundle["models"][run["model"]]
    settings = model_of["settings"]
    scalar = settings["absolute_tolerance"]["scalar"]
    simulator = Simulator(
        n_workers=1,
        engine=Engine.ROADRUNNER,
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
    model = simulator.load(load_model(directory / model_of["sbml"], "roadrunner"))
    preinit: dict[str, float] = dict(run["preinit"])
    for knob in knobs:
        recipe = run["knobs"][knob.id]
        if recipe["target"] is not None:
            preinit[recipe["target"]] = (
                float(values.get(knob.id, knob.default)) * recipe["factor"]
            )
    timed: dict[float, dict[str, float]] = {}
    for time, target, value in run["changes"]:
        timed.setdefault(time, {})[target] = value
    times = np.linspace(run["start"], run["end"], run["points"] + 1)
    simulation = Simulation(
        start=run["start"],
        end=run["end"],
        preinit_changes=dict(sorted(preinit.items())),
        changes=[Change(times=t, values=v) for t, v in sorted(timed.items())],
        times=times.tolist(),
    )
    result = simulator.run(
        model,
        Scan(simulation),
        time=times,
        keep=model_of["selections"],
        progress=False,
    )
    return {
        curve_id: np.asarray(result.ds[curve["selection"]].values, dtype=float).reshape(
            -1
        )
        * curve["factor"]
        for curve_id, curve in run["curves"].items()
    }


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
    answers = bundle.content["answers"][""]
    assert list(answers["maps"]) == ["lobule"]
    assert list(answers["figures"]) == ["flow_figure"]
    assert "created" not in bundle.content
