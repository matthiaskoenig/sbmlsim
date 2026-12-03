"""The service and the bundle name a unit whose factor is no prefix as a reader reads it.

The unit `ml_per_min_1p73m2` of a clearance per body surface area is a unit
of the registry of the name `<id>_<hash>`, which the payloads of a panel, a
map and a live figure and the bundle of the web app never carry: they carry
the name the SBML gives the unit definition, else its expression
(`sbmlsim.units.short_unit`), the creatinine app of pkdb_models labelled its
axis `ml_per_min_1p73m2_691ff7cc`.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, override

import pytest

import sbmlsim.units
from sbmlsim.data import Data
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.model import AbstractModel
from sbmlsim.panel import (
    ExperimentFigure,
    MapGeometry,
    MapPanel,
    MapReadout,
    Panel,
    PanelCurve,
    PanelSimulation,
)
from sbmlsim.plot import Axis, Figure
from sbmlsim.project import Project
from sbmlsim.serve.export import build_bundle
from sbmlsim.serve.runner import ModelRegistry
from sbmlsim.simulation import Scan, Simulation
from sbmlsim.task import Task
from tests.test_unit_text import EXPRESSION, NAME, clearance_sbml

#: the name of a unit of the registry of a model, `<id>_<8 hex digits>`
HASHED = re.compile(r"_[0-9a-f]{8}\b")


@pytest.fixture(autouse=True)
def _recorded_units() -> Iterator[None]:
    """Keep the units of the models recorded by the process as they were."""
    units = dict(sbmlsim.units._MODEL_UNITS)
    names = dict(sbmlsim.units._MODEL_UNIT_NAMES)
    yield
    sbmlsim.units._MODEL_UNITS.clear()
    sbmlsim.units._MODEL_UNITS.update(units)
    sbmlsim.units._MODEL_UNIT_NAMES.clear()
    sbmlsim.units._MODEL_UNIT_NAMES.update(names)


def clearance_experiment(sbml: Path) -> type[SimulationExperiment]:
    """An experiment whose figure draws the clearances in their units."""

    class ClearanceDecay(SimulationExperiment):
        """The decline of the clearance."""

        @override
        def models(self) -> dict[str, AbstractModel | Path]:
            return {"m": AbstractModel(source=sbml)}

        @override
        def simulations(self) -> dict[str, Simulation | Scan]:
            return {"sim": Simulation(start=0.0, end=10.0)}

        @override
        def tasks(self) -> dict[str, Task]:
            return {"task": Task(model="m", simulation="sim")}

        @override
        def figures(self) -> dict[str, Figure]:
            figure = Figure(experiment=self, sid="clearance", num_cols=2)
            named, bare = figure.create_plots(xaxis=Axis("time", unit="min"))
            time = Data("time", task="task")
            named.set_yaxis("crcl", unit="ml_per_min_1p73m2")
            named.curve(x=time, y=Data("crcl", task="task"), label="crcl")
            bare.set_yaxis("crcl", unit="ml_per_min_1p73m2_bare")
            bare.curve(x=time, y=Data("crcl_bare", task="task"), label="bare")
            return {"clearance": figure}

    return ClearanceDecay


def clearance_project(sbml: Path) -> Project:
    """A project of the clearances: a panel, a map and a live figure."""
    panel = Panel(
        id="clearance",
        title="clearance",
        knobs=(),
        curves=(
            PanelCurve(id="crcl", label="crcl"),
            PanelCurve(id="crcl_bare", label="crcl bare"),
            PanelCurve(id="k", label="k"),
        ),
        simulation=PanelSimulation(end=10.0, points=10),
    )
    geometry = MapGeometry(
        ids=("a", "b"),
        rings=(
            (((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),),
            (((1.0, 0.0), (2.0, 0.0), (2.0, 1.0)),),
        ),
    )
    clearance_map = MapPanel(
        id="map",
        title="map",
        geometry=geometry,
        readouts=(MapReadout(id="crcl", label="crcl", targets=("crcl", "crcl_bare")),),
        simulation=PanelSimulation(end=10.0, points=10),
    )
    experiment = clearance_experiment(sbml)
    figure = ExperimentFigure(
        id="figure", title="figure", experiment="ClearanceDecay", figure="clearance"
    )
    return Project(
        name="clearance",
        root=sbml.parent,
        variants={"default": sbml},
        panels={panel.id: panel},
        maps={clearance_map.id: clearance_map},
        experiments=[experiment],
        live_figures={figure.id: figure},
    )


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    sbml = clearance_sbml(tmp_path / "clearance.xml")
    return ModelRegistry.of_projects({"clearance": clearance_project(sbml)})


def _client(registry: ModelRegistry) -> Any:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    return TestClient(create_app(registry))


def test_the_service_names_the_units_as_a_reader_reads_them(
    registry: ModelRegistry,
) -> None:
    models = "/api/models/clearance"
    with _client(registry) as client:
        panel = client.post(f"{models}/panels/clearance/simulate", json={"values": {}})
        clearance_map = client.post(f"{models}/maps/map/simulate", json={"values": {}})
        figure = client.post(f"{models}/figures/figure/simulate", json={"values": {}})
    for response in (panel, clearance_map, figure):
        assert response.status_code == 200, response.text
        assert not HASHED.search(response.text), response.text
    units = panel.json()["units"]
    assert (units["crcl"], units["crcl_bare"], units["k"]) == (
        NAME,
        EXPRESSION,
        "ml/min",
    )
    assert NAME in clearance_map.text
    shown = {e["unit"] for e in figure.json()["elements"].values()}
    assert shown == {NAME, EXPRESSION}


def test_the_bundle_names_the_units_as_a_reader_reads_them(
    registry: ModelRegistry,
) -> None:
    bundle = build_bundle(registry, "clearance").content
    # the unit a binding of a live figure converts its values into is the unit
    # of the registry the service computes with, which no reader sees
    for answers in bundle["answers"].values():
        for figure in answers["figures"].values():
            for binding in figure["declaration"]["bindings"]:
                assert HASHED.search(binding.pop("unit"))
    content = json.dumps(bundle)
    assert not HASHED.search(content)
    assert json.dumps(NAME) in content
    assert json.dumps(EXPRESSION) in content
