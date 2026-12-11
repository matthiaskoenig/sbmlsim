"""A panel of a model with draws of distrib draws them from the seed of its simulation.

sbmlsim-core draws a draw of distrib in an initial assignment from the seed of
a request and refuses a model with draws without one. A panel runs a scan,
whose point `i` draws from `child_seed(seed, i)` of its seed
(`PanelSimulation.seed`); a panel of a model with draws and without a seed is
refused with a message which names the draws and the seed.
"""

import json
from pathlib import Path
from typing import Any, override

import numpy as np
import pytest

from examples.panels.population import PROJECT as POPULATION_PROJECT
from examples.panels.population import RISK
from examples.panels.population_model import MODEL_PATH as POPULATION_MODEL
from sbmlsim.panel import ContractError, Knob, Panel, PanelCurve, PanelSimulation
from sbmlsim.panel_sbml import panels_from_sbml, write_panels
from sbmlsim.project import Project
from sbmlsim.serve.export import build_bundle
from sbmlsim.serve.runner import ModelRegistry, PanelRunner, SeedError
from sbmlsim.simulation import Scan, Simulation
from sbmlsim.simulation.definition import child_seed
from sbmlsim.simulator import Simulator
from tests.serve.draws_toy import END, FIGURES, MODEL_PATH, Decay
from tests.simulator.models import DRAWS, sbml

#: the route of the simulation of a panel of the model `draws`
SIMULATE = "/api/models/draws/panels/{panel}/simulate"

#: the initial values of `x` of the grid of the tests
GRID = [0.5, 1.25, 2.0]


def _panel(panel_id: str = "decay", seed: int | None = 7) -> Panel:
    """A panel of the decay of `x` at the drawn rate `k`, a knob of `x0`."""
    return Panel(
        id=panel_id,
        title="decay",
        knobs=(
            Knob(
                id="x0",
                label="x0",
                target="x0",
                kind="range",
                min=0.5,
                max=2.0,
                steps=3,
                default=1.0,
            ),
        ),
        curves=(PanelCurve(id="x", label="x"),),
        simulation=PanelSimulation(end=1.0, points=4, seed=seed),
    )


def _registry(tmp_path: Path, *panels: Panel) -> ModelRegistry:
    """The registry of the model with a draw of `k` and its panels."""
    path = tmp_path / "draws.xml"
    path.write_text(sbml(DRAWS), encoding="utf-8")
    project = Project(
        name="draws",
        root=tmp_path,
        variants={"default": path},
        panels={panel.id: panel for panel in panels},
    )
    return ModelRegistry.of_projects({"draws": project})


def _client(registry: ModelRegistry) -> Any:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    return TestClient(create_app(registry))


def _x(path: Path, seed: int, x0: float) -> np.ndarray:
    """Get `x` of a simulation of the seed on the grid of the panel."""
    result = Simulator().simulate(
        path,
        Simulation(
            end=1.0,
            times=[0.0, 0.25, 0.5, 0.75, 1.0],
            preinit_changes={"x0": x0},
            seed=seed,
        ),
    )
    return np.asarray(result.values[:, result.columns.index("x")], dtype=float)


def test_a_panel_draws_from_its_seed(tmp_path: Path) -> None:
    """The run of a state draws from the seed, the point `i` of a grid from its child seed."""
    registry = _registry(tmp_path, _panel())
    path = tmp_path / "draws.xml"
    with _client(registry) as client:
        one = client.post(SIMULATE.format(panel="decay"), json={})
        grid = client.post(SIMULATE.format(panel="decay"), json={"grid": {"x0": 3}})
    assert one.status_code == 200, one.text
    (curve,) = one.json()["curves"]["x"]
    np.testing.assert_allclose(curve, _x(path, 7, 1.0), rtol=1e-5)
    # another seed draws another rate, which moves `x` by percents at 1
    assert abs(curve[-1] - _x(path, 8, 1.0)[-1]) > 1e-3

    assert grid.status_code == 200, grid.text
    rows = grid.json()["curves"]["x"]
    assert len(rows) == len(GRID)
    for i, (row, x0) in enumerate(zip(rows, GRID, strict=True)):
        np.testing.assert_allclose(row, _x(path, child_seed(7, i), x0), rtol=1e-5)


def test_two_panels_of_other_seeds_share_no_run(tmp_path: Path) -> None:
    """The seed is part of the run a panel shares with the panels of its state."""
    registry = _registry(tmp_path, _panel("seven", 7), _panel("eight", 8))
    with _client(registry) as client:
        seven = client.post(SIMULATE.format(panel="seven"), json={})
        eight = client.post(SIMULATE.format(panel="eight"), json={})
    assert seven.status_code == eight.status_code == 200
    assert seven.json()["spec_hash"] != eight.json()["spec_hash"]
    assert seven.json()["curves"]["x"] != eight.json()["curves"]["x"]


def test_a_panel_of_a_model_with_draws_without_a_seed_is_refused(
    tmp_path: Path,
) -> None:
    """The refusal names the draws and the seed of the panel to give."""
    registry = _registry(tmp_path, _panel(seed=None))
    with _client(registry) as client:
        response = client.post(SIMULATE.format(panel="decay"), json={})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "k__0" in detail
    assert "PanelSimulation(seed=...)" in detail


def test_the_seed_of_a_panel_is_written_into_its_annotation(tmp_path: Path) -> None:
    """The attribute `seed` of the simulation of a panel, the largest seed included."""
    path = tmp_path / "draws.xml"
    path.write_text(sbml(DRAWS), encoding="utf-8")
    panels = [
        _panel("seven", 7),
        _panel("zero", 0),
        _panel("largest", 2**64 - 1),
        _panel("none", None),
    ]
    write_panels(path, tmp_path / "annotated.xml", panels)

    read, problems = panels_from_sbml(tmp_path / "annotated.xml")
    assert problems == ()
    assert {key: panel.simulation.seed for key, panel in read.items()} == {
        "seven": 7,
        "zero": 0,
        "largest": 2**64 - 1,
        "none": None,
    }
    text = (tmp_path / "annotated.xml").read_text(encoding="utf-8")
    assert text.count('seed="') == 3


def test_a_seed_is_an_integer_of_64_bits() -> None:
    with pytest.raises(ValueError, match="seed"):
        _panel(seed=-1)
    with pytest.raises(ValueError, match="seed"):
        _panel(seed=2**64)


def test_a_bundle_of_a_panel_of_draws_without_a_seed_is_refused(
    tmp_path: Path,
) -> None:
    """A page draws from the seed of a panel, so a panel without one has no bundle."""
    registry = _registry(tmp_path, _panel(seed=None))
    with pytest.raises(
        SeedError, match=r"'decay'.*k__0.*PanelSimulation\(seed=\.\.\.\)"
    ):
        build_bundle(registry, "draws")


def test_the_run_of_a_bundle_carries_the_seed_of_its_panel(tmp_path: Path) -> None:
    """The run of a panel of a seed carries it, the run of a panel without none."""
    path = tmp_path / "plain.xml"
    path.write_text(sbml(DRAWS.replace("normal(1, 0.1)", "1")), encoding="utf-8")
    registry = _registry(tmp_path, _panel("seven", 7), _panel("largest", 2**64 - 1))
    content = build_bundle(registry, "draws").content
    panels = content["answers"][content["variant"]]["panels"]
    assert panels["seven"]["run"]["seed"] == 7
    assert panels["largest"]["run"]["seed"] == 2**64 - 1
    # the digits of the largest seed, which no double holds
    assert '"seed": 18446744073709551615' in json.dumps(content)

    # a panel of a model without draws and without a seed runs without one
    plain = Project(
        name="plain",
        root=tmp_path,
        variants={"default": path},
        panels={"plain": _panel("plain", None)},
    )
    unseeded = ModelRegistry.of_projects({"plain": plain})
    content = build_bundle(unseeded, "plain").content
    runs = content["answers"][content["variant"]]["panels"]
    assert set(runs) == {"plain"}
    assert "seed" not in runs["plain"]["run"]


def test_a_live_figure_of_a_simulation_of_draws_without_a_seed_is_refused() -> None:
    """The experiment of a live figure whose simulation draws without a seed does not run."""

    class Unseeded(Decay):
        @override
        def simulations(self) -> dict[str, Simulation | Scan]:
            return {**super().simulations(), "sim_decay": Simulation(end=END)}

    figure = FIGURES["timecourse"].model_copy(update={"experiment": "Unseeded"})
    project = Project(
        name="draws",
        root=MODEL_PATH.parent,
        variants={"draws": MODEL_PATH},
        experiments=[Unseeded],
        live_figures={"timecourse": figure},
    )
    with pytest.raises(
        ContractError, match=r"k__0 of distrib.*Simulation\(\.\.\., seed=\.\.\.\)"
    ):
        build_bundle(ModelRegistry.of_projects({"draws": project}), "draws")


#: the draw of the uptake `kup` of the toy of a population, as sbmlsim-core
#: reads a draw of distrib
KUP_DRAW = (
    '<initialAssignment symbol="kup"><math '
    'xmlns="http://www.w3.org/1998/Math/MathML"><apply><csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/distrib/normal">normal'
    "</csymbol><cn> 0.3 </cn><cn> 0.03 </cn></apply></math></initialAssignment>"
)


def _population(tmp_path: Path, seed: int | None) -> tuple[PanelRunner, Any, Any]:
    """Get a runner of the toy of a population whose uptake is drawn, its entry and panel."""
    text = POPULATION_MODEL.read_text(encoding="utf-8")
    text = text.replace(
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" '
        'version="1">',
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" '
        'xmlns:distrib="http://www.sbml.org/sbml/level3/version1/distrib/version1" '
        'level="3" version="2" distrib:required="true">',
    ).replace("<listOfInitialAssignments>", "<listOfInitialAssignments>" + KUP_DRAW)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "population.xml"
    path.write_text(text, encoding="utf-8")
    panel = RISK.model_copy(
        update={"simulation": RISK.simulation.model_copy(update={"seed": seed})}
    )
    project = POPULATION_PROJECT.replace(
        root=tmp_path, variants={"population": path}, populations={panel.id: panel}
    )
    registry = ModelRegistry.of_projects({"toy": project})
    return PanelRunner(registry), registry.entry("toy"), panel


def test_the_patients_of_a_population_draw_from_the_seed(tmp_path: Path) -> None:
    """The patients draw from the child seeds of the seed, the same in every run."""
    runner, entry, panel = _population(tmp_path, 7)
    first = runner.population(entry, panel, {}, 0.5)
    again = runner.population(entry, panel, {}, 0.5)
    other_runner, other_entry, other = _population(tmp_path / "other", 8)
    eight = other_runner.population(other_entry, other, {}, 0.5)

    assert first.failed == ()
    np.testing.assert_array_equal(first.scalars["R15"], again.scalars["R15"])
    assert not np.allclose(first.scalars["R15"], eight.scalars["R15"])

    runner, entry, unseeded = _population(tmp_path / "unseeded", None)
    with pytest.raises(SeedError, match=r"'risk'.*kup__0"):
        runner.population(entry, unseeded, {}, 0.5)
