"""A loading dose: a first dose of a knob of its own, by a change of a piecewise of the knobs.

A regimen which starts with a loading dose in mg and continues with a
maintenance dose is a change of the first dose, `piecewise(loading,
loading > 0, PODOSE_hctz)`, whose condition reads the knobs alone, and the
changes of the further doses. The service folds the formula with the state
before the change; the static bundle carries it as one form per value under
the condition of the knobs which chooses it (`when`), which a page runs to the
bit as the service does (pkdb_models #627).
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from examples.panels.hctz import PROJECT
from sbmlsim.panel import (
    Choice,
    Knob,
    Panel,
    PanelChange,
    PanelCurve,
    PanelSimulation,
)
from sbmlsim.serve.app import create_app
from sbmlsim.serve.export import BUNDLE_FILE, export_bundles
from sbmlsim.serve.runner import ModelRegistry
from tests.serve.recipes import bundle_model, engine_curves

#: three days in the minutes of the model
END = 3 * 24 * 60.0
#: the route of the panel
ROUTE = "/api/models/hctz/panels/loading/simulate"

DOSE = Knob(
    id="dose",
    label="dose",
    target="PODOSE_hctz",
    unit="mg",
    kind="range",
    min=12.5,
    max=50.0,
    steps=4,
    default=25.0,
)
LOADING = Knob(
    id="loading",
    label="loading dose",
    unit="mg",
    kind="choice",
    choices=(
        Choice(label="none", value=0.0),
        Choice(label="50 mg", value=50.0),
        Choice(label="75 mg", value=75.0),
    ),
    default=0.0,
)
PANEL = Panel(
    id="loading",
    title="A loading dose",
    knobs=(DOSE, LOADING),
    curves=(PanelCurve(id="[Cve_hctz]", label="plasma", unit="uM"),),
    simulation=PanelSimulation(
        end=END,
        points=72,
        preinit={"BW": 75.0},
        changes=(
            PanelChange(
                time=0.0,
                target="PODOSE_hctz",
                formula="piecewise(loading, loading > 0, PODOSE_hctz)",
            ),
            *(
                PanelChange(
                    time=time, target="PODOSE_hctz", formula="PODOSE_hctz + dose"
                )
                for time in (1440.0, 2880.0)
            ),
        ),
    ),
)
#: the project of the panel alone
LOADING_PROJECT = PROJECT.replace(
    panels={PANEL.id: PANEL}, maps={}, live_figures={}, app=None
)


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    """Get the registry of the panel, checked as the service starts."""
    return ModelRegistry.of_projects({"hctz": LOADING_PROJECT})


@pytest.fixture(scope="module")
def client(registry: ModelRegistry) -> Any:
    """Get a client of the service of the panel."""
    with TestClient(create_app(registry)) as client:
        yield client


@pytest.fixture(scope="module")
def exported(
    registry: ModelRegistry, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, Any]]:
    """Get the directory and the content of the bundle of the panel."""
    out = tmp_path_factory.mktemp("bundle")
    export_bundles(registry, out)
    directory = out / "hctz"
    return directory, json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))


@pytest.mark.parametrize("loading", [0.0, 50.0])
def test_the_loading_dose_is_the_first_dose(client: TestClient, loading: float) -> None:
    """The first dose is the loading dose where there is one, else the dose.

    The answer is the one of the panel whose first dose is the number of that
    dose, to the bit.
    """
    served = client.post(
        ROUTE, json={"values": {"dose": 25.0, "loading": loading}}
    ).json()
    fixed = PANEL.model_copy(
        update={
            "id": "fixed",
            "knobs": (DOSE,),
            "simulation": PANEL.simulation.model_copy(
                update={
                    "changes": (
                        PanelChange(
                            time=0.0, target="PODOSE_hctz", value=loading or 25.0
                        ),
                        *PANEL.simulation.changes[1:],
                    )
                }
            ),
        }
    )
    registry = ModelRegistry.of_projects(
        {"hctz": LOADING_PROJECT.replace(panels={fixed.id: fixed})}
    )
    with TestClient(create_app(registry)) as other:
        expected = other.post(
            "/api/models/hctz/panels/fixed/simulate",
            json={"values": {"dose": 25.0}},
        ).json()
    assert served["x"] == expected["x"]
    assert served["curves"] == expected["curves"]
    none = client.post(ROUTE, json={"values": {"dose": 25.0, "loading": 0.0}}).json()
    if loading:
        assert max(served["curves"]["[Cve_hctz]"][0]) > max(
            none["curves"]["[Cve_hctz]"][0]
        )


def test_the_bundle_carries_a_form_per_value_of_the_piecewise(
    exported: tuple[Path, dict[str, Any]],
) -> None:
    _, bundle = exported
    run = bundle["answers"][bundle["variant"]]["panels"]["loading"]["run"]
    first = [form for form in run["forms"] if form["time"] == 0.0]
    condition = [">", ["knob", "loading"], 0.0]
    assert first == [
        {
            "time": 0.0,
            "target": "PODOSE_hctz",
            "constant": ["knob", "loading"],
            "terms": [],
            "at": {},
            "when": condition,
        },
        {
            "time": 0.0,
            "target": "PODOSE_hctz",
            "constant": 0.0,
            "terms": [["PODOSE_hctz", 1.0]],
            "at": {},
            "when": ["!", condition],
        },
    ]
    assert all(form["when"] is None for form in run["forms"] if form["time"] > 0.0)


@pytest.mark.parametrize(
    ("values", "grid"),
    [
        ({"dose": 25.0, "loading": 0.0}, {}),
        ({"dose": 12.5, "loading": 75.0}, {}),
        ({"dose": 50.0}, {"loading": [0.0, 50.0, 75.0]}),
        ({"loading": 50.0}, {"dose": [12.5, 25.0]}),
    ],
)
def test_the_recipe_runs_the_loading_dose_as_the_service(
    client: TestClient,
    exported: tuple[Path, dict[str, Any]],
    values: dict[str, float],
    grid: dict[str, list[float]],
) -> None:
    """A page runs the forms of the loading dose as the service folds it, to the bit."""
    import itertools

    directory, bundle = exported
    served = client.post(ROUTE, json={"values": values, "grid": grid}).json()
    run = bundle["answers"][bundle["variant"]]["panels"]["loading"]["run"]
    assert run["x"] == served["x"]
    model = bundle_model(directory, bundle, run)
    defaults = {knob.id: knob.default for knob in PANEL.knobs}
    ids = list(grid)
    for p, point in enumerate(itertools.product(*(grid[k] for k in ids))):
        state = {**defaults, **values, **dict(zip(ids, point, strict=True))}
        curves = engine_curves(model, run, state)
        for curve, rows in curves.items():
            assert np.array_equal(
                rows, np.asarray(served["curves"][curve][p], dtype=float)
            ), (curve, state)


def test_a_change_a_page_cannot_run_is_refused_when_the_service_starts() -> None:
    """A change whose condition reads the state names the panel, the change and why."""
    bad = PANEL.model_copy(
        update={
            "simulation": PANEL.simulation.model_copy(
                update={
                    "changes": (
                        PanelChange(
                            time=0.0,
                            target="PODOSE_hctz",
                            formula="piecewise(loading, PODOSE_hctz > 0, 1)",
                        ),
                    )
                }
            )
        }
    )
    project = LOADING_PROJECT.replace(panels={bad.id: bad})
    with pytest.raises(
        ValueError,
        match=r"of the change of 'PODOSE_hctz' at 0.0 of the panel 'loading'.*"
        r"is no change a page runs.*reads a selection",
    ):
        ModelRegistry.of_projects({"hctz": project})


@pytest.mark.parametrize(
    ("values", "grid"),
    [
        ({"loading": 0.0, "dose": 5.0}, {}),
        ({"loading": 20.0, "dose": 1.0}, {}),
        ({"loading": 50.0, "dose": 10.0}, {}),
        ({"dose": 5.0}, {"loading": [0.0, 20.0, 50.0]}),
        ({"loading": 0.0}, {"dose": [1.0, 4.0, 7.0, 10.0]}),
    ],
)
def test_the_forms_of_a_piecewise_of_the_knobs_run_as_the_service(
    tmp_path: Path, values: dict[str, float], grid: dict[str, list[float]]
) -> None:
    """A start value, a constant of the logic of the knobs and a piecewise of two forms.

    The toy of events changes `[A]` at the start by the loading, at 45 by a
    constant of a comparison and the logic of the knobs and at 70 by a
    `piecewise` of two forms of the state (`tests.serve.events_toy`), which
    the page runs as the service folds them, to the bit, whichever value of
    a `piecewise` the knobs choose.
    """
    import itertools

    from tests.serve.events_toy import LOADING_PANEL
    from tests.serve.events_toy import PROJECT as EVENTS

    registry = ModelRegistry.of_projects({"events": EVENTS})
    route = "/api/models/events/panels/loading/simulate"
    with TestClient(create_app(registry)) as client:
        served = client.post(route, json={"values": values, "grid": grid}).json()
    export_bundles(registry, tmp_path)
    directory = tmp_path / "events"
    bundle = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
    run = bundle["answers"][bundle["variant"]]["panels"]["loading"]["run"]
    assert {form["time"] for form in run["forms"] if form["when"]} == {0.0, 70.0}
    assert run["x"] == served["x"]
    model = bundle_model(directory, bundle, run)
    defaults = {knob.id: knob.default for knob in LOADING_PANEL.knobs}
    ids = list(grid)
    for p, point in enumerate(itertools.product(*(grid[k] for k in ids))):
        state = {**defaults, **values, **dict(zip(ids, point, strict=True))}
        curves = engine_curves(model, run, state)
        for curve, rows in curves.items():
            assert np.array_equal(
                rows, np.asarray(served["curves"][curve][p], dtype=float)
            ), (curve, state)


@pytest.mark.parametrize(
    "formula",
    [
        "piecewise(loadng, loadng > 0, PODOSE_hctz)",
        "2*piecewise(1, loadng > 0, PODOSE_hctz)",
    ],
)
def test_a_misspelled_knob_is_refused_as_an_unknown_symbol(formula: str) -> None:
    """A symbol which is neither a knob nor an entity is named as such, not as a selection."""
    bad = PANEL.model_copy(
        update={
            "simulation": PANEL.simulation.model_copy(
                update={
                    "changes": (
                        PanelChange(time=0.0, target="PODOSE_hctz", formula=formula),
                    )
                }
            )
        }
    )
    project = LOADING_PROJECT.replace(panels={bad.id: bad})
    with pytest.raises(ValueError, match=r"reads \['loadng'\], which are no knobs"):
        ModelRegistry.of_projects({"hctz": project})
