"""The scans of a page of an app: their checks, their payload and their runs.

A scan of a page (`sbmlsim.panel.PageScan`) runs one knob of the page over its
values in every panel which declares it, one request of a grid of these values
per panel (`SimulateRequest.grid`); the service resolves the values a scan
declares by its knob and checks them where it registers the model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from examples.panels.hctz import CRCL, DOSE, EGFR_STAGES
from examples.panels.lobule import O2_IN
from sbmlsim.panel import AppPage, PageScan, Panel
from sbmlsim.project import Project
from sbmlsim.serve.app import create_app
from sbmlsim.serve.export import build_bundle
from sbmlsim.serve.payload import AppResponse
from sbmlsim.serve.runner import ModelEntry, ModelRegistry, PanelRunner
from tests.serve.conftest import APP, SIMULATE

#: the simulation of the panels of the page of a patient
PATIENT_SIMULATE = "/api/models/hctz/panels/patient_plasma/simulate"


def _with_page(project: Project, page: AppPage) -> Project:
    """Get the project whose app is the one page."""
    app = project.load_app()
    assert app is not None
    return project.replace(app=app.model_copy(update={"pages": (page,)}))


def _registered(project: Project) -> ModelRegistry:
    """Register a project with the checks of a service, see `ModelRegistry.of`."""
    return ModelRegistry.of_projects({"hctz": project})


def test_the_app_carries_the_values_every_scan_runs(client: TestClient) -> None:
    """A shell reads the values of a scan and never the rule which gave them."""
    pages = {page["id"]: page for page in client.get(APP).json()["pages"]}
    # the stages of a choice knob
    assert pages["renal"]["scan"] == [
        {
            "knob": "egfr",
            "values": [choice.value for choice in EGFR_STAGES.choices],
            "on": False,
        }
    ]
    # four points over the range of the dose, as a grid of 4 runs them
    assert pages["dose"]["scan"] == [
        {"knob": "dose", "values": [12.5, 25.0, 37.5, 50.0], "on": False}
    ]
    # the named stops of a range knob and the choices of the dose
    assert pages["patient"]["scan"] == [
        {
            "knob": "crcl",
            "values": [choice.value for choice in CRCL.choices],
            "on": False,
        },
        {
            "knob": "dose",
            "values": [choice.value for choice in DOSE.choices],
            "on": False,
        },
    ]
    # a page without a scan carries an empty one, every field is dumped
    assert pages["dosing"]["scan"] == []


def test_a_knob_a_page_scans_is_a_knob_of_the_page(project: Project) -> None:
    """The shell sets a scanned knob, so it owns it even when one panel declares it."""
    app = project.load_app()
    assert app is not None
    page = AppPage(
        id="lone",
        title="Lone",
        panels=("dose_plasma",),
        scan=(PageScan(knob="egfr"),),
    )
    entry = ModelEntry(id="hctz", project=_with_page(project, page), title="x")
    assert [one.knob.id for one in entry.shared()["lone"]] == ["egfr"]
    without = page.model_copy(update={"scan": ()})
    lone = ModelEntry(id="hctz", project=_with_page(project, without), title="x")
    assert lone.shared() == {"lone": ()}


@pytest.mark.parametrize(
    ("scan", "message"),
    [
        (PageScan(knob="interval"), "scans a knob which no part of the page declares"),
        (PageScan(knob="dose", values=(5.0, 75.0)), "scans the value 75.0"),
        (
            PageScan(knob="dose", values=(12.5, 30.0)),
            "none of the choices",
        ),
        (PageScan(knob="dose", points=3), "a scan of a choice knob"),
    ],
)
def test_a_scan_the_parts_of_its_page_cannot_run_refuses_the_startup(
    project: Project, scan: PageScan, message: str
) -> None:
    page = AppPage(
        id="renal",
        title="Renal",
        panels=("renal_plasma", "renal_urine"),
        scan=(scan,),
    )
    with pytest.raises(ValueError, match=message) as raised:
        _registered(_with_page(project, page))
    assert "the page 'renal'" in str(raised.value)
    assert "the model 'hctz'" in str(raised.value)


def test_a_scan_of_a_range_knob_without_stops_needs_its_values(
    project: Project,
) -> None:
    page = AppPage(
        id="dose",
        title="Dose",
        panels=("dose_plasma", "dose_urine"),
        scan=(PageScan(knob="dose"),),
    )
    with pytest.raises(ValueError, match="the knob has 0 stops"):
        _registered(_with_page(project, page))


def test_a_scan_of_a_panel_of_the_steps_of_the_integrator_is_refused(
    project: Project,
) -> None:
    """A panel of the steps runs no grid, which a scan is."""
    plasma = project.panels_of()["dose_plasma"]
    steps = Panel.model_validate(
        {
            **plasma.model_dump(),
            "id": "steps",
            "simulation": {**plasma.simulation.model_dump(), "output": "steps"},
        }
    )
    page = AppPage(
        id="dose",
        title="Dose",
        panels=("steps", "dose_urine"),
        scan=(PageScan(knob="dose", points=3),),
    )
    with_steps = _with_page(project, page).replace(
        panels={**project.load_panels(), "steps": steps}
    )
    with pytest.raises(ValueError, match="'steps', which outputs the steps"):
        _registered(with_steps)


def test_a_grid_of_the_values_of_a_scan_draws_a_curve_per_value(
    client: TestClient,
) -> None:
    """A panel runs a scan as one grid, its curves the ones of each value alone."""
    values = [110.0, 45.0, 10.0]
    body = client.post(
        PATIENT_SIMULATE, json={"values": {"dose": 25.0}, "grid": {"crcl": values}}
    ).json()
    assert body["dims"] == [
        {
            "id": "crcl",
            "label": "creatinine clearance",
            "unit": "ml/min",
            "values": values,
        }
    ]
    assert body["status"] == {"ok": True, "points": 3, "failed": []}
    plasma = body["curves"]["[Cve_hctz]"]
    assert len(plasma) == len(values)
    for value, curve in zip(values, plasma, strict=True):
        alone = client.post(
            PATIENT_SIMULATE,
            json={"values": {"dose": 25.0, "crcl": value}, "grid": {}},
        ).json()
        assert curve == alone["curves"]["[Cve_hctz]"][0]
    # the renal function falls with the clearance, so the curves differ
    assert np.nanmax(plasma[0]) < np.nanmax(plasma[2])


def test_a_grid_of_values_and_a_grid_of_a_count_are_answered_alike(
    client: TestClient,
) -> None:
    """The stages of a choice knob given as values are its grid of a count."""
    stages = [choice.value for choice in EGFR_STAGES.choices]
    counted = client.post(
        SIMULATE, json={"values": {"dose": 25.0}, "grid": {"egfr": len(stages)}}
    ).json()
    given = client.post(
        SIMULATE, json={"values": {"dose": 25.0}, "grid": {"egfr": stages}}
    ).json()
    assert given["curves"] == counted["curves"]
    assert given["dims"] == counted["dims"]
    # another request, so another hash, while a count keeps the one it had
    assert given["spec_hash"] != counted["spec_hash"]


def test_a_grid_of_values_is_answered_from_the_cache(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = {"values": {"dose": 25.0}, "grid": {"egfr": [0.4, 1.0]}}
    first = client.post(SIMULATE, json=body).json()
    ran: list[Any] = []
    original = PanelRunner.run

    def counting(self: PanelRunner, *args: Any, **kwargs: Any) -> Any:
        ran.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PanelRunner, "run", counting)
    again = client.post(SIMULATE, json=body).json()
    assert again == first
    assert ran == []
    # the values in another order are another request, its curves reordered
    reversed_body = {"values": {"dose": 25.0}, "grid": {"egfr": [1.0, 0.4]}}
    other = client.post(SIMULATE, json=reversed_body).json()
    assert other["spec_hash"] != first["spec_hash"]
    assert other["curves"]["[Cve_hctz]"] == first["curves"]["[Cve_hctz]"][::-1]


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ({"egfr": [0.4, 0.5]}, "The value 0.5 of the grid over the knob 'egfr'"),
        ({"egfr": [0.4, 0.4]}, "gives the values [0.4] twice"),
        ({"dose": [5.0, 75.0]}, "The value 75.0 of the grid over the knob 'dose'"),
    ],
)
def test_a_grid_of_values_its_knob_does_not_take_is_refused(
    client: TestClient, never_runs: None, grid: dict[str, list[float]], message: str
) -> None:
    response = client.post(SIMULATE, json={"values": {}, "grid": grid})
    assert response.status_code == 422
    assert message in response.json()["detail"]


@pytest.mark.parametrize(
    ("points", "kind", "message"),
    [
        # a count which is no count: the bodies of a grid of a count alone, as
        # sbmlsim 0.61 answered them, one error at the knob
        (
            2.5,
            "int_from_float",
            "Input should be a valid integer, got a number with a fractional part",
        ),
        (
            "a",
            "int_parsing",
            "Input should be a valid integer, unable to parse string as an integer",
        ),
        (None, "int_type", "Input should be a valid integer"),
        (0, "greater_than_equal", "Input should be greater than or equal to 1"),
        (65, "less_than_equal", "Input should be less than or equal to 64"),
        # values which are no values, which 0.61 refused as no count (`int_type`):
        # a list is a grid of values now, so its error is the first of them
        (
            [0.4, "x"],
            "float_parsing",
            "Input should be a valid number, unable to parse string as a number",
        ),
        ([], "too_short", "List should have at least 1 item after validation, not 0"),
        (
            [0.4] * 65,
            "too_long",
            "List should have at most 64 items after validation, not 65",
        ),
    ],
)
def test_a_grid_of_no_points_is_one_error_at_its_knob(
    client: TestClient, never_runs: None, points: Any, kind: str, message: str
) -> None:
    """A bad entry of a grid is the one error it was before a grid took values."""
    response = client.post(SIMULATE, json={"values": {}, "grid": {"egfr": points}})
    assert response.status_code == 422
    assert response.json()["detail"] == [
        {"type": kind, "loc": ["body", "grid", "egfr"], "msg": message}
    ]


def test_the_hash_of_a_grid_of_a_count_is_the_one_it_had(
    registry: ModelRegistry, project: Project
) -> None:
    """A count is hashed as `int(...)` of it, as before a grid took values."""
    from sbmlsim.hashing import canonical_json_sha256
    from sbmlsim.panel import CONTRACT, panel_payload
    from sbmlsim.serve.app import VERSIONS, _spec_hash
    from sbmlsim.serve.payload import SimulateRequest
    from sbmlsim.serve.runner import check_draws

    entry = registry.entry("hctz")
    panel = project.panels_of()["renal_plasma"]
    # a count given as a float is the int it was hashed as
    request = SimulateRequest.model_validate(
        {"values": {"dose": 12.5}, "grid": {"egfr": 3.0}}
    )
    before = canonical_json_sha256(
        {
            "contract": CONTRACT,
            "model": "hctz",
            "panel": panel.id,
            "declaration": panel_payload(panel),
            "variant": "hctz",
            "model_sha256": "a" * 64,
            "values": {"dose": 12.5},
            "grid": {"egfr": 3},
            "draws": check_draws(panel, 0),
            "simulator": entry.project.simulator.model_dump(mode="json"),
            "versions": VERSIONS,
        }
    )
    assert _spec_hash(entry, panel, request, "a" * 64, "hctz") == before


def test_the_panels_of_a_page_which_share_a_simulation_share_the_run_of_a_scan(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two panels of the patient run the values of its scan once."""
    import sbmlsim.serve.runner as runner_module

    scans: list[Any] = []
    original = runner_module._run

    def counting(*args: Any, **kwargs: Any) -> Any:
        scans.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner_module, "_run", counting)
    with TestClient(create_app(registry)) as client:
        for panel in ("patient_plasma", "patient_urine"):
            response = client.post(
                f"/api/models/hctz/panels/{panel}/simulate",
                json={"values": {"dose": 12.5}, "grid": {"crcl": [110.0, 20.0]}},
            )
            assert response.status_code == 200
    assert len(scans) == 1


def test_the_bundle_carries_the_values_every_scan_runs(registry: ModelRegistry) -> None:
    bundle = build_bundle(registry, "hctz")
    pages = {
        page["id"]: page
        for page in bundle.content["answers"][bundle.content["variant"]]["app"]["pages"]
    }
    assert pages["dose"]["scan"] == [
        {"knob": "dose", "values": [12.5, 25.0, 37.5, 50.0], "on": False}
    ]
    assert pages["dosing"]["scan"] == []


def test_a_scan_of_a_page_of_a_map_panel_resolves_against_its_knobs() -> None:
    """The flow and the oxygen of the toy lobule, which its map and panel share."""
    registry = ModelRegistry.of({"lobule": "examples.panels.lobule:PROJECT"})
    entry = registry.entry("lobule")
    app = entry.project.load_app()
    assert app is not None
    payload = AppResponse.of(app, entry.shared(), entry.pages(), "", None, {})
    pages = {page.id: page for page in payload.pages}
    assert [scan.model_dump(mode="json") for scan in pages["map"].scan] == [
        {"knob": "flow", "values": [0.5, 1.0, 2.0], "on": False},
        {"knob": "o2_in", "values": list(O2_IN.values(12)), "on": False},
    ]
    shared = {one.knob.id: one for one in entry.shared()["map"]}
    assert [part.id for part in shared["flow"].panels] == ["lobule", "zones"]
