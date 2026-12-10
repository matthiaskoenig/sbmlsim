"""The HTTP API over the panels of the served models.

The model, the panel and the application of the tests are the fixtures of
`tests/serve/conftest.py`; the tests of the runner build their own.
"""

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from pydantic import ValidationError

import sbmlsim
from examples.hctz_fitting import MODEL_PATH
from examples.panels.hctz import EGFR_STAGES, END, POINTS
from sbmlsim.panel import CONTRACT, MAX_KNOBS, Choice, Knob, Panel, Scenario
from sbmlsim.project import Project
from sbmlsim.serve.app import FAILED, MAX_ERRORS, NO_APP, create_app
from sbmlsim.serve.payload import (
    MAX_ID,
    PanelsResponse,
    PanelSummary,
    Provenance,
    SimulateRequest,
)
from sbmlsim.serve.runner import ModelEntry, ModelRegistry, PanelRunner
from tests.serve.conftest import APP, PANEL, SIMULATE

#: the reference of the project of the HCTZ example
HCTZ_REFERENCE = "examples.hctz_fitting.project:PROJECT"


def test_healthz_answers_without_a_model(client: TestClient) -> None:
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["sbmlsim"] == sbmlsim.__version__


def test_models_lists_the_registered_models(client: TestClient) -> None:
    body = client.get("/api/models").json()
    assert [model["id"] for model in body["models"]] == ["hctz"]
    assert body["models"][0]["title"] == "Hydrochlorothiazide"
    assert body["contract"] == CONTRACT


def test_the_panels_of_a_model_are_listed(client: TestClient) -> None:
    body = client.get("/api/models/hctz/panels").json()
    assert [panel["id"] for panel in body["panels"]] == [
        "renal_plasma",
        "renal_urine",
        "dose_plasma",
        "dose_urine",
        "patient_plasma",
        "patient_urine",
        "dosing_plasma",
        "dosing_urine",
    ]
    assert body["panels"][0]["title"] == "Plasma concentration over the renal function"
    assert body["contract"] == CONTRACT


def test_a_panel_is_served_as_the_contract(client: TestClient) -> None:
    body = client.get(PANEL).json()
    assert body["contract"] == "panel/2"
    assert [axis["id"] for axis in body["axes"]] == ["egfr", "dose"]
    assert body["limits"]["grid"] == 64


def test_the_app_route_answers_the_contract(client: TestClient) -> None:
    body = client.get(APP).json()
    assert body["contract"] == "app/1"
    assert body["pages"][0]["panels"] == ["renal_plasma", "renal_urine"]
    assert body["title"] == "Hydrochlorothiazide"
    assert body["pages"][0]["id"] == "renal"
    assert [page["panels"] for page in body["pages"]] == [
        ["renal_plasma", "renal_urine"],
        ["dose_plasma", "dose_urine"],
        ["patient_plasma", "patient_urine"],
        ["dosing_plasma", "dosing_urine"],
    ]
    assert [page["scenarios"] for page in body["pages"][:2]] == [[], []]
    assert [one["id"] for one in body["pages"][2]["scenarios"]] == [
        "healthy",
        "moderate",
        "severe",
    ]
    assert body["licenses"] == ["CC BY-SA 4.0"]
    assert body["doi"] == "10.5281/zenodo.0000000"
    assert body["variants"] == []


def test_the_app_names_the_variant_it_answers(
    client: TestClient, project: Project
) -> None:
    """The default variant of the project without a query, the queried one with it."""
    default = next(iter(project.variants))
    assert client.get(APP).json()["variant"] == default
    assert client.get(APP, params={"variant": default}).json()["variant"] == default


def test_the_app_route_names_the_knobs_the_panels_of_each_page_share(
    client: TestClient,
) -> None:
    """Both panels of every HCTZ page declare both knobs, so both are shared.

    The knobs are derived from the panels and are no part of the declaration
    of the app: they are the declarations of the panels, in the order the first
    panel of a page lists them, and name the panels they set.
    """
    body = client.get(APP).json()
    panels = {
        one: client.get(f"/api/models/hctz/panels/{one}").json()
        for page in body["pages"]
        for one in page["panels"]
    }
    assert body["shared"] == {
        page["id"]: [
            {
                "knob": axis,
                "panels": [
                    {"id": one, "title": panels[one]["panel"]["title"]}
                    for one in page["panels"]
                ],
            }
            for axis in panels[page["panels"][0]]["axes"]
        ]
        for page in body["pages"]
    }
    assert [one["knob"]["id"] for one in body["shared"]["renal"]] == ["egfr", "dose"]
    assert [one["knob"]["id"] for one in body["shared"]["dose"]] == ["dose", "egfr"]
    assert body["shared"]["renal"][1]["knob"]["kind"] == "choice"
    assert body["shared"]["dose"][0]["knob"]["kind"] == "range"
    assert [one["title"] for one in body["shared"]["renal"][0]["panels"]] == [
        "Plasma concentration over the renal function",
        "Urinary excretion over the renal function",
    ]


def test_the_app_route_names_the_heads_of_the_panels_of_each_page(
    client: TestClient,
) -> None:
    """The app carries the title and the subtitle of every panel of a page.

    They are the heads of the declarations of the panels, in the order the page
    shows them, which a shell reserves the head of a card for before its panel
    has read its own declaration; they are no part of the declaration of the
    app.
    """
    body = client.get(APP).json()
    panels = {
        one: client.get(f"/api/models/hctz/panels/{one}").json()["panel"]
        for page in body["pages"]
        for one in page["panels"]
    }
    assert body["heads"] == {
        page["id"]: [
            {
                "id": one,
                "title": panels[one]["title"],
                "subtitle": panels[one]["subtitle"],
                "kind": "panel",
                "columns": None,
            }
            for one in page["panels"]
        ]
        for page in body["pages"]
    }
    assert [one["id"] for one in body["heads"]["renal"]] == [
        "renal_plasma",
        "renal_urine",
    ]
    assert all(one["subtitle"] != "" for one in body["heads"]["renal"])


def test_a_knob_one_panel_of_a_page_declares_is_no_shared_knob(
    project: Project,
) -> None:
    """A knob one panel of a page declares is that panel's and no knob of the page."""
    app = project.load_app()
    assert app is not None
    plasma = project.panels_of()["renal_plasma"]
    renal_only = plasma.model_copy(update={"id": "renal_only", "knobs": (EGFR_STAGES,)})
    urine = project.panels_of()["dose_urine"]
    reordered = urine.model_copy(
        update={"id": "reordered", "knobs": tuple(reversed(urine.knobs))}
    )
    lone = project.replace(
        panels={
            **project.load_panels(),
            "renal_only": renal_only,
            "reordered": reordered,
        },
        app=app.model_copy(
            update={
                "pages": (
                    app.pages[0].model_copy(
                        update={"panels": ("renal_only", "renal_urine"), "scan": ()}
                    ),
                    # a page of no scan, which would make its knob the page's
                    app.pages[1].model_copy(
                        update={"panels": ("dose_plasma",), "scan": ()}
                    ),
                    app.pages[1].model_copy(
                        update={
                            "id": "order",
                            "panels": ("dose_plasma", "reordered", "dose_urine"),
                            "scan": (),
                        }
                    ),
                )
            }
        ),
    )
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=lone, title="Hydrochlorothiazide")}
    )
    with TestClient(create_app(registry)) as client:
        body = client.get(APP).json()
    shared = body["shared"]
    # every page names the heads of its panels, also a page which shares nothing
    assert {
        page: [one["id"] for one in heads] for page, heads in body["heads"].items()
    } == {
        "renal": ["renal_only", "renal_urine"],
        "dose": ["dose_plasma"],
        "order": ["dose_plasma", "reordered", "dose_urine"],
    }
    # the renal function is declared by both panels of the page and the dose by
    # the urine panel alone; a page of one panel shares nothing
    assert [one["knob"]["id"] for one in shared["renal"]] == ["egfr"]
    assert [one["id"] for one in shared["renal"][0]["panels"]] == [
        "renal_only",
        "renal_urine",
    ]
    assert shared["dose"] == []
    # the order is the one of the first panel which declares the knobs
    assert [one["knob"]["id"] for one in shared["order"]] == ["dose", "egfr"]
    # and a knob sets every panel of the page which declares it
    assert [one["id"] for one in shared["order"][0]["panels"]] == [
        "dose_plasma",
        "reordered",
        "dose_urine",
    ]


def test_a_knob_a_scenario_sets_is_owned_by_the_shell_of_its_page(
    project: Project,
) -> None:
    """A scenario sets a knob one panel of the page declares, so the shell owns it.

    The page of one panel shares no knob of its own, and the scenario hoists the
    dose into `shared`, while the renal function, which it does not set, stays
    the panel's.
    """
    app = project.load_app()
    assert app is not None
    scenario = Scenario(id="low", label="12.5 mg", values={"dose": 12.5})
    hoisted = project.replace(
        app=app.model_copy(
            update={
                "pages": (
                    app.pages[0],
                    app.pages[1].model_copy(
                        update={"panels": ("dose_plasma",), "scenarios": (scenario,)}
                    ),
                )
            }
        )
    )
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=hoisted, title="Hydrochlorothiazide")}
    )
    with TestClient(create_app(registry)) as client:
        body = client.get(APP).json()
        axes = client.get("/api/models/hctz/panels/dose_plasma").json()["axes"]
    assert body["pages"][1]["scenarios"] == [
        {"id": "low", "label": "12.5 mg", "values": {"dose": 12.5}}
    ]
    assert body["pages"][0]["scenarios"] == []
    title = "Plasma concentration over the dose"
    assert axes[0]["id"] == "dose"
    assert body["shared"]["dose"] == [
        {"knob": axes[0], "panels": [{"id": "dose_plasma", "title": title}]}
    ]
    assert [one["knob"]["id"] for one in body["shared"]["renal"]] == ["egfr", "dose"]


def test_the_app_route_loads_no_model(client: TestClient, never_loads: None) -> None:
    """The app is the declaration of the project, no model is read for it."""
    assert client.get(APP).status_code == 200


def test_a_model_without_an_app_is_404(project: Project) -> None:
    without = ModelRegistry(
        {
            "hctz": ModelEntry(
                id="hctz",
                project=project.replace(app=None),
                title="Hydrochlorothiazide",
            )
        }
    )
    with TestClient(create_app(without)) as client:
        response = client.get(APP)
        assert response.status_code == 404
        assert response.json() == {"detail": NO_APP}
        assert "hctz" not in response.text


def test_the_app_of_an_unknown_model_is_404(client: TestClient) -> None:
    assert client.get("/api/models/nope/app").status_code == 404
    reference = "/api/models/pkdb_models.models.hctz:PROJECT/app"
    assert client.get(reference).status_code == 404


def test_simulate_answers_a_grid_with_provenance_and_a_hash(
    client: TestClient,
) -> None:
    # the renal function is a choice knob, so a grid over it runs its stages
    stages = len(EGFR_STAGES.choices)
    body = client.post(
        SIMULATE, json={"values": {"dose": 25.0}, "grid": {"egfr": stages}}
    ).json()
    assert body["contract"] == CONTRACT
    assert len(body["curves"]["[Cve_hctz]"]) == stages
    assert len(body["x"]) == POINTS + 1
    assert [axis["id"] for axis in body["dims"]] == ["egfr"]
    assert len(body["dims"][0]["values"]) == stages
    assert body["units"]["x"] == "min"
    assert body["units"]["[Cve_hctz]"] == "μM"
    assert body["status"] == {"ok": True, "points": stages, "failed": []}
    provenance = body["provenance"]
    assert provenance["sbmlsim"] == sbmlsim.__version__
    assert provenance["model"] == "hctz"
    assert provenance["panel"] == "renal_plasma"
    # the demo names no engine, so its runs are on the default engine
    assert provenance["engine"] == "core"
    assert len(provenance["model_sha256"]) == 64
    assert provenance["seconds"] > 0.0
    assert len(body["spec_hash"]) == 64


def test_the_hash_is_the_one_of_the_resolved_request(client: TestClient) -> None:
    """A knob which a request leaves out is its default, the same request."""
    given = client.post(SIMULATE, json={"values": {"dose": 25.0}, "grid": {}}).json()
    left_out = client.post(SIMULATE, json={"values": {}, "grid": {}}).json()
    assert left_out["spec_hash"] == given["spec_hash"]
    other = client.post(SIMULATE, json={"values": {"dose": 12.5}, "grid": {}}).json()
    assert other["spec_hash"] != given["spec_hash"]


def test_the_hash_covers_the_declaration_of_the_panel(
    client: TestClient, project: Project, panel: Panel
) -> None:
    """A panel of a project changes no SBML, so the model hash alone is not enough.

    A response is read back by its hash, so a changed declaration must not
    answer under the hash of the one before it.
    """
    shorter = panel.model_copy(
        update={"simulation": panel.simulation.model_copy(update={"end": END / 2.0})}
    )
    changed = ModelRegistry(
        {
            "hctz": ModelEntry(
                id="hctz",
                project=project.replace(panels={panel.id: shorter}),
                title="Hydrochlorothiazide",
            )
        }
    )
    body = {"values": {}, "grid": {}}
    declared = client.post(SIMULATE, json=body).json()
    with TestClient(create_app(changed)) as other:
        redeclared = other.post(SIMULATE, json=body).json()
    # the same model, the same ids and the same request, another panel
    assert redeclared["provenance"]["model"] == declared["provenance"]["model"]
    assert redeclared["provenance"]["panel"] == declared["provenance"]["panel"]
    assert (
        redeclared["provenance"]["model_sha256"]
        == declared["provenance"]["model_sha256"]
    )
    assert redeclared["x"][-1] == declared["x"][-1] / 2.0
    assert redeclared["spec_hash"] != declared["spec_hash"]


def test_the_hash_covers_the_derived_targets_and_the_limits_of_a_panel(
    project: Project, panel: Panel
) -> None:
    """The extension of the declaration is part of it, so of the hash as well."""
    crcl = Knob(
        id="crcl",
        label="creatinine clearance",
        unit="ml/min",
        min=10.0,
        max=150.0,
        default=55.0,
    )

    def answer(formula: str, **limits: float) -> dict[str, Any]:
        derived = panel.model_copy(
            update={
                "knobs": (crcl, *panel.knobs[1:]),
                "simulation": panel.simulation.model_copy(
                    update={"derived": {"f_renal_function": formula}}
                ),
                **limits,
            }
        )
        entry = ModelEntry(
            id="hctz",
            project=project.replace(panels={panel.id: derived}),
            title="Hydrochlorothiazide",
        )
        with TestClient(create_app(ModelRegistry({"hctz": entry}))) as client:
            response = client.post(SIMULATE, json={"values": {}, "grid": {}})
            assert response.status_code == 200
            return response.json()

    declared = answer("min(crcl / 110, 1)")
    other = answer("min(crcl / 55, 1)")
    limited = answer("min(crcl / 110, 1)", y_max=2.0)
    assert len({declared["spec_hash"], other["spec_hash"], limited["spec_hash"]}) == 3
    # a clearance of 55 ml/min is half the renal function of the one and the
    # whole of the other, so the curves differ, while the limits change none
    assert declared["curves"] != other["curves"]
    assert declared["curves"] == limited["curves"]


def test_the_hash_covers_the_settings_of_the_simulator(
    client: TestClient, project: Project
) -> None:
    """The tolerances are the numbers of the curves as much as the engine is."""
    tightened = project.replace(
        simulator=project.simulator.model_copy(update={"relative_tolerance": 1e-10})
    )
    changed = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=tightened, title="Hydrochlorothiazide")}
    )
    body = {"values": {}, "grid": {}}
    loose = client.post(SIMULATE, json=body).json()
    with TestClient(create_app(changed)) as other:
        tight = other.post(SIMULATE, json=body).json()
    assert tight["provenance"]["model_sha256"] == loose["provenance"]["model_sha256"]
    assert tight["provenance"]["engine"] == loose["provenance"]["engine"]
    assert tight["spec_hash"] != loose["spec_hash"]


def test_the_hash_covers_the_versions_of_sbmlsim_and_sbmlsim_core(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer is served by its hash as immutable, so a version is part of it."""
    import importlib.metadata

    import sbmlsim.serve.app as app_module

    assert {
        "sbmlsim": sbmlsim.__version__,
        "sbmlsim-core": importlib.metadata.version("sbmlsim-core"),
    } == app_module.VERSIONS
    registry = ModelRegistry(
        {"hctz": ModelEntry(id="hctz", project=project, title="Hydrochlorothiazide")}
    )
    body = {"values": {}, "grid": {}}
    hashes = []
    for name in ("sbmlsim", "sbmlsim-core"):
        with TestClient(create_app(registry)) as client:
            hashes.append(client.post(SIMULATE, json=body).json()["spec_hash"])
        versions = {**app_module.VERSIONS, name: "0.0.0"}
        monkeypatch.setattr(app_module, "VERSIONS", versions)
        with TestClient(create_app(registry)) as client:
            answer = client.post(SIMULATE, json=body).json()
        assert answer["spec_hash"] != hashes[-1]
        monkeypatch.undo()


def test_a_point_which_does_not_integrate_is_null_and_flagged(
    project: Project, panel: Panel
) -> None:
    """JSON has no `NaN`, a point which failed is `null` and is in the status.

    The panel declares a renal function below its bounds as a choice, for which
    the model does not integrate, so the request is one of the declaration.
    """
    stages = (Choice(label="broken", value=-1.0), *EGFR_STAGES.choices)
    broken = panel.model_copy(
        update={
            "knobs": tuple(
                knob.model_copy(update={"choices": stages})
                if knob.id == "egfr"
                else knob
                for knob in panel.knobs
            )
        }
    )
    registry = ModelRegistry(
        {
            "hctz": ModelEntry(
                id="hctz",
                project=project.replace(panels={panel.id: broken}),
                title="Hydrochlorothiazide",
            )
        }
    )
    with TestClient(create_app(registry)) as client:
        body = client.post(SIMULATE, json={"values": {"egfr": -1.0}, "grid": {}}).json()
    assert body["status"] == {"ok": False, "points": 1, "failed": [0]}
    assert body["curves"]["[Cve_hctz]"][0][-1] is None


def test_a_value_its_knob_does_not_take_is_422_and_runs_nothing(
    client: TestClient, never_runs: None
) -> None:
    """A request runs the states the panel declares and no other.

    A value of a choice knob which is none of its choices, the points of a grid
    over a choice knob which are not its choices, and a value of a range knob
    outside its bounds are the 422 of a knob, naming the knob, the value and
    what the knob takes, before the cache is read.
    """
    for body, said in (
        (
            {"values": {"egfr": 0.5}, "grid": {}},
            "The value 0.5 of the knob 'egfr' of the panel 'renal_plasma' is none "
            "of the choices [0.4, 0.7, 1.0].",
        ),
        (
            {"values": {"dose": 25.0}, "grid": {"egfr": 2}},
            "A grid of 2 points over the knob 'egfr' of the panel 'renal_plasma' "
            "is none it runs: a grid over it runs its 3 choices.",
        ),
    ):
        response = client.post(SIMULATE, json=body)
        assert response.status_code == 422
        assert response.json() == {"detail": said}
    patient = "/api/models/hctz/panels/patient_plasma/simulate"
    for crcl in (9.0, 150.5):
        response = client.post(patient, json={"values": {"crcl": crcl}, "grid": {}})
        assert response.status_code == 422
        assert response.json() == {
            "detail": f"The value {crcl!r} of the knob 'crcl' of the panel "
            "'patient_plasma' is outside the bounds [10.0, 150.0]."
        }


def test_a_value_its_knob_takes_runs_a_stop_or_not(client: TestClient) -> None:
    """A range knob takes every value within its bounds, its stops and the rest."""
    patient = "/api/models/hctz/panels/patient_plasma/simulate"
    for crcl in (10.0, 45.0, 52.3, 150.0):
        response = client.post(
            patient, json={"values": {"crcl": crcl, "dose": 12.5}, "grid": {}}
        )
        assert response.status_code == 200


def test_an_unknown_model_or_panel_is_404(client: TestClient) -> None:
    assert client.get("/api/models/nope/panels/renal").status_code == 404
    reference = "/api/models/pkdb_models.models.hctz:PROJECT/panels/renal"
    assert client.get(reference).status_code == 404
    assert client.get("/api/models/hctz/panels/nope").status_code == 404
    assert client.get("/api/models/nope/panels").status_code == 404
    unknown = client.post(
        SIMULATE.replace("hctz", "nope"), json={"values": {}, "grid": {}}
    )
    assert unknown.status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"values": {}, "grid": {"egfr": 100}},
        {"values": {}, "grid": {"egfr": 0}},
        {"values": {}, "grid": {"egfr": 9, "dose": 8}},
        {"values": {}, "grid": {f"k{i}": 1 for i in range(MAX_KNOBS + 1)}},
        {"values": {str(knob): 1.0 for knob in range(10_000)}, "grid": {}},
    ],
)
def test_a_request_over_the_limits_is_422_and_runs_nothing(
    client: TestClient, never_runs: None, body: dict[str, Any]
) -> None:
    response = client.post(SIMULATE, json=body)
    assert response.status_code == 422


def test_a_request_sets_sixteen_knobs_and_no_more() -> None:
    """The bound of a request is the one of a declaration, `MAX_KNOBS`."""
    knobs = {f"k{i}": 1.0 for i in range(MAX_KNOBS)}
    assert len(SimulateRequest(values=knobs).values) == MAX_KNOBS == 16
    with pytest.raises(ValidationError, match="at most 16"):
        SimulateRequest(values={**knobs, "k16": 1.0})


def test_a_request_of_an_unknown_field_is_422_and_runs_nothing(
    client: TestClient, never_runs: None
) -> None:
    response = client.post(SIMULATE, json={"values": {}, "grid": {}, "steps": 3})
    assert response.status_code == 422


def test_an_unknown_knob_id_is_422_and_loads_no_model(
    client: TestClient, never_loads: None
) -> None:
    """The knobs are checked against the panel before a model is loaded."""
    response = client.post(SIMULATE, json={"values": {"kidney": 1.0}, "grid": {}})
    assert response.status_code == 422
    assert "kidney" in response.json()["detail"]
    response = client.post(SIMULATE, json={"values": {}, "grid": {"kidney": 3}})
    assert response.status_code == 422
    assert "kidney" in response.json()["detail"]


def test_a_value_error_of_a_run_is_500_and_carries_nothing_of_it(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the knob ids of a request are answered, no other `ValueError`.

    A `ValueError` below the runner, e.g. of a knob whose target is no entity
    of the model, carries the inside of the service in its message.
    """

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("'f_renal_function' is no selection of src/sbmlsim")

    monkeypatch.setattr(PanelRunner, "run", broken)
    response = client.post(SIMULATE, json={"values": {}, "grid": {}})
    assert response.status_code == 500
    assert response.json() == {"detail": FAILED}
    assert "f_renal_function" not in response.text


def test_the_body_of_an_invalid_request_does_not_repeat_it(
    client: TestClient, never_runs: None
) -> None:
    """The errors name what is wrong, they do not send the input back."""
    sent = "a_knob_of_no_panel"
    response = client.post(
        SIMULATE, json={"values": {sent: 1.0}, "grid": {"egfr": 1000}}
    )
    assert response.status_code == 422
    assert sent not in response.text
    assert set(response.json()) == {"detail"}
    error = response.json()["detail"][0]
    assert set(error) == {"type", "loc", "msg"}
    assert error["loc"] == ["body", "grid", "egfr"]


def test_a_large_body_is_not_answered_with_a_larger_one(
    client: TestClient, never_runs: None
) -> None:
    """A body of a value per error is answered with `MAX_ERRORS` of them."""
    body = {"values": {str(knob): float("inf") for knob in range(10_000)}, "grid": {}}
    response = client.post(
        SIMULATE,
        content=json.dumps(body),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert len(response.json()["detail"]) <= MAX_ERRORS
    assert len(response.content) < 1024


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_a_value_which_is_no_number_is_422_and_runs_nothing(
    client: TestClient, never_runs: None, value: str
) -> None:
    """`json.loads` reads them, the knobs of a panel do not take them."""
    response = client.post(
        SIMULATE,
        content=f'{{"values": {{"egfr": {value}}}, "grid": {{}}}}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422


def test_the_error_body_carries_no_traceback_and_no_path(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"'{MODEL_PATH}' of {HCTZ_REFERENCE} did not integrate")

    monkeypatch.setattr(PanelRunner, "run", broken)
    response = client.post(SIMULATE, json={"values": {}, "grid": {}})
    assert response.status_code == 500
    assert set(response.json()) == {"detail"}
    text = response.text
    assert "Traceback" not in text
    assert "RuntimeError" not in text
    assert str(MODEL_PATH) not in text
    assert HCTZ_REFERENCE not in text


def test_a_static_directory_is_served_under_the_api(
    registry: ModelRegistry, tmp_path: Path
) -> None:
    (tmp_path / "index.html").write_text("<p>the panel</p>", encoding="utf-8")
    with TestClient(create_app(registry, static=tmp_path)) as client:
        assert client.get("/").text == "<p>the panel</p>"
        body = client.get("/api/models").json()
        assert [model["id"] for model in body["models"]] == ["hctz"]


def test_the_origins_of_a_request_are_the_ones_the_service_is_given(
    registry: ModelRegistry,
) -> None:
    origin = "https://example.org"
    with TestClient(create_app(registry, allow_origins=[origin])) as client:
        response = client.get("/api/models", headers={"origin": origin})
        assert response.headers["access-control-allow-origin"] == origin
    with TestClient(create_app(registry)) as client:
        response = client.get("/api/models", headers={"origin": origin})
        assert "access-control-allow-origin" not in response.headers


@pytest.fixture
def two_variants(project: Project, tmp_path: Path) -> TestClient:
    """A client of the HCTZ project with a second variant of another model.

    The variant is the SBML with one parameter changed, so a request which
    ignores its variant after validating it runs the wrong model.
    """
    text = MODEL_PATH.read_text(encoding="utf-8")
    marker = 'id="f_GFR_Qki" name="relationship GFR and Qki" value="151"'
    assert marker in text
    other = tmp_path / "other.xml"
    other.write_text(
        text.replace(marker, marker.replace('"151"', '"60"')), encoding="utf-8"
    )
    two = project.replace(variants={"default": MODEL_PATH, "other": other})
    entry = ModelEntry(id="hctz", project=two, title="Hydrochlorothiazide")
    return TestClient(create_app(ModelRegistry({"hctz": entry})))


def test_a_request_names_the_variant_which_ran_and_it_selects_another_model(
    two_variants: TestClient,
) -> None:
    body: dict[str, Any] = {"values": {"dose": 25.0}, "grid": {}}
    declared = two_variants.post(SIMULATE, json=body).json()
    named = two_variants.post(SIMULATE, json={**body, "variant": "other"}).json()
    assert declared["provenance"]["variant"] == "default"
    assert named["provenance"]["variant"] == "other"
    assert named["spec_hash"] != declared["spec_hash"]
    assert named["provenance"]["model_sha256"] != declared["provenance"]["model_sha256"]
    # the curves are the ones of the other model and not of the default
    assert named["curves"]["[Cve_hctz]"] != declared["curves"]["[Cve_hctz]"]


def test_a_request_without_a_variant_and_one_naming_the_default_are_one_request(
    two_variants: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[object] = []
    original = PanelRunner.run

    def counted(self: PanelRunner, *args: Any, **kwargs: Any) -> Any:
        runs.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PanelRunner, "run", counted)
    body: dict[str, Any] = {"values": {"dose": 25.0}, "grid": {}}
    left_out = two_variants.post(SIMULATE, json=body).json()
    named = two_variants.post(SIMULATE, json={**body, "variant": "default"}).json()
    assert named["spec_hash"] == left_out["spec_hash"]
    assert named == left_out
    # the second was served from the cache of the first
    assert len(runs) == 1


def test_an_unknown_variant_is_422_and_loads_no_model(
    client: TestClient, never_loads: None
) -> None:
    response = client.post(SIMULATE, json={"values": {}, "grid": {}, "variant": "x"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "'x'" in detail
    assert "default" in detail
    assert "/" not in detail


@pytest.mark.parametrize(
    "body",
    [
        {"values": {"k" * (MAX_ID + 1): 1.0}},
        {"grid": {"k" * (MAX_ID + 1): 2}},
        {"variant": "v" * (MAX_ID + 1)},
    ],
    ids=["value", "grid", "variant"],
)
def test_an_id_longer_than_any_declaration_is_422_and_not_echoed(
    client: TestClient, body: dict[str, Any], never_loads: None
) -> None:
    answer = client.post(SIMULATE, json=body)
    assert answer.status_code == 422
    assert "k" * (MAX_ID + 1) not in answer.text
    assert "v" * (MAX_ID + 1) not in answer.text


def test_the_key_of_a_large_body_is_not_echoed_whole(
    client: TestClient, never_loads: None
) -> None:
    """A key is a part of the `loc` of its error, which is cut to `MAX_ID`."""
    key = "k" * 100_000
    answer = client.post(SIMULATE, json={"values": {key: 1.0}})
    assert answer.status_code == 422
    assert len(answer.content) < 2 * MAX_ID + 1000


@pytest.mark.parametrize("route", [PANEL, f"{PANEL}/data", APP])
def test_a_variant_query_longer_than_any_declaration_is_422_and_not_echoed(
    client: TestClient, route: str, never_loads: None
) -> None:
    long = "v" * (MAX_ID + 1)
    answer = client.get(route, params={"variant": long})
    assert answer.status_code == 422
    assert long not in answer.text
    # the query is still the query: a variant the model does not have is the
    # 422 of the registry, which names it
    answer = client.get(route, params={"variant": "nope"})
    assert answer.status_code == 422
    assert "nope" in answer.text


def test_the_panels_of_a_model_are_listed_as_summaries(client: TestClient) -> None:
    """The body of a listed panel is `PanelSummary`, its name in sbmlsim-web."""
    answer = PanelsResponse.model_validate(client.get("/api/models/hctz/panels").json())
    assert answer.panels
    assert all(isinstance(panel, PanelSummary) for panel in answer.panels)


def test_the_provenance_of_a_response_always_names_its_variant() -> None:
    """The variant of a provenance is resolved, so it is never `null`."""
    fields = {
        "model": "hctz",
        "panel": "renal_plasma",
        "model_sha256": "0" * 64,
        "engine": "core",
        "sbmlsim": sbmlsim.__version__,
        "seconds": 1.0,
        "created": "2026-11-14T10:00:00+00:00",
    }
    assert Provenance(**fields, variant="default").variant == "default"
    with pytest.raises(ValidationError):
        Provenance(**fields, variant=None)  # ty: ignore[invalid-argument-type]


def test_the_hash_of_the_sbml_has_one_source(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hash of a request, its provenance and the warm model read one value.

    The file is hashed once, by the runner, and every reader takes that value,
    so a file rewritten between two reads never gives a request the hash of
    another file than the one its model was loaded from.
    """
    hashed: list[Path] = []

    def fake(path: Path) -> str:
        hashed.append(path)
        return "a" * 64

    monkeypatch.setattr("sbmlsim.serve.runner.file_sha256", fake)
    app = create_app(registry)
    with TestClient(app) as client:
        assert client.get(PANEL).status_code == 200
        body = client.post(SIMULATE, json={}).json()
    assert body["provenance"]["model_sha256"] == "a" * 64
    assert len(hashed) == 1


def _with_figure(project: Project, curve_id: str) -> Project:
    """The project with a figure which selects a panel of the curve `curve_id`."""
    from sbmlsim.panel import AppFigure

    app = project.load_app()
    assert app is not None
    plasma = project.panels_of()["renal_plasma"]
    ghost = plasma.model_copy(
        update={
            "id": "li_gli",
            "curves": (plasma.curves[0].model_copy(update={"id": curve_id}),),
        }
    )
    pages = (
        app.pages[0].model_copy(update={"panels": (*app.pages[0].panels, "li_gli")}),
        *app.pages[1:],
    )
    figure = AppFigure(svg="<svg/>", title="Body", panels={"li/sub:gli": ("li_gli",)})
    return project.replace(
        panels={**project.load_panels(), "li_gli": ghost},
        app=app.model_copy(update={"pages": pages, "figure": figure}),
    )


def test_a_curve_the_model_does_not_have_names_the_id(project: Project) -> None:
    with pytest.raises(ValueError, match="LI__Cpl_nope") as error:
        ModelRegistry.of_projects({"hctz": _with_figure(project, "LI__Cpl_nope")})
    assert "li/sub:gli" in str(error.value)
    assert "'li_gli'" in str(error.value)


def test_a_figure_of_curves_the_model_has_is_accepted(project: Project) -> None:
    registry = ModelRegistry.of_projects({"hctz": _with_figure(project, "[Cve_hctz]")})
    app = registry.entry("hctz").project.load_app()
    assert app is not None and app.figure is not None


def test_the_figure_survives_the_service_and_the_bundle(project: Project) -> None:
    from sbmlsim.serve.export import build_bundle

    registry = ModelRegistry.of_projects({"hctz": _with_figure(project, "[Cve_hctz]")})
    with TestClient(create_app(registry)) as client:
        served = client.get(APP).json()
    content = build_bundle(registry, "hctz").content
    bundled = content["answers"][content["variant"]]["app"]
    for body in (served, bundled):
        assert body["figure"]["panels"] == {"li/sub:gli": ["li_gli"]}
        assert body["figure"]["svg"] == "<svg/>"
        assert body["figure"]["title"] == "Body"
        assert body["pages"][0]["figure"] is False
        assert body["pages"][0]["shown"] == []


def test_an_app_without_a_figure_answers_none(client: TestClient) -> None:
    body = client.get(APP).json()
    assert body["figure"] is None
    assert all(
        page["figure"] is False and page["shown"] == [] for page in body["pages"]
    )


def test_a_restricted_figure_registers_with_the_pages_rebuilt(project: Project) -> None:
    from sbmlsim.panel import AppFigure
    from sbmlsim.panel_figure import restrict_to_model

    app = project.load_app()
    assert app is not None
    plasma = project.panels_of()["renal_plasma"]
    real = plasma.curves[0]

    def panel(pid: str, *ids: str) -> Panel:
        curves = tuple(real.model_copy(update={"id": one}) for one in ids)
        return plasma.model_copy(update={"id": pid, "curves": curves})

    panels = {
        "li_gli": panel("li_gli", "[Cve_hctz]", "LI__nope"),
        "ki": panel("ki", "KI__nope"),
    }
    figure = AppFigure(
        svg="<svg/>", title="Body", panels={"li/sub:gli": ("li_gli",), "ki": ("ki",)}
    )
    kept, restricted, dropped = restrict_to_model(
        panels, figure, lambda one: one == "[Cve_hctz]"
    )
    assert dropped == ("LI__nope", "KI__nope")
    assert restricted.panels == {"li/sub:gli": ("li_gli",), "ki": ()}
    page = app.pages[0]

    def declared(have: dict[str, Panel], ready: AppFigure) -> Project:
        pages = (
            page.model_copy(update={"panels": (*page.panels, *have)}),
            *app.pages[1:],
        )
        return project.replace(
            panels={**project.load_panels(), **have},
            app=app.model_copy(update={"pages": pages, "figure": ready}),
        )

    # the pages of the app list the panels which survived
    ModelRegistry.of_projects({"hctz": declared(kept, restricted)})
    # the pages still list the panels the model lacks curves of
    with pytest.raises(ValueError, match="LI__nope"):
        ModelRegistry.of_projects({"hctz": declared(panels, figure)})
