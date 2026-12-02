"""The routes, the payloads and the app of a population panel.

The service is the one of the demo `examples.panels.population`, started from
its reference as `python -m sbmlsim.serve --model
population=examples.panels.population:PROJECT` starts it: the population panel
`risk` of 16 patients over a scan of the resected fraction of the liver.
"""

import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from examples.panels.population import PROJECT, RISK
from examples.panels.population_model import MODEL_PATH
from sbmlsim.panel import (
    MAX_KNOBS,
    POPULATION_CONTRACT,
    POPULATION_RESULT_CONTRACT,
    App,
    AppFigure,
    AppPage,
    Knob,
    PageScan,
    Panel,
    PanelCurve,
    PanelSimulation,
    Scenario,
)
from sbmlsim.serve import app as app_module
from sbmlsim.serve import runner as runner_module
from sbmlsim.serve.app import OVERLOADED, create_app
from sbmlsim.serve.payload import PanelSummary, PopulationRequest
from sbmlsim.serve.runner import MAX_WAITING, ModelRegistry, PanelRunner

#: the reference of the demo, the one the command line serves
REFERENCE = "examples.panels.population:PROJECT"
#: the declaration of the population panel of the demo
POPULATION = "/api/models/population/populations/risk"
#: the simulation of that panel
SIMULATE = f"{POPULATION}/simulate"
#: the seconds a wait which must succeed gives up after, i.e. a failed test
TIMEOUT = 120.0


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    """Get the registry of the demo, built from its reference as the service does."""
    return ModelRegistry.of({"population": REFERENCE})


@pytest.fixture(scope="module")
def client(registry: ModelRegistry) -> Iterator[TestClient]:
    """Get a client of the service of the demo, shared by the module."""
    with TestClient(create_app(registry)) as client:
        yield client


def test_the_demo_is_served(client: TestClient) -> None:
    body = client.get("/api/models").json()
    assert [model["id"] for model in body["models"]] == ["population"]
    assert client.get("/api/models/population/app").status_code == 200


def test_the_declaration_route(client: TestClient) -> None:
    response = client.get(POPULATION)
    assert response.status_code == 200
    body = response.json()
    assert body["contract"] == POPULATION_CONTRACT
    assert body["panel"]["id"] == "risk"
    assert [axis["id"] for axis in body["axes"]] == [knob.id for knob in RISK.knobs]
    # the variant of the toy is its default, which a query names alike
    named = client.get(POPULATION, params={"variant": "population"})
    assert named.json() == body


def test_a_simulation_answers_populationresult_1(client: TestClient) -> None:
    response = client.post(SIMULATE, json={"values": {}, "scan": 0.5})
    assert response.status_code == 200
    body = response.json()
    assert body["contract"] == POPULATION_RESULT_CONTRACT
    assert body["scan"] == 0.5
    assert set(body["scalars"]) == {"R15", "pdr", "p", "cmax"}
    assert set(body["draws"]) == {"FUPTAKE", "PVKG", "LIVVOLKG", "LIVBFKG"}
    for values in (*body["scalars"].values(), *body["draws"].values()):
        assert len(values) == 16
    assert body["units"]["cmax"] == "ng/ml"
    assert body["units"]["R15"] is None
    assert body["status"] == {"ok": True, "patients": 16, "failed": []}
    provenance = body["provenance"]
    assert provenance["model"] == "population"
    assert provenance["panel"] == "risk"
    assert provenance["variant"] == "population"
    assert provenance["engine"] == "core"
    assert len(provenance["model_sha256"]) == 64
    # every patient of the toy integrates and has a finite retention
    assert all(value is not None for value in body["scalars"]["R15"])


def test_an_optional_knob_at_its_bound_is_known(client: TestClient) -> None:
    """A value at the lower bound is a value, `None` is unknown (F4)."""
    at_bound = client.post(
        SIMULATE, json={"values": {"liver_volume": 500.0}, "scan": 0.9}
    ).json()
    unknown = client.post(
        SIMULATE, json={"values": {"liver_volume": None}, "scan": 0.9}
    ).json()
    left_out = client.post(SIMULATE, json={"values": {}, "scan": 0.9}).json()
    assert at_bound["draws"]["LIVVOLKG"] != unknown["draws"]["LIVVOLKG"]
    assert at_bound["spec_hash"] != unknown["spec_hash"]
    # a measured liver volume of 500 ml is about 500 / 75 ml/kg
    assert all(
        5.0 < value < 8.5
        for value in at_bound["draws"]["LIVVOLKG"]
        if value is not None
    )
    # an optional knob left out is unknown: the hash and the answer of `None`
    assert left_out["spec_hash"] == unknown["spec_hash"]
    assert left_out == unknown


def test_a_required_knob_left_out_takes_its_default(client: TestClient) -> None:
    left_out = client.post(SIMULATE, json={"values": {}, "scan": 0.1}).json()
    default = client.post(SIMULATE, json={"values": {"bw": 75.0}, "scan": 0.1}).json()
    assert left_out["spec_hash"] == default["spec_hash"]


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({"values": {"nope": 1.0}, "scan": 0.5}, "are no knobs"),
        ({"values": {"bw": 10.0}, "scan": 0.5}, "outside the bounds"),
        ({"values": {"bw": None}, "scan": 0.5}, "is not optional"),
        ({"values": {"resection": 0.5}, "scan": 0.5}, "knob of its scan"),
        ({"values": {}, "scan": 0.3}, "none of its values"),
        ({"values": {}, "scan": 0.5, "variant": "nope"}, "nope"),
    ],
    ids=["knob", "value", "required", "scan_knob", "scan_value", "variant"],
)
def test_the_refusals_are_422(
    client: TestClient, body: dict[str, Any], detail: str
) -> None:
    response = client.post(SIMULATE, json=body)
    assert response.status_code == 422
    assert detail in response.json()["detail"]


@pytest.mark.parametrize(
    "content",
    [
        '{"values": {"bw": NaN}, "scan": 0.5}',
        '{"values": {}, "scan": Infinity}',
        '{"values": {}}',
        '{"values": {}, "scan": 0.5, "grid": {}}',
    ],
    ids=["nan_value", "infinite_scan", "no_scan", "unknown_field"],
)
def test_a_body_which_is_no_request_is_422(client: TestClient, content: str) -> None:
    response = client.post(
        SIMULATE, content=content, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_a_request_has_at_most_max_knobs_values() -> None:
    with pytest.raises(ValueError, match="at most"):
        PopulationRequest(values={f"k{k}": 1.0 for k in range(MAX_KNOBS + 1)}, scan=0.5)


@pytest.mark.parametrize(
    "path",
    [
        "/api/models/nope/populations/risk",
        "/api/models/population/populations/nope",
    ],
)
def test_an_unknown_model_or_population_is_404(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 404
    assert client.post(f"{path}/simulate", json={"scan": 0.5}).status_code == 404


def test_an_answer_is_cached_and_stored(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs: list[float] = []
    original = PanelRunner.population

    def counted(self: PanelRunner, *args: Any, **kwargs: Any) -> Any:
        runs.append(args[3])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PanelRunner, "population", counted)
    with TestClient(create_app(registry)) as client:
        request = {"values": {"bw": 90.0}, "scan": 0.1}
        first = client.post(SIMULATE, json=request)
        second = client.post(SIMULATE, json=request)
        assert first.status_code == second.status_code == 200
        assert second.content == first.content
        assert runs == [0.1]
        stored = client.get(f"/api/sim/{first.json()['spec_hash']}")
        assert stored.status_code == 200
        assert stored.content == first.content
        assert "immutable" in stored.headers["cache-control"]
        # the cached hash of an answer leaves out no other value of the scan
        other = client.post(SIMULATE, json={**request, "scan": 0.5})
        assert other.json()["spec_hash"] != first.json()["spec_hash"]
        assert runs == [0.1, 0.5]


def test_an_interrupted_run_is_not_stored(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "interrupted", lambda _result: True)
    with TestClient(create_app(registry)) as client:
        response = client.post(SIMULATE, json={"values": {"bw": 60.0}, "scan": 0.1})
        assert response.status_code == 200
        stored = client.get(f"/api/sim/{response.json()['spec_hash']}")
        assert stored.status_code == 404


def test_a_busy_model_is_503(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = PanelRunner(registry, max_waiting=1)
    monkeypatch.setattr(app_module, "PanelRunner", lambda _registry: runner)
    entered, release = threading.Event(), threading.Event()

    def hold() -> None:
        with runner.admitted("population"):
            entered.set()
            release.wait(TIMEOUT)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert entered.wait(TIMEOUT)
        with TestClient(create_app(registry)) as client:
            response = client.post(SIMULATE, json={"scan": 0.5})
        assert response.status_code == 503
        assert response.json()["detail"] == OVERLOADED
        assert response.headers["retry-after"] == "2"
    finally:
        release.set()
        thread.join()


def test_a_cached_answer_needs_no_slot_of_a_busy_model(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hash of a built population SBML is read without the admission."""
    runner = PanelRunner(registry, max_waiting=1)
    monkeypatch.setattr(app_module, "PanelRunner", lambda _registry: runner)
    entered, release = threading.Event(), threading.Event()

    def hold() -> None:
        with runner.admitted("population"):
            entered.set()
            release.wait(TIMEOUT)

    with TestClient(create_app(registry)) as client:
        first = client.post(SIMULATE, json={"scan": 0.5})
        assert first.status_code == 200
        thread = threading.Thread(target=hold)
        thread.start()
        try:
            assert entered.wait(TIMEOUT)
            again = client.post(SIMULATE, json={"scan": 0.5})
            assert again.status_code == 200
            assert again.content == first.content
            # a request which is not cached needs the slot
            other = client.post(SIMULATE, json={"scan": 0.9})
            assert other.status_code == 503
        finally:
            release.set()
            thread.join()


def test_a_page_of_every_scan_value_of_a_cold_model_is_never_refused(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client which asks for every value of the scan at once is admitted.

    A request is one value of the scan, so a page asks for at most
    `MAX_SCAN_VALUES` of them, of which a well behaved client keeps at most
    four in flight, below `MAX_WAITING`; each of them waits for the load of
    the cold model and none is refused. The runner admits exactly four
    requests, so a request which held two slots at once would refuse another
    one with a 503.
    """
    assert MAX_WAITING >= 4
    runner = PanelRunner(registry, max_waiting=4)
    monkeypatch.setattr(app_module, "PanelRunner", lambda _registry: runner)
    release = threading.Event()
    load = runner_module._load

    def held(*args: Any) -> Any:
        if not release.wait(timeout=TIMEOUT):
            raise TimeoutError("the test did not release the load")
        return load(*args)

    monkeypatch.setattr(runner_module, "_load", held)
    bodies = [
        *({"values": {}, "scan": scan} for scan in RISK.scan.values),
        {"values": {"liver_volume": 1800.0}, "scan": 0.5},
    ]
    with (
        TestClient(create_app(registry)) as client,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        try:
            futures = [pool.submit(client.post, SIMULATE, json=one) for one in bodies]
            # every request is in the runner, one slot each, waiting for the
            # load of the model, and none was refused
            deadline = time.monotonic() + TIMEOUT
            while runner._in_runner.get("population", 0) < 4:
                assert time.monotonic() < deadline, runner._in_runner
                assert not any(future.done() for future in futures)
                time.sleep(0.01)
            assert not any(future.done() for future in futures)
        finally:
            release.set()
        statuses = [future.result(timeout=TIMEOUT).status_code for future in futures]
    assert statuses == [200] * 4
    assert runner._in_runner == {"population": 0}


def test_the_slot_of_a_request_is_held_while_its_body_is_built(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    held: list[int] = []
    original = app_module.encode_response

    def watched(response: Any) -> bytes:
        held.append(runner._in_runner.get("population", 0))
        return original(response)

    runner = PanelRunner(registry)
    monkeypatch.setattr(app_module, "PanelRunner", lambda _registry: runner)
    monkeypatch.setattr(app_module, "encode_response", watched)
    with TestClient(create_app(registry)) as client:
        assert client.post(SIMULATE, json={"scan": 0.5}).status_code == 200
    assert held == [1]
    assert runner._in_runner == {"population": 0}


def test_the_head_of_a_population_is_its_kind(client: TestClient) -> None:
    body = client.get("/api/models/population/app").json()
    assert body["heads"]["population"] == [
        {
            "id": "risk",
            "title": RISK.title,
            "subtitle": RISK.subtitle,
            "kind": "population",
            "columns": None,
        }
    ]
    assert PanelSummary.of(RISK).kind == "population"
    # the knobs of a population panel are its own, no page shares them
    assert body["shared"]["population"] == []


def _app(page: AppPage, figure: AppFigure | None = None) -> App:
    """Get the app of the toy of one page."""
    return App(title="t", pages=(page,), figure=figure)


def test_a_scenario_cannot_set_a_population_knob() -> None:
    page = AppPage(
        id="population",
        title="Population",
        panels=("risk",),
        scenarios=(Scenario(id="heavy", label="heavy", values={"bw": 120.0}),),
    )
    with pytest.raises(ValueError, match=r"'population'.*'bw'.*population panel"):
        ModelRegistry.of_projects({"population": PROJECT.replace(app=_app(page))})


def test_a_scan_cannot_scan_a_population_knob() -> None:
    page = AppPage(
        id="population",
        title="Population",
        panels=("risk",),
        scan=(PageScan(knob="age", values=(30.0, 60.0)),),
    )
    with pytest.raises(ValueError, match=r"'population'.*'age'.*population panel"):
        ModelRegistry.of_projects({"population": PROJECT.replace(app=_app(page))})


def test_a_region_cannot_open_a_population_knob() -> None:
    page = AppPage(id="population", title="Population", panels=("risk",), figure=True)
    figure = AppFigure(svg="<svg/>", title="t", panels={}, knobs={"liver": ("bw",)})
    with pytest.raises(ValueError, match=r"'population'.*'bw'.*population panel"):
        ModelRegistry.of_projects(
            {"population": PROJECT.replace(app=_app(page, figure))}
        )


def test_a_panel_and_a_population_panel_of_one_knob_id_are_independent() -> None:
    """A knob id of a population panel is its own: a panel of the page shares nothing.

    The panel declares `bw` with other bounds than the population panel, which
    two panels of one page could not; the knob of the page is the one of the
    panel alone, which a scenario sets to a value only the panel takes.
    """
    plain = Panel(
        id="plain",
        title="Plain",
        knobs=(
            Knob(
                id="bw",
                label="body weight",
                target="BW",
                unit="kg",
                min=30.0,
                max=200.0,
                default=75.0,
            ),
        ),
        curves=(PanelCurve(id="C", label="dye"),),
        simulation=PanelSimulation(end=15.0),
    )
    page = AppPage(
        id="population",
        title="Population",
        panels=("plain", "risk"),
        scenarios=(Scenario(id="heavy", label="heavy", values={"bw": 180.0}),),
    )
    project = PROJECT.replace(panels={"plain": plain}, app=_app(page))
    registry = ModelRegistry.of_projects({"population": project})
    with TestClient(create_app(registry)) as client:
        body = client.get("/api/models/population/app").json()
    (shared,) = body["shared"]["population"]
    assert shared["knob"]["max"] == 200.0
    assert [one["id"] for one in shared["panels"]] == ["plain"]
    assert [head["kind"] for head in body["heads"]["population"]] == [
        "panel",
        "population",
    ]


def test_a_variant_of_the_request_is_the_one_of_the_hash_and_the_run(
    tmp_path: Path,
) -> None:
    """The variant is resolved once, so the hash names the variant which runs."""
    from sbmlsim.serve.app import _population_hash

    text = MODEL_PATH.read_text(encoding="utf-8")
    assert '<parameter id="DOSE" name="dose of the dye" value="37.5"' in text
    other = tmp_path / "other.xml"
    other.write_text(
        text.replace(
            '<parameter id="DOSE" name="dose of the dye" value="37.5"',
            '<parameter id="DOSE" name="dose of the dye" value="50.0"',
        ),
        encoding="utf-8",
    )
    project = PROJECT.replace(variants={"population": MODEL_PATH, "other": other})
    registry = ModelRegistry.of_projects({"population": project})
    runner = PanelRunner(registry)
    entry = registry.entry("population")
    with TestClient(create_app(registry)) as client:
        answers = {
            name: client.post(
                SIMULATE,
                json={"scan": 0.5, **({} if name is None else {"variant": name})},
            ).json()
            for name in (None, "population", "other")
        }
    # leaving the variant out and naming the default are one run
    assert answers[None] == answers["population"]
    body = answers["other"]
    assert body["provenance"]["variant"] == "other"
    assert body["spec_hash"] != answers[None]["spec_hash"]
    assert body["scalars"]["cmax"] != answers[None]["scalars"]["cmax"]
    panel = registry.population("population", "risk", "other")
    sha = runner.population_sha256(entry, panel, "other")
    assert body["provenance"]["model_sha256"] == sha
    assert sha != runner.population_sha256(entry, panel, None)
    request = PopulationRequest(scan=0.5, variant="other")
    assert body["spec_hash"] == _population_hash(entry, panel, request, sha, "other")
