"""The fixture of the panel endpoint of sbmlsim-core, `scripts/panel_fixture.py`.

The script writes the bundle of a project and the answers of the service to
requests, which the tests of sbmlsim-core compare their endpoint with; the
fixtures are declared in `tests/data/panel_fixtures`.
"""

import functools
import importlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from sbmlsim.project import Project
from sbmlsim.serve.app import create_app
from sbmlsim.serve.export import BUNDLE_FILE, CONTRACT, MODELS_DIR, SBML_FILE
from sbmlsim.serve.runner import ModelRegistry

#: the script
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "panel_fixture.py"
#: the reference of the demo of a steady state
REFERENCE = "examples.panels.equilibrium:PROJECT"


@functools.cache
def _script() -> ModuleType:
    """Import the script as a module, once."""
    spec = importlib.util.spec_from_file_location("panel_fixture", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # a dataclass of the module finds its module there
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _declare(path: Path, requests: list[dict[str, object]]) -> Path:
    """Write the declaration of a fixture of the demo into a file."""
    path.write_text(
        json.dumps({"reference": f"equilibrium={REFERENCE}", "requests": requests}),
        encoding="utf-8",
    )
    return path


def test_the_fixture_is_the_bundle_and_the_answers_of_the_service(
    tmp_path: Path,
) -> None:
    script = _script()
    requests: list[dict[str, object]] = [
        {"route": "panels/equilibrium/simulate", "body": {"values": {"f_renal": 0.0}}},
        {"route": "figures/renal/simulate", "body": {"values": {}}},
    ]
    file = _declare(tmp_path / "toy.json", requests)
    out = tmp_path / "fixture"
    assert script.main([str(file), str(out)]) == 0
    bundle = json.loads((out / BUNDLE_FILE).read_text(encoding="utf-8"))
    assert bundle["contract"] == CONTRACT
    assert bundle["model"] == "equilibrium"
    # no time of the export, so a project writes the same fixture again
    assert "created" not in bundle
    for key, model in bundle["models"].items():
        assert model["sbml"] == f"{MODELS_DIR}/{key}/{SBML_FILE}"
        assert (out / model["sbml"]).is_file()
    answers = json.loads((out / script.ANSWERS_FILE).read_text(encoding="utf-8"))
    assert list(answers) == [
        'panels/equilibrium/simulate {"values":{"f_renal":0.0}}',
        'figures/renal/simulate {"values":{}}',
    ]
    registry = ModelRegistry.of({"equilibrium": REFERENCE})
    with TestClient(create_app(registry)) as client:
        for request, answer in zip(requests, answers.values(), strict=True):
            served = client.post(
                f"/api/models/equilibrium/{request['route']}", json=request["body"]
            ).json()
            del served["provenance"]
            assert answer == {
                "route": request["route"],
                "request": request["body"],
                **served,
            }
    # the condition without a steady state is a failed point of the answer
    first = next(iter(answers.values()))
    assert first["status"]["failed"] == [0]
    # the same project writes the same fixture again
    again = tmp_path / "again"
    script.main([str(file), str(again)])
    for name in (BUNDLE_FILE, script.ANSWERS_FILE):
        assert (again / name).read_bytes() == (out / name).read_bytes()


def test_all_writes_every_fixture_of_the_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    declared = tmp_path / "declared"
    declared.mkdir()
    _declare(declared / "toy-bundle.json", [])
    monkeypatch.setattr(script, "FIXTURES_DIR", declared)
    assert script.main(["--all", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "toy-bundle" / BUNDLE_FILE).is_file()
    assert (
        json.loads(
            (tmp_path / "out" / "toy-bundle" / script.ANSWERS_FILE).read_text(
                encoding="utf-8"
            )
        )
        == {}
    )
    with pytest.raises(SystemExit):
        script.main(["toy-bundle", "--all", str(tmp_path / "out")])


def test_a_fixture_is_named_by_its_name_or_its_file() -> None:
    script = _script()
    assert script.fixture_path("lobule-bundle") == (
        script.FIXTURES_DIR / "lobule-bundle.json"
    )
    assert script.fixture_path("x/y.json") == Path("x/y.json")


@pytest.mark.parametrize("path", _script().fixture_paths(), ids=lambda path: path.stem)
def test_every_committed_fixture_names_a_project_and_its_requests(path: Path) -> None:
    """A committed fixture parses and its reference imports a project."""
    script = _script()
    fixture = script.read_fixture(path)
    assert fixture.name.endswith("-bundle")
    assert fixture.requests
    module, _, attribute = fixture.reference.partition(":")
    assert isinstance(getattr(importlib.import_module(module), attribute), Project)
    for route, _body in fixture.requests:
        kind, _part, action = route.split("/")
        assert kind in {"panels", "maps", "figures", "populations"}
        assert action == "simulate"


def test_the_repository_declares_the_fixtures_of_sbmlsim_core() -> None:
    names = [path.stem for path in _script().fixture_paths()]
    assert names == [
        "draws-bundle",
        "equilibrium-bundle",
        "events-bundle",
        "lobule-bundle",
        "population-bundle",
        "protocols-bundle",
    ]


def test_the_fixture_of_a_population_is_its_bundle_and_the_answers(
    tmp_path: Path,
) -> None:
    """The population SBML of each population is a model of the bundle in the directory of its key.

    The fixture holds the demo `risk` and the population `redose`, whose
    simulation has changes (`tests/serve/population_toy.py`).
    """
    script = _script()
    fixture = script.read_fixture(script.fixture_path("population-bundle"))
    out = script.write_fixture(fixture, tmp_path / "population-bundle")
    bundle = json.loads((out / BUNDLE_FILE).read_text(encoding="utf-8"))
    assert bundle["contract"] == CONTRACT == "panelbundle/7"
    populations = bundle["answers"][bundle["variant"]]["populations"]
    assert list(populations) == ["risk", "redose"]
    keys = [populations[one]["run"]["model"] for one in ("risk", "redose")]
    assert len(set(keys)) == 2
    assert sorted(bundle["models"]) == sorted(keys)
    for key in keys:
        assert bundle["models"][key]["sbml"] == f"{MODELS_DIR}/{key}/{SBML_FILE}"
        assert (out / MODELS_DIR / key / SBML_FILE).is_file()
    redose = populations["redose"]["run"]
    assert redose["changes"] == [[10.0, "kup", 0.15]]
    assert [form["time"] for form in redose["forms"]] == [5.0]
    answers = json.loads((out / script.ANSWERS_FILE).read_text(encoding="utf-8"))
    assert len(answers) == len(fixture.requests) == 9
    routes = [answer["route"] for answer in answers.values()]
    assert routes == 6 * ["populations/risk/simulate"] + 3 * [
        "populations/redose/simulate"
    ]
    for answer in answers.values():
        assert answer["contract"] == "populationresult/1"
        assert answer["status"]["patients"] == (
            16 if answer["route"] == "populations/risk/simulate" else 8
        )
        assert "provenance" not in answer
    # the three values of the scan at the defaults, then the known, the
    # heavy and the explicitly unknown requests and the three of redose
    scans = [answer["scan"] for answer in answers.values()]
    assert scans == [0.1, 0.5, 0.9, 0.5, 0.5, 0.5, 0.2, 0.8, 0.8]


def test_a_request_the_service_refuses_is_an_error(tmp_path: Path) -> None:
    script = _script()
    file = _declare(
        tmp_path / "toy.json",
        [{"route": "panels/equilibrium/simulate", "body": {"values": {"x": 1}}}],
    )
    with pytest.raises(RuntimeError, match="with 422"):
        script.main([str(file), str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"requests": []}, "no {reference, requests}"),
        ({"reference": "a:b", "requests": []}, "no ID=MODULE:ATTRIBUTE"),
        ({"reference": "a=b:c", "requests": {}}, "are no list"),
        ({"reference": "a=b:c", "requests": [{"route": "x"}]}, "request 0"),
    ],
)
def test_a_declaration_of_a_fixture_is_checked(
    tmp_path: Path, content: dict[str, object], message: str
) -> None:
    file = tmp_path / "bad.json"
    file.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(message)):
        _script().read_fixture(file)
