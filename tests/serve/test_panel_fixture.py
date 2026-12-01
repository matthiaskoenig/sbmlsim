"""The fixture of the panel endpoint of sbmlsim-core, `scripts/panel_fixture.py`.

The script writes the bundle of a project and the answers of the service to
requests, which the tests of sbmlsim-core compare their endpoint with.
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from sbmlsim.serve.app import create_app
from sbmlsim.serve.export import BUNDLE_FILE, CONTRACT, MODELS_DIR, SBML_FILE
from sbmlsim.serve.runner import ModelRegistry

#: the script
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "panel_fixture.py"
#: the reference of the demo of a steady state
REFERENCE = "examples.panels.equilibrium:PROJECT"


def _script() -> ModuleType:
    """Import the script as a module."""
    spec = importlib.util.spec_from_file_location("panel_fixture", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_fixture_is_the_bundle_and_the_answers_of_the_service(
    tmp_path: Path,
) -> None:
    script = _script()
    requests = [
        {"route": "panels/equilibrium/simulate", "body": {"values": {"f_renal": 0.0}}},
        {"route": "figures/renal/simulate", "body": {"values": {}}},
    ]
    file = tmp_path / "requests.json"
    file.write_text(json.dumps(requests), encoding="utf-8")
    out = tmp_path / "fixture"
    assert script.main([f"equilibrium={REFERENCE}", str(file), str(out)]) == 0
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


def test_a_request_the_service_refuses_is_an_error(tmp_path: Path) -> None:
    script = _script()
    file = tmp_path / "requests.json"
    file.write_text(
        json.dumps(
            [{"route": "panels/equilibrium/simulate", "body": {"values": {"x": 1}}}]
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="with 422"):
        script.main([f"equilibrium={REFERENCE}", str(file), str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_the_requests_are_a_list_of_routes_and_bodies(tmp_path: Path) -> None:
    script = _script()
    file = tmp_path / "requests.json"
    file.write_text(json.dumps([{"route": "panels/x/simulate"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="request 0"):
        script.read_requests(file)
