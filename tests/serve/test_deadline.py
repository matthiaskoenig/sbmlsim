"""The wall clock deadline of the service, `python -m sbmlsim.serve --timeout`.

The deadline belongs to the runtime of the engine, one per process, which a
worker of the tests created long before, so a run under a deadline runs in a
process of its own; `set_timeout` is tested against a runtime which was not
created yet.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sbmlsim.model import model_core
from sbmlsim.serve import cli

#: the root of the repository, which the process of a run imports from
ROOT = Path(__file__).resolve().parents[2]

#: a run of the HCTZ panel of the renal function on a model which creeps: a
#: step of the integrator of at most 1e-4 minutes over a day, 14 million steps,
#: which the deadline of the process interrupts
CREEPING = """
import json, time
from fastapi.testclient import TestClient
from examples.panels.hctz import PROJECT
from sbmlsim.serve.app import create_app
from sbmlsim.serve.runner import ModelEntry, ModelRegistry

settings = PROJECT.simulator.model_copy(
    update={"integrator": {"maximum_time_step": 1e-4, "maximum_num_steps": 10**9}}
)
project = PROJECT.replace(simulator=settings)
registry = ModelRegistry({"hctz": ModelEntry(id="hctz", project=project, title="HCTZ")})
with TestClient(create_app(registry)) as client:
    started = time.perf_counter()
    answer = client.post(
        "/api/models/hctz/panels/renal_plasma/simulate", json={"values": {}}
    )
    seconds = time.perf_counter() - started
print(json.dumps({"code": answer.status_code, "status": answer.json()["status"],
                  "seconds": seconds}))
"""


class _Runtime:
    """A stand-in of the cached `model_core.runtime`, created or not."""

    def __init__(self, created: bool) -> None:
        self.created = created

    def cache_info(self) -> Any:
        """Get the number of runtimes the cache holds."""
        return type("Info", (), {"currsize": int(self.created)})()


def test_a_point_past_the_deadline_is_a_failed_point_and_names_it() -> None:
    """The run answers a 200 with the point failed and frees its thread."""
    pytest.importorskip("fastapi")
    environment = {
        **os.environ,
        model_core.TIMEOUT_VARIABLE: "300",
        "PYTHONPATH": str(ROOT),
    }
    run = subprocess.run(
        [sys.executable, "-c", CREEPING],
        capture_output=True,
        text=True,
        env=environment,
        cwd=ROOT,
        timeout=600,
        check=True,
    )
    answer = json.loads(run.stdout.strip().splitlines()[-1])
    assert answer["code"] == 200
    assert answer["status"] == {"ok": False, "points": 1, "failed": [0]}
    # the run ends at the deadline and not after the day of 14 million steps
    assert answer["seconds"] < 30
    assert "wall clock deadline of its runtime, 300 ms" in run.stderr


def test_the_deadline_is_set_before_the_runtime_is_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_core, "runtime", _Runtime(created=False))
    # empty is no deadline of the environment, and restored after the test
    monkeypatch.setenv(model_core.TIMEOUT_VARIABLE, "")
    assert cli.set_timeout(None) == 30000
    assert os.environ[model_core.TIMEOUT_VARIABLE] == "30000"
    assert cli.set_timeout(2.5) == 2500
    assert cli.set_timeout(0) == 0
    assert os.environ[model_core.TIMEOUT_VARIABLE] == "0"


def test_a_deadline_of_the_environment_is_kept_without_the_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_core, "runtime", _Runtime(created=False))
    monkeypatch.setenv(model_core.TIMEOUT_VARIABLE, "1234")
    assert cli.set_timeout(None) == 1234
    assert cli.set_timeout(1.0) == 1000


def test_a_runtime_which_exists_keeps_its_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_core, "runtime", _Runtime(created=True))
    with pytest.raises(RuntimeError, match="before its deadline was set"):
        cli.set_timeout(1.0)


@pytest.mark.parametrize("value", ["-1", "inf", "nan", "soon"])
def test_a_deadline_which_is_no_number_of_seconds_exits_with_the_usage(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["--model", "toy=tests.project_toy:PROJECT", "--timeout", value])
    assert code == cli.EXIT_USAGE
    assert "--timeout" in capsys.readouterr().err
