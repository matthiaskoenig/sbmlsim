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

#: two runs of the HCTZ panel of the renal function on a model which creeps,
#: a step of the integrator of at most 1e-4 minutes over a day, 14 million
#: steps, which the deadline of the process interrupts, or which a bound of
#: the steps ends, a failure of the model: the answers, the runs of the panel
#: (`sbmlsim.serve.runner._run`) and whether the hash of the answer is stored
TWICE = """
import json, sys, time
from fastapi.testclient import TestClient
from examples.panels.hctz import PROJECT
import sbmlsim.serve.runner as runner_module
from sbmlsim.serve.app import create_app
from sbmlsim.serve.runner import ModelEntry, ModelRegistry

runs = []
original = runner_module._run

def counted(*args, **kwargs):
    runs.append(1)
    return original(*args, **kwargs)

runner_module._run = counted
steps = int(sys.argv[1])
settings = PROJECT.simulator.model_copy(
    update={"integrator": {"maximum_time_step": 1e-4, "maximum_num_steps": steps}}
)
project = PROJECT.replace(simulator=settings)
registry = ModelRegistry({"hctz": ModelEntry(id="hctz", project=project, title="HCTZ")})
route = "/api/models/hctz/panels/renal_plasma/simulate"
with TestClient(create_app(registry)) as client:
    answers = []
    for _ in range(2):
        started = time.perf_counter()
        answer = client.post(route, json={"values": {}})
        answers.append({
            "code": answer.status_code,
            "status": answer.json()["status"],
            "seconds": time.perf_counter() - started,
            "hash": answer.json()["spec_hash"],
        })
    stored = client.get(f"/api/sim/{answers[0]['hash']}").status_code
print(json.dumps({"answers": answers, "runs": len(runs), "stored": stored}))
"""


def _twice(milliseconds: str, steps: int) -> tuple[dict[str, Any], str]:
    """Run the panel twice in a process of a deadline, see `TWICE`."""
    pytest.importorskip("fastapi")
    environment = {
        **os.environ,
        model_core.TIMEOUT_VARIABLE: milliseconds,
        "PYTHONPATH": str(ROOT),
    }
    run = subprocess.run(
        [sys.executable, "-c", TWICE, str(steps)],
        capture_output=True,
        text=True,
        env=environment,
        cwd=ROOT,
        timeout=600,
        check=True,
    )
    return json.loads(run.stdout.strip().splitlines()[-1]), run.stderr


class _Runtime:
    """A stand-in of the cached `model_core.runtime`, created or not."""

    def __init__(self, created: bool) -> None:
        self.created = created

    def cache_info(self) -> Any:
        """Get the number of runtimes the cache holds."""
        return type("Info", (), {"currsize": int(self.created)})()


def test_a_point_past_the_deadline_is_a_failed_point_and_is_run_again() -> None:
    """A 200 with the point failed, its thread free, and no cache keeps it.

    Whether a point completes under a deadline depends on the load of the
    machine, so the next request of the state runs it again: neither the run
    nor the answer is stored, and its hash is no answer `GET /api/sim` serves.
    """
    result, stderr = _twice("300", 10**9)
    for answer in result["answers"]:
        assert answer["code"] == 200
        assert answer["status"] == {"ok": False, "points": 1, "failed": [0]}
        # the run ends at the deadline and not after the day of 14 million steps
        assert answer["seconds"] < 30
    assert result["runs"] == 2
    assert result["stored"] == 404
    assert "wall clock deadline of its runtime, 300 ms" in stderr


def test_a_failure_of_the_model_under_a_deadline_stays_cached() -> None:
    """A bound of the steps fails the point whatever the machine does."""
    result, stderr = _twice("60000", 1000)
    for answer in result["answers"]:
        assert answer["status"] == {"ok": False, "points": 1, "failed": [0]}
    assert result["runs"] == 1
    assert result["stored"] == 200
    assert "wall clock deadline" not in stderr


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


@pytest.mark.parametrize(
    ("status", "errors", "milliseconds", "expected"),
    [
        ([0, 0], [], "300", False),
        (
            [1, 0],
            ["The engine 'core' failed to simulate: CV_TOO_MUCH_WORK"],
            "300",
            False,
        ),
        ([1, 0], ["0: wasm trap: interrupt"], "", True),
        (
            [1, 0],
            ["was interrupted on a point by the wall clock deadline of its runtime"],
            "",
            True,
        ),
        # a failed point without its message is taken as interrupted under a
        # deadline, never without one
        ([1, 1], ["CV_TOO_MUCH_WORK"], "300", True),
        ([1, 1], ["CV_TOO_MUCH_WORK"], "", False),
    ],
)
def test_a_run_is_interrupted_when_a_failed_point_may_be_of_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
    status: list[int],
    errors: list[str],
    milliseconds: str,
    expected: bool,
) -> None:
    import numpy as np
    import xarray as xr

    from sbmlsim.result import ScanResult
    from sbmlsim.serve.runner import interrupted

    monkeypatch.setenv(model_core.TIMEOUT_VARIABLE, milliseconds)
    ds = xr.Dataset(
        {"status": (("point",), np.asarray(status, dtype=np.int8))},
        attrs={"errors": errors},
    )
    assert interrupted(ScanResult(ds)) is expected
