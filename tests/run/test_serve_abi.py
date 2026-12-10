"""The analyses of the run layer as a process of the unit ABI, `sbmlsim.run.serve`."""

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from sbmlsim import run
from sbmlsim.run.serve import ABI, answer, serve
from tests.run import kinds_dummy

DUMMY = "tests.run.kinds_dummy:DUMMY"

#: the dummy kind as a kind which runs whole
WHOLE = run.Kind(
    name="dummy_whole",
    spec=kinds_dummy.DummySpec,
    run=kinds_dummy.run,
    plan=kinds_dummy.plan,
)

SETTINGS = {"n": 5, "seed": 2}


def _paths(out: Path) -> dict[str, Any]:
    """The directories of a task as the host of the ABI names them."""
    task = out / "task"
    task.mkdir(parents=True, exist_ok=True)
    (out / "scratch").mkdir(parents=True, exist_ok=True)
    return {
        "out": str(out),
        "inputs": {},
        "scratch": str(out / "scratch"),
        "task": str(task),
    }


def test_describe_names_the_abi_and_the_operations() -> None:
    """A host asks what an implementation provides when it loads it."""
    split = answer(DUMMY, {"op": "describe"})["ok"]
    whole = answer("tests.run.test_serve_abi:WHOLE", {"op": "describe"})["ok"]

    assert split == {
        "abi": ABI,
        "name": "sbmlsim.dummy",
        "ops": ["plan", "count_units", "unit", "merge"],
    }
    assert whole["ops"] == ["plan", "run"]
    assert whole["name"] == "sbmlsim.dummy_whole"


def test_plan_answers_what_was_given_and_what_the_plan_set() -> None:
    """The planned settings go back to the client, the defaults stay with the kind."""
    planned = answer(DUMMY, {"op": "plan", "settings": {"n": 5}})["ok"]

    assert planned["n"] == 5
    assert planned["units"] == run.count_units(DUMMY, run.plan(DUMMY, {"n": 5}))
    assert isinstance(planned["seed"], int)
    assert "fail" not in planned  # a default of the spec is none of them


def test_the_units_and_the_merge_give_the_result_of_the_whole_run(
    tmp_path: Path,
) -> None:
    """The analysis of a split kind through the operations of the ABI."""
    spec = run.plan(DUMMY, SETTINGS).model_dump(mode="json", exclude_unset=True)
    out = tmp_path / "task"
    paths = _paths(out)

    units = answer(DUMMY, {"op": "count_units", "settings": spec})["ok"]
    for index in range(units):
        assert answer(
            DUMMY, {"op": "unit", "settings": spec, "index": index, "paths": paths}
        ) == {"ok": None}
    summary = answer(DUMMY, {"op": "merge", "settings": spec, "paths": paths})["ok"]

    whole = run.execute(DUMMY, spec, tmp_path / "whole")
    assert summary["total"] == whole["total"]
    assert json.loads((out / "out" / "total.json").read_text(encoding="utf-8")) == (
        json.loads((tmp_path / "whole" / "total.json").read_text(encoding="utf-8"))
    )
    # the host writes `summary.json` of the answer; the merge writes it as well
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == summary


def test_a_kind_which_runs_whole_runs_and_resumes(tmp_path: Path) -> None:
    """A whole task runs with `run`, which resumes: it may be evicted and go on."""
    whole = "tests.run.test_serve_abi:WHOLE"
    paths = _paths(tmp_path / "task")
    spec = run.plan(whole, SETTINGS).model_dump(mode="json", exclude_unset=True)

    summary = answer(whole, {"op": "run", "settings": spec, "paths": paths})["ok"]
    again = answer(whole, {"op": "run", "settings": spec, "paths": paths})["ok"]

    assert summary["total"] == run.execute(whole, spec, tmp_path / "once")["total"]
    assert again["total"] == summary["total"]


def test_settings_which_are_not_valid_are_an_error_of_settings() -> None:
    """A host tells the two apart: its own fault and the fault of the task."""
    error = answer(DUMMY, {"op": "count_units", "settings": {"n": "many"}})["error"]

    assert error["kind"] == "settings"
    assert "n" in error["message"]


def test_an_operation_which_is_not_provided_is_unsupported() -> None:
    """A split kind has no `run` and a whole kind no `unit`."""
    assert (
        answer(DUMMY, {"op": "run", "settings": {}})["error"]["kind"] == "unsupported"
    )
    assert (
        answer("tests.run.test_serve_abi:WHOLE", {"op": "unit", "settings": {}})[
            "error"
        ]["kind"]
        == "unsupported"
    )
    assert answer(DUMMY, {"op": "setup", "settings": {}})["error"]["kind"] == (
        "unsupported"
    )


def test_an_operation_which_fails_is_an_error_of_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A unit which raises is a failure of the task, not of its settings."""
    monkeypatch.setenv("DUMMY_FAIL_UNIT", "0")
    spec = run.plan(DUMMY, SETTINGS).model_dump(mode="json", exclude_unset=True)

    error = answer(
        DUMMY,
        {"op": "unit", "settings": spec, "index": 0, "paths": _paths(tmp_path / "t")},
    )["error"]

    assert error["kind"] == "failed"
    assert "the dummy unit fails" in error["message"]


def test_an_unknown_kind_is_an_error_of_settings() -> None:
    assert answer("sbmlsim.nothing", {"op": "describe"})["error"]["kind"] == "settings"


def test_a_message_which_is_no_object_is_answered_and_the_stream_goes_on() -> None:
    """A malformed message is an error, not the end of the process."""
    stdin = io.StringIO('[]\nnot json\n{"op": "describe"}\n')
    stdout = io.StringIO()

    serve(DUMMY, stdin, stdout)

    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [a["error"]["kind"] for a in answers[:2]] == ["failed", "failed"]
    assert answers[2]["ok"]["abi"] == ABI


def test_the_process_answers_one_json_line_per_message(tmp_path: Path) -> None:
    """`python -m sbmlsim.run serve <kind>`: its standard output is the protocol."""
    messages = (
        json.dumps({"op": "describe"})
        + "\n"
        + json.dumps({"op": "plan", "settings": SETTINGS})
        + "\n"
    )

    process = subprocess.run(
        [sys.executable, "-m", "sbmlsim.run", "serve", DUMMY],
        input=messages,
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[2],
        timeout=600,
    )

    assert process.returncode == 0, process.stderr
    lines = [json.loads(line) for line in process.stdout.splitlines()]
    assert len(lines) == 2
    assert lines[0]["ok"]["name"] == "sbmlsim.dummy"
    assert lines[1]["ok"]["seed"] == SETTINGS["seed"]
