"""The analyses of the run layer as a process of the unit ABI of simrun.

`python -m sbmlsim.run serve <kind>` answers the messages of the unit ABI
`simrun.unit/1` of simrun on its standard input, one JSON message per line on
its standard output and its log on its standard error: the carrier `serve` of
the task types of sbmlsim (`sbmlsim.<kind>`), which the harness of simrun runs
as one process per instance, so the import of sbmlsim and of its model package
is paid once per process instead of once per unit, as the carrier `command`
pays it (`sbmlsim.simrun`, the manifests of `share/simrun/task-types`).

The operations are the ones of the run layer: `plan`, `count_units`, `unit`
and `merge` of a kind which splits, `plan` and `run` of a kind which runs
whole, and `describe`, which names them. A `setup` is none of them: a unit of
sbmlsim needs nothing of its instance, which is what lets a unit run again
anywhere (`sbmlsim.run`).

The directories of a message are the ones of the task: the analysis runs into
`<out>/out` (the output port `OUTPUT` of `sbmlsim.simrun`) and the summary of
a `merge` or a `run` is written into `<out>/summary.json` and answered, as the
carrier `command` writes it. The events of a run go into `progress/` of its
output, as they do under every carrier.

Nothing of simrun is imported here: a process of this module serves the ABI
wherever sbmlsim is installed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from collections.abc import Mapping
from contextlib import redirect_stdout
from pathlib import Path
from typing import IO, Any

from sbmlsim.run.kinds import ConfigurationError, Kind, get_kind

logger = logging.getLogger(__name__)

#: the unit ABI this module speaks
ABI = "simrun.unit/1"
#: the output port of a task, the directory the analysis runs into
OUTPUT = "out"
#: the file of the summary of a task, which `simrun compare` reads
SUMMARY_FILE = "summary.json"
#: the prefix of the task types of sbmlsim, which `describe` answers
PREFIX = "sbmlsim."
#: the operations of a kind which splits into units and of one which runs whole
SPLIT_OPS = ("plan", "count_units", "unit", "merge")
WHOLE_OPS = ("plan", "run")


def _ops(kind: Kind[Any]) -> list[str]:
    """Get the operations of a kind, see the module."""
    return list(SPLIT_OPS if kind.splittable else WHOLE_OPS)


def _error(kind: str, message: str) -> dict[str, Any]:
    """Get the error response of a kind (`settings`, `failed`, `unsupported`)."""
    return {"error": {"kind": kind, "message": message}}


def _paths(paths: Mapping[str, Any]) -> tuple[Path, dict[str, Path], Path]:
    """Get the output, the inputs and the summary of a message."""
    out = Path(paths["out"])
    inputs = {port: Path(path) for port, path in (paths.get("inputs") or {}).items()}
    return out / OUTPUT, inputs, out / SUMMARY_FILE


def answer(name: str, request: Mapping[str, Any]) -> dict[str, Any]:
    """Get the response to a request of the host.

    Args:
        name: the name of the kind, with or without its `sbmlsim.` prefix.
        request: the message of the host.

    Returns:
        `{"ok": ...}` or `{"error": {"kind", "message"}}`, see the module.
    """
    from sbmlsim import run

    kind_name = name[len(PREFIX) :] if name.startswith(PREFIX) else name
    try:
        kind = get_kind(kind_name)
    except ConfigurationError as error:
        return _error("settings", str(error))
    op = request.get("op")
    if op == "describe":
        return {"ok": {"abi": ABI, "name": f"{PREFIX}{kind.name}", "ops": _ops(kind)}}
    if op not in _ops(kind):
        return _error("unsupported", f"the operation {op} is not provided")
    try:
        settings = kind.spec.model_validate(request.get("settings") or {})
    except Exception as error:
        return _error("settings", f"{type(error).__name__}: {error}")
    try:
        if op == "plan":
            # what was given and what the plan set, as the client sends them
            planned = run.plan(kind_name, settings)
            return {"ok": planned.model_dump(mode="json", exclude_unset=True)}
        if op == "count_units":
            return {"ok": int(run.count_units(kind_name, settings))}
        out, inputs, summary = _paths(request["paths"])
        if op == "unit":
            run.compute_unit(
                kind_name, settings, int(request["index"]), out, inputs=inputs
            )
            return {"ok": None}
        if op == "merge":
            return {
                "ok": run.merge(
                    kind_name, settings, out, inputs=inputs, summary=summary
                )
            }
        # a kind which runs whole resumes, so a task which was evicted goes on
        return {
            "ok": run.execute(
                kind_name, settings, out, inputs=inputs, summary=summary, resume=True
            )
        }
    except ConfigurationError as error:
        logger.error("%s of %s was refused:\n%s", op, name, traceback.format_exc())
        return _error("settings", f"{type(error).__name__}: {error}")
    except Exception as error:
        logger.error("%s of %s failed:\n%s", op, name, traceback.format_exc())
        return _error("failed", f"{type(error).__name__}: {error}")


def serve(name: str, stdin: IO[str], stdout: IO[str]) -> None:
    """Answer the messages of `stdin` on `stdout` until its end.

    What an operation prints goes to the standard error, the log: the standard
    output carries the protocol alone.

    Args:
        name: the name of the kind, with or without its `sbmlsim.` prefix.
        stdin: the messages of the host, one JSON object per line.
        stdout: the responses, one JSON object per line.
    """
    for line in stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("a message is a JSON object")
        except ValueError as error:
            response = _error("failed", f"the message is no JSON object: {error}")
        else:
            with redirect_stdout(sys.stderr):
                response = answer(name, request)
        stdout.write(json.dumps(response, default=str, allow_nan=False) + "\n")
        stdout.flush()


def main(argv: list[str] | None = None) -> int:
    """Serve the unit ABI for a kind, `python -m sbmlsim.run serve <kind>`.

    Args:
        argv: the arguments after `serve`, `sys.argv[2:]` by default.

    Returns:
        The exit code: 0 at the end of the input, 4 for an unknown kind.
    """
    parser = argparse.ArgumentParser(
        prog="python -m sbmlsim.run serve",
        description=(
            "Answer the messages of the unit ABI simrun.unit/1 of a kind on "
            "the standard input and output, one JSON object per line."
        ),
    )
    parser.add_argument("kind", help="the kind or `module:attribute` of a kind")
    arguments = parser.parse_args(sys.argv[2:] if argv is None else argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    serve(arguments.kind, sys.stdin, sys.stdout)
    return 0
