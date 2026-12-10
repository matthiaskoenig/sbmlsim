"""The manifests of the task types of sbmlsim, `simrun.task-type/1`.

`uv run python scripts/simrun_manifests.py` writes one manifest per task type
of sbmlsim into `share/simrun/task-types/`, which the wheel installs into
`share/simrun/task-types/` of the environment, where the harness of simrun
finds them without importing anything: a task type as data, with its settings
as a JSON Schema, its ports, its resource hint and its implementations.

The implementations are, in the order of the carriers a harness prefers:

- `serve`, a process of the unit ABI per instance, `python -m sbmlsim.run
  serve <kind>` (`sbmlsim.run.serve`), which pays the import of sbmlsim and of
  the model package once per process,
- `command`, one process per operation of `python -m sbmlsim.run`, and
- `python`, the functions of the plugin of `sbmlsim.simrun`, which the harness
  runs through `python -m simrun.unit_serve <type>`.

The manifests are written by simrun (`simrun.manifest.manifest_of` of the
`simrun` extra, so the format is the one of the version of the lock) and the
`serve` implementation is added here. They are committed, and
`tests/run/test_simrun_manifests.py` writes them again and compares, so a
manifest never falls behind the spec of its kind; `--check` does the same on
the command line and names every manifest which is not current.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

#: the directory of the manifests, installed into the prefix of the environment
MANIFESTS = Path(__file__).resolve().parents[1] / "share" / "simrun" / "task-types"
#: the argv of a serve process, the kind after `serve`
SERVE_ARGV = ("python", "-m", "sbmlsim.run", "serve")
#: the operations of the carrier `serve` of a kind which splits and of one which
#: runs whole, see `sbmlsim.run.serve`
SPLIT_OPS = ("plan", "count_units", "unit", "merge")
WHOLE_OPS = ("plan", "run")
#: the argv of a command of the run layer, before the kind
COMMAND = ("python", "-m", "sbmlsim.run")
#: the output port of a task, the directory an analysis runs into
OUTPUT = "out"


def manifests() -> dict[str, dict[str, Any]]:
    """Get the manifest of every task type of sbmlsim by its name.

    Returns:
        The manifests, with the implementation `serve` before the others.

    Raises:
        ImportError: when simrun is not installed (the extra `simrun`).
    """
    from simrun.manifest import manifest_of
    from simrun.plugins import load_task_types

    import sbmlsim.simrun  # noqa: F401  the task types are registered by it

    written: dict[str, dict[str, Any]] = {}
    for name, task_type in sorted(load_task_types().items()):
        if not name.startswith("sbmlsim."):
            continue
        manifest = manifest_of(task_type)
        # the `command` of simrun's writer is the argv of a whole task, which
        # only a kind that runs whole declares; `_command` writes one per
        # operation, which every kind has
        others = [i for i in manifest["implementations"] if i["kind"] != "command"]
        manifest["implementations"] = [
            _serve(name, manifest["splittable"]),
            _command(name, manifest["splittable"]),
            *others,
        ]
        written[name] = manifest
    return written


def _serve(name: str, splittable: bool) -> dict[str, Any]:
    """Get the `serve` implementation of a task type.

    Args:
        name: the name of the task type, `sbmlsim.<kind>`.
        splittable: whether the kind splits into units.

    Returns:
        The implementation: the argv of the process and its operations.
    """
    kind = name.split(".", 1)[1]
    return {
        "kind": "serve",
        "argv": [*SERVE_ARGV, kind],
        "ops": list(SPLIT_OPS if splittable else WHOLE_OPS),
    }


def _command(name: str, splittable: bool) -> dict[str, Any]:
    """Get the `command` implementation of a task type.

    One process per operation, the argv of `python -m sbmlsim.run` with the
    placeholders of the harness: `{settings}` the file of the settings,
    `{out}` the directory of the task, whose port `out` the analysis runs
    into, `{index}` the unit and `{input}` one `<port>=<path>` per input port.

    Args:
        name: the name of the task type, `sbmlsim.<kind>`.
        splittable: whether the kind splits into units.

    Returns:
        The implementation: the argv of every operation.
    """
    kind = name.split(".", 1)[1]
    out = ["--out", f"{{out}}/{OUTPUT}"]
    summary = ["--summary", "{out}/summary.json"]
    implementation: dict[str, Any] = {
        "kind": "command",
        "plan": [*COMMAND, "plan", kind, "{settings}"],
    }
    if splittable:
        implementation["count_units"] = {"setting": "units"}
        implementation["unit"] = [
            *COMMAND,
            "unit",
            kind,
            "{settings}",
            "{index}",
            *out,
            "--input={input}",
        ]
        implementation["merge"] = [
            *COMMAND,
            "merge",
            kind,
            "{settings}",
            *out,
            *summary,
            "--input={input}",
        ]
    else:
        # a task which was evicted goes on where it stopped
        implementation["run"] = [
            *COMMAND,
            kind,
            "{settings}",
            *out,
            *summary,
            "--resume",
            "--input={input}",
        ]
    return implementation


def text_of(manifest: dict[str, Any]) -> str:
    """Get the text of a manifest as it is written, with its newline."""
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def write(out: Path) -> list[Path]:
    """Write every manifest into a directory, which is created.

    Args:
        out: the directory of the manifests.

    Returns:
        The files, in the order of their names.
    """
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, manifest in manifests().items():
        path = out / f"{name}.json"
        path.write_text(text_of(manifest), encoding="utf-8")
        paths.append(path)
    return paths


def check(out: Path) -> list[str]:
    """Get the names of the manifests in a directory which are not current."""
    current = manifests()
    stale = [
        name
        for name, manifest in current.items()
        if not (out / f"{name}.json").exists()
        or (out / f"{name}.json").read_text(encoding="utf-8") != text_of(manifest)
    ]
    extra = [
        path.stem
        for path in sorted(out.glob("sbmlsim.*.json"))
        if path.stem not in current
    ]
    return sorted({*stale, *extra})


def main() -> int:
    """Write or check the manifests, see the module."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=MANIFESTS, help="the directory of the manifests"
    )
    parser.add_argument(
        "--check", action="store_true", help="compare instead of writing"
    )
    arguments = parser.parse_args()
    if arguments.check:
        stale = check(arguments.out)
        for name in stale:
            print(f"{name} is not current", file=sys.stderr)
        if stale:
            print(
                "run `uv run python scripts/simrun_manifests.py` to write them",
                file=sys.stderr,
            )
        return 1 if stale else 0
    for path in write(arguments.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
