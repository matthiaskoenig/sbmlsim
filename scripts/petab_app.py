"""Write the files the PEtab app of the documentation is served with.

    uv run python scripts/petab_app.py            # into docs/petab_app/
    uv run python scripts/petab_app.py --check    # the files are the ones of the sources

The app (`docs/petab_app.md`) fits a PEtab v2 problem in the reader's browser:
the inline build of the JavaScript host of sbmlsim-core compiles the model and
runs the optimizer, and the simulations of every step run on a pool of web
workers. Its files are generated and git-ignored, never committed: they are a
function of the installed `sbmlsim-core`, which `uv.lock` pins, and the 8.65 MB
of WebAssembly would otherwise enter the history once per release of the engine
(the vendored assets of a browser go stale on every engine bump, which is why
nothing here is kept by hand).

The `documentation` workflow runs this before the build, next to
`scripts/docs_outputs.py`. Without it the page says which command to run, so a
local `zensical serve` is never a broken app.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).parents[1]
"""The root of the repository."""

OUT: Final = ROOT / "docs" / "petab_app"
"""Where the app is served from, git-ignored and written by this script."""

WEB_SOURCE: Final = ROOT / "src" / "sbmlsim" / "resources" / "web" / "petab_app"
"""The hand written files of the app, copied beside the generated ones."""

RUNTIME: Final[tuple[tuple[str, str], ...]] = (
    ("engine", "engine.wasm"),
    ("mathlib", "mathlib.wasm"),
    ("compiler", "compiler.wasm"),
)
"""The modules of `sbmlsim_core.runtime_wasm()` and the names they are served as."""

VERSION_FILE: Final = "VERSION.json"
"""The version of the engine and the digest of every file, compared by `--check`."""

PLOT: Final = "plot.wasm"
"""The renderer of sbmlsim-core, with which the app draws its figures.

Every figure of sbmlsim is drawn by this renderer, so the app draws its own with it rather
than carrying a second plotting implementation: the page loads it, makes one `Plot` and
attaches a `figure/1` spec per figure. `sbmlsim_core.web.figure_script()` carries the same
renderer with the host in one 2.88 MB script, which is the asset of a report page; a page
which already loads the host alone takes the module beside it instead.
"""

GENERATED: Final[tuple[str, ...]] = (
    "host.js",
    *(name for _, name in RUNTIME),
    PLOT,
    VERSION_FILE,
)
"""The files this script writes which are not copied from the sources."""


EXAMPLE_INDEX: Final = "examples/index.json"
"""The choices of the dropdown, without the problems, which load when one is chosen."""


def _examples() -> tuple[str, ...]:
    """The served names of the example problems and of their index."""
    from sbmlsim.petab_app.examples import EXAMPLES

    return (EXAMPLE_INDEX, *(f"examples/{example.id}.json" for example in EXAMPLES))


def _sources() -> tuple[str, ...]:
    """The served names of the hand written files of the app."""
    if not WEB_SOURCE.is_dir():
        return ()
    return tuple(sorted(path.name for path in WEB_SOURCE.iterdir() if path.is_file()))


def asset_names() -> tuple[str, ...]:
    """Every file the app is served with, in no particular order.

    Returns:
        the served paths, relative to the out.
    """
    return (*GENERATED, *_examples(), *_sources())


def _example_content(directory: Path) -> dict[str, str]:
    """Read the files of a PEtab problem as text, by their names.

    Args:
        directory: the problem.

    Returns:
        the text of every file of the problem the reader needs.
    """
    wanted = {".yaml", ".yml", ".tsv", ".xml", ".sbml"}
    return {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in wanted
    }


def _digest(path: Path) -> str:
    """The sha256 of a file, as `--check` compares it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_assets(out: Path | str = OUT) -> list[Path]:
    """Write every file of the app into a directory.

    Args:
        out: where the app is served from; created when it is not there.

    Returns:
        the files written, in the order of `asset_names`.
    """
    from sbmlsim.engine import core_module, import_core
    from sbmlsim.petab_app.examples import EXAMPLES

    core = import_core()
    directory = Path(out)
    (directory / "examples").mkdir(parents=True, exist_ok=True)

    (directory / "host.js").write_text(core_module("web").script(), encoding="utf-8")
    runtime = core.runtime_wasm()
    for key, name in RUNTIME:
        (directory / name).write_bytes(bytes(runtime[key]))
    (directory / PLOT).write_bytes(bytes(core.plot_wasm()))

    for example in EXAMPLES:
        content = {
            "id": example.id,
            "title": example.title,
            "citation": example.citation,
            "note": example.note,
            "reference": example.reference,
            "reference_kind": example.reference_kind,
            "files": _example_content(ROOT / example.directory),
        }
        path = directory / "examples" / f"{example.id}.json"
        path.write_text(json.dumps(content, indent=1, sort_keys=True), encoding="utf-8")

    index = [
        {
            "id": example.id,
            "title": example.title,
            "citation": example.citation,
            "note": example.note,
            "reference": example.reference,
            "reference_kind": example.reference_kind,
        }
        for example in EXAMPLES
    ]
    (directory / EXAMPLE_INDEX).write_text(
        json.dumps(index, indent=1), encoding="utf-8"
    )

    for name in _sources():
        shutil.copyfile(WEB_SOURCE / name, directory / name)

    names = [name for name in asset_names() if name != VERSION_FILE]
    version = {
        "sbmlsim_core": core.__version__,
        "files": {name: _digest(directory / name) for name in names},
    }
    version["files"][VERSION_FILE] = ""
    (directory / VERSION_FILE).write_text(
        json.dumps(version, indent=1, sort_keys=True), encoding="utf-8"
    )
    return [directory / name for name in asset_names()]


def check_assets(out: Path | str = OUT) -> list[str]:
    """Compare the files of a directory with the sources they come from.

    Args:
        out: where the app is served from.

    Returns:
        one line per problem, empty when every file is the one of its source.
    """
    directory = Path(out)
    recorded = directory / VERSION_FILE
    if not recorded.is_file():
        return [f"{recorded} is missing: run `uv run python scripts/petab_app.py`"]
    version = json.loads(recorded.read_text(encoding="utf-8"))
    problems: list[str] = []
    for name in asset_names():
        path = directory / name
        if not path.is_file():
            problems.append(f"{name} is missing")
            continue
        if name == VERSION_FILE:
            continue
        if name not in version["files"]:
            problems.append(f"{name} is not recorded in {VERSION_FILE}")
        elif version["files"][name] != _digest(path):
            problems.append(f"{name} is not the file which was written")
    for name in version["files"]:
        if name not in asset_names():
            problems.append(f"{name} is recorded but is no asset of the app")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Write the assets, or compare them.

    Args:
        argv: the arguments, `sys.argv[1:]` without.

    Returns:
        the exit code, 1 when `--check` found a problem.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare instead of writing"
    )
    parser.add_argument(
        "--out", type=Path, default=OUT, help="where the app is served from"
    )
    arguments = parser.parse_args(argv)
    if arguments.check:
        problems = check_assets(arguments.out)
        for problem in problems:
            print(problem)
        if problems:
            print("run `uv run python scripts/petab_app.py`")
        return 1 if problems else 0
    written = write_assets(arguments.out)
    print(f"{arguments.out}: {len(written)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
