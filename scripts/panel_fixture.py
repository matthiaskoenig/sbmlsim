"""Write a fixture of the panel endpoint of sbmlsim-core: a bundle and the answers of the service.

    uv run python scripts/panel_fixture.py FIXTURE OUT
    uv run python scripts/panel_fixture.py --all DIR

The panel endpoint of sbmlsim-core answers the routes of the service of the
panels in a page from a static bundle (`sbmlsim.serve.export`), and its tests
(`js/test/fixtures/<name>/` of sbmlsim-core) compare its answers with the
answers of the service to the same requests, by their bits. A fixture is
declared by a JSON file of this repository, `tests/data/panel_fixtures/<name>.json`,
whose name is the name of the directory of the fixture in sbmlsim-core:

    {"reference": "ID=MODULE:ATTRIBUTE", "requests": [{"route": ..., "body": ...}]}

`reference` is the model id of the bundle and of the routes and the project
which is exported, as `python -m sbmlsim.serve --model` takes it, and every
request is a `route`, the path of a `POST` route below `/api/models/<ID>/`,
e.g. `panels/zones/simulate` or `populations/risk/simulate`, and its JSON
`body`. `FIXTURE` is the name of such a file or its path. The script writes
the fixture into the directory `OUT`, which it replaces as a whole, and
`--all DIR` writes every fixture of the repository into `DIR/<name>`:

    OUT/bundle.json
    OUT/models/<directory>/model.xml
    OUT/service-answers.json

A directory of a model is the one of the SBML of a variant, named after its
first variant, or the one of the population SBML of a population panel, named
after its model key (`sbmlsim.serve.export`).

The bundle is the one `python -m sbmlsim.serve --model ID=MODULE:ATTRIBUTE
--export` writes for the project, without the time of its export
(`build_bundle(..., stamped=False)`), so the same project writes the same
bundle. `service-answers.json` holds the answer of a
`fastapi.testclient.TestClient` of the service of the project to every
request, by the key `<route> <body>`, the body its canonical JSON (the keys
sorted, no whitespace, as `sbmlsim.hashing.canonical_json_sha256` writes it),
and every answer is `{route, request, ...}`, the route, the body and the body
of the answer without its `provenance`, which carries the time and the length
of the run and the version of sbmlsim. A reader of the answers reads `route`
and `request` of an answer and does not compute its key, since JavaScript does
not write the numbers of a body as python does (`0.0` is `0`). A request which
the service does not answer with 200 is an error of the script.

To bring the fixtures of sbmlsim-core in step with a change of sbmlsim, write
them all and copy every directory over the one of its name in
`js/test/fixtures/` of a checkout of sbmlsim-core (see `docs/development.md`).

The repository is put first on the path, so a project of `examples` or of
`tests` is found (`tests.serve.events_toy:PROJECT`). The service needs the
extra `web`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: the root of the repository
ROOT = Path(__file__).resolve().parents[1]
#: the directory of the declarations of the fixtures
FIXTURES_DIR = ROOT / "tests" / "data" / "panel_fixtures"
#: the file of the answers of the service in a fixture
ANSWERS_FILE = "service-answers.json"


@dataclass(frozen=True)
class Fixture:
    """The declaration of a fixture, see the module.

    Attributes:
        name: the name of the fixture, the name of its directory.
        model_id: the id of the model in the bundle and in the service.
        reference: the reference of the project, `module:attribute`.
        requests: the route and the body of every request, in their order.
    """

    name: str
    model_id: str
    reference: str
    requests: tuple[tuple[str, Any], ...]


def request_key(route: str, body: Any) -> str:
    """Get the key of a request in the answers: its route and its canonical JSON.

    Args:
        route: the route below the model.
        body: the JSON body.

    Returns:
        The key, `<route> <body>`.
    """
    return f"{route} {json.dumps(body, sort_keys=True, separators=(',', ':'))}"


def fixture_path(fixture: str) -> Path:
    """Get the file of a fixture of its name or its path.

    Args:
        fixture: the name of a fixture of the repository or the path of a file.

    Returns:
        The file.
    """
    path = Path(fixture)
    if path.suffix == ".json" or path.parent != Path():
        return path
    return FIXTURES_DIR / f"{fixture}.json"


def fixture_paths() -> list[Path]:
    """Get the files of the fixtures of the repository, by their names."""
    return sorted(FIXTURES_DIR.glob("*.json"))


def read_fixture(path: Path) -> Fixture:
    """Read the declaration of a fixture.

    Args:
        path: the JSON file, `{reference, requests}`.

    Returns:
        The fixture, named after the file.

    Raises:
        ValueError: naming the file, for a file which is no such declaration,
            and the entry for a request which is no `{route, body}`.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"reference", "requests"}:
        raise ValueError(f"The fixture '{path}' is no {{reference, requests}}.")
    model_id, separator, reference = str(data["reference"]).partition("=")
    if not separator or not model_id or ":" not in reference:
        raise ValueError(
            f"The reference of the fixture '{path}' is no ID=MODULE:ATTRIBUTE."
        )
    if not isinstance(data["requests"], list):
        raise ValueError(f"The requests of the fixture '{path}' are no list.")
    requests: list[tuple[str, Any]] = []
    for k, entry in enumerate(data["requests"]):
        if (
            not isinstance(entry, dict)
            or set(entry) != {"route", "body"}
            or not isinstance(entry["route"], str)
        ):
            raise ValueError(
                f"The request {k} of the fixture '{path}' is no {{route, body}} "
                f"of a route text."
            )
        requests.append((entry["route"].strip("/"), entry["body"]))
    return Fixture(
        name=path.stem,
        model_id=model_id,
        reference=reference,
        requests=tuple(requests),
    )


def service_answers(fixture: Fixture) -> dict[str, dict[str, Any]]:
    """Get the answers of the service of the project of a fixture to its requests.

    Args:
        fixture: the fixture.

    Returns:
        By the key of every request (`request_key`) the route, the body and
        the answer without its `provenance`.

    Raises:
        RuntimeError: naming the request, for an answer which is not 200.
    """
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app
    from sbmlsim.serve.runner import ModelRegistry

    answers: dict[str, dict[str, Any]] = {}
    registry = ModelRegistry.of({fixture.model_id: fixture.reference})
    with TestClient(create_app(registry)) as client:
        for route, body in fixture.requests:
            response = client.post(f"/api/models/{fixture.model_id}/{route}", json=body)
            if response.status_code != 200:
                raise RuntimeError(
                    f"The service answers the request '{request_key(route, body)}' "
                    f"with {response.status_code}: {response.text}"
                )
            answer = {
                key: value
                for key, value in response.json().items()
                if key != "provenance"
            }
            answers[request_key(route, body)] = {
                "route": route,
                "request": body,
                **answer,
            }
    return answers


def write_fixture(fixture: Fixture, out: Path) -> Path:
    """Write a fixture into a directory, which it replaces.

    Args:
        fixture: the fixture.
        out: the directory of the fixture.

    Returns:
        The directory.
    """
    from sbmlsim.atomic import atomic_directory
    from sbmlsim.serve.export import BUNDLE_FILE, MODELS_DIR, build_bundle, write_bundle
    from sbmlsim.serve.runner import ModelRegistry

    answers = service_answers(fixture)
    bundle = build_bundle(
        ModelRegistry.of({fixture.model_id: fixture.reference}),
        fixture.model_id,
        stamped=False,
    )
    with tempfile.TemporaryDirectory() as tmp:
        written = write_bundle(bundle, Path(tmp))
        out.parent.mkdir(parents=True, exist_ok=True)
        with atomic_directory(out) as directory:
            shutil.copy2(written / BUNDLE_FILE, directory / BUNDLE_FILE)
            shutil.copytree(written / MODELS_DIR, directory / MODELS_DIR)
            text = json.dumps(answers, indent=1, ensure_ascii=False, allow_nan=False)
            (directory / ANSWERS_FILE).write_text(f"{text}\n", encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line, see the module.

    Args:
        argv: the arguments, those of the process without.

    Returns:
        The exit code, 0.
    """
    parser = argparse.ArgumentParser(
        description="Write a bundle and the answers of the service to requests."
    )
    parser.add_argument(
        "fixture",
        nargs="?",
        help="the name of a fixture of tests/data/panel_fixtures or its file",
    )
    parser.add_argument("out", type=Path, help="the directory of the fixture")
    parser.add_argument(
        "--all",
        action="store_true",
        help="write every fixture of the repository into OUT/<name>",
    )
    arguments = parser.parse_args(argv)
    if arguments.all == (arguments.fixture is not None):
        parser.error("give either FIXTURE OUT or --all OUT")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if arguments.all:
        for path in fixture_paths():
            fixture = read_fixture(path)
            print(write_fixture(fixture, arguments.out / fixture.name))
        return 0
    fixture = read_fixture(fixture_path(arguments.fixture))
    print(write_fixture(fixture, arguments.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
