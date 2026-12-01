"""Write a fixture of the panel endpoint of sbmlsim-core: a bundle and the answers of the service.

    uv run python scripts/panel_fixture.py ID=MODULE:ATTRIBUTE REQUESTS OUT

The panel endpoint of sbmlsim-core answers the routes of the service of the
panels in a page from a static bundle (`sbmlsim.serve.export`), and its tests
compare its answers with the answers of the service to the same requests, by
their bits. This script writes such a fixture into the directory `OUT`, which
it replaces as a whole:

    OUT/bundle.json
    OUT/models/<model key>/model.xml
    OUT/service-answers.json

The bundle is the one `python -m sbmlsim.serve --model ID=MODULE:ATTRIBUTE
--export` writes for the project, without the time of its export
(`build_bundle(..., stamped=False)`), so the same project writes the same
bundle. `REQUESTS` is a JSON file of the requests, a list of `{route, body}`:
`route` the path of a `POST` route below `/api/models/<ID>/`, e.g.
`panels/zones/simulate`, and `body` its JSON body. `service-answers.json`
holds the answer of a `fastapi.testclient.TestClient` of the service of the
project to every request, by the key `<route> <body>`, the body its canonical
JSON (the keys sorted, no whitespace, `sbmlsim.hashing.canonical_json_sha256`),
and every answer is `{route, request, ...}`, the route, the body and the body
of the answer without its `provenance`, which carries the time and the length
of the run and the version of sbmlsim. A request which the service does not
answer with 200 is an error of the script.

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
from pathlib import Path
from typing import Any

#: the root of the repository
ROOT = Path(__file__).resolve().parents[1]
#: the file of the answers of the service in a fixture
ANSWERS_FILE = "service-answers.json"


def request_key(route: str, body: Any) -> str:
    """Get the key of a request in the answers: its route and its canonical JSON.

    Args:
        route: the route below the model.
        body: the JSON body.

    Returns:
        The key, `<route> <body>`.
    """
    return f"{route} {json.dumps(body, sort_keys=True, separators=(',', ':'))}"


def read_requests(path: Path) -> list[tuple[str, Any]]:
    """Read the requests of a fixture, a JSON list of `{route, body}`.

    Args:
        path: the JSON file.

    Returns:
        The route and the body of every request, in their order.

    Raises:
        ValueError: for a file which is no such list, naming the entry.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"The requests '{path}' are no list of {{route, body}}.")
    requests: list[tuple[str, Any]] = []
    for k, entry in enumerate(data):
        if (
            not isinstance(entry, dict)
            or set(entry) != {"route", "body"}
            or not isinstance(entry["route"], str)
        ):
            raise ValueError(
                f"The request {k} of '{path}' is no {{route, body}} of a route text."
            )
        requests.append((entry["route"].strip("/"), entry["body"]))
    return requests


def service_answers(
    model_id: str, reference: str, requests: Sequence[tuple[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Get the answers of the service of a project to requests.

    Args:
        model_id: the id of the model in the service.
        reference: the reference of the project, `module:attribute`.
        requests: the route and the body of every request.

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
    registry = ModelRegistry.of({model_id: reference})
    with TestClient(create_app(registry)) as client:
        for route, body in requests:
            response = client.post(f"/api/models/{model_id}/{route}", json=body)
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


def write_fixture(
    model_id: str, reference: str, requests: Sequence[tuple[str, Any]], out: Path
) -> Path:
    """Write the fixture of a project into a directory, which it replaces.

    Args:
        model_id: the id of the model in the bundle and in the service.
        reference: the reference of the project, `module:attribute`.
        requests: the route and the body of every request.
        out: the directory of the fixture.

    Returns:
        The directory.
    """
    from sbmlsim.atomic import atomic_directory
    from sbmlsim.serve.export import BUNDLE_FILE, MODELS_DIR, build_bundle, write_bundle
    from sbmlsim.serve.runner import ModelRegistry

    answers = service_answers(model_id, reference, requests)
    bundle = build_bundle(
        ModelRegistry.of({model_id: reference}), model_id, stamped=False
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
        "reference", help="ID=MODULE:ATTRIBUTE, the model id and its project"
    )
    parser.add_argument("requests", type=Path, help="a JSON list of {route, body}")
    parser.add_argument("out", type=Path, help="the directory of the fixture")
    arguments = parser.parse_args(argv)
    model_id, separator, reference = str(arguments.reference).partition("=")
    if not separator or not model_id or ":" not in reference:
        parser.error("REFERENCE is ID=MODULE:ATTRIBUTE")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    out = write_fixture(
        model_id, reference, read_requests(arguments.requests), arguments.out
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
