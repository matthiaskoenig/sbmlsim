"""The oracle fixtures of the scans of the engine core are current.

The fixtures of `scripts/scan_fixtures.py` are what the scan planner of
sbmlsim-core and the JavaScript package are tested against, so a change of
the python path of the engine core which changes a request or a result shows
here: run the script again and commit the fixtures in both repositories.
"""

import json
import sys
from pathlib import Path

import pytest

from sbmlsim.simulation import PK
from scripts import scan_fixtures

FIXTURES = Path(__file__).parents[1] / "data" / "scan_fixtures"
CASES = [case.name for case in scan_fixtures.cases()]
#: how the fixtures are written again
COMMAND = (
    "uv run --no-sync python scripts/scan_fixtures.py --out tests/data/scan_fixtures "
    "--core-testdata ~/git/sbmlsim-core-scan/testdata/scan"
)


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write every fixture and the units corpus into a temporary directory."""
    if sys.platform != "linux":
        pytest.skip(
            "the fixtures are written on linux, the last bits of an integration "
            "of the engine may differ on another platform"
        )
    pytest.importorskip("sbmlsim_core")
    from sbmlsim.engine import import_core

    version = import_core().__version__
    written = json.loads((FIXTURES / "steps_plain.json").read_text(encoding="utf-8"))
    if written["core_version"] != version:
        pytest.skip(
            f"the fixtures were written with sbmlsim-core "
            f"{written['core_version']}, the installed one is {version}"
        )
    out = tmp_path_factory.mktemp("scan_fixtures")
    scan_fixtures.write(
        out, out / "units_corpus.json", model_units_dir=out / "model_units"
    )
    return out


@pytest.mark.parametrize("case", CASES)
def test_fixtures_are_current(regenerated: Path, case: str) -> None:
    committed = (FIXTURES / f"{case}.json").read_text(encoding="utf-8")
    again = (regenerated / f"{case}.json").read_text(encoding="utf-8")
    assert again == committed, f"the fixture '{case}' is stale, run `{COMMAND}`"


def test_the_models_are_current(regenerated: Path) -> None:
    committed = sorted(p.name for p in (FIXTURES / "models").iterdir())
    again = sorted(p.name for p in (regenerated / "models").iterdir())
    assert again == committed
    for name in committed:
        assert (regenerated / "models" / name).read_bytes() == (
            FIXTURES / "models" / name
        ).read_bytes(), f"the model '{name}' is stale, run `{COMMAND}`"


def test_the_units_corpus_is_current(regenerated: Path) -> None:
    committed = (FIXTURES.parent / "units_corpus.json").read_text(encoding="utf-8")
    again = (regenerated / "units_corpus.json").read_text(encoding="utf-8")
    assert again == committed, f"the units corpus is stale, run `{COMMAND}`"


def test_the_model_units_are_current(regenerated: Path) -> None:
    committed_dir = FIXTURES.parent / "model_units"
    committed = sorted(p.name for p in committed_dir.iterdir())
    again = sorted(p.name for p in (regenerated / "model_units").iterdir())
    assert again == committed, f"the model units are stale, run `{COMMAND}`"
    for name in committed:
        assert (regenerated / "model_units" / name).read_text(encoding="utf-8") == (
            committed_dir / name
        ).read_text(encoding="utf-8"), (
            f"the model units '{name}' are stale, run `{COMMAND}`"
        )


def test_a_fixture_round_trips_every_float() -> None:
    assert scan_fixtures.jsonable([float("nan"), float("inf"), -float("inf")]) == [
        None,
        "inf",
        "-inf",
    ]
    value = 0.1 + 0.2
    assert json.loads(scan_fixtures.dumps([value]))[0] == value


def test_a_fixture_keeps_the_order_of_the_mappings_of_its_request() -> None:
    def request(case: str) -> dict:
        text = (FIXTURES / f"{case}.json").read_text(encoding="utf-8")
        return json.loads(text)["request"]

    simulation = request("preinit")["scan"]["simulation"]
    assert list(simulation["preinit_changes"]) == [
        "Vmax_bA",
        "Vmax_bB",
        "Km_A",
        "[e__A]",
    ]
    dimension = request("scan_simulations")["scan"]["dimensions"][0]
    assert list(dimension["simulations"]) == ["short", "long"]
    assert list(request("tutorial_scan")["observables"][1]) == list(
        PK("pk", "cp", dose="PODOSE_hctz", route="oral").to_dict()
    )
