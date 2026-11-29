"""The code still gives what the frozen oracle fixtures of the fits record.

The fixtures of `scripts/fit_fixtures.py` (`tests/data/fit_fixtures`) are the
frozen record of the fits of sbmlsim 0.57: the document `fitproblem/1` of
every problem of a corpus, the request `fit/1` of the problems the engine
fits, the residuals and the jacobian at two points, seeded optimizations and
the analyses of a fit, the oracle the fits of sbmlsim-core are tested
against. They are never written again: every test here builds a case with the
current code and compares its record with the committed one by meaning
(`fit_fixtures.compare`, the rules of the README), so a change of the code
which changes a number, a gap or a request shows here and is fixed in the
code. The seeded fits and the analyses are `slow`.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import fit_fixtures
from tests.native import GLIBC

FIXTURES = fit_fixtures.FIXTURES
CASES = {case.name: case for case in fit_fixtures.CASES}
#: the cases with seeded fits or analyses
SLOW = [case.name for case in fit_fixtures.CASES if case.fits or case.analyses]
#: how the fixtures of the current code are written for a look at them; the
#: committed record is never written again
COMMAND = "uv run python scripts/fit_fixtures.py --check"
#: the hint of a failure
STALE = (
    "the code no longer gives what the frozen record pins; fix the code, the "
    f"record is never written again (`{COMMAND}` lists the differences)"
)
#: the kinds of gaps of `gaps_of` the corpus has a problem of, see the README
GAP_CODES = {
    "change_value",
    "loss_function",
    "objective",
    "observable",
    "parameter",
    "parameter_value",
    "residual",
    "weights",
}


def _committed(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _check(got: dict[str, Any], name: str) -> None:
    # the record of the current code is JSON as the committed one is
    got = json.loads(fit_fixtures.dumps(got))
    found = fit_fixtures.compare(got, _committed(name))
    assert not found, f"{name}: {STALE}:\n" + "\n".join(found[:20])


def test_the_record_has_a_file_per_case_and_nothing_else() -> None:
    """The cases of the script are the files of the record."""
    files = {path.stem for path in FIXTURES.glob("*.json")}

    assert files == set(CASES)


def test_the_models_of_the_record_are_the_files_it_names() -> None:
    """Every model a case names is a file of `models/` with its sha256."""
    named = set()
    for name in CASES:
        for model in _committed(name)["models"].values():
            text = (FIXTURES / "models" / model["file"]).read_bytes()
            assert hashlib.sha256(text).hexdigest() == model["sha256"]
            named.add(model["file"])

    assert named == {path.name for path in (FIXTURES / "models").glob("*.xml")}


def test_the_corpus_reaches_every_gap_the_readme_names() -> None:
    """The problems of the gaps have the gaps they are for, the others none."""
    found = set()
    for name in CASES:
        codes = {gap["code"] for gap in _committed(name)["problem"]["gaps"]}
        assert bool(codes) == name.startswith("gap_"), name
        found |= codes

    assert found == GAP_CODES


@pytest.mark.parametrize("name", list(CASES))
def test_the_problem_of_a_case_is_the_record(name: str) -> None:
    """The document, the gaps, the request, the residuals and the jacobians."""
    pytest.importorskip("sbmlsim_core")

    got = fit_fixtures.record(CASES[name], sections=("problem",))

    _check(got, name)


@pytest.mark.slow
@pytest.mark.parametrize("name", SLOW)
def test_the_fits_and_the_analyses_of_a_case_are_the_record(name: str) -> None:
    """The seeded optimizations within the tolerance of the optimizer, the analyses."""
    pytest.importorskip("sbmlsim_core")

    got = fit_fixtures.record(CASES[name], sections=("fits", "analyses"))

    _check(got, name)


def test_a_difference_of_a_number_is_found(tmp_path: Path) -> None:
    """The comparison finds a residual which moved and keeps what did not."""
    want = _committed("toy_decay")
    got = json.loads(json.dumps(want))
    got["fits"] = None
    got["analyses"] = None
    assert fit_fixtures.compare(got, want) == []

    got["problem"]["points"][0]["residuals"][1] *= 1.0 + 1e-6

    found = fit_fixtures.compare(got, want)
    assert len(found) == 1
    assert found[0].startswith("problem.points[0].residuals[1]")


def test_the_scale_of_a_field_is_the_one_of_its_own_key() -> None:
    """A small number is held to itself, not to a large neighbour of its record."""
    want = _committed("toy_decay")
    got = json.loads(json.dumps(want))
    got["problem"] = None
    got["fits"] = None
    # the cost of the information is 1.9e-6, its matrix about 2, whose
    # magnitude would hide a change of the cost of 1e-4 relative
    got["analyses"]["fisher"]["cost"] *= 1.0 + 1e-4

    found = fit_fixtures.compare(got, want)

    assert [line.split(":")[0] for line in found] == ["analyses.fisher.cost"]


@pytest.mark.skipif(not GLIBC, reason="the bits of a request are the ones of glibc")
def test_a_request_is_compared_by_its_bits() -> None:
    """A number of the request which moved by one unit in the last place is found."""
    import math

    want = _committed("toy_decay")
    got = json.loads(json.dumps(want))
    got["fits"] = None
    got["analyses"] = None
    noise = got["problem"]["request"]["curves"][0]["noise"]
    noise[1] = math.nextafter(noise[1], math.inf)

    found = fit_fixtures.compare(got, want)

    assert len(found) == 1
    assert "request.curves[0].noise[1]" in found[0]
