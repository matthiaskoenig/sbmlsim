"""The code still gives what the frozen oracle fixtures of the fits record.

The fixtures of `scripts/fit_fixtures.py` (`tests/data/fit_fixtures`) are the
frozen record of the fits of sbmlsim 0.57: the document `fitproblem/1` of
every problem of a corpus, the request `fit/1` of the problems the engine
fits, the residuals and the jacobian at two points, seeded optimizations and
the analyses of a fit, the oracle the fits of sbmlsim-core are tested
against. They are never written again: every test here builds a case with the
current code, which writes the document and evaluates it in sbmlsim-core, and
compares its record with the committed one by meaning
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
#: the kinds of gaps the corpus has a problem of, see the README
GAP_CODES = {
    "change_value",
    "derived",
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

    got = fit_fixtures.record(
        CASES[name], sections=("problem",), recorded=_committed(name)
    )

    _check(got, name)


#: the cases whose seeded fits in python leave the record: the fits of
#: `hctz_pk` end on a ridge of the cost, and the residuals of sbmlsim-core
#: differ from the ones of the record in the last bit (58 of the 186 residuals
#: of its first point by one unit in the last place), which the steps of the
#: optimizer along the ridge amplify into other optima and another profile
RIDGE = {"hctz_pk"}


@pytest.mark.slow
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                strict=True,
                reason="a fit on a ridge of the cost amplifies the last bit of "
                "the residuals, see RIDGE",
            ),
        )
        if name in RIDGE
        else name
        for name in SLOW
    ],
)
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


def _with_own_scale(record: dict[str, Any], k: int, value: object) -> dict[str, Any]:
    """Get a copy of a record whose parameter `k` of the document carries `own_scale`."""
    changed = json.loads(json.dumps(record))
    changed["problem"]["problem"]["parameters"][k]["own_scale"] = value
    return changed


@pytest.mark.parametrize("name", sorted(fit_fixtures.OWN_SCALE_EXEMPT))
def test_the_exemption_hides_a_fresh_own_scale_of_an_exempt_record(name: str) -> None:
    record = _committed(name)
    assert "own_scale" not in record["problem"]["problem"]["parameters"][0]
    assert fit_fixtures.compare(_with_own_scale(record, 0, True), record) == []


@pytest.mark.parametrize("name", sorted(fit_fixtures.OWN_SCALE_EXEMPT))
def test_the_exemption_hides_no_other_difference_of_an_exempt_record(name: str) -> None:
    record = _committed(name)
    changed = _with_own_scale(record, 0, True)
    changed["problem"]["problem"]["parameters"][0]["upper"] = 16.0
    found = fit_fixtures.compare(changed, record)
    assert found and all("upper" in line for line in found), found
    # a fresh `false`, which the writer never writes, is a difference
    assert fit_fixtures.compare(_with_own_scale(record, 0, False), record)


def test_the_exemption_does_not_apply_to_another_record() -> None:
    record = _committed("own_linear_scale")
    parameters = record["problem"]["problem"]["parameters"]
    assert parameters[0]["own_scale"] is True
    assert "own_scale" not in parameters[1]
    assert "own_linear_scale" not in fit_fixtures.OWN_SCALE_EXEMPT
    # a spurious `own_scale` of `Vc` is a difference
    assert fit_fixtures.compare(_with_own_scale(record, 1, True), record)
    assert fit_fixtures.compare(_with_own_scale(record, 1, False), record)


def test_the_underflow_exemption_takes_the_prior_rows_of_its_record_only() -> None:
    """A prior row of the penalty of 0.57 takes the score of sbmlsim-core, nothing else."""
    (name,) = fit_fixtures.PRIOR_UNDERFLOW_EXEMPT
    want = _committed(name)
    point = want["problem"]["points"][0]
    rows = [
        k
        for k, value in enumerate(point["residuals"])
        if fit_fixtures.number(value) == fit_fixtures.PRIOR_PENALTY
    ]
    assert rows
    scored = json.loads(json.dumps(point))
    for k in rows:
        scored["residuals"][k] = 43.5
    scored["cost"] = 1.0

    kept = fit_fixtures._without_underflow(name, scored, point)

    assert kept["residuals"] == point["residuals"]
    assert kept["cost"] == point["cost"]
    # another residual which moved is still a difference
    scored["residuals"][0] *= 2.0
    assert (
        fit_fixtures._without_underflow(name, scored, point)["residuals"][0]
        != (point["residuals"][0])
    )
    # another record keeps every row
    assert fit_fixtures._without_underflow("toy_decay", scored, point) is scored
