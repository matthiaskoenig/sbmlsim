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

The stored native references (`tests/data/native_oracles`) cover backend-sensitive numerical outputs.
The original requests, discrete outcomes and comparison rules remain in force.
"""

import hashlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import fit_fixtures, native_oracles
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
    expected = _committed(name)
    if name in {"hctz_pk", "gap_parameter_versions"} and got.get("problem"):
        # the model of HCTZ takes the sparse solver, whose steps since
        # sbmlsim-core 0.87.0 are others than the ones of KLU of the record
        share = fit_fixtures.solver_share(expected)
        assert share is not None
        for point, native, errors in zip(
            expected["problem"]["points"],
            native_oracles.read(name),
            native_oracles.read(f"{name}_errors"),
            strict=True,
        ):
            # Compare integrations across backends as an independent accuracy check,
            # then apply the original fit fixture rules to the native replay.
            # CVODES now bounds its first step by the stop time. Use the
            # same convergence check as sbmlsim-core, capped at 0.1% for
            # the trajectory and 1% for its finite differences.
            for field in ("residuals", "cost", "jacobian"):
                scale = np.max(np.abs(point[field]))
                if field == "jacobian":
                    floor, cap = fit_fixtures.SENSITIVITIES_RTOL, 1e-2
                else:
                    floor, cap = share, 1e-3
                np.testing.assert_allclose(
                    native[field],
                    point[field],
                    rtol=0,
                    atol=max(floor * scale, min(100 * errors[field], cap * scale)),
                )
            assert native["cost"] == pytest.approx(
                sum(r * r for r in native["residuals"]) / 2, rel=1e-14
            )
    if name == "hctz_pk" and got.get("analyses"):
        fields = native_oracles.read("hctz_uncertainty")
        fisher = fields["fisher"]
        matrix, inverse = np.array(fisher["matrix"]), np.array(fisher["inverse"])
        np.testing.assert_allclose(matrix @ inverse, np.eye(len(matrix)), atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(matrix)[::-1], fisher["spectrum"], rtol=1e-12
        )
        sigma2 = fields["posterior"]["sigma2"]
        np.testing.assert_allclose(
            inverse * sigma2, fields["posterior"]["covariance"], rtol=1e-7
        )
        # the analyses of the forward sensitivities, see
        # `SENSITIVITY_ANALYSES_RTOL`
        for group, values in fields.items():
            for field, numeric in values.items():
                recorded = np.asarray(expected["analyses"][group][field])
                np.testing.assert_allclose(
                    numeric,
                    recorded,
                    rtol=0,
                    atol=fit_fixtures.SENSITIVITY_ANALYSES_RTOL
                    * np.max(np.abs(recorded)),
                )
    if name == "own_linear_scale" and got.get("fits"):
        reference_costs = native_oracles.read(name)["scipy_costs"]
        # Keep the original spread of the frozen SciPy runs as a second,
        # tighter gate. Volume is unidentifiable from concentration alone.
        tolerance = fit_fixtures.ridge_tolerance(expected["fits"])
        curve = expected["problem"]["request"]["curves"][0]
        times, data = np.array(curve["times"]), np.array(curve["values"])
        for run, scipy_cost in zip(
            got["fits"][0]["runs"], reference_costs, strict=True
        ):
            assert run["cost"] == pytest.approx(scipy_cost, rel=tolerance, abs=0)
            # d[A]/dt=-k[A], [A](0)=1, independently of Vc.
            residuals = np.exp(-run["x"][0] * times) - data
            exact = np.dot(residuals, residuals) / 2
            assert abs(run["cost"] - exact) < 1e-9
    found = fit_fixtures.compare(got, native_oracles.native_fit_reference(expected))
    assert not found, f"{name}: {STALE}:\n" + "\n".join(found[:20])


def test_scan_interpolation_roundoff() -> None:
    """Replay the macOS residual at an exact fit, keeping the cost check."""
    want = native_oracles.native_fit_reference(_committed("scan_between"))
    got = json.loads(json.dumps(want))
    mapping = got["problem"]["evaluation"]["mappings"][0]
    point = got["problem"]["points"][0]
    step = math.ulp(mapping["prediction"][1])
    mapping["prediction"][1] -= step
    point["residuals"][1] = mapping["residuals_weighted"][1] = -step
    point["cost"] = mapping["cost"] = step**2 / 2
    assert not fit_fixtures.compare(got, want)
    point["cost"] = 0.0
    assert fit_fixtures.compare(got, want)
    point["residuals"][1] = -2 * step
    point["cost"] = (2 * step) ** 2 / 2
    assert fit_fixtures.compare(got, want)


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


@pytest.mark.slow
@pytest.mark.parametrize("name", SLOW)
def test_the_fits_and_the_analyses_of_a_case_are_the_record(name: str) -> None:
    """The seeded optimizations within the tolerance of the optimizer, the analyses."""
    pytest.importorskip("sbmlsim_core")

    got = fit_fixtures.record(CASES[name], sections=("fits", "analyses"))

    _check(got, name)


def test_explicit_relative_step_replays_the_original_decay_fit() -> None:
    """The frozen SciPy record remains the control for an explicit relative step."""
    case = CASES["own_linear_scale"]
    historical = _committed(case.name)
    [spec] = case.fits
    step = historical["fits"][0]["runs"][0]["arguments"]["diff_step"]
    explicit = replace(
        case, fits=(replace(spec, arguments={**spec.arguments, "diff_step": step}),)
    )
    actual = fit_fixtures.record(explicit, sections=("fits",), recorded=historical)
    assert fit_fixtures.compare(actual, historical) == []
    for run in actual["fits"][0]["runs"]:
        assert run["arguments"]["diff_step"] == step


def test_a_difference_of_a_number_is_found(tmp_path: Path) -> None:
    """The comparison finds a residual which moved and keeps what did not."""
    want = _committed("toy_decay")
    got = _fresh(want)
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
    # magnitude would hide a change of the cost of 1e-2 relative (the rule of
    # the analyses of the sensitivities is 1e-3 of the field)
    got["analyses"]["fisher"]["cost"] *= 1.0 + 1e-2

    found = fit_fixtures.compare(got, want)

    assert [line.split(":")[0] for line in found] == ["analyses.fisher.cost"]


def _with_rule(record: dict[str, Any], rule: str) -> dict[str, Any]:
    """Get a copy of a record whose `FitSettings` carry a `count_weighting`."""
    changed = json.loads(json.dumps(record))
    for fit in changed["fits"]:
        fit["settings"]["count_weighting"] = rule
    changed["analyses"]["profile"]["result"]["fit_settings"]["count_weighting"] = rule
    return changed


def test_the_record_names_the_smallest_count_it_was_migrated_to() -> None:
    """The record was migrated to `count_weighting` `smallest` (#786), compared as such."""
    want = _committed("toy_decay")
    assert want["fits"][0]["settings"]["count_weighting"] == "smallest"
    assert fit_fixtures.RECORDED_COUNT_WEIGHTING.value == "smallest"

    assert fit_fixtures.compare(_with_rule(_fresh(want), "smallest"), want) == []
    found = fit_fixtures.compare(_with_rule(_fresh(want), "row"), want)
    assert found
    assert all("count_weighting" in line for line in found)


@pytest.mark.skipif(not GLIBC, reason="the bits of a request are the ones of glibc")
def test_a_request_is_compared_by_its_bits() -> None:
    """A number of the request which moved by one unit in the last place is found."""
    import math

    want = _committed("toy_decay")
    got = _fresh(want)
    got["fits"] = None
    got["analyses"] = None
    noise = got["problem"]["request"]["curves"][0]["noise"]
    noise[1] = math.nextafter(noise[1], math.inf)

    found = fit_fixtures.compare(got, want)

    assert len(found) == 1
    assert "request.curves[0].noise[1]" in found[0]


def _fresh(record: dict[str, Any]) -> dict[str, Any]:
    """Get a copy of a record as the current code writes it, see `with_default_noise`."""
    return json.loads(json.dumps(fit_fixtures.with_default_noise(record)))


def test_the_default_noise_of_data_without_errors_is_migrated() -> None:
    """The records have the noise 1.0 of data without errors, the code its scale.

    The record is compared with the noise of sbmlsim #920, the mean of the
    absolute values of the data, so a document with the noise of the record
    is a difference.
    """
    want = _committed("toy_decay")
    mapping = want["problem"]["problem"]["mappings"][0]
    assert not mapping["noise"]["declared"]
    assert mapping["noise"]["formula"] == fit_fixtures.LEGACY_DEFAULT_NOISE
    migrated = fit_fixtures.with_default_noise(want)
    noise = migrated["problem"]["problem"]["mappings"][0]["noise"]
    scale = float(np.mean(np.abs(mapping["data"]["y"])))
    assert noise["placeholder_values"] == [[scale]] * len(mapping["data"]["y"])
    got = _fresh(want)
    got["fits"] = None
    got["analyses"] = None
    assert fit_fixtures.compare(got, want) == []
    legacy = json.loads(json.dumps(want))
    legacy["fits"] = None
    legacy["analyses"] = None
    found = fit_fixtures.compare(legacy, want)
    assert "problem.problem.mappings[0].noise.formula: '1.0' != 'sd'" in found


def test_the_likelihood_of_the_default_noise_is_migrated() -> None:
    """The residuals, jacobian and costs of a likelihood follow the new noise."""
    want = _committed("gap_kept_noise_model")
    recorded = want["problem"]["points"][0]
    point = fit_fixtures.with_default_noise(want)["problem"]["points"][0]
    y = want["problem"]["problem"]["mappings"][2]["data"]["y"]
    scale = float(np.mean(np.abs(y)))
    # the data row and the scale row of the mapping without errors
    assert point["jacobian"][10][0] == pytest.approx(
        recorded["jacobian"][10][0] / scale
    )
    assert point["residuals"][11] ** 2 == pytest.approx(
        recorded["residuals"][11] ** 2 + 2.0 * np.log(scale)
    )
    assert point["residuals"][:10] == recorded["residuals"][:10]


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


def test_the_underflow_exemption_compares_the_prior_rows_with_their_closed_form() -> (
    None
):
    """A prior row of the penalty of 0.57 is compared with its closed form, and its cost too."""
    (name,) = fit_fixtures.PRIOR_UNDERFLOW_EXEMPT
    want = _committed(name)
    document = want["problem"]["problem"]
    point = want["problem"]["points"][0]
    rows = [
        k
        for k, value in enumerate(point["residuals"])
        if fit_fixtures.number(value) == fit_fixtures.PRIOR_PENALTY
    ]
    assert rows
    closed = fit_fixtures._normal_prior_row(document, 0, float(point["x"][0]))
    assert closed == pytest.approx(43.5, abs=0.05)
    scored = json.loads(json.dumps(point))
    for k in rows:
        scored["residuals"][k] = closed
    scored["cost"] = (
        point["cost"] + 0.5 * closed**2 - 0.5 * fit_fixtures.PRIOR_PENALTY**2
    )

    kept, found = fit_fixtures._compare_underflow(name, document, scored, point, "p")

    assert found == []
    assert kept["residuals"] == point["residuals"]
    assert kept["cost"] == point["cost"]
    # a prior row or a cost which is not the closed form is a difference
    wrong = json.loads(json.dumps(scored))
    wrong["residuals"][rows[0]] = 43.5
    wrong["cost"] = 1.0
    _, found = fit_fixtures._compare_underflow(name, document, wrong, point, "p")
    assert len(found) == 2
    # another residual which moved is still a difference of the point
    scored["residuals"][0] *= 2.0
    kept, _ = fit_fixtures._compare_underflow(name, document, scored, point, "p")
    assert kept["residuals"][0] != point["residuals"][0]
    # another record keeps every row
    assert fit_fixtures._compare_underflow(
        "toy_decay", document, scored, point, "p"
    ) == (
        scored,
        [],
    )


#: a test which defines the units `two`, `deg` and `half_per_s` of a model in
#: the registry of the package, which last for its process, and a case whose
#: problem has the id `two`
LEAKING = "tests/test_units.py::test_a_model_of_scaled_dimensionless_units_loads_and_simulates"
TWO = "tests/fit/test_fit_fixtures.py::test_the_problem_of_a_case_is_the_record[two_models]"
#: pytest in one process, the tests in the order they are given
PYTEST = [sys.executable, "-m", "pytest", "-q", "-n", "0", "-p", "no:cacheprovider"]


def test_a_unit_an_earlier_test_defined_is_no_unit_of_a_recorded_document() -> None:
    """The document of a case is the record after a test which defined its id as a unit.

    The units a model defines are units of the registry of the process; a
    request of sbmlsim-core carries the ones it uses as units
    (`sbmlsim.units.host_units`), not every one whose name is an identifier
    of it, so a frozen record does not depend on the tests before it.
    """
    pytest.importorskip("sbmlsim_core")
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        [*PYTEST, LEAKING, TWO],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert "2 passed" in done.stdout
