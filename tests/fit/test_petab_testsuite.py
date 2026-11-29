"""The cases of the PEtab v2 test suite.

Every case is a test, so a failure names the case. They are marked
`petab_testsuite` and deselected by default, because they need the download of
the suite: `pytest -m petab_testsuite` runs them and `tox r -e petab`
downloads the cases first. A case is compared with
`tests/data/petab_baseline.json`, which records the cases that do not pass,
each with its reason.

The baseline fails in both directions. A case which passed and now fails is a
regression. A case which is in the baseline and passes is a baseline which is
out of date.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import ObjectiveType
from sbmlsim.fit.petab_v2.likelihood import log_likelihood
from sbmlsim.fit.petab_v2.reader import PetabReader
from sbmlsim.fit.petab_v2.testsuite import (
    CASE_SETTINGS,
    MATH,
    PETAB_SUITE_COMMIT,
    SBML,
    V1_SBML,
    CaseResult,
    PetabSuite,
)
from tests.engines import require_core_fit

pytestmark = pytest.mark.petab_testsuite

#: the expected outcome of the cases which do not pass
BASELINE_PATH = Path(__file__).parent.parent / "data" / "petab_baseline.json"

SKIP_REASON = (
    f"the PEtab test suite '{PETAB_SUITE_COMMIT}' is not on this machine, run "
    f"`uv run python scripts/petab_testsuite.py download` to fetch it"
)


def _case_ids() -> list[tuple[str, str]]:
    """Get the groups and cases of the models of the cached suite.

    The cases of PEtab v1 are the ones converted to PEtab v2, which a
    download converts.
    """
    suite = PetabSuite.cached()
    if suite is None:
        return []
    return [(group, cid) for group in (SBML, V1_SBML) for cid in suite.case_ids(group)]


def _engine_ids() -> list[str]:
    """Get the cases of the group `sbml`, which are problems of sbmlsim-core."""
    suite = PetabSuite.cached()
    return [] if suite is None else list(suite.case_ids(SBML))


def _engine_problem(suite: PetabSuite, cid: str) -> OptimizationProblem:
    """Get the problem of a case, initialized on sbmlsim-core."""
    reader = PetabReader.from_yaml(suite.case(cid, SBML).problem_file)
    problem = reader.to_optimization_problem(opid=f"case_{cid}")
    problem.initialize(CASE_SETTINGS)
    return problem


def _math_ids() -> list[int]:
    """Get the positions of the math cases of the cached suite."""
    suite = PetabSuite.cached()
    return [] if suite is None else [case.index for case in suite.math_cases()]


@pytest.fixture(scope="session")
def baseline() -> dict:
    """Get the expected outcome of the cases."""
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def suite() -> PetabSuite:
    """Get the cached suite, skipping the tests when it was not downloaded."""
    cached = PetabSuite.cached()
    if cached is None:
        pytest.skip(SKIP_REASON)
    return cached


def _check(result: CaseResult, baseline: dict) -> None:
    """Compare the outcome of a case with the baseline."""
    expected = baseline["expected_failures"].get(result.key)
    if expected is None:
        assert result.passed, (
            f"'{result.key}' is a regression, it passed before: "
            f"{result.status.value} {result.message}"
        )
    else:
        assert not result.passed, (
            f"'{result.key}' passes now, it is expected to fail with "
            f"'{expected['status']}' ({expected['reason']}). Refresh the "
            f"baseline: uv run python scripts/petab_testsuite.py baseline"
        )
        assert result.status.value == expected["status"], (
            f"'{result.key}' fails differently than recorded: "
            f"'{expected['status']}' -> '{result.status.value}' ({result.message})"
        )


@pytest.mark.parametrize(
    ("group", "cid"), _case_ids(), ids=[f"{g}/{c}" for g, c in _case_ids()]
)
def test_case(group: str, cid: str, suite: PetabSuite, baseline: dict) -> None:
    """A case of a model has the outcome the baseline records."""
    _check(suite.run_case(cid, group), baseline)


@pytest.mark.parametrize("index", _math_ids())
def test_math_case(index: int, suite: PetabSuite, baseline: dict) -> None:
    """A math case has the outcome the baseline records."""
    _check(suite.math_cases()[index].run(), baseline)


def test_the_baseline_matches_the_suite(suite: PetabSuite, baseline: dict) -> None:
    """The baseline was recorded for the commit which is pinned and cached."""
    assert baseline["suite_commit"] == PETAB_SUITE_COMMIT == suite.commit
    assert baseline["n_cases"] == len(_case_ids()) + len(_math_ids())
    assert all(
        key.rsplit("/", 1)[0] in {SBML, V1_SBML, MATH}
        for key in baseline["expected_failures"]
    )
    for key, expected in baseline["expected_failures"].items():
        assert expected["reason"] != "reason missing", f"'{key}' has no reason"


# the cases as problems of sbmlsim-core: every case of a model is a problem the
# engine fits, of least squares and of the likelihood PEtab defines its
# objective as, whose cost is the negative log-likelihood


@pytest.mark.parametrize("cid", _engine_ids(), ids=_engine_ids())
def test_a_case_is_a_problem_of_sbmlsim_core(cid: str, suite: PetabSuite) -> None:
    """A case initializes on sbmlsim-core and evaluates at its nominal parameters."""
    require_core_fit()
    problem = _engine_problem(suite, cid)
    x = np.asarray(problem.to_scale(problem.xmodel), dtype=float)

    residuals = np.asarray(problem.residuals(x), dtype=float)

    assert residuals.size
    assert np.isfinite(problem.cost_least_square(x))


@pytest.mark.parametrize("cid", _engine_ids(), ids=_engine_ids())
def test_the_cost_of_the_likelihood_of_a_case_is_its_negative_log_likelihood(
    cid: str, suite: PetabSuite
) -> None:
    """The likelihood of a case is the objective PEtab defines (#613).

    A problem read without the `sbmlsim` extension is fitted with it, and its
    cost at the nominal parameters is the negative log-likelihood of the
    solution of the case, within the tolerance of the solution.
    """
    require_core_fit()
    case = suite.case(cid, SBML)
    reader = PetabReader.from_yaml(case.problem_file)
    problem = reader.to_optimization_problem(opid=f"case_{cid}")
    problem.initialize(
        dataclasses.replace(CASE_SETTINGS, objective=ObjectiveType.LIKELIHOOD)
    )
    nominal = reader.nominal_parameters(problem)
    x = np.asarray(problem.to_scale(nominal.x(problem.pids)), dtype=float)

    cost = problem.cost_least_square(x)

    solution = case.solution
    assert abs(cost + solution["llh"]) <= solution["tol_llh"], (cost, solution["llh"])
    assert cost == pytest.approx(-log_likelihood(problem, nominal), rel=1e-12)
