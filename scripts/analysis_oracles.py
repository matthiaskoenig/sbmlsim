"""Write the oracles of the analyses of a fit for sbmlsim-core.

    uv run --no-sync python scripts/analysis_oracles.py --core ~/git/sbmlsim-core
    uv run --no-sync python scripts/analysis_oracles.py --core ~/git/sbmlsim-core --check

The analyses of a fit move into sbmlsim-core; the fit fixtures
(`tests/data/fit_fixtures`) record the Fisher information, the posterior, the
metrics and a profile of their cases. This script records what sbmlsim 0.57
computes beyond them, as the oracle of the tests of sbmlsim-core, into the tree
given by `--core`:

- `crates/fitproblem/tests/data/predictive_check.json`: predictive checks of
  `sbmlsim.fit.variability.predictive_check` on the problems of the fixtures
  `toy_decay` and `hctz_pk`: correlated factors of a parameter of the fit and
  of a compartment no simulation sets, a variability between studies of two
  parameter vectors, and virtual groups of the counts of the HCTZ data; per
  check its inputs and its table of the data points with the coverage;
- `crates/fitproblem/tests/data/hctz_pk_profile_nudged.json`: the profile of
  `KI__HCTZEX_k` of the fixture `hctz_pk` from its parameter set moved by the
  relative offsets `NUDGES`: the other parameters end on the ridge of
  `Ka_dis_hctz * GU__HCTZABS_k`, where their values at a point depend on the
  noise of the steps of the fits, which these profiles measure.

`--check` writes the oracles into a temporary tree and compares them with the
files of `--core` by their bytes. The files end with a newline; a double is
written as the shortest text which reads back as itself, `NaN` as `null` and
an infinity as `"inf"`/`"-inf"`.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

#: the relative offsets of the parameter set of the nudged profiles, from
#: `1e-13` to `1e-9` of both signs
NUDGES = (
    0.0,
    *(
        sign * scale
        for scale in (1e-13, 3e-13, 1e-12, 3e-12, 1e-11, 3e-11, 1e-10, 3e-10, 1e-9)
        for sign in (1.0, -1.0)
    ),
)

#: the parameter sets of the analyses of the fixtures
HCTZ_PK_SET = {
    "Ka_dis_hctz": 0.3469559347907037,
    "GU__HCTZABS_k": 0.018738516226117087,
    "KI__HCTZEX_k": 0.005325042947276851,
}
TOY_SET = {"k": 0.20040751363831524}


def _number(value: Any) -> Any:
    """A double of the record: itself, `None` for `NaN`, the text of an infinity."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    value = float(value)
    if math.isnan(value):
        return None
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _jsonable(value: Any) -> Any:
    """A value of the record, its numbers by `_number`."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    return _number(value)


def _problem(case: str) -> Any:
    """The initialized problem of a case of the fit fixtures."""
    sys.path.insert(0, str(ROOT))
    if case == "hctz_pk":
        from examples.hctz_fitting.fitting.fitting import FIT_DEFINITIONS, FIT_SETTINGS

        problem = FIT_DEFINITIONS["PK"].problem(opid="hctz_pk")
        problem.initialize(FIT_SETTINGS)
        return problem, FIT_SETTINGS
    from sbmlsim.fit.options import FitSettings
    from tests.project_toy.fitting import FIT_DEFINITIONS

    problem = FIT_DEFINITIONS["DECAY"].problem(opid="toy_decay")
    settings = FitSettings()
    problem.initialize(settings)
    return problem, settings


def _variability(spec: dict[str, Any]) -> Any:
    """The `Variability` of the dictionary of a check."""
    from sbmlsim.fit.variability import Variability
    from sbmlsim.simulation.sampling.distributions import LogNormal
    from sbmlsim.uncertainty.covariance import Covariance

    between = spec.get("between")
    return Variability(
        {target: LogNormal(cv=cv) for target, cv in spec["factors"].items()},
        covariance=[
            Covariance(c["targets"], c["matrix"], kind="correlation")
            for c in spec.get("covariance", [])
        ],
        between=None if between is None else _variability(between),
    )


def _variability_dict(variability: Any) -> dict[str, Any]:
    """The dictionary of a `Variability` as sbmlsim-core reads it."""
    return {
        "factors": {t: d.to_dict() for t, d in variability.factors.items()},
        "covariance": [c.to_dict() for c in variability.covariance],
        "between": None
        if variability.between is None
        else _variability_dict(variability.between),
    }


#: the predictive checks: case, parameter vectors (factors of the parameter
#: set of the case), variability and the options of `predictive_check`
CHECKS: tuple[dict[str, Any], ...] = (
    {
        "name": "toy_correlated",
        "case": "toy_decay",
        "vectors": [1.0],
        "variability": {
            "factors": {"k": 0.3, "Vc": 0.2},
            "covariance": [
                {"targets": ["k", "Vc"], "matrix": [[1.0, 0.5], [0.5, 1.0]]}
            ],
        },
        "options": {"n_subjects": 16, "groups": 50, "seed": 7, "design": "sobol"},
    },
    {
        "name": "toy_between",
        "case": "toy_decay",
        "vectors": [1.0, 1.1],
        "variability": {"factors": {"k": 0.2}, "between": {"factors": {"k": 0.1}}},
        "options": {
            "n_subjects": 8,
            "groups": 20,
            "seed": 11,
            "design": "random",
            "studies": 3,
            "quantiles": [0.1, 0.5, 0.9],
        },
    },
    {
        "name": "hctz_groups",
        "case": "hctz_pk",
        "vectors": [1.0],
        "variability": {
            "factors": {"KI__HCTZEX_k": 0.25, "Ka_dis_hctz": 0.4},
            "covariance": [
                {
                    "targets": ["KI__HCTZEX_k", "Ka_dis_hctz"],
                    "matrix": [[1.0, -0.3], [-0.3, 1.0]],
                }
            ],
        },
        "options": {"n_subjects": 12, "groups": 40, "seed": 3, "design": "lhs"},
    },
)


def predictive_checks() -> dict[str, Any]:
    """The predictive checks of `CHECKS`."""
    from sbmlsim.fit.variability import predictive_check

    checks = []
    for check in CHECKS:
        problem, _ = _problem(check["case"])
        base = HCTZ_PK_SET if check["case"] == "hctz_pk" else TOY_SET
        x = np.asarray([base[pid] for pid in problem.pids], dtype=float)
        vectors = [x * factor for factor in check["vectors"]]
        variability = _variability(check["variability"])
        result = predictive_check(problem, vectors, variability, **check["options"])
        points = result.points.astype(object).where(result.points.notna(), None)
        checks.append(
            {
                "name": check["name"],
                "case": check["case"],
                "parameters": _jsonable(vectors),
                "variability": _jsonable(_variability_dict(variability)),
                "options": _jsonable(check["options"]),
                "result": {
                    "quantiles": _jsonable(list(result.quantiles)),
                    "n_subjects": result.n_subjects,
                    "n_vectors": result.n_vectors,
                    "n_studies": result.n_studies,
                    "groups": result.groups,
                    "seed": result.seed,
                    "targets": list(result.targets),
                    "failed": result.failed,
                    "points": {
                        "columns": [str(c) for c in points.columns],
                        "rows": [
                            _jsonable(list(r)) for r in points.itertuples(index=False)
                        ],
                    },
                    "coverage": _number(result.coverage),
                    "coverage_by_mapping": {
                        "columns": ["experiment", "mapping", "n", "coverage"],
                        "rows": [
                            _jsonable(list(r))
                            for r in result.coverage_by_mapping().itertuples(
                                index=False
                            )
                        ],
                    },
                },
            }
        )
    return {"format": "predictive-check/1", "checks": checks}


def hctz_profile_nudged() -> dict[str, Any]:
    """The profiles of `KI__HCTZEX_k` of `hctz_pk` from its moved parameter set."""
    from sbmlsim.fit.identifiability import ProfileSettings, profile_likelihood
    from sbmlsim.fit.parameters import ParameterSet

    problem, settings = _problem("hctz_pk")
    runs = []
    for offset in NUDGES:
        pset = ParameterSet(
            sid="nudged",
            values={pid: v * (1.0 + offset) for pid, v in HCTZ_PK_SET.items()},
            units={pid: problem.parameter_units[pid] for pid in HCTZ_PK_SET},
        )
        result = profile_likelihood(
            problem,
            settings,
            pset,
            ProfileSettings(max_points=10),
            pids=["KI__HCTZEX_k"],
            show_progress=False,
            engine_profiles=False,
        )
        profile = result.profiles["KI__HCTZEX_k"]
        runs.append(
            {
                "offset": offset,
                "values": _jsonable(profile.values),
                "costs": _jsonable(profile.costs),
                "paths": _jsonable(profile.paths),
                "index_optimum": profile.index_optimum,
            }
        )
    return {
        "format": "hctz-profile-nudged/1",
        "pids": list(problem.pids),
        "parameter_set": HCTZ_PK_SET,
        "runs": runs,
    }


def write(path: Path, record: dict[str, Any]) -> None:
    """Write a record as JSON with a final newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


#: the oracles by their path in the tree of sbmlsim-core
ORACLES: dict[str, Any] = {
    "crates/fitproblem/tests/data/predictive_check.json": predictive_checks,
    "crates/fitproblem/tests/data/hctz_pk_profile_nudged.json": hctz_profile_nudged,
}


def main() -> int:
    """Write the oracles into the tree of sbmlsim-core, or compare them with it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--core", type=Path, required=True, help="the tree of sbmlsim-core"
    )
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    args = parser.parse_args()
    core = args.core.expanduser()
    if not args.check:
        for path, oracle in ORACLES.items():
            write(core / path, oracle())
        return 0
    import tempfile

    differ = []
    with tempfile.TemporaryDirectory() as directory:
        for path, oracle in ORACLES.items():
            fresh = Path(directory) / path
            write(fresh, oracle())
            committed = core / path
            if not committed.exists() or committed.read_bytes() != fresh.read_bytes():
                differ.append(path)
    for path in differ:
        print(f"{path}: differs from the oracle of the current code")
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
