"""Write the oracles of the analyses of a fit for sbmlsim-core.

    uv run --no-sync python scripts/analysis_oracles.py --core ~/git/sbmlsim-core
    uv run --no-sync python scripts/analysis_oracles.py --core ~/git/sbmlsim-core --check
    uv run --no-sync python scripts/analysis_oracles.py --core ~/git/sbmlsim-core \
        testdata/fit/analyses/curves.json

The analyses of a fit move into sbmlsim-core; the fit fixtures
(`tests/data/fit_fixtures`) record the Fisher information, the posterior, the
metrics and a profile of their cases. This script records what sbmlsim 0.57
computes beyond them, as the oracle of the tests of sbmlsim-core, into the tree
given by `--core`:

- `testdata/fit/analyses/predictive_check.json`: predictive checks of
  `sbmlsim.fit.variability.predictive_check` on the problems of the fixtures
  `toy_decay`, `hctz_pk` and `likelihood_gsd`: correlated factors of a
  parameter of the fit and of a compartment no simulation sets, a variability
  between studies of two parameter vectors, virtual groups of the counts of
  the HCTZ data and the geometric means of virtual groups of geometric means;
  per check its inputs and its table of the data points with the coverage;
- `testdata/fit/analyses/cases.json`: the Fisher information, the Laplace
  posterior and the tables of the metrics of the cases of the fixtures which
  record no analyses (`CASES`: missing data, weights of zero, likelihoods of
  a fixed normal and Laplace noise) at the first point of their record, or the
  error sbmlsim raises;
- `testdata/fit/analyses/hctz_pk_profile_nudged.json`: the profile of
  `KI__HCTZEX_k` of the fixture `hctz_pk` from its parameter set moved by the
  relative offsets `NUDGES` (75, from `1e-13` to `1e-9` of both signs): the
  other parameters end on the ridge of
  `Ka_dis_hctz * GU__HCTZABS_k`, where their values at a point depend on the
  noise of the steps of the fits, which these profiles measure.

- `testdata/fit/analyses/curves.json`: the curves of a report of the cases
  `CURVE_CASES` at the first point of their record, the `x_obs` and `y_obs`
  of every evaluated mapping of `OptimizationProblem.residuals(x,
  complete_data=True)`: the own output of the simulation of every group,
  timecourses of columns, of formulas of reductions, over another column and
  of a `Custom` observable, values per simulation and the points of a
  dimension.

`--check` writes the oracles of the current code into a temporary tree and
compares them with the files of `--core` by meaning, the rules of
`tests/data/fit_fixtures/README.md` (`compare`): the python of sbmlsim 0.57
which wrote them no longer exists, every analysis runs in sbmlsim-core, whose
numbers agree with the ones of 0.57 within those rules and not by their bits.
The predictive checks and the analyses of the cases by the rule of the
analyses, the curves by the rule of the residuals, and every profile from a
moved parameter set within the envelope of the recorded ones, widened by
`1e-3` of the field (the ridge of `hctz_pk`). The files end with a newline; a
double is written as the shortest text which reads back as itself, `NaN` as
`null` and an infinity as `"inf"`/`"-inf"`.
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
    # the denser offsets of the same family, after the first ones, whose runs keep their
    # places: 19 profiles undersampled the ridge
    *(
        sign * factor * decade
        for decade in (1e-13, 1e-12, 1e-11, 1e-10)
        for factor in (1.5, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0)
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


def _fixture(case: str) -> Any:
    """The case of the fit fixtures of a name, `scripts/fit_fixtures.py`."""
    sys.path.insert(0, str(ROOT))
    from scripts import fit_fixtures

    return next(c for c in fit_fixtures.CASES if c.name == case)


def _problem(case: str, directory: Path | None = None) -> Any:
    """The initialized problem of a case of the fit fixtures."""
    sys.path.insert(0, str(ROOT))
    if case not in ("hctz_pk", "toy_decay"):
        assert directory is not None
        problem, settings = _fixture(case).build(directory)
        problem.initialize(settings)
        return problem, settings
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
    {
        "name": "gsd_groups",
        "case": "likelihood_gsd",
        "vectors": [1.0],
        "variability": {"factors": {"V": 0.25}},
        "options": {"n_subjects": 16, "groups": 30, "seed": 9, "design": "random"},
    },
    {
        "name": "hctz_doses",
        "case": "hctz_pk",
        "vectors": [1.0],
        "variability": {"factors": {"PODOSE_hctz": 0.3, "IVDOSE_hctz": 0.2}},
        "options": {"n_subjects": 12, "groups": 40, "seed": 5, "design": "lhs"},
    },
)

#: the cases of the fixtures whose analyses `cases.json` records
CASES = (
    "nan_data",
    "zero_mapping_weight",
    "zero_measurement",
    "likelihood_normal",
    "likelihood_laplace",
)


#: the parameter sets of the checks, by their case
SETS: dict[str, dict[str, float]] = {
    "hctz_pk": HCTZ_PK_SET,
    "toy_decay": TOY_SET,
    "likelihood_gsd": {"V": 10.5},
}


def predictive_checks() -> dict[str, Any]:
    """The predictive checks of `CHECKS`."""
    import tempfile

    checks = []
    for check in CHECKS:
        with tempfile.TemporaryDirectory() as directory:
            checks.append(_check(check, Path(directory)))
    return {"format": "predictive-check/1", "checks": checks}


def _check(check: dict[str, Any], directory: Path) -> dict[str, Any]:
    """One predictive check of `CHECKS`."""
    from sbmlsim.fit.variability import predictive_check

    problem, _ = _problem(check["case"], directory)
    base = SETS[check["case"]]
    x = np.asarray([base[pid] for pid in problem.pids], dtype=float)
    vectors = [x * factor for factor in check["vectors"]]
    variability = _variability(check["variability"])
    result = predictive_check(problem, vectors, variability, **check["options"])
    points = result.points.astype(object).where(result.points.notna(), None)
    return {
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
                "rows": [_jsonable(list(r)) for r in points.itertuples(index=False)],
            },
            "coverage": _number(result.coverage),
            "coverage_by_mapping": {
                "columns": ["experiment", "mapping", "n", "coverage"],
                "rows": [
                    _jsonable(list(r))
                    for r in result.coverage_by_mapping().itertuples(index=False)
                ],
            },
        },
    }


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


def _error(err: Exception) -> dict[str, Any]:
    """The error sbmlsim raised, its type and its message."""
    return {"error": {"type": type(err).__name__, "message": str(err)}}


def case_analyses() -> dict[str, Any]:
    """The Fisher information, the posterior and the metrics of the cases of `CASES`."""
    import tempfile

    from sbmlsim.fit.fisher import fisher_information
    from sbmlsim.fit.metrics import FitMetrics
    from sbmlsim.fit.parameters import ParameterSet
    from sbmlsim.fit.posterior import posterior_laplace

    cases = []
    for case in CASES:
        record = json.loads(
            (ROOT / "tests" / "data" / "fit_fixtures" / f"{case}.json").read_text(
                encoding="utf-8"
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            problem, settings = _problem(case, Path(directory))
            x = np.asarray(record["problem"]["points"][0]["x"], dtype=float)
            values = dict(
                zip(problem.pids, problem.from_scale(x).tolist(), strict=True)
            )
            pset = ParameterSet(
                sid="recorded",
                values=values,
                units={pid: problem.parameter_units[pid] for pid in values},
            )
            entry: dict[str, Any] = {"case": case, "parameter_set": _jsonable(values)}
            fisher = None
            try:
                fisher = fisher_information(problem, settings, pset)
                entry["fisher"] = _jsonable(fisher.to_dict())
            except ValueError as err:
                entry["fisher"] = _error(err)
            try:
                posterior = posterior_laplace(problem, settings, pset, fisher=fisher)
                entry["posterior"] = _jsonable(posterior.to_dict())
            except ValueError as err:
                entry["posterior"] = _error(err)
            try:
                metrics = FitMetrics(problem=problem, parameter_set=pset)
                entry["metrics"] = {
                    name: _table(frame)
                    for name, frame in (
                        ("datapoints", metrics.datapoints_df()),
                        ("mappings", metrics.mappings_df()),
                        ("summary", metrics.summary_df()),
                    )
                }
            except ValueError as err:
                entry["metrics"] = _error(err)
            cases.append(entry)
    return {"format": "case-analyses/1", "cases": cases}


def _table(frame: Any) -> dict[str, Any]:
    """A table as its columns and its rows of JSON types."""
    frame = frame.astype(object).where(frame.notna(), None)
    return {
        "columns": [str(c) for c in frame.columns],
        "rows": [_jsonable(list(r)) for r in frame.itertuples(index=False)],
    }


#: the cases of the fixtures whose curves of a report `curves.json` records
CURVE_CASES = (
    "toy_decay",
    "gap_derived",
    "urine_shifted",
    "gap_change_value",
    "observables_pointwise",
    "kept_reductions",
    "gap_observable_x",
    "gap_observable_reduction",
    "gap_observable_custom_timecourse",
    "validation_custom",
    "scan_doses",
    "scan_between",
    "likelihood_laplace",
    "likelihood_formula",
)


def curves() -> dict[str, Any]:
    """The curves of a report of the cases of `CURVE_CASES` at the first point of their record."""
    import tempfile

    cases = []
    for case in CURVE_CASES:
        record = json.loads(
            (ROOT / "tests" / "data" / "fit_fixtures" / f"{case}.json").read_text(
                encoding="utf-8"
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            problem, _ = _problem(case, Path(directory))
            x = np.asarray(record["problem"]["points"][0]["x"], dtype=float)
            data = problem.residuals(x, complete_data=True)
            # the complete data has every mapping of the problem, in their order
            evaluated = range(len(problem.mapping_keys))
            cases.append(
                {
                    "case": case,
                    "x": _jsonable(x),
                    "mappings": [
                        {
                            "mapping": int(k),
                            "key": f"{problem.experiment_keys[k]}.{problem.mapping_keys[k]}",
                            "x": _jsonable(
                                np.atleast_1d(np.asarray(x_obs, dtype=float))
                            ),
                            "y": _jsonable(
                                np.atleast_1d(np.asarray(y_obs, dtype=float))
                            ),
                        }
                        for k, x_obs, y_obs in zip(
                            evaluated, data["x_obs"], data["y_obs"], strict=True
                        )
                    ],
                }
            )
    return {"format": "curves/1", "cases": cases}


#: the oracles by their path in the tree of sbmlsim-core
ORACLES: dict[str, Any] = {
    "testdata/fit/analyses/predictive_check.json": predictive_checks,
    "testdata/fit/analyses/cases.json": case_analyses,
    "testdata/fit/analyses/hctz_pk_profile_nudged.json": hctz_profile_nudged,
    "testdata/fit/analyses/curves.json": curves,
}


def compare(path: str, got: Any, want: Any) -> list[str]:
    """List where an oracle of the current code differs from the recorded one.

    See the module: the rules of the fit fixtures, the envelope of the moved
    profiles of the ridge of `hctz_pk`.
    """
    sys.path.insert(0, str(ROOT))
    from scripts import fit_fixtures
    from tests.native import GLIBC

    rules = fit_fixtures._rules(GLIBC)
    if path.endswith("hctz_pk_profile_nudged.json"):
        return _compare_nudged(got, want, path)
    rule = rules["native"] if path.endswith("curves.json") else rules["analyses"]
    return fit_fixtures.differences(got, want, rule, path)


def _compare_nudged(got: Any, want: Any, path: str) -> list[str]:
    """Compare the moved profiles with the envelope of the recorded ones."""
    from scripts.fit_fixtures import FIT_X_RTOL

    found: list[str] = []
    for key in ("format", "pids", "parameter_set"):
        if got[key] != want[key]:
            found.append(f"{path}.{key}: {got[key]!r} != {want[key]!r}")
    if len(got["runs"]) != len(want["runs"]):
        return [*found, f"{path}.runs: other length"]
    for key in ("values", "costs", "paths"):
        recorded = np.stack([np.asarray(run[key], dtype=float) for run in want["runs"]])
        scale = float(np.nanmax(np.abs(recorded)))
        low = np.min(recorded, axis=0) - FIT_X_RTOL * scale
        high = np.max(recorded, axis=0) + FIT_X_RTOL * scale
        for n, run in enumerate(got["runs"]):
            ours = np.asarray(run[key], dtype=float)
            if ours.shape != low.shape:
                found.append(f"{path}.runs[{n}].{key}: another shape")
                continue
            for index in np.argwhere((ours < low) | (ours > high))[:4]:
                at = tuple(int(i) for i in index)
                found.append(
                    f"{path}.runs[{n}].{key}{list(at)}: {ours[at]} outside "
                    f"[{low[at]}, {high[at]}]"
                )
    return found


def main() -> int:
    """Write the oracles into the tree of sbmlsim-core, or compare them with it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--core", type=Path, required=True, help="the tree of sbmlsim-core"
    )
    parser.add_argument("--check", action="store_true", help="compare, write nothing")
    parser.add_argument(
        "oracles",
        nargs="*",
        help="the paths of the oracles of `ORACLES`, every one without",
    )
    args = parser.parse_args()
    core = args.core.expanduser()
    unknown = sorted(set(args.oracles) - set(ORACLES))
    if unknown:
        parser.error(f"no oracles {unknown}")
    chosen = {
        path: oracle
        for path, oracle in ORACLES.items()
        if not args.oracles or path in args.oracles
    }
    if not args.check:
        for path, oracle in chosen.items():
            write(core / path, oracle())
        return 0
    import tempfile

    differ: list[str] = []
    with tempfile.TemporaryDirectory() as directory:
        for path, oracle in chosen.items():
            fresh = Path(directory) / path
            write(fresh, oracle())
            committed = core / path
            if not committed.exists():
                differ.append(f"{path}: no oracle")
                continue
            differ += compare(
                path,
                json.loads(fresh.read_text(encoding="utf-8")),
                json.loads(committed.read_text(encoding="utf-8")),
            )
    for line in differ:
        print(line)
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
