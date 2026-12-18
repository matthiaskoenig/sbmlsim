"""Generate the native numerical records of a release of sbmlsim-core.

Run `python -m scripts.native_oracles --out tests/data/native_oracles/<release>`
on glibc with the release of sbmlsim-core installed. The original records keep
the requests, draws, parameters, model files and discrete choices; these
records hold the values of the integrations which moved with the native engine
(0.70.0), with its own sparse solver in place of KLU (0.87.0, the models of
more than 6 states, which the case `time_unit_hr_quantities` joined) and with
the functions of mathlib in the C of a native model (0.88.0, the results of the
native engine equal the ones of engine.wasm in their last bits). The records of
0.91.0 to 0.93.0 hold the values of 0.88.0 to their bits: only the version of
the compiler, which the C source of a native model carries, and so the digests
of the source and the library moved. As of 0.94.0, CVODES bases its initial
step on the stop time, independently of the first requested output.

The records are written with the C target (`native-c`), whose source and
library they name, while sbmlsim simulates with the JIT of sbmlsim-core
(`native-jit`) by default since 0.92.0: the tests which read them check that
the JIT gives the bits of the C target.
"""

import argparse
import hashlib
import json
import math
import platform
import tempfile
from collections.abc import Callable
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

from sbmlsim.fit import FitSettings
from scripts import fit_fixtures, sampling_fixtures, scan_fixtures

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"
RELEASE = "0.94.0"
ORACLES = DATA / "native_oracles" / RELEASE
#: the scan cases whose integration is a record of its own: the result (its
#: adaptive steps, so its sizes, and its values), its text and its table
VALUES = (
    "custom_observable",
    "failing_point",
    "events_times",
    "preinit",
    "multiple_dosing",
    "pk_oral",
    "time_unit_hr_quantities",
    "tutorial_scan",
)
#: the keys of a scan fixture which the record of a case of `VALUES` holds
SCAN_KEYS = ("result", "repr", "pandas")


def read(name: str) -> Any:
    """Read an immutable numerical record for native model callbacks."""
    document = json.loads((ORACLES / f"{name}.json").read_text(encoding="utf-8"))
    if (document["core"], document["backend"]) != (RELEASE, "native-c"):
        raise ValueError(f"Unexpected native reference identity in {name}")
    if not document["models"] or any(
        len(model["source_sha256"]) != 64
        or len(model["library_sha256"]) != 64
        or not model["compiler"]
        or not model["compiler_flags"]
        for model in document["models"]
    ):
        raise ValueError(f"Incomplete native compiler provenance in {name}")
    return document["expected"]


def native_scan_reference(fixture: dict[str, Any]) -> dict[str, Any]:
    """Get a scan fixture with the integration of its native record, see `VALUES`."""
    if fixture["case"] not in VALUES:
        return fixture
    native = read(fixture["case"])
    if set(native) != {key for key in SCAN_KEYS if key in fixture}:
        raise ValueError(f"{fixture['case']}: the native record has other keys")
    return {**fixture, **native}


def native_fit_reference(record: dict[str, Any]) -> dict[str, Any]:
    """Apply the native numerics, keeping the legacy requests, choice of Jacobian and fits."""
    name = record["case"]
    if record.get("fits"):
        case = next(case for case in fit_fixtures.CASES if case.name == name)
        for caller, fit in zip(case.fits, record["fits"], strict=True):
            if caller.name != fit["name"]:
                raise ValueError(f"{name}: unexpected fit {fit['name']}")
            if caller.algorithm != "LEAST_SQUARE" or "diff_step" in caller.arguments:
                continue
            # The historical recorder materialized sqrt(rtol) for an omitted
            # step. The native API preserves omission, explicit None and numeric
            # steps as distinct requests. Check the original value before removal.
            for run in fit["runs"]:
                if run["arguments"].pop("diff_step") != math.sqrt(
                    fit["settings"]["relative_tolerance"]
                ):
                    raise ValueError(
                        f"{name}/{caller.name}: unexpected historical automatic step"
                    )
    if name in {"hctz_pk", "gap_parameter_versions"}:
        for point, expected in zip(
            record["problem"]["points"], read(name), strict=True
        ):
            point.update(expected)
    if name == "own_linear_scale":
        costs = read("own_linear_scale")["scipy_costs"]
        for run, cost in zip(record["fits"][0]["runs"], costs, strict=True):
            run["cost"] = cost
    if name == "hctz_pk":
        for key, fields in read("hctz_uncertainty").items():
            record["analyses"][key].update(fields)
    record = dict(fit_fixtures.with_default_noise(record))
    # Only numerical leaves reached through the allowlist below can move.
    # An absent field, a failed integration or a changed shape still fails.
    expected = read("fit_integrations").get(name, {})
    for path, (container, key) in _integrated_fields(record).items():
        if path in expected:
            container[key] = expected.pop(path)
    if expected:
        raise ValueError(f"{name}: unmatched integration fields {list(expected)[:3]}")
    return record


def _integrated_fields(record: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Locate numerical outputs and measurements generated by simulated studies."""
    fields = {}

    def add(parent: Any, key: Any, path: str) -> None:
        value = parent[key]
        if isinstance(value, list):
            for i in range(len(value)):
                add(value, i, f"{path}.{i}")
        elif isinstance(value, float) and math.isfinite(value):
            fields[path] = (parent, key)

    problem = record["problem"] or {}
    for i, mapping in enumerate((problem.get("problem") or {}).get("mappings", [])):
        for group, key in (
            ("data", "y"),
            ("data", "sd"),
            ("noise", "placeholder_values"),
            ("weights", "points"),
        ):
            if key in (mapping.get(group) or {}):
                add(mapping[group], key, f"mapping.{i}.{group}.{key}")
    for i, curve in enumerate((problem.get("request") or {}).get("curves", [])):
        for key in ("values", "noise"):
            if key in curve:
                add(curve, key, f"curve.{i}.{key}")
    for i, mapping in enumerate((problem.get("evaluation") or {}).get("mappings", [])):
        for key in ("prediction", "residuals_weighted", "cost"):
            if key in mapping:
                add(mapping, key, f"evaluation.{i}.{key}")
    # The two large fits already have separate native point records.
    if record["case"] not in {
        "hctz_pk",
        "gap_parameter_versions",
        *fit_fixtures.PRIOR_UNDERFLOW_EXEMPT,
    }:
        for i, point in enumerate(problem.get("points") or []):
            if not point["failed"]:
                for key in ("residuals", "cost"):
                    add(point, key, f"point.{i}.{key}")
                # All other Jacobians remain within their original error bounds.
                if record["case"] in {
                    "gap_change_value",
                    "gap_loss_function",
                    "gap_observable_custom",
                    "gap_observable_custom_timecourse",
                    "gap_residual",
                }:
                    add(point, "jacobian", f"point.{i}.jacobian")
    if record["case"] == "likelihood_gsd":
        for table, data in record["analyses"]["metrics"].items():
            add(data, "rows", f"metrics.{table}")
    return fields


def _fit_integrations() -> dict[str, dict[str, float]]:
    """Record changes from the first step of CVODES, retaining the original documents."""
    integrations = {}
    for case in fit_fixtures.CASES:
        old = json.loads(
            (fit_fixtures.FIXTURES / f"{case.name}.json").read_text(encoding="utf-8")
        )
        sections = (
            ("problem", "analyses") if case.name == "likelihood_gsd" else ("problem",)
        )
        current = fit_fixtures.record(case, sections=sections, recorded=old)
        before = _integrated_fields(dict(fit_fixtures.with_default_noise(old)))
        changes = {}
        for path, (container, key) in _integrated_fields(current).items():
            if path not in before:
                continue
            original, index = before[path]
            previous = original[index]
            value = container[key]
            if value == previous:
                continue
            # The finite differences amplify integration error. Keep the
            # original trajectory as an independent guard on the C reference.
            limit = {
                "mapping": 2e-6,
                "curve": 2e-6,
                "metrics": 1e-4,
                "evaluation": 1e-3,
            }.get(path.split(".")[0], 0.02 if ".jacobian." in path else 0.002)
            if abs(value - previous) > limit * max(1.0, abs(previous)):
                raise ValueError(f"{case.name} {path}: {value} vs {previous}")
            changes[path] = value
        if changes:
            integrations[case.name] = changes
    return integrations


def generate(directory: Path) -> None:
    """Record the changing integrations with a verified release and model backend."""
    from sbmlsim.model import model_sbml

    if version("sbmlsim-core") != RELEASE:
        raise ValueError(f"Generation requires sbmlsim-core {RELEASE}")
    if platform.libc_ver()[0] != "glibc":
        raise ValueError("Generate the reference on glibc")
    directory.mkdir(exist_ok=True, parents=True)

    artifacts: dict[str, dict[str, Any]] = {}
    compile_model = model_sbml.compiled_model

    def capture(*args: Any, **kwargs: Any) -> Any:
        kwargs["backend"] = "native-c"
        loaded = compile_model(*args, **kwargs)
        if loaded.backend != "native-c" or not loaded.native_c_provenance:
            raise ValueError("The reference calculation requires native C callbacks")
        provenance = dict(loaded.native_c_provenance)
        library = Path(provenance.pop("library_path"))
        if (
            hashlib.sha256(library.read_bytes()).hexdigest()
            != provenance["library_sha256"]
        ):
            raise ValueError("Native library digest mismatch")
        artifacts[provenance["source_sha256"]] = provenance
        return loaded

    def save(name: str, model: Path | bytes, expected: Any) -> None:
        if not artifacts:
            raise ValueError(f"{name} produced no native model evidence")
        record = {
            "core": RELEASE,
            "backend": "native-c",
            "models": list(artifacts.values()),
            "model_sha256": hashlib.sha256(
                model
                if isinstance(model, bytes)
                else b"".join(p.read_bytes() for p in sorted(model.glob("*.xml")))
                if model.is_dir()
                else model.read_bytes()
            ).hexdigest(),
            "expected": expected,
        }
        (directory / f"{name}.json").write_text(
            fit_fixtures.dumps(record), encoding="utf-8"
        )

    with patch.object(model_sbml, "compiled_model", capture):
        _record(save, artifacts.clear)


def _tighter(case: fit_fixtures.Case) -> fit_fixtures.Case:
    """HCTZ at tolerances 10,000 times tighter, as in the Rust convergence tests."""

    def build(path: Path) -> tuple[Any, FitSettings]:
        problem, settings = case.build(path)
        return problem, replace(
            settings, relative_tolerance=1e-10, absolute_tolerance=1e-10
        )

    return replace(case, build=build, profile=None)


def _record(
    save: Callable[[str, Path | bytes, Any], None], reset: Callable[[], None]
) -> None:
    import numpy as np

    from sbmlsim.resources import HCTZ_SBML
    from tests.simulator.test_fold_chain import (
        GRID_CASES,
        MACHINE_PERFUSION,
        _source,
        record_case,
    )

    for name, source in (
        ("hctz_doses", HCTZ_SBML),
        ("mp_q3_mc1", MACHINE_PERFUSION),
        ("mp_q3_mc2", MACHINE_PERFUSION),
    ):
        reset()
        save(f"fold_{name}", source, record_case(name))

    reset()
    sources = []
    hashes = {}
    for name in GRID_CASES:
        model, _ = _source(name)
        sources.append(
            model.read_bytes() if isinstance(model, Path) else model.encode()
        )
        hashes[name] = record_case(name)["sha256"]
    save("fold_grid", b"".join(sources), hashes)

    for case in scan_fixtures.cases():
        if case.name not in {
            "failing_point_raise",
            *VALUES,
        }:
            continue
        reset()
        scan, model = scan_fixtures.run_case(case)
        if case.name == "events_times":
            save(
                "events_fold",
                model,
                scan["engine_rounds"][1][0]["changes"][1]["values"][0][1],
            )
        if case.name == "failing_point_raise":
            expected = [scan["error"]["message"]]
        else:
            expected = {key: scan[key] for key in SCAN_KEYS if key in scan}
        save(case.name, model, expected)

    reset()
    save("fit_integrations", fit_fixtures.FIXTURES / "models", _fit_integrations())
    for fit_case in fit_fixtures.CASES:
        if fit_case.name not in {"hctz_pk", "gap_parameter_versions"}:
            continue
        old = json.loads(
            (fit_fixtures.FIXTURES / f"{fit_case.name}.json").read_text(
                encoding="utf-8"
            )
        )
        reset()
        fit = fit_fixtures.record(fit_case, sections=("problem",), recorded=old)
        reference = fit_fixtures.record(
            _tighter(fit_case), sections=("problem",), recorded=old
        )
        save(
            f"{fit_case.name}_errors",
            fit_fixtures.FIXTURES / "models" / old["models"]["model"]["file"],
            [
                {
                    key: float(np.max(np.abs(np.asarray(point[key]) - other[key])))
                    for key in ("residuals", "jacobian", "cost")
                }
                for point, other in zip(
                    fit["problem"]["points"],
                    reference["problem"]["points"],
                    strict=True,
                )
            ],
        )
        save(
            fit_case.name,
            fit_fixtures.FIXTURES / "models" / old["models"]["model"]["file"],
            [
                {key: point[key] for key in ("residuals", "jacobian", "cost")}
                for point in fit["problem"]["points"]
            ],
        )
    hctz = next(c for c in fit_fixtures.CASES if c.name == "hctz_pk")
    old = json.loads(
        (fit_fixtures.FIXTURES / "hctz_pk.json").read_text(encoding="utf-8")
    )
    reset()
    analyses = fit_fixtures.record(hctz, sections=("analyses",), recorded=old)[
        "analyses"
    ]
    save(
        "hctz_uncertainty",
        fit_fixtures.FIXTURES / "models" / old["models"]["model"]["file"],
        {
            "fisher": {
                k: analyses["fisher"][k] for k in ("matrix", "inverse", "spectrum")
            },
            "posterior": {
                k: analyses["posterior"][k] for k in ("covariance", "sigma2")
            },
        },
    )

    # Measure per-column integration error independently of both the frozen
    # Python record and the JIT under test. HCTZ uses 1e-6 for both tolerances.
    tight = fit_fixtures.record(_tighter(hctz), sections=("analyses",), recorded=old)[
        "analyses"
    ]["metrics"]
    errors = {}
    for table, metrics in analyses["metrics"].items():
        reference = fit_fixtures._columns(tight[table])
        errors[table] = {}
        for column, values in fit_fixtures._columns(metrics).items():
            error = max(
                (
                    abs(a - b)
                    for a, b in zip(values, reference[column], strict=True)
                    if isinstance(a, float)
                    and isinstance(b, float)
                    and math.isfinite(a)
                    and math.isfinite(b)
                ),
                default=0.0,
            )
            if error:
                errors[table][column] = error
    save(
        "hctz_metric_errors",
        fit_fixtures.FIXTURES / "models" / old["models"]["model"]["file"],
        errors,
    )
    reset()
    model, control = _automatic_decay_fit()
    save("own_linear_scale", model, control)
    reset()
    model, moved = _cauchy_second_start()
    save("hctz_pk_cauchy_second_start", model, moved)
    reset()
    local = sampling_fixtures._local_cases()
    # Keep design, labels, parameters and errors in the historical record.
    for model, names in (
        ("domains", {"clamped_steps"}),
        ("chain", {"timecourses", "failed_points", "cut_result"}),
    ):
        save(
            f"local_{model}",
            DATA / f"sampling_fixtures/models/{model}.xml",
            {
                case["case"]: {
                    "observables": case["input"]["observables"],
                    "indices": {
                        k: v
                        for k, v in (case["output"] or {}).items()
                        if k != "parameters"
                    },
                }
                for case in local
                if case["case"] in names
            },
        )
    reset()
    propagation = sampling_fixtures._propagation_cases()
    # Blocks contain the exact sampled points. Keep comparing those to the original record.
    keys = ("outputs", "rounds", "record", "summary", "report")
    save(
        "propagation",
        DATA / "sampling_fixtures/models/pk.xml",
        {
            case["case"]: {key: case["output"][key] for key in keys}
            for case in propagation
        },
    )


def _automatic_decay_fit() -> tuple[Path, dict[str, Any]]:
    """Independently solve the two starts with SciPy and the native automatic step."""
    import numpy as np
    import scipy
    from scipy.optimize import least_squares

    case = next(c for c in fit_fixtures.CASES if c.name == "own_linear_scale")
    old = json.loads(
        (fit_fixtures.FIXTURES / "own_linear_scale.json").read_text(encoding="utf-8")
    )
    parameters = old["problem"]["request"]["parameters"]
    model = fit_fixtures.FIXTURES / "models" / old["models"]["model"]["file"]
    costs = []
    with tempfile.TemporaryDirectory() as work:
        problem, settings = case.build(Path(work))
        problem.initialize(
            replace(settings, count_weighting=fit_fixtures.RECORDED_COUNT_WEIGHTING)
        )
        lower, upper = [
            problem.to_scale([p[k] for p in parameters]) for k in ("lower", "upper")
        ]
        factor = math.sqrt(settings.relative_tolerance)

        def jacobian(x: Any) -> Any:
            residuals = np.asarray(problem.residuals(x))
            columns = []
            for index, value in enumerate(x):
                # Native automatic finite differences resolve changes at the ODE noise scale.
                h = math.copysign(factor * max(1.0, abs(value)), value)
                if not lower[index] <= value + h <= upper[index]:
                    h = -h
                next_x = x.copy()
                next_x[index] += h
                columns.append(
                    (np.asarray(problem.residuals(next_x)) - residuals)
                    / (next_x[index] - value)
                )
            return np.array(columns).T

        for run in old["fits"][0]["runs"]:
            options = dict(run["arguments"])
            assert options.pop("diff_step") == factor
            solution = least_squares(
                lambda x: np.asarray(problem.residuals(x)),
                problem.to_scale(run["start"]),
                bounds=(lower, upper),
                jac=jacobian,
                **options,
            )
            if not solution.success:
                raise ValueError(f"SciPy failed at {run['start']}: {solution.message}")
            costs.append(float(solution.cost))
    return model, {"scipy": scipy.__version__, "scipy_costs": costs}


def _cauchy_second_start() -> tuple[Path, dict[str, Any]]:
    """Get scipy's runs of `lsq_cauchy` of `hctz_pk` from its second start moved.

    The second start of the fits of `hctz_pk` takes a step whose direction is
    the noise of the integration (the README of the fit fixtures). With the
    cauchy loss, the run of scipy of the record (0.57) ended at 11.59; with the
    residuals of the native engine and its own sparse solver (0.87.0) the runs
    of scipy from that start moved by the offsets of the frozen record of the
    other losses (`ridge/hctz_pk_second_start.json`) end in the minimum at the
    upper bounds near 41.93, where the run of sbmlsim-core ends (with the
    functions of mathlib in a native model, 0.88.0, one of them at 11.60).
    """
    import numpy as np
    import scipy
    from scipy.optimize import least_squares

    case = next(c for c in fit_fixtures.CASES if c.name == "hctz_pk")
    old = json.loads(
        (fit_fixtures.FIXTURES / "hctz_pk.json").read_text(encoding="utf-8")
    )
    nudged = json.loads(
        (fit_fixtures.RIDGE_DIR / "hctz_pk_second_start.json").read_text(
            encoding="utf-8"
        )
    )
    offsets = [run["offset"] for run in nudged["fits"][0]["runs"]]
    fit = next(f for f in old["fits"] if f["name"] == "lsq_cauchy")
    run = fit["runs"][1]
    if run["start"] != nudged["fits"][0]["start"]:
        raise ValueError("lsq_cauchy: the second start is not the moved one")
    parameters = old["problem"]["request"]["parameters"]
    model = fit_fixtures.FIXTURES / "models" / old["models"]["model"]["file"]
    runs = []
    with tempfile.TemporaryDirectory() as work:
        problem, _ = case.build(Path(work))
        # the residuals of sbmlsim-core carry the loss of the settings
        problem.initialize(FitSettings.from_dict(fit["settings"]))
        lower, upper = [
            problem.to_scale([p[k] for p in parameters]) for k in ("lower", "upper")
        ]
        for offset in offsets:
            start = np.asarray(run["start"]) * (1.0 + offset)
            solution = least_squares(
                lambda x: np.asarray(problem.residuals(x)),
                problem.to_scale(start),
                bounds=(lower, upper),
                **run["arguments"],
            )
            runs.append(
                {
                    "offset": offset,
                    "cost": float(solution.cost),
                    "status": int(solution.status),
                    "x": [float(v) for v in problem.from_scale(solution.x)],
                }
            )
    return model, {
        "name": fit["name"],
        "start": run["start"],
        "arguments": run["arguments"],
        "scipy": scipy.__version__,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
