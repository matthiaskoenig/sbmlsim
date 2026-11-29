"""Write the oracles of the optimizers of a fit for sbmlsim-core.

    uv run --no-sync python scripts/optimizer_oracles.py --core ~/git/sbmlsim-core
    uv run --no-sync python scripts/optimizer_oracles.py --core ~/git/sbmlsim-core --check

The optimizers of a fit moved from scipy into sbmlsim-core with scipy's
semantics. This script records what scipy computes, as the oracle of the tests
of sbmlsim-core, into the tree given by `--core`:

- `crates/fit/tests/data/scipy_least_squares.json`: the parts of
  `scipy.optimize.least_squares` (the robust losses with `f_scale`, the
  scaling of the residuals and the jacobian by a loss, the scale of `"jac"`,
  the steps of the forward differences of a relative `diff_step` at the
  bounds) and the optima of seeded problems of plain functions, with the
  number of evaluations and the status of every run.

Two oracles of the same tree are frozen records of sbmlsim 0.57, which this
script wrote before the fit moved into sbmlsim-core and which the current code
does not compute again (`FROZEN`): the start values of `create_samples` of
sbmlsim 0.57 (`crates/fitproblem/tests/data/create_samples.json`), whose
sampling is the one of sbmlsim-core now, and the runs of scipy of the fits of
the fixture `hctz_pk` from its second start moved by small offsets
(`crates/fitproblem/tests/data/hctz_pk_second_start.json`), whose ridge is
chaotic and whose residuals are the ones of sbmlsim-core now.

`--check` writes the oracles into a temporary tree and compares them with the
files of `--core` by their bytes. The files end with a newline; a double is written as the shortest text which
reads back as itself, an infinity as `"inf"`/`"-inf"`.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._lsq.common import compute_jac_scale, scale_for_robust_loss_function
from scipy.optimize._lsq.least_squares import construct_loss_function
from scipy.optimize._numdiff import _adjust_scheme_to_bounds, _compute_absolute_step

#: the residuals the losses are evaluated at, across the knee of every loss
RESIDUALS = [-3.0, -1.5, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 2.0, 10.0]

#: the robust losses of scipy, `linear` has no `rho` of its own
LOSSES = ["soft_l1", "huber", "cauchy", "arctan"]


def _number(value: float) -> float | str:
    """A double of the record: itself, or the text of an infinity."""
    if np.isposinf(value):
        return "inf"
    if np.isneginf(value):
        return "-inf"
    return float(value)


def _numbers(values: Any) -> Any:
    """The doubles of an array or a nested list of the record."""
    if isinstance(values, (list, tuple, np.ndarray)):
        return [_numbers(v) for v in values]
    return _number(float(values))


def losses() -> list[dict[str, Any]]:
    """The `rho` of every robust loss and its scaling of the residuals and a jacobian."""
    f = np.array(RESIDUALS)
    jacobian = np.arange(1.0, 1.0 + 2 * f.size).reshape(f.size, 2) / 7.0
    cases = []
    for loss in LOSSES:
        for f_scale in (1.0, 0.3):
            function = construct_loss_function(f.size, loss, f_scale)
            # the function fills one array of its own, which the next call overwrites
            rho = function(f.copy()).copy()
            cost = function(f.copy(), cost_only=True)
            scaled_j, scaled_f = scale_for_robust_loss_function(
                jacobian.copy(), f.copy(), rho.copy()
            )
            cases.append(
                {
                    "loss": loss,
                    "f_scale": f_scale,
                    "f": _numbers(f),
                    "rho": _numbers(rho),
                    "cost": _number(cost),
                    "jacobian": _numbers(jacobian),
                    "scaled_f": _numbers(scaled_f),
                    "scaled_jacobian": _numbers(scaled_j),
                }
            )
    return cases


def jacobian_scales() -> list[dict[str, Any]]:
    """The scale of `x_scale="jac"`, at the start and after a smaller jacobian."""
    jacobian = np.array(
        [[1.0, 0.0, -2.0], [3.0, 0.0, 0.5], [-1.0, 0.0, 4.0], [2.0, 0.0, 1.0]]
    )
    scale, scale_inv = compute_jac_scale(jacobian)
    later_scale, later_inv = compute_jac_scale(0.1 * jacobian, scale_inv)
    return [
        {
            "jacobian": _numbers(jacobian),
            "scale": _numbers(scale),
            "scale_inv": _numbers(scale_inv),
            "later_jacobian": _numbers(0.1 * jacobian),
            "later_scale": _numbers(later_scale),
            "later_scale_inv": _numbers(later_inv),
        }
    ]


def steps() -> list[dict[str, Any]]:
    """The steps of the forward differences of `2-point` at points next to their bounds."""
    x = np.array([0.0, -2.0, 1e-300, 3.0, 0.999, -0.5, 1e5])
    lower = np.array([-1.0, -2.5, -np.inf, 0.0, 0.0, -0.5005, -np.inf])
    upper = np.array([1.0, -1.999, np.inf, 3.001, 1.0, 0.0, np.inf])
    cases = []
    for rel_step in (None, 1e-3, 0.5):
        h = _compute_absolute_step(rel_step, x, np.zeros(1), "2-point")
        adjusted, _ = _adjust_scheme_to_bounds(x, h, 1, "1-sided", lower, upper)
        cases.append(
            {
                "rel_step": rel_step,
                "x": _numbers(x),
                "lower": _numbers(lower),
                "upper": _numbers(upper),
                "steps": _numbers(adjusted),
            }
        )
    return cases


#: the times and the data of the problem of a decay, with two outliers
TIMES = np.linspace(0.0, 10.0, 21)
DATA = 2.5 * np.exp(-0.4 * TIMES) + 0.3 + 0.02 * np.sin(7.0 * TIMES)
DATA[[4, 13]] += np.array([1.5, -1.0])


def decay(x: np.ndarray) -> np.ndarray:
    """The residuals of a decay `a exp(-b t) + c` against its data."""
    return x[0] * np.exp(-x[1] * TIMES) + x[2] - DATA


def decay_jacobian(x: np.ndarray) -> np.ndarray:
    """The jacobian of `decay`."""
    e = np.exp(-x[1] * TIMES)
    return np.stack([e, -x[0] * TIMES * e, np.ones_like(TIMES)], axis=1)


def rosenbrock(x: np.ndarray) -> np.ndarray:
    """The residuals of the function of Rosenbrock."""
    return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])


def rosenbrock_jacobian(x: np.ndarray) -> np.ndarray:
    """The jacobian of `rosenbrock`."""
    return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])


#: the problems: residuals, jacobian, start, bounds
PROBLEMS = {
    "decay": (
        decay,
        decay_jacobian,
        [1.0, 1.0, 0.0],
        ([0.0, 0.0, -1.0], [10.0, 5.0, 1.0]),
    ),
    "rosenbrock": (
        rosenbrock,
        rosenbrock_jacobian,
        [-1.2, 1.0],
        ([-np.inf] * 2, [np.inf] * 2),
    ),
    "rosenbrock_bounded": (
        rosenbrock,
        rosenbrock_jacobian,
        [-1.2, 1.0],
        ([-2.0, -2.0], [0.5, 2.0]),
    ),
}

#: the runs: problem, whether the jacobian is the analytic one, and the arguments of scipy
RUNS: list[tuple[str, bool, dict[str, Any]]] = [
    ("decay", False, {}),
    ("decay", True, {}),
    ("decay", False, {"diff_step": 1e-3, "ftol": 1e-6, "xtol": 1e-6, "gtol": 1e-6}),
    ("decay", False, {"x_scale": "jac"}),
    ("decay", False, {"x_scale": [0.5, 1.0, 2.0], "diff_step": 1e-3}),
    ("decay", True, {"loss": "soft_l1", "f_scale": 0.1}),
    ("decay", True, {"loss": "huber", "f_scale": 0.1}),
    ("decay", True, {"loss": "cauchy", "f_scale": 0.1}),
    ("decay", True, {"loss": "arctan", "f_scale": 0.1}),
    ("decay", False, {"loss": "soft_l1", "x_scale": "jac", "diff_step": 1e-3}),
    ("decay", True, {"max_nfev": 3}),
    ("decay", True, {"ftol": 1e-3, "xtol": 1e-12, "gtol": 1e-12}),
    ("rosenbrock", True, {}),
    ("rosenbrock", False, {"x_scale": "jac"}),
    ("rosenbrock", True, {"loss": "cauchy"}),
    ("rosenbrock_bounded", True, {}),
    ("rosenbrock_bounded", False, {"diff_step": 1e-3, "x_scale": "jac"}),
]


def optima() -> list[dict[str, Any]]:
    """The optima of `least_squares` of every run, with what it took."""
    cases = []
    for name, analytic, arguments in RUNS:
        fun, jac, x0, bounds = PROBLEMS[name]
        result = least_squares(
            fun,
            np.array(x0),
            jac=jac if analytic else "2-point",
            bounds=bounds,
            **arguments,
        )
        cases.append(
            {
                "problem": name,
                "analytic": analytic,
                "arguments": arguments,
                "x": _numbers(result.x),
                "cost": _number(result.cost),
                "nfev": int(result.nfev),
                "njev": int(result.njev),
                "status": int(result.status),
            }
        )
    return cases


def scipy_least_squares() -> dict[str, Any]:
    """The record of `scipy.optimize.least_squares`."""
    import scipy

    return {
        "format": "scipy-least-squares/1",
        "scipy": scipy.__version__,
        "times": _numbers(TIMES),
        "data": _numbers(DATA),
        "losses": losses(),
        "jacobian_scales": jacobian_scales(),
        "steps": steps(),
        "optima": optima(),
    }


def write(path: Path, record: dict[str, Any]) -> None:
    """Write a record as JSON with a final newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


#: the oracles by their path in the tree of sbmlsim-core
ORACLES: dict[str, Any] = {
    "crates/fit/tests/data/scipy_least_squares.json": scipy_least_squares,
}

#: the oracles which are frozen records of sbmlsim 0.57, see the module
FROZEN: dict[str, str] = {
    "crates/fitproblem/tests/data/create_samples.json": "the start values of "
    "create_samples of sbmlsim 0.57, which sbmlsim-core draws now",
    "crates/fitproblem/tests/data/hctz_pk_second_start.json": "the runs of scipy "
    "of the chaotic ridge of hctz_pk of sbmlsim 0.57, whose residuals are the "
    "core's now",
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
    for path, reason in FROZEN.items():
        print(f"{path}: frozen, not computed again ({reason})")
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
