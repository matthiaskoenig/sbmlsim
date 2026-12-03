"""The scalar trees of a population panel and their reference evaluator."""

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from sbmlsim.simulator.formula import (
    ScalarScope,
    form_constant_value,
    scalar_tree,
    scalar_values,
    tree_selections,
)

TIMES = (0.0, 2.0, 15.0)


def tree(formula: str, **kwargs: Any) -> Any:
    """The tree of a scalar formula, with the defaults of these tests."""
    arguments: dict[str, Any] = {
        "knobs": ("bw", "dose", "crcl"),
        "optional": ("crcl",),
        "draws": ("weight",),
        "scalars": ("cmax",),
        "times": TIMES,
    }
    arguments.update(kwargs)
    return scalar_tree(formula, **arguments)


def scope(
    times: Any,
    curves: Mapping[str, Any],
    knobs: Mapping[str, float] | None = None,
    known: Mapping[str, float] | None = None,
    draws: Mapping[str, Any] | None = None,
    scalars: Mapping[str, Any] | None = None,
) -> ScalarScope:
    """A scope of float arrays."""
    return ScalarScope(
        times=np.asarray(times, dtype=float),
        curves={k: np.asarray(v, dtype=float) for k, v in curves.items()},
        knobs=dict(knobs or {}),
        known=dict(known or {}),
        draws={k: np.asarray(v, dtype=float) for k, v in (draws or {}).items()},
        scalars={k: np.asarray(v, dtype=float) for k, v in (scalars or {}).items()},
    )


def bits(x: Any) -> bytes:
    """The bytes of an array of doubles, every NaN the one NaN.

    IEEE 754 leaves the sign and the payload of a NaN to the hardware and the
    order of the operands, which a reader neither keeps nor compares.
    """
    values = np.array(x, dtype=np.float64)
    values[np.isnan(values)] = np.nan
    return np.ascontiguousarray(values).tobytes()


def test_the_r15_of_the_spec_is_a_tree() -> None:
    """The ratio at 15 of the spec reads the curve inside its reductions."""
    assert tree("at(C, 15) / loglinear_intercept(C, 2, 15)") == [
        "/",
        ["at", ["sel", "C"], 15.0],
        ["loglinear_intercept", ["sel", "C"], 2.0, 15.0],
    ]
    assert tree("at(C, 15) / max(C)") == [
        "/",
        ["at", ["sel", "C"], 15.0],
        ["max", ["sel", "C"]],
    ]


def test_the_leaves_of_a_tree() -> None:
    """Knobs, flags, draws, earlier scalars and selections of a concentration."""
    product = ["*", ["knob", "bw"], ["draw", "weight"]]
    flagged = ["+", product, ["known", "crcl"]]
    assert tree("bw * weight + known_crcl - cmax + max([C] * dose)") == [
        "+",
        ["-", flagged, ["scalar", "cmax"]],
        ["max", ["*", ["sel", "[C]"], ["knob", "dose"]]],
    ]
    assert tree("loglinear_slope(C, 2, 15)") == [
        "loglinear_slope",
        ["sel", "C"],
        2.0,
        15.0,
    ]
    assert tree("piecewise(1, crcl > 30 && known_crcl, 0)") == [
        "piecewise",
        1.0,
        ["&&", [">", ["knob", "crcl"], 30.0], ["known", "crcl"]],
        0.0,
    ]
    assert tree("min(bw, dose)") == ["fn", "minimum", ["knob", "bw"], ["knob", "dose"]]


def test_the_selections_of_a_tree() -> None:
    """The selections a tree reads inside its reductions."""
    assert tree_selections(tree("at(C, 15) / max([D] + C) + bw")) == frozenset(
        {"C", "[D]"}
    )
    assert tree_selections(tree("bw * 2")) == frozenset()


def test_loglinear_recovers_an_exponential() -> None:
    """The closed form of the log-linear line is the one of an exponential."""
    t = np.arange(0.0, 15.0 + 0.25, 0.5)
    c = 3.0 * np.exp(-0.2 * t)
    times = tuple(float(x) for x in t)
    s = scope(t, {"C": c[None, :]})
    intercept = scalar_values(tree("loglinear_intercept(C, 2, 15)", times=times), s)
    slope = scalar_values(tree("loglinear_slope(C, 2, 15)", times=times), s)
    assert intercept.shape == slope.shape == (1,)
    assert intercept[0] == pytest.approx(3.0, rel=1e-12)
    assert slope[0] == pytest.approx(-0.2, rel=1e-12)
    window = (t >= 2.0) & (t <= 15.0)
    fitted_slope, fitted_intercept = np.polyfit(t[window], np.log(c[window]), 1)
    assert slope[0] == pytest.approx(fitted_slope, rel=1e-12)
    assert intercept[0] == pytest.approx(np.exp(fitted_intercept), rel=1e-12)


def test_loglinear_without_three_positive_rows_is_nan() -> None:
    """Fewer than three positive finite rows in the window, and a failed patient."""
    t = [0.0, 2.0, 5.0, 10.0, 15.0, 20.0]
    curves = {
        "C": [
            [9.0, 4.0, 2.0, 0.0, -1.0, 7.0],  # two positive rows in the window
            [9.0, 4.0, 2.0, 1.0, np.inf, 7.0],  # three positive finite rows
            [np.nan] * 6,  # a failed patient
            [9.0, 4.0, np.nan, 1.0, 0.0, 7.0],  # NaN and 0 excluded, two rows
        ]
    }
    s = scope(t, curves)
    times = tuple(t)
    for name in ("loglinear_intercept", "loglinear_slope"):
        values = scalar_values(tree(f"{name}(C, 2, 15)", times=times), s)
        assert np.isnan(values[0])
        assert np.isfinite(values[1])
        assert np.isnan(values[2])
        assert np.isnan(values[3])
    slope = scalar_values(tree("loglinear_slope(C, 2, 15)", times=times), s)
    window = np.array([2.0, 5.0, 10.0])
    expected, _ = np.polyfit(window, np.log([4.0, 2.0, 1.0]), 1)
    assert slope[1] == pytest.approx(expected, rel=1e-12)


def test_loglinear_sums_in_the_order_of_the_rows() -> None:
    """The closed form of the brief with sums taken row after row."""
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0.0, 20.0, 40))
    c = rng.uniform(0.1, 10.0, (5, 40))
    times = tuple(float(x) for x in t)
    s = scope(t, {"C": c})
    intercept = scalar_values(tree("loglinear_intercept(C, 2, 15)", times=times), s)
    slope = scalar_values(tree("loglinear_slope(C, 2, 15)", times=times), s)
    for p in range(5):
        n = st = sl = stt = stl = 0.0
        for k in range(40):
            if 2.0 <= t[k] <= 15.0:
                lv = float(np.log(c[p, k]))
                n += 1.0
                st += float(t[k])
                sl += lv
                stt += float(t[k]) * float(t[k])
                stl += float(t[k]) * lv
        b = (n * stl - st * sl) / (n * stt - st * st)
        assert bits(slope[p]) == bits(b)
        assert bits(intercept[p]) == bits(np.exp((sl - b * st) / n))


def test_at_reads_the_state_after_a_change() -> None:
    """At a time of two rows, the last one, the state after the change."""
    s = scope([0.0, 5.0, 5.0, 10.0], {"C": [[1.0, 2.0, 3.0, 4.0]]})
    values = scalar_values(tree("at(C, 5)", times=(0.0, 5.0, 10.0)), s)
    assert values.tolist() == [3.0]


def test_max_ignores_nan_and_a_failed_patient_is_nan() -> None:
    """The extremes over the rows ignore NaN, a patient of NaN alone is NaN."""
    s = scope(
        [0.0, 1.0, 2.0],
        {"C": [[1.0, np.nan, 3.0], [np.nan] * 3, [-1.0, 5.0, np.nan]]},
    )
    times = (0.0, 1.0, 2.0)
    largest = scalar_values(tree("max(C)", times=times), s)
    smallest = scalar_values(tree("min(C)", times=times), s)
    assert largest[[0, 2]].tolist() == [3.0, 5.0]
    assert smallest[[0, 2]].tolist() == [1.0, -1.0]
    assert np.isnan(largest[1])
    assert np.isnan(smallest[1])


@pytest.mark.parametrize("n", [2, 3, 17, 64, 257])
def test_a_zero_extreme_is_positive_zero(n: int) -> None:
    """Whichever zero numpy's reduction keeps, the extreme of zeros is 0.0."""
    rows = np.full((n, n), -1.0)
    for p in range(n):
        rows[p, 0] = -0.0
        rows[p, p] = 0.0 if p else -0.0
    s = scope(np.arange(float(n)), {"C": np.concatenate([rows, rows + 2.0])})
    times = tuple(float(t) for t in range(n))
    largest = scalar_values(tree("max(C)", times=times), s)
    assert not np.signbit(largest[:n]).any()
    assert largest[:n].tolist() == [0.0] * n
    smallest = scalar_values(tree("min(-C)", times=times), s)
    assert not np.signbit(smallest[:n]).any()
    assert bits(largest[n:]) == bits(np.fmax.reduce(rows + 2.0, axis=-1))


def test_the_classifier_matches_the_closed_form() -> None:
    """The classifier of the spec computes numpy's closed form to the bit."""
    a = -24.598681860905426
    c = 1.736028453025909
    big_a = -0.6900440637259828
    big_b = -1.315540286304538
    formula = f"1/(1 + exp({big_a}*({a}*R15^2 + {c}) + {big_b}))"
    r15 = np.array([0.05, 0.1, 0.2])
    s = scope(TIMES, {"C": np.zeros((3, 3))}, scalars={"R15": r15})
    values = scalar_values(tree(formula, scalars=("R15",)), s)
    expected = 1 / (1 + np.exp(big_a * (a * r15**2 + c) + big_b))
    assert bits(values) == bits(expected)


def test_a_scalar_reads_an_earlier_scalar_before_its_factor() -> None:
    """F13: an earlier scalar is read in its derived unit, the scan knob is a knob.

    The scope of `cmax_per_dose` holds `cmax` as the run computes it in the
    units of the model (mmol/l), not the value delivered after its factor
    (1000, to µmol/l), and the knob `dose` of the scan at its scan value.
    """
    t = [0.0, 1.0, 2.0]
    curves = {"C": [[0.0, 0.004, 0.002], [0.0, 0.008, 0.003]]}
    knobs = {"dose": 50.0}
    s0 = scope(t, curves, knobs=knobs)
    cmax = scalar_values(tree("max(C)", times=tuple(t)), s0)
    delivered = cmax * 1000.0  # the factor of the output, applied after
    s1 = scope(t, curves, knobs=knobs, scalars={"cmax": cmax})
    ratio = scalar_values(tree("cmax / dose", times=tuple(t)), s1)
    assert bits(ratio) == bits(cmax / 50.0)
    assert not np.array_equal(ratio, delivered / 50.0)


def test_a_draw_and_an_earlier_scalar_inside_a_reduction() -> None:
    """A value per patient broadcasts over the rows inside a reduction."""
    s = scope(
        [0.0, 1.0],
        {"C": [[1.0, 2.0], [3.0, 4.0]]},
        knobs={"bw": 2.0},
        draws={"weight": [10.0, 100.0]},
    )
    values = scalar_values(tree("max(C * weight) + bw", times=(0.0, 1.0)), s)
    assert values.tolist() == [22.0, 402.0]


def test_a_tree_of_knobs_alone_is_a_value_per_patient() -> None:
    """A tree which reads no array is broadcast to every patient."""
    s = scope(TIMES, {"C": np.zeros((4, 3))}, knobs={"bw": 70.0}, known={"crcl": 1.0})
    values = scalar_values(tree("bw / 7 + known_crcl"), s)
    assert values.tolist() == [11.0] * 4
    values[0] = 0.0  # the values are an array of their own


@pytest.mark.parametrize(
    ("formula", "kwargs"),
    [
        ("loglinear_slope(C, 15, 2)", {}),
        ("loglinear_slope(C, t0, 15)", {}),
        ("loglinear_intercept(C, 2)", {}),
        ("mean(C)", {}),
        ("max(max(C))", {}),
        ("at(max(C), 15)", {}),
        ("at(C, t0)", {}),
        ("at(C, 7)", {}),
        ("C + 1", {}),
        ("known_bw", {}),
        ("time", {}),
        ("max(C * time)", {}),
        ("bw +", {}),
    ],
)
def test_refusals(formula: str, kwargs: dict[str, Any]) -> None:
    """Every refusal names the formula."""
    with pytest.raises(ValueError, match=f"'{re.escape(formula)}'"):
        tree(formula, **kwargs)


def _random_tree(rng: np.random.Generator, depth: int, leaves: list[Any]) -> Any:
    """A random tree of arithmetic, comparisons, logic and piecewise."""
    if depth == 0 or rng.random() < 0.2:
        if rng.random() < 0.3:
            return float(rng.choice([0.0, 1.0, -2.5, 3.0, 0.1, 1e300, np.inf]))
        return leaves[int(rng.integers(len(leaves)))]
    kind = int(rng.integers(6))
    if kind == 0:
        return ["neg", _random_tree(rng, depth - 1, leaves)]
    if kind == 1:
        operator = str(rng.choice(["+", "-", "*", "/"]))
    elif kind == 2:
        operator = str(rng.choice(["<", "<=", ">", ">=", "==", "!="]))
    elif kind == 3:
        operator = str(rng.choice(["&&", "||"]))
    elif kind == 4:
        return ["!", _random_tree(rng, depth - 1, leaves)]
    else:
        pieces = [
            _random_tree(rng, depth - 1, leaves) for _ in range(2 * rng.integers(3) + 1)
        ]
        return ["piecewise", *pieces]
    return [
        operator,
        _random_tree(rng, depth - 1, leaves),
        _random_tree(rng, depth - 1, leaves),
    ]


def _as_knobs(node: Any) -> Any:
    """The tree with every draw read as a knob of its name."""
    if not isinstance(node, list):
        return node
    if node[0] == "draw":
        return ["knob", node[1]]
    return [node[0], *(_as_knobs(one) for one in node[1:])]


def test_piecewise_and_comparisons_follow_form_constant_value() -> None:
    """Random trees evaluated per patient by form_constant_value, to the bit."""
    rng = np.random.default_rng(11)
    patients = 64
    draws = {
        "u": rng.choice([0.0, -1.0, 2.0, np.nan, np.inf], patients),
        "v": rng.normal(size=patients),
    }
    knobs = {"a": 0.5, "b": 0.0, "c": -3.0}
    leaves: list[Any] = [["knob", k] for k in knobs] + [["draw", k] for k in draws]
    s = scope(TIMES, {"C": np.zeros((patients, 3))}, knobs=knobs, draws=draws)
    for _ in range(300):
        t = _random_tree(rng, 5, leaves)
        values = scalar_values(t, s)
        expected = [
            form_constant_value(
                _as_knobs(t), {**knobs, **{k: float(v[p]) for k, v in draws.items()}}
            )
            for p in range(patients)
        ]
        assert bits(values) == bits(expected), t


def test_functions_and_powers_follow_form_constant_value() -> None:
    """The functions of numpy and the power, per patient and vectorized."""
    rng = np.random.default_rng(5)
    draws = {"u": rng.uniform(0.1, 4.0, 32)}
    s = scope(TIMES, {"C": np.zeros((32, 3))}, knobs={"a": 1.5}, draws=draws)
    for t in (
        ["fn", "exp", ["draw", "u"]],
        ["fn", "log", ["*", ["draw", "u"], ["knob", "a"]]],
        ["fn", "sqrt", ["draw", "u"]],
        ["^", ["draw", "u"], ["knob", "a"]],
        ["fn", "maximum", ["draw", "u"], 2.0],
    ):
        values = scalar_values(t, s)
        expected = [
            form_constant_value(_as_knobs(t), {"a": 1.5, "u": float(u)})
            for u in draws["u"]
        ]
        np.testing.assert_array_max_ulp(values, np.array(expected), maxulp=4)


#: the edges of the power, the values of IEEE `pow` (C99 Annex F): base,
#: exponent, power
POWER_EDGES = (
    (-np.inf, 0.5, np.inf),
    (-0.0, 0.5, 0.0),
    (0.0, -1.0, np.inf),
    (-0.0, -1.0, -np.inf),
    (-2.0, 0.5, np.nan),
    (-8.0, 1.0 / 3.0, np.nan),
    (np.nan, 0.0, 1.0),
    (np.inf, 0.0, 1.0),
    (-3.0, -0.0, 1.0),
    (1.0, np.nan, 1.0),
    (1.0, np.inf, 1.0),
    (-1.0, np.inf, 1.0),
    (4.0, 0.5, 2.0),
)


def test_the_power_follows_ieee_pow_on_numbers_and_arrays() -> None:
    """The power of a number, of the patients and of the rows is IEEE `pow`.

    The power of an array to 0.5 is the square root of numpy, whose `-inf`
    and `-0.0` are not the ones of `pow`; a scalar tree gives the values of
    `pow` alike for a constant, a draw per patient and a curve in a reduction.
    """
    bases = np.array([base for base, _, _ in POWER_EDGES])
    exponents = np.array([exponent for _, exponent, _ in POWER_EDGES])
    expected = np.array([power for _, _, power in POWER_EDGES])
    n = bases.size
    for k, (base, exponent, power) in enumerate(POWER_EDGES):
        value = form_constant_value(["^", ["knob", "a"], exponent], {"a": base})
        assert bits(value) == bits(power), (base, exponent)
        s = scope(
            [0.0],
            {"C": np.full((n, 1), base)},
            knobs={"b": exponent},
            draws={"u": bases, "e": exponents},
        )
        # the bases of every patient to one exponent, the path of the root
        row = scalar_values(["^", ["draw", "u"], ["knob", "b"]], s)
        assert bits(row[k]) == bits(power), (base, exponent)
        reduced = scalar_values(["max", ["^", ["sel", "C"], ["knob", "b"]]], s)
        assert bits(reduced) == bits(np.full(n, power) + 0.0), (base, exponent)
    s = scope([0.0], {"C": np.zeros((n, 1))}, draws={"u": bases, "e": exponents})
    values = scalar_values(["^", ["draw", "u"], ["draw", "e"]], s)
    assert bits(values) == bits(expected)
