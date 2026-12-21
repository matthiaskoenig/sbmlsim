"""Tests of the formulas of SBML which are read with the native SBML reader."""

import re
from typing import Any

import numpy as np
import pytest
import sympy

from sbmlsim.engine import core_module
from sbmlsim.sciml.formula import (
    evaluate_formula,
    expression_to_formula,
    expression_to_mathml,
    formula_expression,
    formula_symbols,
)


@pytest.mark.parametrize(
    ("formula", "variables", "expected"),
    [
        ("alpha", {"alpha": 1.3}, 1.3),
        ("prey + (alpha - 1.3)", {"prey": 1.0, "alpha": 2.0}, 1.7),
        ("0.5", {}, 0.5),
        ("2 * x^2", {"x": 3.0}, 18.0),
        ("piecewise(1, x > 2, 0)", {"x": 3.0}, 1.0),
        ("piecewise(1, x > 2, 0)", {"x": 1.0}, 0.0),
        ("exp(x) + ln(y)", {"x": 0.0, "y": 1.0}, 1.0),
        ("log10(x)", {"x": 100.0}, 2.0),
        ("log(x)", {"x": 100.0}, 2.0),
        ("time / 2", {"time": 4.0}, 2.0),
        ("pi", {}, np.pi),
    ],
)
def test_a_formula_is_evaluated(
    formula: str, variables: dict[str, float], expected: float
) -> None:
    """A formula is evaluated on the values of its identifiers."""
    assert evaluate_formula(formula, variables) == pytest.approx(expected)


@pytest.mark.parametrize(
    "symbol", ["beta", "gamma", "lambda", "S", "I", "E", "N", "O", "Q", "zeta", "re"]
)
def test_an_identifier_which_is_a_name_of_sympy(symbol: str) -> None:
    """An identifier of a model is a symbol, whatever sympy calls by its name.

    `sympify` reads `beta` and `gamma` as functions and `S`, `I` and `E` as
    its registry, the imaginary unit and the number of Euler.
    """
    assert formula_symbols(f"2 * {symbol} + 1") == {symbol}
    assert evaluate_formula(f"2 * {symbol} + 1", {symbol: 3.0}) == pytest.approx(7.0)


def test_the_values_of_a_formula_are_arrays() -> None:
    """A formula of arrays is an array."""
    values = evaluate_formula("a * time", {"a": 2.0, "time": np.array([1.0, 2.0])})
    np.testing.assert_allclose(values, [2.0, 4.0])


def test_symbolic_decimals_survive_an_sbml_round_trip() -> None:
    assert formula_expression("1.0") == formula_expression("1")
    assert formula_expression("1.2") == sympy.Rational(6, 5)


def test_the_symbols_of_a_formula() -> None:
    """The identifiers are the symbols, the time of the model is `time`."""
    assert formula_symbols("prey + (alpha - 1.3) * time") == {"prey", "alpha", "time"}
    assert formula_symbols("0.5") == set()
    assert formula_symbols("pi * 2") == set()


def test_values_which_are_not_used() -> None:
    """The values of other identifiers are ignored."""
    assert evaluate_formula("a", {"a": 1.0, "b": 2.0}) == 1.0


@pytest.mark.parametrize(
    "formula", ["", "  ", "x +", "1 +* 2", "(x", "3x", "2 mM", "2 mole"]
)
def test_a_formula_which_is_not_math(formula: str) -> None:
    """A formula which cannot be read names itself."""
    with pytest.raises(ValueError, match=r"The formula '.*' is (empty|not valid math)"):
        formula_expression(formula)


@pytest.mark.parametrize("formula", [None, 1.0, ["x"]])
def test_a_formula_which_is_not_text(formula: Any) -> None:
    """A formula is text, a number is not read as one."""
    with pytest.raises(ValueError, match="is empty"):
        formula_expression(formula)


@pytest.mark.parametrize("formula", ["f(x)", "rateOf(x)", "delay(x, 1)"])
def test_a_function_without_a_value(formula: str) -> None:
    """A function which sympy cannot evaluate is an error and not a symbol."""
    with pytest.raises(ValueError, match="uses the functions"):
        formula_expression(formula)


def test_an_identifier_without_a_value() -> None:
    """An identifier without a value names itself and the values."""
    with pytest.raises(ValueError, match=r"'a \+ b' uses \['b'\].*\['a', 'c'\]"):
        evaluate_formula("a + b", {"a": 1.0, "c": 2.0})


@pytest.mark.parametrize(
    ("expression", "formula"),
    [
        (sympy.log(sympy.Symbol("x")), "ln(x)"),
        (sympy.tanh(sympy.Symbol("x")), "tanh(x)"),
        (sympy.Symbol("x") ** 2, "x^2"),
        (sympy.Float(1.5) * sympy.Symbol("net1__layer1__weight__0_1"), None),
        (sympy.Piecewise((sympy.Symbol("x"), sympy.Symbol("x") > 0), (0, True)), None),
        (sympy.Abs(sympy.Symbol("x")), "abs(x)"),
        (sympy.exp(-sympy.Symbol("x")), "exp(-x)"),
    ],
)
def test_an_expression_is_a_formula(
    expression: sympy.Basic, formula: str | None
) -> None:
    """An expression is written as a formula which has its value."""
    written = expression_to_formula(expression)
    if formula is not None:
        assert written == formula
    # no unit of a number, which the math of SBML level 2 does not have
    assert "dimensionless" not in written
    symbols = sorted(expression.free_symbols, key=str)
    for value in (-0.75, 0.5, 2.0):
        if expression.has(sympy.log) and value <= 0:
            continue
        variables = {str(symbol): value for symbol in symbols}
        expected = float(sympy.N(expression.subs(dict.fromkeys(symbols, value))))
        assert evaluate_formula(written, variables) == pytest.approx(expected)


def test_the_logarithm_of_a_formula_is_not_the_natural_logarithm() -> None:
    """`log` is the logarithm to the base 10 in a formula of SBML."""
    x = sympy.Symbol("x")
    assert expression_to_formula(sympy.log(x)) == "ln(x)"
    assert evaluate_formula("ln(x)", {"x": np.e}) == pytest.approx(1.0)
    assert evaluate_formula("log(x)", {"x": 10.0}) == pytest.approx(1.0)


def test_an_expression_is_math_of_sbml() -> None:
    """The printed MathML can be used in an SBML assignment rule."""
    a, b = sympy.symbols("a b")
    xml = expression_to_mathml(a * b + 1)
    assert "units" not in xml
    sbml = core_module("sbml")
    document = sbml.build(
        {
            "id": "model",
            "parameters": [
                {"id": sid, "constant": sid != "c", "value": 2.0}
                for sid in ("a", "b", "c")
            ],
            "rules": [
                {
                    "kind": "assignment",
                    "variable": "c",
                    "math": sbml.mathml_formula(xml),
                }
            ],
        }
    )
    assert sbml.inspect(document)["rules"][0]["math"] == "1 + a * b"


def test_an_expression_without_mathml() -> None:
    """The error function is not a function of the MathML of SBML."""
    with pytest.raises(ValueError, match=r"'erf\(x\)' has no MathML.*\['erf'\]"):
        expression_to_mathml(sympy.erf(sympy.Symbol("x")))


def test_the_logarithm_is_read_as_natural_logarithms() -> None:
    """`log(x)`, `log10(x)` and `log(b, x)` are no two-argument logarithms.

    The printer of MathML has no logarithm with a base, so the expression is
    a quotient of natural logarithms.
    """
    for formula in ("log(x)", "log10(x)", "log(2, x)"):
        expression = formula_expression(formula)
        assert not any(len(log.args) == 2 for log in expression.atoms(sympy.log))
        assert expression_to_formula(expression)
    assert evaluate_formula("log(1000)", {}) == 3.0
    assert evaluate_formula("log10(1000)", {}) == 3.0
    assert evaluate_formula("2 * log10(x)", {"x": 1000.0}) == 6.0
    assert evaluate_formula("log(2, 8)", {}) == pytest.approx(3.0)
    assert evaluate_formula("log(3, x)", {"x": 9.0}) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("formula", "x", "expected"),
    [
        ("piecewise(1, x > 2)", 3.0, 1.0),
        ("piecewise(1, x > 2)", 1.0, np.nan),
        ("piecewise(1, x > 2, 2, x > 1)", 1.5, 2.0),
        ("piecewise(1, x > 2, 2, x > 1)", 0.5, np.nan),
    ],
)
def test_a_piecewise_without_otherwise(formula: str, x: float, expected: float) -> None:
    """A piecewise without otherwise is written without it and is undefined outside."""
    written = expression_to_formula(formula_expression(formula))
    assert "otherwise" not in core_module("sbml").formula_mathml(written)
    value = evaluate_formula(written, {"x": x})
    np.testing.assert_allclose(value, expected, equal_nan=True)
    xml = expression_to_mathml(formula_expression(formula))
    assert "<piecewise>" in xml


def test_avogadro_is_a_constant() -> None:
    """The constant of Avogadro is neither an identifier nor a value to give."""
    assert formula_symbols("avogadro * x") == {"x"}
    value = evaluate_formula("avogadro * x", {"x": 2.0})
    assert value == pytest.approx(2 * 6.02214179e23)
    written = expression_to_formula(formula_expression("avogadro * x"))
    assert "avogadro" in written
    assert "symbols/avogadro" in core_module("sbml").formula_mathml(written)


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("rem(-7, 3)", -1.0),
        ("rem(7, 3)", 1.0),
        ("rem(7, -3)", 1.0),
        ("rem(-7, -3)", -1.0),
        ("rem(7.5, 2)", 1.5),
        ("quotient(-7, 3)", -2.0),
        ("quotient(7, 3)", 2.0),
        ("quotient(7, -3)", -2.0),
        ("quotient(-7, -3)", 2.0),
        ("quotient(7.5, 2)", 3.0),
    ],
)
def test_rem_and_quotient_truncate(formula: str, expected: float) -> None:
    """The remainder and the quotient of SBML round to zero, also written."""
    assert evaluate_formula(formula, {}) == expected
    written = expression_to_formula(formula_expression(formula))
    assert evaluate_formula(written, {}) == expected


def test_the_time_of_an_expression_is_the_time_of_the_model() -> None:
    """A symbol `time` is written as the time of the model and not as an identifier."""
    time = sympy.Symbol("time")
    mathml = expression_to_mathml(time * 2)
    assert 'definitionURL="http://www.sbml.org/sbml/symbols/time"' in mathml
    assert "<ci>" not in mathml
    assert expression_to_formula(time * 2) == "2 * time"
    assert formula_symbols(expression_to_formula(time * 2)) == {"time"}


def test_the_value_of_a_formula_is_a_float_or_an_array() -> None:
    """A number is a float and an array is an array of the shape of the values."""
    assert type(evaluate_formula("3.0", {})) is float
    assert type(evaluate_formula("3", {})) is float
    assert type(evaluate_formula("x > 2", {"x": 3.0})) is float
    assert type(evaluate_formula("x", {"x": np.float32(1.5)})) is float
    outside = evaluate_formula("piecewise(1, x > 2)", {"x": 1.0})
    assert type(outside) is float
    assert np.isnan(outside)
    time = np.array([0.0, 1.0, 2.0])
    constant = evaluate_formula("3", {"time": time})
    assert isinstance(constant, np.ndarray)
    np.testing.assert_array_equal(constant, [3.0, 3.0, 3.0])
    scaled = evaluate_formula("a * time", {"a": 2.0, "time": time})
    assert isinstance(scaled, np.ndarray)
    assert scaled.shape == (3,)
    array = evaluate_formula("piecewise(1, x > 1)", {"x": time})
    assert isinstance(array, np.ndarray)
    np.testing.assert_array_equal(np.isnan(array), [True, True, False])
    with pytest.raises(ValueError, match="cannot be broadcast"):
        evaluate_formula("a", {"a": time, "b": np.zeros(2)})


ROUND_TRIP_FORMULAS = [
    "x + y * 2",
    "x - y",
    "x / y",
    "-x + y",
    "x^y",
    "pow(x, 2)",
    "root(3, x)",
    "sqrt(x)",
    "exp(x)",
    "ln(x)",
    "log(x)",
    "log10(x)",
    "log(2, x)",
    "abs(-x)",
    "ceil(x)",
    "floor(x)",
    "min(x, y, 1.5)",
    "max(x, y)",
    "sin(x) + cos(y) + tanh(x)",
    "rem(x, y)",
    "quotient(x, y)",
    "piecewise(1, x > 2, 0)",
    "piecewise(1, x > 2)",
    "piecewise(1, x > 2, 2, x > 1)",
    "piecewise(x, x > y, y)",
    "x < y",
    "x <= y",
    "x > y",
    "x >= y",
    "x == y",
    "x != y",
    "x && y",
    "x || y",
    "!x",
    "xor(x, y)",
    "piecewise(1, x > 0 && y > 0 || x < -2, 0)",
    "pi * x",
    "exponentiale * x",
    "time * x",
    "avogadro * x",
    "beta * gamma + lambda",
]


@pytest.mark.parametrize("formula", ROUND_TRIP_FORMULAS)
def test_a_formula_round_trips(formula: str) -> None:
    """A formula written from its expression has the value of the formula."""
    rng = np.random.default_rng(42)
    names = sorted(formula_symbols(formula))
    variables = {name: np.round(rng.uniform(-4.0, 4.0, size=40), 1) for name in names}
    variables["x"] = variables.get("x", np.zeros(40))
    written = expression_to_formula(formula_expression(formula))
    # the formula written is a formula of SBML which the native parser reads again
    assert core_module("sbml").formula_mathml(written)
    assert formula_symbols(written) == set(names)
    # the values are also outside of the domains of the functions
    with np.errstate(all="ignore"):
        expected = evaluate_formula(formula, variables)
        actual = evaluate_formula(written, variables)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, equal_nan=True)
    # the formula has values, it is not only undefined
    assert np.isfinite(expected).any()
    # and the syntax tree is math of SBML too
    xml = expression_to_mathml(formula_expression(formula))
    assert core_module("sbml").mathml_formula(xml)


@pytest.mark.parametrize(
    ("formula", "variables"),
    [
        ("sqrt(x)", {"x": -1.0}),
        ("x^y", {"x": -8.0, "y": 0.5}),
        ("x^y", {"x": 10.0, "y": 400.0}),
        ("rem(x, y)", {"x": 7.0, "y": 0.0}),
        ("quotient(x, y)", {"x": 7.0, "y": 0.0}),
    ],
)
def test_a_formula_without_a_real_value(formula: str, variables: dict) -> None:
    """A complex value, an overflow or a division by zero names the formula."""
    with pytest.raises(ValueError, match=rf"The formula '{re.escape(formula)}' cannot"):
        evaluate_formula(formula, variables)


@pytest.mark.parametrize("formula", ["rem(x, 0)", "quotient(x, 0)"])
def test_the_remainder_by_zero_is_not_defined(formula: str) -> None:
    """A literal zero divisor is not simplified away."""
    assert np.isnan(evaluate_formula(formula, {"x": 7.0}))


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("q / 49", 1.0),
        ("rem(q, 49)", 0.0),
        ("quotient(q, 49)", 1.0),
        ("1.1e-5 * q", 1.1e-5 * 49.0),
        ("avogadro / 1e23", 6.02214179e23 / 1e23),
    ],
)
def test_the_operations_of_a_formula_are_kept(formula: str, expected: float) -> None:
    """A division is no product with the inverse, a number is its double (#420).

    `q * (1/49)` is less than 1 for `q = 49`, the remainder 49 and the
    quotient 0; the Avogadro constant has the value roadrunner evaluates.
    """
    assert evaluate_formula(formula, {"q": 49.0}) == expected
