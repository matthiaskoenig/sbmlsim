"""The formulas of the changes of a simulation."""

import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import sympy as sp

from sbmlsim.engine import core_module
from sbmlsim.resources import HCTZ_SBML
from sbmlsim.simulation import Change, Formula, Simulation
from sbmlsim.simulation.scan import Scan
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.formula import (
    compile_formula,
    formula_mathml,
    parse_math,
)


def test_formula_with_concentration_and_time() -> None:
    """`[S]` is a concentration and `time` the time of the change."""
    f = compile_formula("[A] + 2 * time + k1")
    assert f.symbols == ("[A]", "k1", "time")
    assert f.evaluate([1.0, 0.5, 3.0]) == pytest.approx(1.0 + 6.0 + 0.5)


def test_formula_math_of_petab() -> None:
    """The math is the math of PEtab, e.g. `log` is the natural logarithm."""
    assert compile_formula("log(exp(2))").evaluate([]) == pytest.approx(2.0)
    assert compile_formula("piecewise(1, time > 5, 0)").evaluate([6.0]) == 1.0
    assert compile_formula("piecewise(1, time > 5, 0)").evaluate([4.0]) == 0.0


def test_formula_is_compiled_once() -> None:
    """A formula is compiled once and cached."""
    assert compile_formula("A + 1") is compile_formula("A + 1")


def test_invalid_formula() -> None:
    """A formula which is not math is an error which names it."""
    with pytest.raises(ValueError, match=re.escape("'A +'")):
        compile_formula("A +")


def test_compiling_a_formula_does_not_import_petab() -> None:
    """Compiling a formula does not load model authoring or plotting packages."""
    code = (
        "import sys\n"
        "from sbmlsim.simulator.formula import compile_formula\n"
        "assert compile_formula('[S] * k + max(a, 2)').symbols == ('[S]', 'a', 'k')\n"
        "print(sorted(m for m in ('petab', 'torch', 'matplotlib.pyplot', 'scipy.stats')"
        " if m in sys.modules))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_bounded_integer_needs_no_symbolic_parser() -> None:
    """The time in an at() call retains the space after the comma."""
    code = """
import sys
from sbmlsim.simulator.formula import compile_formula, reduce_formula

reduce_formula("at(amount, 720)")
assert compile_formula(" 720").evaluate([]) == 720.0
assert compile_formula("999999999999999").evaluate([]) == 999999999999999.0
assert "sympy" not in sys.modules
assert compile_formula("9007199254740993").evaluate([]) == 9007199254740992.0
assert "sympy" in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_plain_install_formula_compilers() -> None:
    """Exercise all three formula readers with authoring packages unavailable."""
    code = """
import sys
for package in ("libsbml", "sbmlmath", "petab", "antlr4"):
    sys.modules[package] = None

from sbmlsim.sciml.formula import evaluate_formula
from sbmlsim.sbml_math import compile_math
from sbmlsim.simulator.formula import compile_formula, formula_mathml, formula_tree

assert compile_formula("[S] * k + max(a, 2)").symbols == ("[S]", "a", "k")
assert compile_formula("a + (b + c)").evaluate([1e16, -1e16, 1]) == 0
assert compile_formula("-2^2 + 2^3^2").evaluate([]) == 508
assert compile_formula("log(8, 2)").evaluate([]) == 3
assert formula_tree("2 * x", []) == ["*", 2.0, ["sel", "x"]]
assert compile_math(formula_mathml("piecewise(x, x > 0, 0)")).evaluate([-1]) == 0
assert evaluate_formula("log(2, 8) + time", {"time": 1}) == 4
for invalid in ("1/0", "sqrt(-1)", "nan + x", "x +", "x ** 2", "2 mole"):
    try:
        compile_formula(invalid)
    except ValueError:
        continue
    raise AssertionError(invalid)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "formula",
    [
        "-x^2",
        "2^3^2",
        "a && b || !c",
        "piecewise(1, x > 2, 0)",
        "log(x, 2) + ln(y) + log10(z) + log2(w)",
        "x == y",
        "true + false",
        "abs(sign(-x)) * exp(pi) / inf",
        "min(a, b) - max(a, b)",
        "1e-3 * x - 0.5",
    ],
)
def test_native_symbolic_and_compiled_math_agree(formula: str) -> None:
    """Check symbol resolution and PEtab logic against the executable tree."""
    expression = parse_math(formula)
    compiled = compile_formula(formula)
    assert sorted(str(s) for s in expression.free_symbols) == list(compiled.symbols)
    values = dict.fromkeys(expression.free_symbols, sp.Float(2.0))
    assert float(expression.xreplace(values).doit()) == pytest.approx(
        compiled.evaluate([2.0] * len(compiled.symbols))
    )


def test_symbolic_numbers_and_truth_values() -> None:
    assert parse_math("0.1", exact_decimals=True) == sp.Rational(1, 10)
    assert parse_math("1e-5", exact_decimals=True) == sp.Rational(1, 100000)
    assert parse_math("0.1") == sp.Float(0.1)
    x = sp.Symbol("x")
    assert parse_math("x - x").free_symbols == {x}
    expression = parse_math("piecewise((x > 0) + 1, x, 3)")
    for value, expected in [(-1, 1), (0, 3), (1, 2)]:
        assert float(expression.subs(x, value).doit()) == expected


#: values of `x`, `y` and `z`, many of which a reciprocal of 15 digits misses
_X = np.linspace(0.1, 1000.0, 997)
_Y = np.linspace(-3.0, 3.0, 997)
_Z = np.geomspace(1e-6, 1e6, 997)


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("x/90", lambda x, y, z: x / 90.0),
        ("x / 90 * y", lambda x, y, z: x / 90.0 * y),
        ("2*x/3", lambda x, y, z: 2.0 * x / 3.0),
        ("2*(x/3)", lambda x, y, z: 2.0 * (x / 3.0)),
        ("x / (y + 7) / z", lambda x, y, z: x / (y + 7.0) / z),
        ("x - y - z", lambda x, y, z: x - y - z),
        ("x - (y - z)", lambda x, y, z: x - (y - z)),
        ("x + (y + z)", lambda x, y, z: x + (y + z)),
        ("x * (y * z)", lambda x, y, z: x * (y * z)),
        ("1e-3 * x", lambda x, y, z: 1e-3 * x),
        ("1.5e+2 / x + 2.5E-7", lambda x, y, z: 150.0 / x + 2.5e-7),
        ("7 / 90 * x", lambda x, y, z: 7.0 / 90.0 * x),
        ("-3 / x", lambda x, y, z: -3.0 / x),
        ("x * -0.1", lambda x, y, z: x * -0.1),
        ("-x^2", lambda x, y, z: -(x**2.0)),
        ("(-y)^2", lambda x, y, z: (-y) ** 2.0),
        ("x^(1/3)", lambda x, y, z: x ** (1.0 / 3.0)),
        ("pow(x, 0.5) + sqrt(x)", lambda x, y, z: x**0.5 + np.sqrt(x)),
        ("2^3^y", lambda x, y, z: 2.0 ** (3.0**y)),
        ("exp(y / 3)", lambda x, y, z: np.exp(y / 3.0)),
        ("log(z / 7)", lambda x, y, z: np.log(z / 7.0)),
        ("ln(z) / 3", lambda x, y, z: np.log(z) / 3.0),
        ("log10(z) + log2(z)", lambda x, y, z: np.log10(z) + np.log2(z)),
        ("log(z, 10) + log(z, 2)", lambda x, y, z: np.log10(z) + np.log2(z)),
        ("log(z, 3)", lambda x, y, z: np.log(z) / np.log(3.0)),
        ("abs(y) / 9 + sign(y)", lambda x, y, z: np.abs(y) / 9.0 + np.sign(y)),
        ("sin(y) / cos(y) - tan(y)", lambda x, y, z: np.sin(y) / np.cos(y) - np.tan(y)),
        ("sec(y)", lambda x, y, z: 1.0 / np.cos(y)),
        ("arccot(x)", lambda x, y, z: np.arctan(1.0 / x)),
        (
            "max(min(x / 3, exp(y) / 7), log(z) / 11)",
            lambda x, y, z: np.maximum(
                np.minimum(x / 3.0, np.exp(y) / 7.0), np.log(z) / 11.0
            ),
        ),
        (
            "piecewise(x / 3, x > 10 && y <= 2, y / 7, !(x == y), 1e-3)",
            lambda x, y, z: np.where(
                (x > 10.0) & (y <= 2.0), x / 3.0, np.where(x != y, y / 7.0, 1e-3)
            ),
        ),
        (
            "piecewise(z / 3, y, 0.1 + 0.2)",
            lambda x, y, z: np.where(y != 0.0, z / 3.0, 0.1 + 0.2),
        ),
        ("x - x", lambda x, y, z: x - x),
        ("(x + y) * z / 3", lambda x, y, z: (x + y) * z / 3.0),
        ("-(x - y) / 3", lambda x, y, z: -(x - y) / 3.0),
        ("(2 > 1) * x / 3", lambda x, y, z: 1.0 * x / 3.0),
    ],
)
def test_formula_operations_as_written(
    formula: str, expected: Callable[..., np.ndarray]
) -> None:
    """A number is the double of its text and the operations are the ones written.

    sympy folds `x/90` into `0.0111111111111111*x`, a reciprocal of 15 digits,
    and `2*x/3` into `0.666666666666667*x`; the compiled formula divides once,
    in the order written, as numpy does.
    """
    compiled = compile_formula(formula)
    values = {"x": _X, "y": _Y, "z": _Z}
    with np.errstate(all="ignore"):
        result = compiled.apply([values[s] for s in compiled.symbols])
        reference = expected(_X, _Y, _Z)
    np.testing.assert_array_equal(np.broadcast_to(result, _X.shape), reference)


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("min(45 / 90, 1)", 0.5),
        ("45 / 90", 0.5),
        ("0.1 + 0.2", 0.1 + 0.2),
        ("(0.1 + 0.2) + 0.3", (0.1 + 0.2) + 0.3),
        ("0.1 + (0.2 + 0.3)", 0.1 + (0.2 + 0.3)),
        ("7 / 90", 7.0 / 90.0),
        ("10 / 3", 10.0 / 3.0),
        ("0.30000000000000004", 0.30000000000000004),
        ("12345678901234567891", 12345678901234567891.0),
        ("1e-3", 0.001),
        ("2^-1", 0.5),
        ("-2^2", -4.0),
        ("log(1000, 10)", 3.0),
        ("log10(1000)", 3.0),
        ("log(8, 2)", 3.0),
        ("max(-1 / 3, -0.5)", -1.0 / 3.0),
        ("piecewise(1 / 3, 2 > 1, 0)", 1.0 / 3.0),
        ("true + 1 / 3", 1.0 + 1.0 / 3.0),
        ("1 / inf", 0.0),
        ("log(0)", -np.inf),
        ("arccoth(1)", np.inf),
    ],
)
def test_formula_numbers_are_doubles(formula: str, expected: float) -> None:
    """A formula of numbers is evaluated in doubles, not folded at 15 digits.

    A function at its pole is infinite without the warning of numpy.
    """
    assert compile_formula(formula).evaluate([]) == expected


def test_formula_reads_every_symbol_it_names() -> None:
    """The formula is not simplified: `x - x` reads `x` and is `NaN` at infinity."""
    compiled = compile_formula("x - x + 0 * y")
    assert compiled.symbols == ("x", "y")
    assert np.isnan(compiled.evaluate([np.inf, 1.0]))


def test_formula_negation_of_a_comparison_with_nan() -> None:
    """`!(x > 1)` is true for `NaN`, which `x <= 1` is not."""
    compiled = compile_formula("piecewise(1, !(x > 1), 0)")
    assert compiled.evaluate([np.nan]) == 1.0
    assert compiled.evaluate([2.0]) == 0.0


@pytest.mark.parametrize("formula", ["1/0", "sqrt(-1)", "nan + x"])
def test_formula_which_petab_refuses(formula: str) -> None:
    """A formula the parser of PEtab refuses is refused as before."""
    with pytest.raises(ValueError, match="is not valid math"):
        compile_formula(formula)


def test_a_comparison_in_a_numeric_place_is_one_or_zero() -> None:
    """PEtab reads a comparison in a numeric place as `1.0` or `0.0`.

    It raised a `TypeError` for `1 + (x > 0)` before, which `compile_formula`
    reported as math which is not valid.
    """
    compiled = compile_formula("(x > 1) + 1")
    assert compiled.evaluate([2.0]) == 2.0
    assert compiled.evaluate([0.0]) == 1.0


def test_a_number_in_a_boolean_place_is_true_where_it_is_not_zero() -> None:
    """PEtab reads a number in a boolean place as `x != 0`.

    A number in a boolean place was always true before, so `!(x + 1)` was
    always false.
    """
    compiled = compile_formula("!(x + 1)")
    assert compiled.evaluate([-1.0]) == 1.0
    assert compiled.evaluate([0.0]) == 0.0


def test_observable_divides_as_written() -> None:
    """An observable `[Cve_hctz] / 90` is the selection divided by 90, bitwise."""
    times = np.linspace(0, 24 * 60, 145).tolist()
    simulation = Simulation(
        end=24 * 60, preinit_changes={"PODOSE_hctz": 10.0}, times=times
    )
    result = Simulator().run(
        HCTZ_SBML,
        Scan(simulation, []),
        [Formula("c90", "[Cve_hctz] / 90", unit="mM")],
        keep=["[Cve_hctz]", "c90"],
    )
    np.testing.assert_array_equal(
        result.ds["c90"].values, result.ds["[Cve_hctz]"].values / 90.0
    )


def test_change_and_preinit_formulas_divide_as_written() -> None:
    """The value of a formula of a change and of the pre-initialization."""
    simulation = Simulation(
        end=60,
        preinit_changes={"PODOSE_hctz": "10 / 3"},
        changes=[Change(30.0, {"PODOSE_hctz": "PODOSE_hctz + 7 / 90"})],
        times=[0.0, 30.0, 60.0],
    )
    result = Simulator().run(HCTZ_SBML, Scan(simulation, []), keep=["PODOSE_hctz"])
    dose = result.ds["PODOSE_hctz"].values
    assert dose[0] == 10.0 / 3.0
    # the state before and after the change at its time
    assert dose[2] == dose[1] + 7.0 / 90.0


def test_formula_of_many_terms() -> None:
    """A sum of many terms is added in the order written, without nesting."""
    n = 250
    compiled = compile_formula(" + ".join(f"x{i} / {i + 1}" for i in range(n)))
    terms = np.linspace(0.1, 9.0, n)
    values = {f"x{i}": term for i, term in enumerate(terms)}
    expected = terms[0] / 1.0
    for i in range(1, n):
        expected = expected + terms[i] / (i + 1)
    assert compiled.evaluate([values[s] for s in compiled.symbols]) == expected


@pytest.mark.parametrize(
    ("formula", "values", "expected"),
    [
        ("1 / x", [0.0], np.inf),
        ("1 / x", [-0.0], -np.inf),
        ("x / y", [1, 0], np.inf),
        ("x / y", [np.int64(1), np.float32(0.0)], np.inf),
        ("x ^ 0.5", [-4.0], np.nan),
        ("(x - 9) ^ (1 / 3)", [1.0], np.nan),
        ("x / (2 - 2)", [1.0], np.inf),
        # the product underflows to 0 in doubles, sympy keeps it
        ("1 / (1e-200 * 1e-200)", [], np.inf),
        ("log(x)", [0.0], -np.inf),
        ("exp(x)", [1000.0], np.inf),
    ],
)
def test_formula_computes_in_doubles_of_numpy(
    formula: str, values: list[Any], expected: float
) -> None:
    """A number, a python float included, is a double of numpy, as in the math of SBML.

    A division by zero is infinite and the root of a negative number `NaN`,
    never a `ZeroDivisionError` or a complex number, and without a warning.
    """
    np.testing.assert_array_equal(compile_formula(formula).evaluate(values), expected)


def test_formula_on_arrays_gives_doubles_without_warnings() -> None:
    """The arrays of `apply` compute without the warnings of numpy."""
    compiled = compile_formula("1 / x + log(y)")
    value = compiled.apply([np.array([0.0, 2.0]), np.array([1.0, 0.0])])
    np.testing.assert_array_equal(value, [np.inf, -np.inf])


@pytest.mark.parametrize("token", ["; import os", "**", "//", "+ 1 +"])
def test_formula_operator_is_one_of_a_table(token: str) -> None:
    """An operator token is mapped through a fixed table, no text reaches the code."""
    from sbmlsim.simulator.formula import _Node, _NumpyCode

    tree = _Node(
        "AddExpr",
        children=(_Node("Number", "1"), _Node("Token", token), _Node("Number", "2")),
    )
    with pytest.raises(ValueError, match="Unexpected operator"):
        _NumpyCode().compile(tree)


def test_a_function_of_a_reciprocal_reads_its_whole_argument() -> None:
    """`arcsec(x + 1)` is `arccos(1 / (x + 1))`, not `arccos(1 / x + 1)`."""
    x = 1.7
    assert compile_formula("arcsec(x + 1)").evaluate([x]) == np.arccos(1.0 / (x + 1))
    assert compile_formula("arccoth(x * 2)").evaluate([x]) == np.arctanh(1.0 / (x * 2))
    assert compile_formula("arccsc(x / 0.5)").evaluate([x]) == np.arcsin(
        1.0 / (x / 0.5)
    )


#: the values of the identifiers of the formulas of the MathML
MATHML_VALUES = {"x": 1.7, "y": 0.4, "z": -2.5}

#: formulas which cover every construct of the math of PEtab, and whether
#: the engine core computes them bitwise as numpy does: the operations IEEE 754
#: rounds correctly (arithmetic, `sqrt`, comparisons, `abs`, `piecewise`) are
#: the same on every platform, while the elementary functions (`exp`, `log`,
#: the trigonometric and hyperbolic functions and `pow` of a fraction) are the
#: ones of the libm of numpy and of the engine, which may differ in the last
#: bits by platform (`arcsin` on windows and on python 3.15), a logarithm of a
#: base is `log(x) / log(b)` in the engine and `log10` or `log2` in numpy, and
#: a function of a reciprocal of a sum rounds twice
MATHML_FORMULAS = [
    ("x / 90", True),
    ("0.1 + 0.2 + x", True),
    ("x - y - 3", True),
    ("x - (y - 3)", True),
    ("-x^2", False),
    ("+x * -y", True),
    ("2^3^2 + x", True),
    ("pow(x, y)", False),
    ("x * y / 7", True),
    ("1e-3 * x - 2.5e-7", True),
    ("1e300 * x * 1e10", True),
    ("inf - x", True),
    ("min(x, y) + max(x, z)", True),
    ("min(x / 110, 1)", True),
    ("sign(z) + sign(x) + sign(y - y)", True),
    ("abs(z) + sqrt(x)", True),
    ("exp(x) + ln(x) + log(y)", False),
    ("log(x, 10)", False),
    ("log(x, 2) + log2(y)", False),
    ("log(x, 3)", False),
    ("log10(x)", False),
    ("sin(x) + cos(x) + tan(x)", False),
    ("sinh(x) + cosh(x) + tanh(y)", False),
    ("arcsin(y) + arccos(y) + arctan(z)", False),
    ("arcsinh(x) + arccosh(x) + arctanh(y)", False),
    ("sec(x) + csc(x) + cot(x)", False),
    ("sech(x) + csch(x) + coth(x)", False),
    ("arcsec(x + 1) + arccsc(x + 1) + arccot(x)", False),
    ("arcsech(y) + arccsch(x) + arccoth(x + 1)", False),
    ("piecewise(1, x > 2, 2, y < 1, 3)", True),
    ("piecewise(x, x >= 2 && y <= 3 || !(x == y), y)", True),
    ("piecewise(x, x != y, y) + piecewise(z, x, y)", True),
    ("true + false + x", True),
    ("piecewise(1, true, 0) * x", True),
]


def _evaluated_by_the_engine(mathml: str, values: dict[str, float]) -> float:
    """Evaluate MathML as the initial assignment of a parameter in the engine core."""
    from sbmlsim.model import load_model

    parameters = [{"id": sid, "value": value} for sid, value in values.items()]
    parameters.append({"id": "out", "value": 0.0})
    xml = core_module("sbml").build(
        {
            "id": "formula",
            "parameters": parameters,
            "assignments": [{"symbol": "out", "math": mathml}],
        }
    )
    return load_model(xml).loaded_value("out")


@pytest.mark.parametrize(("formula", "bitwise"), MATHML_FORMULAS)
def test_the_mathml_of_a_formula_computes_the_compiled_formula(
    formula: str, bitwise: bool
) -> None:
    """The MathML is the formula of `compile_formula`, evaluated by the engine core."""
    compiled = compile_formula(formula)
    expected = compiled.evaluate([MATHML_VALUES[s] for s in compiled.symbols])
    actual = _evaluated_by_the_engine(formula_mathml(formula), MATHML_VALUES)
    if bitwise:
        assert actual == expected
    else:
        assert actual == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_the_mathml_of_a_formula_names_the_identifiers_of_the_model() -> None:
    mathml = formula_mathml("min(crcl / 110, 1)", {"crcl": "panel_knob__crcl"})
    assert "<ci> panel_knob__crcl </ci>" in mathml
    assert "crcl <" not in mathml.replace("panel_knob__crcl", "")
    assert _evaluated_by_the_engine(mathml, {"panel_knob__crcl": 55.0}) == 0.5


def test_the_mathml_of_a_formula_writes_numbers_as_their_doubles() -> None:
    """A number is written with the shortest digits of its double."""
    mathml = formula_mathml("0.1 * x + 1e-300 + 12345678901234567890")
    assert '<cn type="real"> 0.1 </cn>' in mathml
    assert '<cn type="real"> 12345678901234567000.0 </cn>' in mathml
    assert (
        _evaluated_by_the_engine(formula_mathml("1e-300 * x"), {"x": 2.0})
        == 1e-300 * 2.0
    )


def test_the_time_of_a_formula_is_the_time_of_sbml() -> None:
    mathml = formula_mathml("time + 1")
    assert "http://www.sbml.org/sbml/symbols/time" in mathml
    assert core_module("sbml").mathml_formula(mathml) == "time + 1"


@pytest.mark.parametrize("formula", ["[S] + 1", "hctz.cmax * 2", "x +", "1 / 0"])
def test_the_mathml_of_a_formula_refuses_what_sbml_does_not_read(formula: str) -> None:
    with pytest.raises(ValueError, match=re.escape(f"'{formula}'")):
        formula_mathml(formula)


@pytest.mark.parametrize(
    "formula",
    [
        "(1 - 0.5)*[X_res] + 0.5*X_fresh",
        "(1 - f)*[X] + f*P",
        "x",
        "-x + 3",
        "x - 2*y",
        "3 - x",
        "x + 3 - y",
        "0.1 + 0.2*x - f/3*y",
        "-(2*x) + f*time*y",
    ],
)
def test_a_linear_form_computes_its_formula_to_the_bit(formula: str) -> None:
    """A form summed from its constant computes the formula with the same operations."""
    _assert_forms_compute_the_formula(formula, {"f": [0.3]})


def _assert_forms_compute_the_formula(
    formula: str, knob_values: dict[str, list[float]]
) -> None:
    """Check that the form of every state of the knobs computes the formula to the bit.

    At every state, exactly one form applies (its `when` is not 0), and it
    computes the value of the compiled formula, summed from its constant in
    the order of its terms.
    """
    import itertools

    from sbmlsim.simulator.formula import form_constant_value, linear_forms

    rng = np.random.default_rng(7)
    forms = linear_forms(formula, list(knob_values), 42.0)
    compiled = compile_formula(formula)
    for knobs_tuple in itertools.product(*knob_values.values()):
        knobs = dict(zip(knob_values, knobs_tuple, strict=True))
        applying = [
            form
            for form in forms
            if form.when is None or form_constant_value(form.when, knobs) != 0.0
        ]
        assert len(applying) == 1, (knobs, forms)
        (form,) = applying
        for _ in range(200):
            values = {
                symbol: float(rng.normal() * 10.0 ** rng.integers(-3, 4))
                for symbol in compiled.symbols
            }
            values.update(knobs)
            values["time"] = 42.0
            total = form_constant_value(form.constant, knobs)
            for selection, factor in form.terms:
                total = total + form_constant_value(factor, knobs) * values[selection]
            expected = compiled.evaluate([values[s] for s in compiled.symbols])
            assert np.float64(total).tobytes() == np.float64(expected).tobytes() or (
                total == expected == 0.0
            ), (formula, knobs)


@pytest.mark.parametrize(
    "formula",
    [
        "piecewise(loading, loading > 0, x)",
        "piecewise(loading, loading > 0 && f < 1, x + f*y)",
        "piecewise(2*x, f < 0.5, piecewise(x, f <= 0.7, 3 - y))",
        "piecewise(x, !(f == 0.3) || loading != 0, -y)",
        "x + piecewise(loading, loading > 0, 0)",
        "piecewise(1, f > 0.5, 0)*x + (1 - f)*time*y",
        "piecewise(1, true, 2)*x + 3",
        "f/(loading + 1)*x - y",
        # a condition which is NaN at loading 0 is true, as numpy reads it
        "piecewise(x, loading/loading, y)",
        "piecewise(x, !(loading/loading), y)",
        "x + piecewise(1, loading/loading, 2)",
    ],
)
def test_a_constant_of_knobs_and_a_piecewise_of_knobs_are_forms(formula: str) -> None:
    """Any operation of the knobs is a constant, a piecewise of the knobs a form per value.

    The comparisons, the logic and `piecewise` of the knobs compute to the
    bit, so the form which applies at a state of the knobs computes the
    formula, e.g. the loading dose `piecewise(loading, loading > 0, x)`.
    """
    _assert_forms_compute_the_formula(
        formula, {"f": [0.3, 0.6, 0.9], "loading": [0.0, 25.0]}
    )


def test_a_piecewise_of_the_knobs_is_one_form_per_value() -> None:
    from sbmlsim.simulator.formula import LinearForm, linear_forms

    assert linear_forms("piecewise(loading, loading > 0, x)", ["loading"], 0.0) == (
        LinearForm(
            constant=["knob", "loading"], terms=(), when=[">", ["knob", "loading"], 0.0]
        ),
        LinearForm(
            constant=0.0,
            terms=(("x", 1.0),),
            when=["!", [">", ["knob", "loading"], 0.0]],
        ),
    )
    # a condition of numbers alone is decided: the one form of every state
    assert linear_forms("piecewise(x, 1 > 2, 2*x)", [], 0.0) == (
        LinearForm(constant=0.0, terms=(("x", 2.0),)),
    )
    # a value which is not finite is refused only where the knobs may choose
    # it, and a condition which is not finite is true
    assert linear_forms("x + piecewise(exp(1000), 1 < 0, f)", ["f"], 0.0) == (
        LinearForm(constant=["knob", "f"], terms=(("x", 1.0),)),
    )
    assert linear_forms("piecewise(x, exp(1000), 0)", [], 0.0) == (
        LinearForm(constant=0.0, terms=(("x", 1.0),)),
    )
    assert linear_forms("x + piecewise(f, exp(1000) && f > 1, 2)", ["f"], 0.0)[
        0
    ].constant == [
        "piecewise",
        ["knob", "f"],
        ["&&", 1.0, [">", ["knob", "f"], 1.0]],
        2.0,
    ]
    # a sum of many terms is read in the depth of one
    many = " + ".join(f"{k}*x{k}" for k in range(150))
    assert len(linear_forms(many, [], 0.0)[0].terms) == 150
    # a part of numbers alone is computed as numpy computes it
    (form,) = linear_forms("exp(2)*x + f*sin(1)", ["f"], 0.0)
    assert form.terms == (("x", float(np.exp(2.0))),)
    assert form.constant == ["*", ["knob", "f"], float(np.sin(1.0))]


@pytest.mark.parametrize(
    ("formula", "why"),
    [
        ("2*x + y + 1", "after its second term"),
        ("x*y", "no constant times one selection"),
        ("x/2", "divides"),
        ("exp(x)", "no sum or product"),
        ("x^2", "no sum or product"),
        ("x*2*3", "no constant times one selection"),
        ("2*(x + y)", "no constant times one selection"),
        ("x + (y + z)", "sum"),
        ("-(x + y)", "negates the sum"),
        ("x > 1", "no sum or product"),
        ("piecewise(x, x > 0, 1)", "condition 'x>0' of its piecewise reads"),
        ("2*piecewise(1, f > 0, x)", "is part of an operation"),
        ("piecewise(1, f > 0)", "not valid math|no piecewise of a value otherwise"),
        ("x + piecewise(exp(1000), f > 0, 1)", "not finite"),
        ("piecewise(exp(1000), f > 0, x)", "not finite"),
    ],
)
def test_a_formula_of_another_shape_is_no_linear_form(formula: str, why: str) -> None:
    from sbmlsim.simulator.formula import linear_forms

    with pytest.raises(ValueError, match=why):
        linear_forms(formula, ["f"], 0.0)
