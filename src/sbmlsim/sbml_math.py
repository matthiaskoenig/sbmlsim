"""The math of SBML as sympy expressions and numpy functions.

The MathML of SBML is read into sympy expressions, with the
meaning SBML gives it (`math_expression`): `rem` and `quotient` truncate, a
number in e-notation is the double of its text, and a logarithm with a base is
a quotient of natural logarithms (`log_quotient`). `sbmlsim.sciml.formula`
reads the formulas of the networks with it.

`compile_math` compiles the math of the events of a model, which the executor
evaluates when a change of a simulation makes the trigger of an event true
(`sbmlsim.model.symbols.EventSymbols`): every
function of the MathML of SBML (#299), the function definitions of the model
are expanded when its symbols are read. `rateOf` and `delay` have no value
at a single time, a math with them is no math `compile_math` compiles. The
values are IEEE doubles: a division by zero is
infinite, the root of a negative number is not a number, and every number of
the math is the double of its text.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from itertools import pairwise
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import sympy
from sympy.printing.numpy import NumPyPrinter

from sbmlsim.engine import core_module
from sbmlsim.simulator.formula import CompiledFormula

#: the namespace of MathML
MATHML_NAMESPACE = "http://www.w3.org/1998/Math/MathML"

#: the value of the Avogadro constant of SBML Level 3 Version 1
AVOGADRO = 6.02214179e23

#: the name of the time of the model in a compiled math
TIME = "time"
AVOGADRO_SYMBOL = sympy.Dummy("avogadro")


def _truncate(quotient: sympy.Expr) -> sympy.Expr:
    """Round a quotient towards zero, as `quotient` and `rem` of SBML do.

    Args:
        quotient: the expression to round.

    Returns:
        The expression, a piecewise of `floor` and `ceiling`, which the MathML
        of SBML has.
    """
    return sympy.Piecewise(
        (sympy.floor(quotient), quotient >= 0), (sympy.ceiling(quotient), True)
    )


_CONSTANTS = {
    "true": sympy.true,
    "false": sympy.false,
    "pi": sympy.pi,
    "exponentiale": sympy.E,
    "notanumber": sympy.nan,
    "infinity": sympy.oo,
}
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": sympy.Abs,
    "floor": sympy.floor,
    "ceiling": sympy.ceiling,
    "exp": sympy.exp,
    "factorial": sympy.factorial,
    "ln": sympy.log,
    "min": sympy.Min,
    "max": sympy.Max,
    "power": sympy.Pow,
    "and": sympy.And,
    "or": sympy.Or,
    "not": sympy.Not,
    "xor": sympy.Xor,
    "implies": sympy.Implies,
}
for _name in ("sin", "cos", "tan", "cot", "sec", "csc"):
    for _suffix in ("", "h"):
        _key = _name + _suffix
        _FUNCTIONS[_key] = getattr(sympy, _key)
        _FUNCTIONS["arc" + _key] = getattr(sympy, "a" + _key)

_RELATIONS = {
    "eq": sympy.Eq,
    "neq": sympy.Ne,
    "lt": sympy.Lt,
    "gt": sympy.Gt,
    "leq": sympy.Le,
    "geq": sympy.Ge,
}


def _tag(node: ET.Element) -> str:
    return node.tag.removeprefix(f"{{{MATHML_NAMESPACE}}}")


def math_expression(
    mathml: str, *, exact_decimals: bool = False, numeric_logic: bool = False
) -> sympy.Basic:
    """Read Content MathML without evaluating identifiers as Python names.

    Symbolic editing keeps decimals exact. Numerical evaluation uses the
    double of each literal, including literals in scientific notation.
    With numeric_logic, PEtab conditions test for nonzero and comparisons
    produce a numeric one or zero when used in arithmetic.
    """
    with sympy.evaluate(False):
        expr = _expression(ET.fromstring(mathml), exact_decimals, numeric_logic)
        return _numeric(expr) if numeric_logic else expr


def _numeric(expr: Any) -> Any:
    """Coerce a truth value to a number in PEtab arithmetic."""
    if isinstance(expr, sympy.logic.boolalg.Boolean) and not isinstance(
        expr, sympy.Expr
    ):
        return sympy.Piecewise((sympy.S.One, expr), (sympy.S.Zero, True))
    return expr


def _condition(expr: Any) -> Any:
    """Coerce a PEtab number to a condition."""
    return sympy.Ne(expr, 0) if isinstance(expr, sympy.Expr) else expr


def _expression(node: ET.Element, exact_decimals: bool, numeric_logic: bool) -> Any:
    tag = _tag(node)
    text = (node.text or "").strip()
    if tag in _CONSTANTS:
        return _CONSTANTS[tag]
    if tag in ("math", "degree", "logbase", "semantics"):
        return _expression(node[0], exact_decimals, numeric_logic)
    if tag == "ci" and text:
        return sympy.Symbol(text)
    if tag == "csymbol":
        name = node.get("definitionURL", "").rsplit("/", 1)[-1]
        if name == TIME:
            return sympy.Symbol(TIME)
        if name == "avogadro":
            return AVOGADRO_SYMBOL
    if tag == "cn":
        kind = node.get("type")
        if kind == "integer":
            return sympy.Integer(int(text))
        if kind == "rational":
            return sympy.Rational(int(text), int(node[0].tail or ""))
        if kind == "e-notation":
            text += "e" + (node[0].tail or "").strip()
        elif exact_decimals:
            return sympy.Rational(text)
        return sympy.Float(float(text))
    if tag == "piecewise":
        pieces = []
        for part in node:
            value = _expression(part[0], exact_decimals, numeric_logic)
            condition = (
                _expression(part[1], exact_decimals, numeric_logic)
                if _tag(part) == "piece"
                else True
            )
            if numeric_logic:
                value = _numeric(value)
                condition = _condition(condition)
            pieces.append((value, condition))
        return sympy.Piecewise(*pieces)
    if tag != "apply":
        raise ValueError(f"Unsupported MathML element '{tag}'")
    operator, *operands = node
    tag = _tag(operator)
    args = [_expression(arg, exact_decimals, numeric_logic) for arg in operands]
    if numeric_logic:
        cast = _condition if tag in ("and", "or", "not", "xor", "implies") else _numeric
        args = [cast(value) for value in args]
    if tag in ("ci", "csymbol"):
        function: Any = sympy.Function((operator.text or "").strip())
        return function(*args)
    if tag in _RELATIONS:
        return sympy.And(*[_RELATIONS[tag](a, b) for a, b in pairwise(args)])
    if tag in ("plus", "times"):
        return (sympy.Add if tag == "plus" else sympy.Mul)(*args)
    if tag == "minus":
        return -args[0] if len(args) == 1 else args[0] - args[1]
    if tag == "divide":
        return args[0] / args[1]
    if tag == "root":
        degree = args[0] if len(args) == 2 else sympy.Integer(2)
        return args[-1] ** (1 / degree)
    if tag == "log":
        return sympy.log(args[-1], args[0] if len(args) == 2 else sympy.Integer(10))
    if tag in ("rem", "quotient"):
        x, y = args
        if y.is_zero:
            return sympy.nan
        truncated = _truncate(x / y)
        return truncated if tag == "quotient" else x - y * truncated
    return _FUNCTIONS[tag](*args)


def log_quotient(expression: sympy.Basic) -> sympy.Basic:
    """Write the logarithms with a base as quotients of natural logarithms.

    The parser reads `log(x)`, `log10(x)` and `log(b, x)` as `log(x, b)`,
    which neither the printer of MathML nor `lambdify` at full precision
    handle.

    Args:
        expression: the expression.

    Returns:
        The expression, in which `log(x, b)` is `log(x) / log(b)`.
    """
    return expression.replace(
        lambda node: isinstance(node, sympy.log) and len(node.args) == 2,
        lambda node: sympy.log(node.args[0]) / sympy.log(node.args[1]),
    )


def log10_of_quotient(expression: sympy.Basic) -> sympy.Basic:
    """Write a quotient with the logarithm of 10 as `log10`.

    `log(1000) / log(10)` is 2.9999999999999996, `log10(1000)` is 3.

    Args:
        expression: the expression, in which a base is a quotient of
            logarithms, see `log_quotient`.

    Returns:
        The expression, in which `log(x) / log(10)` is `log10(x)`, which a
        function of `lambdify` evaluates with `numpy.log10`.
    """
    base = 1 / sympy.log(10)
    log10: Any = sympy.Function("log10")

    def replace(product: sympy.Mul) -> sympy.Basic:
        logarithm = next(arg for arg in product.args if isinstance(arg, sympy.log))
        rest = [arg for arg in product.args if arg not in (logarithm, base)]
        return sympy.Mul(*rest, log10(logarithm.args[0]))

    return expression.replace(
        lambda node: (
            isinstance(node, sympy.Mul)
            and base in node.args
            and any(isinstance(arg, sympy.log) for arg in node.args)
        ),
        replace,
    )


class _DoublePrinter(NumPyPrinter):
    """The printer of `lambdify` which writes a number as its double.

    The printer of sympy writes a float with 15 digits, `0.30000000000000004`
    as `0.3`, a different double, and the factorial of a number with the
    factorial of python, which takes integers only.
    """

    def _print_Float(self, expr: sympy.Float) -> str:
        return repr(float(expr))

    def _print_factorial(self, expr: sympy.factorial) -> str:
        # the factorial of SBML of a real number, see `_factorial`
        return f"factorial({self._print(expr.args[0])})"


def _factorial(x: Any) -> Any:
    """Get the factorial of SBML, the gamma function of `x + 1`."""
    stats = core_module("stats")

    return stats.gamma(np.asarray(x, dtype=float) + 1)


def math_formula(mathml: str) -> str:
    """Write the MathML of SBML as an L3 formula, e.g. for a message.

    Args:
        mathml: the MathML.

    Returns:
        The formula, the MathML itself if the native formatter cannot read it.
    """
    try:
        formatter = core_module("sbml").mathml_formula
        formula = formatter(mathml)
        # Some native formatters render infinity and NaN as empty calls.
        # Supply their L3 spellings for display only, preserving the input.
        if "()" in formula and ("infinity" in mathml or "notanumber" in mathml):
            root = ET.fromstring(mathml)
            for element in root.iter():
                tag = _tag(element)
                if tag in ("infinity", "notanumber"):
                    element.tag = f"{{{MATHML_NAMESPACE}}}ci"
                    element.text = tag
            formula = formatter(ET.tostring(root, encoding="unicode"))
        return formula
    except ValueError, ET.ParseError:
        return mathml


@functools.cache
def math_function(mathml: str) -> tuple[tuple[str, ...], Callable[..., Any]]:
    """Get the numpy function of the MathML of SBML and the names of its arguments.

    The function computes the operations of the math as they are written,
    `q / 3` and not `(1/3) * q`, and every number is the double of its text.
    It computes on the values it is given: on numbers python raises for a
    complex value, an overflow or a division by zero, on arrays numpy gives
    `nan` and `inf`; `compile_math` gives IEEE doubles.

    Args:
        mathml: the MathML; the csymbol of the time is `time`, the Avogadro
            constant `AVOGADRO`. The units of its numbers are ignored.

    Returns:
        The names of the identifiers, sorted, and the function of their
        values, in this order.

    Raises:
        ValueError: if the math is not read or uses a function which has no
            value at a time: `rateOf`, `delay` or a function the MathML of
            SBML does not have.
    """
    formula = math_formula(mathml)
    try:
        expression = math_expression(mathml)
    except Exception as err:
        raise ValueError(
            f"The math '{formula}' cannot be read: {type(err).__name__}: {err}"
        ) from err
    functions = sorted(
        {
            str(function.func)
            for function in expression.atoms(sympy.Function)
            if isinstance(function, sympy.core.function.AppliedUndef)
        }
    )
    if functions:
        raise ValueError(
            f"The math '{formula}' uses {functions}, which have no value at a "
            f"time of a simulation"
        )
    # the expression keeps the operations of the math as written, e.g.
    # `q / 3` and not `(1/3) * q`
    with sympy.evaluate(False):
        expression = log_quotient(expression).xreplace(
            {AVOGADRO_SYMBOL: sympy.Float(AVOGADRO)}
        )
        symbols = sorted(expression.free_symbols, key=str)
        # the symbols are arguments by position: an identifier is not always
        # a name of python, e.g. `lambda` or the selection `[S]`
        arguments = [sympy.Dummy() for _ in symbols]
        function = sympy.lambdify(
            arguments,
            log10_of_quotient(
                expression.xreplace(dict(zip(symbols, arguments, strict=True)))
            ),
            modules=[{"log10": np.log10, "factorial": _factorial}, "numpy"],
            # the settings lambdify gives a printer of its own
            printer=_DoublePrinter(
                {
                    "fully_qualified_modules": False,
                    "inline": True,
                    "allow_unknown_functions": True,
                    "user_functions": {},
                }
            ),
        )
    return tuple(str(symbol) for symbol in symbols), function


@functools.cache
def compile_math(mathml: str) -> CompiledFormula:
    """Compile the MathML of SBML whose identifiers are selections, see the module.

    Args:
        mathml: the MathML, its identifiers selections, e.g.
            `[S]` for the concentration of a species, see `math_function`.

    Returns:
        The compiled math, its `formula` the L3 formula of the math. Its
        values are doubles, also where numpy would warn or python raise.

    Raises:
        ValueError: if the math is not read or uses a function which has no
            value at a time, see `math_function`.
    """
    symbols, function = math_function(mathml)

    def evaluate(*values: Any) -> Any:
        with np.errstate(all="ignore"):
            return function(*(np.asarray(value, dtype=float) for value in values))

    return CompiledFormula(
        formula=math_formula(mathml), symbols=symbols, _function=evaluate
    )
