"""The math of SBML as sympy expressions for the network compiler and hybridization.

`formula_expression`, `formula_symbols` and `evaluate_formula` read a formula
with the native SBML parser, which makes a symbol of every identifier, also of
`beta`, `gamma`, `lambda`, `S` or `I`, which `sympify` would read as the
functions and constants of sympy. `expression_to_mathml` and
`expression_to_formula` are the way back, from a sympy expression to the math
of SBML.
"""

import functools
from collections.abc import Mapping
from typing import Any

import numpy as np
import sympy

from sbmlsim.engine import core_module
from sbmlsim.sbml_math import (
    AVOGADRO_SYMBOL,
    log_quotient,
    math_expression,
    math_function,
)

#: the name of the time of the model in the variables of a formula
TIME = "time"


def _mathml(formula: str) -> str:
    """Get the MathML of an L3 formula of SBML.

    Raises:
        ValueError: if the formula is empty or is not valid math (units of a
            number are not).
    """
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError(f"The formula '{formula}' is empty")
    try:
        mathml = core_module("sbml").formula_mathml(formula)
        if "sbml:units=" in mathml:
            raise ValueError("Units on numbers are not allowed")
        return mathml
    except ValueError as err:
        raise ValueError(f"The formula '{formula}' is not valid math: {err}") from err


def formula_expression(formula: str) -> sympy.Basic:
    """Parse an L3 formula of SBML into a sympy expression.

    Every identifier of the formula is a symbol of its name, also the
    identifiers which are functions or constants of sympy (`beta`, `gamma`,
    `lambda`, `S`, `I`). The time of the model is the symbol `time`. The
    constant `avogadro` stays the `csymbol` of SBML, which is not an
    identifier: `formula_symbols` does not list it and `evaluate_formula`
    gives it its value. A logarithm with a base is a quotient of natural
    logarithms, `rem` and `quotient` truncate as they do in SBML.

    Args:
        formula: the formula, e.g. `prey + (alpha - 1.3)`.

    Returns:
        The expression.

    Raises:
        ValueError: if the formula is empty, is not valid math (units of a
            number are not) or uses a function which is not a function of
            the MathML of SBML.
    """
    mathml = _mathml(formula)
    try:
        expression = math_expression(mathml, exact_decimals=True)
    except Exception as err:
        raise ValueError(
            f"The formula '{formula}' cannot be evaluated: {type(err).__name__}: {err}"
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
            f"The formula '{formula}' uses the functions {functions}, which "
            f"have no value: they are not functions of the MathML of SBML, or "
            f"functions of a simulation"
        )
    return log_quotient(expression)


def formula_symbols(formula: str) -> set[str]:
    """Get the identifiers a formula uses.

    Args:
        formula: the formula, an L3 formula of SBML.

    Returns:
        The names of the symbols of the formula, `time` for the time of the
        model. Constants like `pi` or `avogadro` are no identifiers.

    Raises:
        ValueError: if the formula is not valid math, see
            `formula_expression`.
    """
    return {
        str(symbol)
        for symbol in formula_expression(formula).free_symbols
        if symbol != AVOGADRO_SYMBOL
    }


@functools.lru_cache(maxsize=1024)
def _formula_function(formula: str) -> tuple[tuple[str, ...], Any]:
    """Get the function of a formula and the names of its arguments.

    The function is built once per formula: a fit evaluates the formulas of
    its derived changes in every simulation. It computes the operations as
    they are written, `q / 49` and not `q * (1/49)`, and every number is the
    double of its text, see `sbmlsim.sbml_math.math_function` (#420).

    Args:
        formula: the formula.

    Returns:
        The names of the symbols of the formula and the function of their
        values, in this order.

    Raises:
        ValueError: if the formula is not valid math, see
            `formula_expression`.
    """
    # the messages of the formula for math which is no math of SBML
    formula_expression(formula)
    return math_function(_mathml(formula))


def evaluate_formula(formula: str, variables: Mapping[str, Any]) -> Any:
    """Evaluate an L3 formula of SBML on the values of its identifiers.

    Args:
        formula: the formula.
        variables: the value of every identifier of the formula, a number or
            an array. The values of identifiers the formula does not use are
            not used, but give the shape of the result.

    Returns:
        The value of the formula: a float if all values are numbers, else an
        array of the shape the values broadcast to, with `nan` where the
        formula is not defined.

    Raises:
        ValueError: if the formula is not valid math, see
            `formula_expression`, if an identifier has no value, if the
            shapes of the values do not broadcast, or if the value of numbers
            is complex, overflows or divides by zero.
    """
    if not isinstance(formula, str):
        raise ValueError(f"The formula '{formula}' is empty")
    symbols, function = _formula_function(formula)
    missing = [symbol for symbol in symbols if symbol not in variables]
    if missing:
        raise ValueError(
            f"The formula '{formula}' uses {missing}, which have no value. The "
            f"values are given for {sorted(variables)}"
        )
    try:
        shape = np.broadcast_shapes(*(np.shape(value) for value in variables.values()))
    except ValueError as err:
        shapes = {name: np.shape(value) for name, value in variables.items()}
        raise ValueError(
            f"The values of the formula '{formula}' cannot be broadcast to "
            f"one shape: {shapes}"
        ) from err
    try:
        value = np.asarray(function(*[variables[symbol] for symbol in symbols]), float)
    except (ArithmeticError, TypeError) as err:
        # a complex value, an overflow or a division by zero of numbers
        raise ValueError(f"The formula '{formula}' cannot be evaluated: {err}") from err
    if shape == () and value.shape == ():
        return float(value)
    return np.array(np.broadcast_to(value, np.broadcast_shapes(shape, value.shape)))


_CALLS = {
    sympy.log: "ln",
    sympy.Abs: "abs",
    sympy.Max: "max",
    sympy.Min: "min",
    sympy.Eq: "eq",
    sympy.Ne: "neq",
    sympy.Lt: "lt",
    sympy.Le: "leq",
    sympy.Gt: "gt",
    sympy.Ge: "geq",
    sympy.Not: "not",
    sympy.And: "and",
    sympy.Or: "or",
    sympy.Xor: "xor",
    sympy.Implies: "implies",
    sympy.floor: "floor",
    sympy.ceiling: "ceiling",
    sympy.exp: "exp",
    sympy.factorial: "factorial",
}
for _base in ("sin", "cos", "tan", "sec", "csc", "cot"):
    for _suffix in ("", "h"):
        _name = _base + _suffix
        _CALLS[getattr(sympy, _name)] = _name
        _CALLS[getattr(sympy, "a" + _name)] = "arc" + _name

_LITERALS = {
    sympy.true: "true",
    sympy.false: "false",
    sympy.E: "exponentiale",
    sympy.pi: "pi",
    AVOGADRO_SYMBOL: "avogadro",
    sympy.oo: "infinity",
    -sympy.oo: "-infinity",
    sympy.nan: "notanumber",
}


def _infix(expr: sympy.Basic) -> str:
    """Spell a SymPy tree in L3 notation for the native MathML writer."""
    if expr in _LITERALS:
        return _LITERALS[expr]
    if isinstance(expr, sympy.Symbol):
        return expr.name
    if isinstance(expr, sympy.Float):
        return f"({float(expr)!r})"
    if isinstance(expr, sympy.Rational):
        return f"({expr})"
    if isinstance(expr, sympy.Piecewise):
        pieces = []
        for pair in expr.args:
            value, condition = pair.args
            pieces.append(_infix(value))
            if condition is not sympy.true:
                pieces.append(_infix(condition))
        return f"piecewise({', '.join(pieces)})"
    args = [_infix(arg) for arg in expr.args]
    if isinstance(expr, sympy.Mul) and expr.args[0] == -1:
        return f"(-({' * '.join(args[1:])}))"
    if expr.func in (sympy.Add, sympy.Mul, sympy.Pow):
        operator = {sympy.Add: "+", sympy.Mul: "*", sympy.Pow: "^"}[expr.func]
        return "(" + operator.join(args) + ")"
    if expr.func == sympy.log and len(args) == 2:
        return f"log({args[1]}, {args[0]})"
    if expr.func not in _CALLS:
        raise ValueError(f"Unsupported function {expr.func}")
    return f"{_CALLS[expr.func]}({', '.join(args)})"


def expression_to_mathml(expression: sympy.Basic) -> str:
    """Write SBML MathML without units on literals, also for Level 2 models."""
    symbols = [
        s.name
        for s in expression.free_symbols
        if isinstance(s, sympy.Symbol) and s != AVOGADRO_SYMBOL and s.name != TIME
    ]
    try:
        return core_module("sbml").formula_mathml(_infix(expression), symbols=symbols)
    except ValueError as err:
        functions = sorted({str(f.func) for f in expression.atoms(sympy.Function)})
        raise ValueError(
            f"The expression '{expression}' has no MathML of SBML, its "
            f"functions are {functions}: {err}"
        ) from err


def expression_to_formula(expression: sympy.Basic) -> str:
    """Write a SymPy expression as an L3 formula of SBML."""
    return core_module("sbml").mathml_formula(expression_to_mathml(expression))
