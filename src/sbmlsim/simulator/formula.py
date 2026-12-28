"""Formulas of the math of PEtab over the selections.

A formula is a string of the math of PEtab whose symbols are selections:
`S` is the amount of a species, `[S]` its concentration and `time`
the time. The brackets are not math, so `[S]` is replaced by an identifier
before the formula is parsed and mapped back afterwards; so is an identifier
with a dot, the parameter of a PK observable, e.g. `hctz.cmax`.

A formula is compiled to a numpy function once and cached, a `CompiledFormula`
is not pickled: a plan keeps the formula as a string. The operator parser
keeps explicit parentheses. The function is written from this tree with the meaning the package gives the math of SBML as well
(`sbmlsim.sbml_math`): a number is the double of its text and the operations
are the ones written, in the order written, `x / 90` is one division by 90 and
`0.1 + 0.2` is 0.30000000000000004, see `_NumpyCode`.

The formulas of observables extend the math by four reductions over the time
of one simulation, see `reduce_formula` and `evaluate_reduced`: `max(x)` and
`min(x)` with a single argument (with two or more they are the elementwise
functions of PEtab), `mean(x)`, the time weighted mean, and `at(x, t)`, the
value at a time. A value is an array whose last axis is the time of a
simulation, so a scan of many simulations reduces every simulation on its
own. The formulas of data share `reduce_formula` and have only `max` and
`min`, which reduce a labelled array along its dimension of the time or of
the rows of a dataset by name, see `sbmlsim.data.evaluate_function`.

"""

from __future__ import annotations

import functools
import math
import operator as ops
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, override

import numpy as np

from sbmlsim.engine import core_module
from sbmlsim.population.symbols import KNOWN_PREFIX
from sbmlsim.result.timecourse import apply_weights, grid_weights

if TYPE_CHECKING:
    import sympy as sp

#: a concentration `[S]` in a formula
_BRACKETS = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)\]")

#: prefix of the identifier which stands for a concentration while parsing
_PREFIX = "sbmlsim_concentration__"

#: an identifier with a dot, e.g. the parameter `cmax` of the observable `hctz`
_DOTTED = re.compile(
    r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_.])"
)

#: prefix of the identifier which stands for an identifier with a dot
_DOT = "sbmlsim_dotted__"

#: the reductions over the time of a simulation and how they are called
REDUCTIONS: dict[str, str] = {
    "max": "max(x)",
    "min": "min(x)",
    "mean": "mean(x)",
    "at": "at(x, t)",
    "first_from_zero": "first_from_zero(x)",
    "last_from_zero": "last_from_zero(x)",
    "max_from_zero": "max_from_zero(x)",
    "min_from_zero": "min_from_zero(x)",
}

#: the reductions of a scalar of a population panel and how they are called,
#: see `scalar_tree`; `mean` is one so that a scalar refuses it by its name
SCALAR_REDUCTIONS: dict[str, str] = {
    **REDUCTIONS,
    "loglinear_intercept": "loglinear_intercept(x, t0, t1)",
    "loglinear_slope": "loglinear_slope(x, t0, t1)",
}

#: the number of arguments of a reduction, one where it is not given
_ARGUMENTS: dict[str, int] = {"at": 2, "loglinear_intercept": 3, "loglinear_slope": 3}


def _reduction_call(names: Iterable[str]) -> re.Pattern[str]:
    """Get the pattern of a call of a reduction which ends no longer identifier."""
    return re.compile(rf"(?<![A-Za-z0-9_.])({'|'.join(names)})\s*\(")


#: a call of a reduction of an observable
_REDUCTION_CALL = _reduction_call(REDUCTIONS)

#: a call of a reduction of a scalar of a population panel
_SCALAR_REDUCTION_CALL = _reduction_call(SCALAR_REDUCTIONS)

#: prefix of the symbol which stands for the value of a reduction
_REDUCTION_PREFIX = "sbmlsim_reduction__"


@dataclass(frozen=True)
class CompiledFormula:
    """A formula compiled to a numpy function of its symbols.

    Attributes:
        formula: the formula as it was given.
        symbols: the selections the formula reads, sorted.
    """

    formula: str
    symbols: tuple[str, ...]
    _function: Callable[..., Any] = field(repr=False, compare=False)

    def evaluate(self, values: Sequence[float]) -> float:
        """Evaluate the formula.

        Args:
            values: the values of the symbols, in the order of `symbols`.

        Returns:
            The value of the formula.
        """
        return float(self._function(*values))

    def apply(self, values: Sequence[Any]) -> Any:
        """Evaluate the formula on values of any type numpy operates on.

        Unlike `evaluate`, the result is not converted to a float, arrays and
        the quantities of pint keep their shape and their units.

        Args:
            values: the values of the symbols, in the order of `symbols`.

        Returns:
            The value of the formula.
        """
        return self._function(*values)

    def evaluate_array(self, values: Sequence[np.ndarray], size: int) -> np.ndarray:
        """Evaluate the formula on arrays of the values of its symbols.

        Args:
            values: the values of the symbols, in the order of `symbols`, one
                array of `size` values per symbol.
            size: the number of values, which a formula without symbols needs.

        Returns:
            The `size` values of the formula.
        """
        value = np.asarray(self._function(*values), dtype=float)
        return np.broadcast_to(value, (size,)).copy()


def parse_math(formula: str, *, exact_decimals: bool = False) -> sp.Basic:
    """Parse PEtab math with the native grammar and keep the named symbols.

    Args:
        formula: the expression without concentration brackets.
        exact_decimals: read numeric literals as rationals for symbolic editing.
    """
    from sbmlsim.sbml_math import math_expression

    mathml = core_module("petab").formula_mathml(formula)
    return math_expression(mathml, exact_decimals=exact_decimals, numeric_logic=True)


def _escaped(formula: str) -> tuple[str, dict[str, str]]:
    """Get a formula the parser of PEtab reads, with its selections escaped.

    The math of PEtab has identifiers, and two selections are
    none: the concentration of a species, `[S]`, whose brackets the parser
    does not read at all, and the dotted name of an observable, `pk.cmax`,
    which it reads as something else. Both become an identifier of a prefix
    nothing else uses, so the parser sees valid math and every reader of the
    parsed expression maps a symbol back with `_selection`, see
    `compile_formula` (#630).

    Args:
        formula: the formula as it is written.

    Returns:
        The escaped formula and the name of every dotted selection by the
        identifier which stands for it; a concentration is read back from its
        prefix and is no entry of the map.
    """
    dotted: dict[str, str] = {}

    def escape(match: re.Match[str]) -> str:
        return dotted.setdefault(match.group(1), f"{_DOT}{len(dotted)}")

    escaped = _DOTTED.sub(escape, formula)
    escaped = _BRACKETS.sub(lambda m: f"{_PREFIX}{m.group(1)}", escaped)
    return escaped, {identifier: name for name, identifier in dotted.items()}


def _selection(name: str, names: Mapping[str, str]) -> str:
    """Get the selection an escaped identifier stands for.

    Args:
        name: the identifier of the escaped formula.
        names: the dotted selections by their identifier, see `_escaped`.

    Returns:
        The selection, the identifier itself where it was not escaped.
    """
    if name in names:
        return names[name]
    if name.startswith(_PREFIX):
        return f"[{name.removeprefix(_PREFIX)}]"
    return name


@functools.cache
def compile_formula(formula: str) -> CompiledFormula:
    """Compile a formula, see the module.

    Constant expressions are checked in symbolic precision. The compiled
    function preserves the original arithmetic, including divisions.

    The function is compiled from the parse tree by `_NumpyCode` instead:
    every number is the double of its text and every operation the one
    written, in the order written, e.g. `x / 90` divides once by `90.0` and
    `0.1 + 0.2` is 0.30000000000000004. It computes in the doubles of numpy,
    as the math of SBML does (`sbmlsim.sbml_math.compile_math`): a number it
    is given, a python float included, is a double of numpy, so a division by
    zero is infinite and the root of a negative number is `NaN`, without the
    warnings of numpy; arrays, the quantities of pint and the arrays of
    xarray are passed as they are.

    Args:
        formula: the formula.

    Returns:
        The compiled formula, which reads every identifier of the formula.

    Raises:
        ValueError: if the formula is not valid math of PEtab.
    """
    escaped, names = _escaped(formula)

    def selection(name: str) -> str:
        return _selection(name, names)

    try:
        code = _NumpyCode()
        body = code.compile(_expression_tree(escaped))
    except Exception as err:
        raise ValueError(f"The formula '{formula}' is not valid math: {err}") from err
    ordered = sorted(code.arguments, key=selection)
    symbols = tuple(selection(identifier) for identifier in ordered)
    arguments = ", ".join(code.arguments[identifier] for identifier in ordered)
    # the code is written from the tree alone: the generated names of the
    # arguments and the numbers, the functions of numpy and the operators of
    # fixed tables, never a text of the formula
    compiled = eval(f"lambda {arguments}: {body}", {"numpy": np, **code.constants})

    def function(*values: Any) -> Any:
        # a number as a double of numpy; an array or a quantity as it is
        with np.errstate(all="ignore"):
            return compiled(
                *[np.float64(v) if isinstance(v, _NUMBERS) else v for v in values]
            )

    return CompiledFormula(formula=formula, symbols=symbols, _function=function)


#: the types of the numbers a compiled formula computes with as doubles of numpy
_NUMBERS = (int, float, np.number)


# PEtab and SBML differ in logarithms, identifier resolution, and grouping.
# In particular SBML flattens a + (b + c), changing floating point results.
# Keep explicit parentheses and function names for the different visitors.
_TOKEN = re.compile(
    r"(?P<number>(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
    r"|(?P<name>[A-Za-z_][A-Za-z_0-9]*)|&&|\|\||==|!=|<=|>=|\S"
)
_PRECEDENCE = {
    "&&": (1, "BooleanAndOrExpr"),
    "||": (1, "BooleanAndOrExpr"),
    **dict.fromkeys(("==", "!=", "<", ">", "<=", ">="), (2, "ComparisonExpr")),
    "+": (3, "AddExpr"),
    "-": (3, "AddExpr"),
    "*": (4, "MultExpr"),
    "/": (4, "MultExpr"),
    "^": (5, "PowerExpr"),
}


@dataclass(slots=True)
class _Node:
    """A PEtab operator or token with the child order used by the visitors."""

    kind: str
    text: str = ""
    children: tuple[_Node, ...] = ()

    def source(self) -> str:
        return self.text or "".join(child.source() for child in self.children)

    def accept(self, visitor: Any) -> Any:
        return getattr(visitor, "visit" + self.kind)(self)


def _expression_tree(formula: str) -> _Node:
    """Parse PEtab operators by precedence, keeping powers right associative."""
    has_variable = False
    tokens = iter(_TOKEN.finditer(formula))
    current = next(tokens, None)

    def peek() -> str | None:
        return current[0] if current else None

    def take(expected: str | None = None) -> _Node:
        nonlocal current
        if current is None or (expected is not None and current[0] != expected):
            raise ValueError(f"Expected {expected or 'an expression'} in '{formula}'")
        token = _Node("Token", current[0])
        current = next(tokens, None)
        return token

    def expression(minimum: int = 1) -> _Node:
        nonlocal has_variable
        kind = current.lastgroup if current else None
        token = take()
        text = token.text
        if kind == "number":
            left = _Node("Number", text)
        elif text in ("true", "false"):
            left = _Node("BooleanLiteral", text)
        elif text == "inf":
            left = _Node("Number", text)
        elif text.lower() in ("nan", "inf", "true", "false"):
            raise ValueError(f"Use of reserved name '{text}'")
        elif kind == "name":
            if current and current[0] == "(":
                opening = take()
                args = [expression()]
                while peek() == ",":
                    args.extend((take(), expression()))
                arguments = _Node("ArgumentList", children=tuple(args))
                left = _Node(
                    "FunctionCall", children=(token, opening, arguments, take(")"))
                )
            else:
                has_variable = True
                left = _Node("Var", text)
        elif text == "(":
            left = _Node("ParenExpr", children=(token, expression(), take(")")))
        elif text in ("+", "-", "!"):
            unary = "BooleanNotExpr" if text == "!" else "UnaryExpr"
            left = _Node(unary, children=(token, expression(5)))
        else:
            raise ValueError(f"Unexpected token '{text}'")
        while current and current[0] in _PRECEDENCE:
            level, operator = _PRECEDENCE[current[0]]
            if level < minimum:
                break
            op = take()
            right = expression(level if op.text == "^" else level + 1)
            left = _Node(operator, children=(left, op, right))
        return left

    tree = expression()
    if current:
        raise ValueError(f"Unexpected token '{current[0]}'")
    # Check constant expressions in symbolic precision. A double may
    # underflow even when the denominator is mathematically nonzero.
    # A bare integer of up to 15 digits is always real and exactly
    # representable as a double. Keep the same tree for evaluation.
    if not has_variable and not re.fullmatch(r" *[0-9]{1,15} *", formula):
        import sympy as sp

        symbolic = parse_math(formula)
        value = symbolic.doit()
        if (
            value.has(sp.I)
            or value is sp.nan
            or (value is sp.zoo and not symbolic.has(sp.log))
        ):
            raise ValueError(f"Expression '{formula}' is not real-valued")
    return tree


@functools.lru_cache(maxsize=256)
def affine_direction(formula: str, symbol: str) -> int:
    """Return +1 or -1 for a shifted or scaled symbol, 0 if not established.

    Only prove monotonicity for translations, negations and scaling by
    nonzero numeric literals. A reduction or a nonlinear formula needs the
    full observations, even if it happens to be monotone on the simulations.
    """

    def direction(node: _Node) -> int:
        if node.kind == "Var":
            return int(node.text == symbol)
        if node.kind == "ParenExpr":
            return direction(node.children[1])
        if node.kind == "UnaryExpr":
            sign, operand = node.children
            return (-1 if sign.text == "-" else 1) * direction(operand)
        if node.kind in ("AddExpr", "MultExpr"):
            left, op, right = node.children
            if right.kind == "Number" and (
                node.kind == "AddExpr" or float(right.text) > 0
            ):
                return direction(left)
            if left.kind == "Number" and op.text in ("+", "-", "*"):
                if op.text == "*" and float(left.text) == 0:
                    return 0
                return (-1 if op.text == "-" else 1) * direction(right)
        return 0

    return direction(_expression_tree(formula))


#: the precedences of python of the code of `_NumpyCode`, lowest first
_ADD, _MUL, _UNARY, _POW, _ATOM = range(5)

#: the functions of PEtab of one argument which numpy has
_NUMPY_FUNCTIONS: dict[str, str] = {
    "exp": "exp",
    "ln": "log",
    "log10": "log10",
    "log2": "log2",
    "sqrt": "sqrt",
    "abs": "abs",
    "sign": "sign",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "arcsinh": "arcsinh",
    "arccosh": "arccosh",
    "arctanh": "arctanh",
}

#: the functions of PEtab which are the reciprocal of a function of numpy
_RECIPROCALS: dict[str, str] = {
    "sec": "cos",
    "csc": "sin",
    "cot": "tan",
    "sech": "cosh",
    "csch": "sinh",
    "coth": "tanh",
}

#: the functions of PEtab which are a function of numpy of the reciprocal
_OF_RECIPROCAL: dict[str, str] = {
    "arcsec": "arccos",
    "arccsc": "arcsin",
    "arccot": "arctan",
    "arcsech": "arccosh",
    "arccsch": "arcsinh",
    "arccoth": "arctanh",
}

#: the comparisons of PEtab as functions of numpy
_COMPARISONS: dict[str, str] = {
    "==": "equal",
    "!=": "not_equal",
    "<": "less",
    ">": "greater",
    "<=": "less_equal",
    ">=": "greater_equal",
}

#: the operators which group to the left in python and their precedences
_OPERATORS: dict[str, tuple[str, int]] = {
    "+": ("+", _ADD),
    "-": ("-", _ADD),
    "*": ("*", _MUL),
    "/": ("/", _MUL),
}

#: the nodes of the operations which group to the left, see `_NumpyCode._chain`
_CHAINED = frozenset({"AddExpr", "MultExpr"})

#: the logarithms with a base which numpy has
_LOGARITHMS: dict[float, str] = {10.0: "log10", 2.0: "log2"}


@dataclass(frozen=True)
class _Code:
    """The python code of a node of a parse tree, see `_NumpyCode`.

    Attributes:
        text: the code.
        level: its precedence in python, `_ADD` to `_ATOM`.
        boolean: whether it is a truth value.
        literal: the value of a literal, a number or a truth value.
    """

    text: str
    level: int
    boolean: bool = False
    literal: float | bool | None = None


class _NumpyCode:
    """Write the parse tree of the math of PEtab as the code of a numpy function.

    The code computes the operations as written: a number is the double of its
    text, a double of numpy which the code reads by a name (`constants`), so
    an operation of numbers computes as numpy does, e.g. `x / (2 - 2)` is
    infinite; `a / b` is one division, `(a + b) + c` and `a + (b + c)` are
    added in their order, an operator is one of a fixed table, a function is the one of numpy of its name, `sec(x)` is
    `1.0 / numpy.cos(x)` and `log(x, b)` is `numpy.log(x) / numpy.log(b)`, of
    the base 10 or 2 `numpy.log10` or `numpy.log2`. A comparison is the one
    of numpy, `piecewise` is `numpy.select`, a truth value read as a number
    is 1 or 0 and a number read as a truth value is true when it is not 0, as
    the parser of PEtab reads them. Parentheses are written only where python
    would group otherwise, so a sum of many terms does not nest.

    Attributes:
        arguments: the identifiers of the formula with the names of the
            arguments of the function which stand for them.
        constants: the numbers of the formula, doubles of numpy, by the names
            the code reads them by.
    """

    def __init__(self) -> None:
        """Create the writer of one formula."""
        self.arguments: dict[str, str] = {}
        self.constants: dict[str, np.float64] = {}
        self._names: dict[bytes, str] = {}

    def _number(self, value: float) -> _Code:
        """Write a number as the name of its double of numpy."""
        # by its bits, so that 0.0 and -0.0 are two numbers
        key = np.float64(value).tobytes()
        name = self._names.setdefault(key, f"_c{len(self._names)}")
        self.constants[name] = np.float64(value)
        return _Code(name, _ATOM, literal=value)

    def compile(self, tree: _Node) -> str:
        """Write the code of the parse tree of a formula.

        Args:
            tree: the parse tree, see `_expression_tree`.

        Returns:
            The code of the value of the formula; a truth value literal is 1
            or 0, as the parser of PEtab gives it.
        """
        code = self._visit(tree)
        return self._numeric(code).text if code.literal is not None else code.text

    def _visit(self, ctx: _Node) -> _Code:
        result = ctx.accept(self)
        if not isinstance(result, _Code):
            raise ValueError(f"Unexpected expression: {ctx.source()}")
        return result

    def visitParenExpr(self, ctx: _Node) -> _Code:
        """Visit an expression in parentheses, which the tree groups."""
        return self._visit(ctx.children[1])

    def visitNumber(self, ctx: _Node) -> _Code:
        """Write a number as the double of its text."""
        return self._number(float(ctx.source()))

    def visitVar(self, ctx: _Node) -> _Code:
        """Write an identifier as the argument which stands for it."""
        name = self.arguments.setdefault(ctx.source(), f"_{len(self.arguments)}")
        return _Code(name, _ATOM)

    def visitBooleanLiteral(self, ctx: _Node) -> _Code:
        """Write `true` or `false`."""
        value = ctx.text == "true"
        return _Code(str(value), _ATOM, boolean=True, literal=value)

    def visitUnaryExpr(self, ctx: _Node) -> _Code:
        """Write `-a` or `+a`."""
        operand = self._numeric(self._visit(ctx.children[1]))
        if ctx.children[0].source() == "+":
            return operand
        return _Code(f"-{_grouped(operand, operand.level <= _UNARY)}", _UNARY)

    def visitMultExpr(self, ctx: _Node) -> _Code:
        """Write `a * b` or `a / b`."""
        return self._chain(ctx)

    def visitAddExpr(self, ctx: _Node) -> _Code:
        """Write `a + b` or `a - b`."""
        return self._chain(ctx)

    def visitPowerExpr(self, ctx: _Node) -> _Code:
        """Write `a ^ b` as `a ** b`, which groups to the right in python."""
        base = self._numeric(self._visit(ctx.children[0]))
        exponent = self._numeric(self._visit(ctx.children[2]))
        return _power(base, exponent)

    def _chain(self, ctx: _Node) -> _Code:
        """Write a chain of operations which group to the left in python.

        The tree of `a + b + c + ...` nests to the left, one node per
        operation; it is walked down without recursion, so a sum of many terms
        is written in the depth of one.
        """
        spine = [ctx]
        while spine[-1].children[0].kind in _CHAINED:
            spine.append(spine[-1].children[0])
        code = self._numeric(self._visit(spine[-1].children[0]))
        for node in reversed(spine):
            token = node.children[1].source()
            if token not in _OPERATORS:
                raise ValueError(f"Unexpected operator '{token}' in {node.source()}")
            operator, level = _OPERATORS[token]
            right = self._numeric(self._visit(node.children[2]))
            code = _Code(
                f"{_grouped(code, code.level < level)} {operator} "
                f"{_grouped(right, right.level <= level)}",
                level,
            )
        return code

    def visitComparisonExpr(self, ctx: _Node) -> _Code:
        """Write a comparison as the function of numpy."""
        left = self._numeric(self._visit(ctx.children[0]))
        right = self._numeric(self._visit(ctx.children[2]))
        function = _COMPARISONS[ctx.children[1].source()]
        return _Code(
            f"numpy.{function}({left.text}, {right.text})", _ATOM, boolean=True
        )

    def visitBooleanNotExpr(self, ctx: _Node) -> _Code:
        """Write `!a`."""
        operand = self._condition(self._visit(ctx.children[1]))
        return _Code(f"numpy.logical_not({operand.text})", _ATOM, boolean=True)

    def visitBooleanAndOrExpr(self, ctx: _Node) -> _Code:
        """Write `a && b` or `a || b`."""
        left = self._condition(self._visit(ctx.children[0]))
        right = self._condition(self._visit(ctx.children[2]))
        function = "logical_and" if ctx.children[1].text == "&&" else "logical_or"
        return _Code(
            f"numpy.{function}({left.text}, {right.text})", _ATOM, boolean=True
        )

    def visitArgumentList(self, ctx: _Node) -> list[_Code]:
        """Write the arguments of a call."""
        return [self._visit(child) for child in ctx.children[::2]]

    def visitFunctionCall(self, ctx: _Node) -> _Code:
        """Write a call of a function of PEtab."""
        name = ctx.children[0].source()
        arguments: list[_Code] = (
            ctx.children[2].accept(self) if len(ctx.children) >= 4 else []
        )
        if name == "piecewise":
            return self._piecewise(ctx, arguments)
        values = [self._numeric(argument) for argument in arguments]
        arity = 2 if name in ("pow", "min", "max") else 1
        if name == "log" and len(values) == 2:
            arity = 2
        if len(values) != arity:
            raise ValueError(
                f"Unexpected number of arguments: {len(values)} in {ctx.source()}"
            )
        texts = [value.text for value in values]
        if name in _NUMPY_FUNCTIONS or (name == "log" and arity == 1):
            return _Code(
                f"numpy.{_NUMPY_FUNCTIONS.get(name, 'log')}({texts[0]})", _ATOM
            )
        if name in _RECIPROCALS:
            return _Code(f"1.0 / numpy.{_RECIPROCALS[name]}({texts[0]})", _MUL)
        if name in _OF_RECIPROCAL:
            argument = _grouped(values[0], values[0].level <= _MUL)
            return _Code(f"numpy.{_OF_RECIPROCAL[name]}(1.0 / {argument})", _ATOM)
        if name == "pow":
            return _power(values[0], values[1])
        if name in ("min", "max"):
            function = "minimum" if name == "min" else "maximum"
            return _Code(f"numpy.{function}({texts[0]}, {texts[1]})", _ATOM)
        if name == "log":
            base = values[1].literal
            if isinstance(base, float) and base in _LOGARITHMS:
                return _Code(f"numpy.{_LOGARITHMS[base]}({texts[0]})", _ATOM)
            return _Code(f"numpy.log({texts[0]}) / numpy.log({texts[1]})", _MUL)
        raise ValueError(f"Unknown function: {ctx.source()}")

    def _piecewise(self, ctx: _Node, arguments: list[_Code]) -> _Code:
        """Write `piecewise(value, condition, ..., otherwise)` as `numpy.select`."""
        if len(arguments) % 2 != 1:
            raise ValueError(
                f"Unexpected number of arguments: {len(arguments)} in {ctx.source()}"
            )
        values = [self._numeric(value).text for value in arguments[::2]]
        conditions = [self._condition(c).text for c in arguments[1::2]] + ["True"]
        return _Code(
            f"numpy.select([{', '.join(conditions)}], [{', '.join(values)}], "
            f"default=numpy.nan)",
            _ATOM,
        )

    def _numeric(self, code: _Code) -> _Code:
        """Read a truth value as a number, 1 or 0, in PEtab math."""
        if not code.boolean:
            return code
        if code.literal is not None:
            return self._number(1.0 if code.literal else 0.0)
        return _Code(f"numpy.where({code.text}, 1.0, 0.0)", _ATOM)

    @staticmethod
    def _condition(code: _Code) -> _Code:
        """Read a number as a truth value, true when it is not 0."""
        if code.boolean:
            return code
        return _Code(f"numpy.not_equal({code.text}, 0.0)", _ATOM, boolean=True)


def _grouped(code: _Code, parentheses: bool) -> str:
    """Get the text of the code, in parentheses if they are needed."""
    return f"({code.text})" if parentheses else code.text


def _power(base: _Code, exponent: _Code) -> _Code:
    """Write `base ** exponent`; `**` groups to the right in python."""
    return _Code(
        f"{_grouped(base, base.level <= _POW)} ** "
        f"{_grouped(exponent, exponent.level < _POW)}",
        _POW,
    )


#: the namespace of the MathML of SBML
MATHML_NS = "http://www.w3.org/1998/Math/MathML"

#: the symbol of the time of SBML, `time` of the math of PEtab
_TIME_CSYMBOL = (
    '<csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/time"> time </csymbol>'
)

#: the functions of PEtab of one argument as the elements of MathML
_MATHML_FUNCTIONS: dict[str, str] = {
    "exp": "exp",
    "ln": "ln",
    "sqrt": "root",
    "abs": "abs",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "arcsinh": "arcsinh",
    "arccosh": "arccosh",
    "arctanh": "arctanh",
}

#: the comparisons of PEtab as the elements of MathML
_MATHML_COMPARISONS: dict[str, str] = {
    "==": "eq",
    "!=": "neq",
    "<": "lt",
    ">": "gt",
    "<=": "leq",
    ">=": "geq",
}

#: the operators of PEtab which group to the left as the elements of MathML
_MATHML_OPERATORS: dict[str, str] = {
    "+": "plus",
    "-": "minus",
    "*": "times",
    "/": "divide",
}


def formula_mathml(formula: str, names: Mapping[str, str] | None = None) -> str:
    """Write a formula of the math of PEtab as the MathML of SBML.

    The MathML is written from the parse tree `compile_formula` compiles
    (`_NumpyCode`), with the same meaning, so a model which carries it
    computes what the compiled formula computes: a number is the double of its
    text and every operation is the one written, in the order written, `x /
    90` is one division by 90 and `a + b + c` adds `a` and `b` first. A
    comparison, `&&`, `||` and `!` are the elements of MathML, `piecewise` is a
    `piecewise` whose last value is its `otherwise`, a truth value read as a
    number is `piecewise(1, b, 0)` and a number read as a truth value is `x !=
    0`, as the parser of PEtab reads them. `sign(x)` is the piecewise of 1, -1
    and 0 and else `x`, which is `NaN` for `NaN` as `numpy.sign`, `min(a, b)`
    and `max(a, b)` are the piecewise of `a <= b` and `a >= b`, which a model
    of every level of SBML carries, `log(x, b)` is `log` with its `logbase`,
    `log10` and `log2` as well, `sec(x)` is `1 / cos(x)` and `arcsec(x)` is
    `arccos(1 / x)`, and so on for the other reciprocal functions, `pow` is
    `power`, and `time` is the symbol of the time of SBML.

    Args:
        formula: the formula, whose identifiers are SIds; a concentration
            `[S]` and an identifier with a dot are refused, they are no
            identifiers of SBML.
        names: the identifier of the model of an identifier of the formula,
            e.g. `{"crcl": "panel_knob__crcl"}`; an identifier without one is
            written as it is.

    Returns:
        The MathML, a `math` element of the namespace `MATHML_NS`.

    Raises:
        ValueError: if the formula is not valid math of PEtab, and for a
            concentration or an identifier with a dot.
    """
    if _BRACKETS.search(formula) or _DOTTED.search(formula):
        raise ValueError(
            f"The formula '{formula}' reads a concentration '[S]' or an identifier "
            f"with a dot, which are no identifiers of SBML."
        )
    try:
        body = _MathMLCode(dict(names or {})).compile(_expression_tree(formula))
    except Exception as err:
        raise ValueError(f"The formula '{formula}' is not valid math: {err}") from err
    return f'<math xmlns="{MATHML_NS}">{body}</math>'


@dataclass(frozen=True)
class _MathML:
    """The MathML of a node of a parse tree, see `_MathMLCode`.

    Attributes:
        text: the MathML.
        boolean: whether it is a truth value.
        literal: the value of a literal, a number or a truth value.
    """

    text: str
    boolean: bool = False
    literal: float | bool | None = None


def _applied(operator: str, *operands: _MathML) -> str:
    """Write the application of an operator of MathML to its operands."""
    return f"<apply><{operator}/>{''.join(o.text for o in operands)}</apply>"


def _piecewise_of(pieces: Sequence[tuple[str, str]], otherwise: str) -> str:
    """Write a `piecewise` of MathML of its pieces, value and condition."""
    parts = "".join(f"<piece>{value}{condition}</piece>" for value, condition in pieces)
    return f"<piecewise>{parts}<otherwise>{otherwise}</otherwise></piecewise>"


class _MathMLCode:
    """Write the parse tree of the math of PEtab as the MathML of SBML.

    It is the twin of `_NumpyCode` on the same tree and the same rules, see
    `formula_mathml`.
    """

    def __init__(self, names: Mapping[str, str]) -> None:
        """Create the writer of one formula.

        Args:
            names: the identifier of the model of an identifier of the formula.
        """
        self._names = names

    @staticmethod
    def _number(value: float) -> _MathML:
        """Write a number as the double of its text.

        A finite number is written positionally with the shortest digits which
        read back as its double (`numpy.format_float_positional`), so a reader
        of MathML which reads the number with `strtod` gets that double and
        none multiplies a mantissa by a power of ten.
        """
        if math.isnan(value):
            return _MathML("<notanumber/>", literal=value)
        if math.isinf(value):
            text = "<infinity/>"
            if value < 0:
                text = f"<apply><minus/>{text}</apply>"
            return _MathML(text, literal=value)
        digits = np.format_float_positional(value, unique=True, trim="0")
        return _MathML(f'<cn type="real"> {digits} </cn>', literal=value)

    def compile(self, tree: _Node) -> str:
        """Write the MathML of the parse tree of a formula.

        Args:
            tree: the parse tree, see `_expression_tree`.

        Returns:
            The MathML of the value of the formula; a truth value literal is 1
            or 0, as the parser of PEtab gives it.
        """
        code = self._visit(tree)
        return self._numeric(code).text if code.literal is not None else code.text

    def _visit(self, ctx: _Node) -> _MathML:
        result = ctx.accept(self)
        if not isinstance(result, _MathML):
            raise ValueError(f"Unexpected expression: {ctx.source()}")
        return result

    def visitParenExpr(self, ctx: _Node) -> _MathML:
        """Visit an expression in parentheses, which the tree groups."""
        return self._visit(ctx.children[1])

    def visitNumber(self, ctx: _Node) -> _MathML:
        """Write a number as the double of its text."""
        return self._number(float(ctx.source()))

    def visitVar(self, ctx: _Node) -> _MathML:
        """Write an identifier, `time` as the symbol of the time of SBML."""
        name = ctx.source()
        if name in self._names:
            return _MathML(f"<ci> {self._names[name]} </ci>")
        if name == "time":
            return _MathML(_TIME_CSYMBOL)
        return _MathML(f"<ci> {name} </ci>")

    def visitBooleanLiteral(self, ctx: _Node) -> _MathML:
        """Write `true` or `false`."""
        value = ctx.text == "true"
        return _MathML("<true/>" if value else "<false/>", boolean=True, literal=value)

    def visitUnaryExpr(self, ctx: _Node) -> _MathML:
        """Write `-a` or `+a`."""
        operand = self._numeric(self._visit(ctx.children[1]))
        if ctx.children[0].source() == "+":
            return operand
        return _MathML(_applied("minus", operand))

    def visitMultExpr(self, ctx: _Node) -> _MathML:
        """Write `a * b` or `a / b`."""
        return self._chain(ctx)

    def visitAddExpr(self, ctx: _Node) -> _MathML:
        """Write `a + b` or `a - b`."""
        return self._chain(ctx)

    def visitPowerExpr(self, ctx: _Node) -> _MathML:
        """Write `a ^ b` as `power`."""
        base = self._numeric(self._visit(ctx.children[0]))
        exponent = self._numeric(self._visit(ctx.children[2]))
        return _MathML(_applied("power", base, exponent))

    def _chain(self, ctx: _Node) -> _MathML:
        """Write a chain of binary operations which group to the left.

        The tree is walked down without recursion, as `_NumpyCode._chain`
        does, and every operation is one application of two operands, so the
        operations are the ones written in the order written.
        """
        spine = [ctx]
        while spine[-1].children[0].kind in _CHAINED:
            spine.append(spine[-1].children[0])
        code = self._numeric(self._visit(spine[-1].children[0]))
        for node in reversed(spine):
            token = node.children[1].source()
            if token not in _MATHML_OPERATORS:
                raise ValueError(f"Unexpected operator '{token}' in {node.source()}")
            right = self._numeric(self._visit(node.children[2]))
            code = _MathML(_applied(_MATHML_OPERATORS[token], code, right))
        return code

    def visitComparisonExpr(self, ctx: _Node) -> _MathML:
        """Write a comparison."""
        left = self._numeric(self._visit(ctx.children[0]))
        right = self._numeric(self._visit(ctx.children[2]))
        operator = _MATHML_COMPARISONS[ctx.children[1].source()]
        return _MathML(_applied(operator, left, right), boolean=True)

    def visitBooleanNotExpr(self, ctx: _Node) -> _MathML:
        """Write `!a`."""
        operand = self._condition(self._visit(ctx.children[1]))
        return _MathML(_applied("not", operand), boolean=True)

    def visitBooleanAndOrExpr(self, ctx: _Node) -> _MathML:
        """Write `a && b` or `a || b`."""
        left = self._condition(self._visit(ctx.children[0]))
        right = self._condition(self._visit(ctx.children[2]))
        operator = "and" if ctx.children[1].text == "&&" else "or"
        return _MathML(_applied(operator, left, right), boolean=True)

    def visitArgumentList(self, ctx: _Node) -> list[_MathML]:
        """Write the arguments of a call."""
        return [self._visit(child) for child in ctx.children[::2]]

    def visitFunctionCall(self, ctx: _Node) -> _MathML:
        """Write a call of a function of PEtab."""
        name = ctx.children[0].source()
        arguments: list[_MathML] = (
            ctx.children[2].accept(self) if len(ctx.children) >= 4 else []
        )
        if name == "piecewise":
            return self._piecewise(ctx, arguments)
        values = [self._numeric(argument) for argument in arguments]
        arity = 2 if name in ("pow", "min", "max") else 1
        if name == "log" and len(values) == 2:
            arity = 2
        if len(values) != arity:
            raise ValueError(
                f"Unexpected number of arguments: {len(values)} in {ctx.source()}"
            )
        one = self._number(1.0)
        if name in _MATHML_FUNCTIONS or (name == "log" and arity == 1):
            return _MathML(_applied(_MATHML_FUNCTIONS.get(name, "ln"), values[0]))
        if name in _RECIPROCALS:
            inner = _MathML(_applied(_RECIPROCALS[name], values[0]))
            return _MathML(_applied("divide", one, inner))
        if name in _OF_RECIPROCAL:
            inner = _MathML(_applied("divide", one, values[0]))
            return _MathML(_applied(_OF_RECIPROCAL[name], inner))
        if name == "pow":
            return _MathML(_applied("power", values[0], values[1]))
        if name in ("min", "max"):
            a, b = values
            comparison = _applied("leq" if name == "min" else "geq", a, b)
            return _MathML(_piecewise_of([(a.text, comparison)], b.text))
        if name == "sign":
            x = values[0]
            zero = self._number(0.0)
            pieces = [
                (self._number(1.0).text, _applied("gt", x, zero)),
                (self._number(-1.0).text, _applied("lt", x, zero)),
                (zero.text, _applied("eq", x, zero)),
            ]
            return _MathML(_piecewise_of(pieces, x.text))
        if name in ("log10", "log2"):
            base = self._number(10.0 if name == "log10" else 2.0)
            return self._logarithm(values[0], base)
        if name == "log":
            return self._logarithm(values[0], values[1])
        raise ValueError(f"Unknown function: {ctx.source()}")

    @staticmethod
    def _logarithm(x: _MathML, base: _MathML) -> _MathML:
        """Write the logarithm of a base, `log` with its `logbase`."""
        return _MathML(f"<apply><log/><logbase>{base.text}</logbase>{x.text}</apply>")

    def _piecewise(self, ctx: _Node, arguments: list[_MathML]) -> _MathML:
        """Write `piecewise(value, condition, ..., otherwise)`."""
        if len(arguments) % 2 != 1:
            raise ValueError(
                f"Unexpected number of arguments: {len(arguments)} in {ctx.source()}"
            )
        values = [self._numeric(value).text for value in arguments[::2]]
        conditions = [self._condition(c).text for c in arguments[1::2]]
        return _MathML(
            _piecewise_of(list(zip(values[:-1], conditions, strict=True)), values[-1])
        )

    def _numeric(self, code: _MathML) -> _MathML:
        """Read a truth value as a number, 1 or 0, in PEtab math."""
        if not code.boolean:
            return code
        if code.literal is not None:
            return self._number(1.0 if code.literal else 0.0)
        one, zero = self._number(1.0), self._number(0.0)
        return _MathML(_piecewise_of([(one.text, code.text)], zero.text))

    def _condition(self, code: _MathML) -> _MathML:
        """Read a number as a truth value, true when it is not 0."""
        if code.boolean:
            return code
        return _MathML(_applied("neq", code, self._number(0.0)), boolean=True)


@dataclass(frozen=True)
class Reduction:
    """A reduction over the time of a simulation, see `reduce_formula`.

    Attributes:
        symbol: the identifier which stands for its value in the formula.
        function: `max`, `min`, `mean` or `at`.
        arguments: the formulas of its arguments, which read the symbols of
            the reductions inside of them.
    """

    symbol: str
    function: str
    arguments: tuple[str, ...]


@dataclass(frozen=True)
class ReducedFormula:
    """A formula whose reductions are replaced by symbols, see `reduce_formula`.

    Attributes:
        formula: the formula as it was given.
        outer: the formula with every reduction replaced by its symbol.
        reductions: the reductions, an inner one before the one whose
            argument it is.
    """

    formula: str
    outer: str
    reductions: tuple[Reduction, ...]

    @property
    def placeholders(self) -> frozenset[str]:
        """Get the symbols which stand for the reductions."""
        return frozenset(reduction.symbol for reduction in self.reductions)

    @property
    def symbols(self) -> tuple[str, ...]:
        """Get the identifiers the formula reads, also inside of the reductions."""
        parts = (self.outer, *(a for r in self.reductions for a in r.arguments))
        found = {s for part in parts for s in compile_formula(part).symbols}
        return tuple(sorted(found - self.placeholders))

    @property
    def outer_symbols(self) -> tuple[str, ...]:
        """Get the identifiers the formula reads outside of its reductions."""
        return tuple(
            s for s in compile_formula(self.outer).symbols if s not in self.placeholders
        )

    @property
    def time_symbols(self) -> tuple[str, ...]:
        """Get the identifiers the times of the `at` reductions read."""
        found = {
            s
            for r in self.reductions
            if r.function == "at"
            for s in compile_formula(r.arguments[1]).symbols
        }
        return tuple(sorted(found - self.placeholders))


@functools.cache
def reduce_formula(formula: str, *, scalar: bool = False) -> ReducedFormula:
    """Find the reductions of a formula, see the module.

    Args:
        formula: the formula.
        scalar: whether the formula is a scalar of a population panel, whose
            reductions are `SCALAR_REDUCTIONS`, see `scalar_tree`; the
            reductions of an observable, `REDUCTIONS`, without.

    Returns:
        The formula with its reductions.

    Raises:
        ValueError: if the parentheses are not balanced, a reduction has not
            its number of arguments or a part of the formula is not valid math.
    """
    reductions: list[Reduction] = []
    call = _SCALAR_REDUCTION_CALL if scalar else _REDUCTION_CALL
    outer = _replace_reductions(formula, formula, reductions, call)
    for part in (outer, *(a for r in reductions for a in r.arguments)):
        try:
            compile_formula(part)
        except ValueError as err:
            raise ValueError(
                f"The formula '{formula}' is not valid math: {err}"
            ) from err
    return ReducedFormula(formula=formula, outer=outer, reductions=tuple(reductions))


def _closing_parenthesis(text: str, start: int, formula: str) -> int:
    """Find the parenthesis which closes the one opened before `start`.

    Raises:
        ValueError: if the parentheses of the formula are not balanced.
    """
    depth = 1
    for k in range(start, len(text)):
        if text[k] == "(":
            depth += 1
        elif text[k] == ")":
            depth -= 1
            if depth == 0:
                return k
    raise ValueError(f"The parentheses of the formula '{formula}' are not balanced.")


def _split_arguments(text: str) -> list[str]:
    """Split the arguments of a call at the commas outside of parentheses."""
    arguments: list[str] = []
    depth = 0
    start = 0
    for k, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(text[start:k])
            start = k + 1
    arguments.append(text[start:])
    return arguments


def _replace_reductions(
    text: str, formula: str, reductions: list[Reduction], call: re.Pattern[str]
) -> str:
    """Replace every reduction of a text by a symbol, inner reductions first.

    Raises:
        ValueError: if the parentheses are not balanced or a reduction has not
            its number of arguments.
    """
    parts: list[str] = []
    position = 0
    while (match := call.search(text, position)) is not None:
        end = _closing_parenthesis(text, match.end(), formula)
        arguments = [
            _replace_reductions(argument, formula, reductions, call)
            for argument in _split_arguments(text[match.end() : end])
        ]
        name = match.group(1)
        parts.append(text[position : match.start()])
        if name in ("max", "min") and len(arguments) > 1:
            parts.append(f"{name}({','.join(arguments)})")
        else:
            expected = _ARGUMENTS.get(name, 1)
            if len(arguments) != expected or not all(a.strip() for a in arguments):
                raise ValueError(
                    f"The reduction '{name}' of the formula '{formula}' is called "
                    f"as {SCALAR_REDUCTIONS[name]}."
                )
            symbol = f"{_REDUCTION_PREFIX}{len(reductions)}"
            reductions.append(
                Reduction(symbol=symbol, function=name, arguments=tuple(arguments))
            )
            parts.append(symbol)
        position = end + 1
    parts.append(text[position:])
    return "".join(parts)


def evaluate_reduced(
    formula: str,
    values: Mapping[str, Any],
    time: np.ndarray | None = None,
    tolerance: float | np.ndarray = 0.0,
    changes: Sequence[np.ndarray] | None = None,
) -> Any:
    """Evaluate a formula with reductions over the time of every simulation.

    A value is a number, a numpy array or a quantity of pint. The last axis of
    an array is the time of a simulation and the axes before it are the
    simulations, e.g. `(n_points, n_rows)` padded with `NaN` in a worker or
    `(*dims, time)` of a scan. A number, or an array whose last
    axis has one element, is a value per simulation, which is constant in
    time. A reduction keeps its axis with one element, so its value broadcasts
    against the timecourses, and keeps the unit of its argument:

    - `max(x)`, `min(x)`: the largest and the smallest value, ignoring `NaN`;
    - `first_from_zero(x)`, `last_from_zero(x)`, `min_from_zero(x)` and
      `max_from_zero(x)` take the indicated statistic over finite times
      from zero, including both sides of any jump there. A missing value
      in that interval propagates through the minimum and maximum.
    - `mean(x)`: the trapezoidal integral divided by the time between the
      first and the last time point, the value itself for a single time point;
      the two time points of the states before and after a change at its time
      are an interval without time, which adds nothing;
    - `at(x, t)`: the value at the time `t`, a number or a value per
      simulation, interpolated linearly; the value after a change or an event
      of the model at its time, toward the state before a change at a time
      before it (time points at most `tolerance` apart are a jump, see
      `sbmlsim.result.timecourse.grid_weights`) and `NaN` outside of the time
      points.

    The times which are not finite, the padding (`NaN`) and the steady state
    after the end (`inf`), are no time points of a reduction.

    Args:
        formula: the formula.
        values: the values of its identifiers.
        time: the time points of the timecourses, of their shape; `None` where
            there are no times, e.g. for the units of a formula, which allows
            `max` and `min` of a timecourse.
        tolerance: the resolution of the time of every simulation, a number or
            an array of the shape of the simulations, e.g. `(n_points,)`, see
            `sbmlsim.simulator.plan.time_tolerance`; `at` takes two time points
            at most this apart as a jump.
        changes: the times of the changes after the start of every
            simulation, in the order of the simulations flattened, see
            `grid_weights`; `None` for none.

    Returns:
        The value of the formula.

    Raises:
        ValueError: if the formula is not valid, reads an identifier without a
            value, reduces a timecourse with `mean` or `at` without `time`,
            or `changes` are not the ones of every simulation.
    """
    reduced = reduce_formula(formula)
    scope = dict(values)
    for reduction in reduced.reductions:
        x = _apply(reduction.arguments[0], scope, formula)
        if reduction.function == "at":
            when = _apply(reduction.arguments[1], scope, formula)
            scope[reduction.symbol] = _at(x, when, time, tolerance, formula, changes)
        elif reduction.function.endswith("_from_zero"):
            scope[reduction.symbol] = _from_zero(reduction.function, x, time, formula)
        elif reduction.function == "mean":
            scope[reduction.symbol] = _mean(x, time, formula)
        else:
            scope[reduction.symbol] = _extreme(reduction.function, x, time)
    return _apply(reduced.outer, scope, formula)


def _apply(part: str, values: Mapping[str, Any], formula: str) -> Any:
    """Evaluate a part of a formula without reductions on the values.

    Raises:
        ValueError: if the part reads an identifier which has no value.
    """
    compiled = compile_formula(part)
    missing = [symbol for symbol in compiled.symbols if symbol not in values]
    if missing:
        raise ValueError(
            f"The formula '{formula}' reads {missing}, which have no values."
        )
    return compiled.apply([values[symbol] for symbol in compiled.symbols])


def _split(x: Any) -> tuple[np.ndarray, Any]:
    """Split a value into a float array and its unit, `None` without one."""
    units = getattr(x, "units", None)
    if units is not None and hasattr(x, "magnitude"):
        return np.asarray(x.magnitude, dtype=float), units
    return np.asarray(x, dtype=float), None


def _join(magnitude: np.ndarray, units: Any) -> Any:
    """Give an array its unit again."""
    return magnitude if units is None else magnitude * units


def _constant(magnitude: np.ndarray) -> bool:
    """Check whether a value is constant in time: a number or a value per simulation."""
    return magnitude.ndim == 0 or magnitude.shape[-1] == 1


def _times(magnitude: np.ndarray, time: np.ndarray | None) -> np.ndarray:
    """Get the time points of a reduction: the finite times, every point without times."""
    if time is None:
        return np.ones(magnitude.shape, dtype=bool)
    return np.broadcast_to(np.isfinite(np.asarray(time, dtype=float)), magnitude.shape)


def _from_zero(function: str, x: Any, time: np.ndarray | None, formula: str) -> Any:
    """Reduce finite samples from zero in their original order, including jumps."""
    magnitude, units = _split(x)
    if magnitude.ndim == 0 or (
        _constant(magnitude) and (time is None or time.shape[-1] != 1)
    ):
        return x
    if time is None:
        raise _no_time(function, formula)
    valid = _times(magnitude, time) & (time >= 0)
    if not valid.any(axis=-1).all():
        raise ValueError(f"{function} needs a finite time at or after zero.")
    if function == "first_from_zero" or function == "last_from_zero":
        if function == "last_from_zero":
            valid = valid[..., ::-1]
            magnitude = magnitude[..., ::-1]
        index = valid.argmax(axis=-1, keepdims=True)
        return _join(np.take_along_axis(magnitude, index, axis=-1), units)
    maximum = function == "max_from_zero"
    ufunc = np.maximum if maximum else np.minimum
    return _join(
        ufunc.reduce(
            magnitude,
            axis=-1,
            where=valid,
            initial=-np.inf if maximum else np.inf,
            keepdims=True,
        ),
        units,
    )


def _extreme(function: str, x: Any, time: np.ndarray | None) -> Any:
    """Reduce to the largest or the smallest value, ignoring `NaN`."""
    magnitude, units = _split(x)
    if _constant(magnitude):
        return x
    masked = np.where(_times(magnitude, time), magnitude, np.nan)
    ufunc = np.fmax if function == "max" else np.fmin
    # fmax and fmin ignore NaN and give NaN for a row of NaN, without a warning
    return _join(ufunc.reduce(masked, axis=-1, keepdims=True), units)


def _no_time(function: str, formula: str) -> ValueError:
    """Get the error of a reduction which needs the times and has none."""
    return ValueError(
        f"'{function}' in the formula '{formula}' needs the time points of the "
        f"simulation, which were not given; it is a reduction of the Formula "
        f"observables of a scan."
    )


def _mean(x: Any, time: np.ndarray | None, formula: str) -> Any:
    """Reduce to the time weighted mean, see `evaluate_reduced`."""
    magnitude, units = _split(x)
    if _constant(magnitude):
        return x
    if time is None:
        raise _no_time("mean", formula)
    t = np.broadcast_to(np.asarray(time, dtype=float), magnitude.shape)
    valid = np.isfinite(t)
    segment = valid[..., 1:] & valid[..., :-1]
    with np.errstate(invalid="ignore", over="ignore"):
        pieces = 0.5 * (magnitude[..., 1:] + magnitude[..., :-1]) * np.diff(t, axis=-1)
    # a sequential sum: the trailing zeros of the padding leave it unchanged,
    # which the pairwise sum of np.sum does not guarantee for another length
    area = np.cumsum(np.where(segment, pieces, 0.0), axis=-1)[..., -1:]
    finite = np.where(valid, t, np.nan)
    span = np.fmax.reduce(finite, axis=-1, keepdims=True) - np.fmin.reduce(
        finite, axis=-1, keepdims=True
    )
    last = _last(magnitude, valid)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(span > 0, area / np.where(span > 0, span, 1.0), last)
    return _join(mean, units)


def _last(magnitude: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Get the value at the last time point of every simulation, `NaN` without one."""
    index = valid.shape[-1] - 1 - np.argmax(valid[..., ::-1], axis=-1)
    value = np.take_along_axis(magnitude, index[..., None], axis=-1)
    return np.where(valid.any(axis=-1, keepdims=True), value, np.nan)


def _at(
    x: Any,
    when: Any,
    time: np.ndarray | None,
    tolerance: float | np.ndarray,
    formula: str,
    changes: Sequence[np.ndarray] | None = None,
) -> Any:
    """Reduce to the value at a time, see `evaluate_reduced`."""
    magnitude, units = _split(x)
    if _constant(magnitude):
        return x
    if time is None:
        raise _no_time("at", formula)
    target, _ = _split(when)
    shape = magnitude.shape
    times = np.broadcast_to(np.asarray(time, dtype=float), shape).reshape(-1, shape[-1])
    rows = magnitude.reshape(-1, shape[-1])
    targets = np.broadcast_to(target, (*shape[:-1], 1)).reshape(-1)
    tolerances = np.broadcast_to(
        np.asarray(tolerance, dtype=float)[..., None], (*shape[:-1], 1)
    ).reshape(-1)
    if changes is not None and len(changes) != rows.shape[0]:
        raise ValueError(
            f"'{formula}': the changes of {len(changes)} simulations for the "
            f"timecourses of {rows.shape[0]}, the changes of every simulation are "
            f"given or none."
        )
    out = np.array(
        [
            apply_weights(
                grid_weights(
                    times[k],
                    targets[k : k + 1],
                    float(tolerances[k]),
                    None if changes is None else changes[k],
                ),
                rows[k],
            )[0]
            for k in range(rows.shape[0])
        ]
    )
    return _join(out.reshape(*shape[:-1], 1), units)


#: a constant of a linear form (`LinearForm`): a number, or the tree of numbers
#: and knobs which a reader evaluates at the numbers of its knobs
#: (`form_constant_value`): `["knob", id]`, the arithmetic `["+", a, b]`,
#: `["-", a, b]`, `["*", a, b]`, `["/", a, b]` and `["neg", a]`, the power
#: `["^", a, b]` and `["fn", name, a]` or `["fn", name, a, b]` of a function
#: of `TREE_FUNCTIONS`, as in a `FormulaTree`, the comparisons `["<", a, b]`,
#: `["<=", a, b]`, `[">", a, b]`, `[">=", a, b]`, `["==", a, b]` and
#: `["!=", a, b]` and the logic `["&&", a, b]`, `["||", a, b]` and `["!", a]`,
#: each 1 for true and 0 for false, a number read as a truth value being true
#: when it is not 0, and `["piecewise", v_1, c_1, ..., otherwise]`, the first
#: value whose condition is true, else the last
type FormConstant = float | list[Any]


@dataclass(frozen=True)
class LinearForm:
    """A formula of a change which the engine core evaluates as written.

    The value of the formula is `constant + factor_1 * x_1 + factor_2 * x_2 +
    ...`, summed from the constant in the order of the terms, which is how a
    form of the contract `simulation/1` of sbmlsim-core is evaluated from the
    state of the model before a change (`forms` of a change). `linear_forms`
    gives it only for a formula whose operations are these, in this order, so
    the engine computes the value of the formula to the bit, as sbmlsim
    computes it where it folds the formula, see `linear_forms`.

    Attributes:
        constant: the constant, see `FormConstant`.
        terms: the selections and their factors, in the order of the formula.
        when: the condition of the knobs under which the form is the formula,
            a `FormConstant` which is true when it is not 0, for a value of a
            `piecewise` whose conditions read the knobs; `None` for a form of
            every state of the knobs.
    """

    constant: FormConstant
    terms: tuple[tuple[str, FormConstant], ...]
    when: FormConstant | None = None


def linear_forms(
    formula: str, knobs: Iterable[str], time: float
) -> tuple[LinearForm, ...]:
    """Get the linear forms of a formula of a change, which the engine evaluates.

    The formula is read from the parse tree of the math of PEtab, as
    `compile_formula` reads it, and is a linear form when its operations are
    the ones of a form in the order of a form: a sum of terms from the left,
    `t_1 + t_2 - t_3 ...`, of which at most one is a constant, the first or
    the second, and every other one is a selection of the model times a
    constant (`c * x`, `x * c`, `x`, `-x`). A constant is any part of the
    formula which reads no selection: numbers, knobs and `time`, which is the
    time of the change, with every operation and function of the math, e.g.
    `piecewise(1, dose > 0, 0)` or `exp(-k * 2)`. A constant of numbers alone
    is computed here as `compile_formula` computes it (`form_constant_value`),
    and one of knobs stays the tree a reader computes at the numbers of its
    knobs, its parts of numbers alone computed here. The arithmetic, the
    comparisons, the logic and `piecewise` are the ones of IEEE 754 in every
    reader, so the form computes the value the formula computes, to the bit;
    the power and a function of a knob are the ones of the math library of
    the reader, each call within 4 units in the last place of its value of
    numpy, as in a `FormulaTree`. A constant first which the formula does not
    have is 0, and `0 + t` is `t` but for `t = -0.0`, whose sign it drops.

    A formula which is a `piecewise` whose conditions read only knobs,
    numbers and `time` is one form per value, each under the condition of
    the knobs which chooses it (`LinearForm.when`), e.g. the loading dose
    `piecewise(loading, loading > 0, PODOSE)`: `loading` where `loading > 0`
    and `PODOSE` else; a value which is such a `piecewise` again is one form
    per value of it, under both conditions. A value whose condition is false
    whatever the knobs is no form, and a condition true whatever the knobs is
    a form of every state.

    A part of numbers alone whose value is not finite, e.g. `exp(1000)`, is
    no number a bundle holds (JSON has none), so it is refused, but only
    where it can be used: a condition is read by its truth, so a condition
    which is not finite is true, and a value of a `piecewise` whose
    condition of numbers alone is false, or which follows a true one, is
    never chosen and dropped. Whether a condition of the knobs is ever true
    depends on the values a reader may give the knobs, which are not decided
    here, so a value which is not finite under such a condition is refused.

    Args:
        formula: the formula, with `[S]` the concentration of a species.
        knobs: the ids of the knobs a formula may read.
        time: the time of the change, the value of `time`.

    Returns:
        The forms, in the order of the values of a `piecewise`; one form of
        every state for a formula which is no `piecewise` of the state.

    Raises:
        ValueError: naming the formula and why, for a formula which is no math
            of PEtab and for one which is no such form, e.g. a power or a
            function of a selection, a product of two selections, a quotient
            of a selection, a constant after the second term, a comparison of
            a selection, a condition of a `piecewise` which reads a selection,
            a `piecewise` of a selection inside an operation, and a constant
            of numbers which is not finite.
    """
    escaped, names = _escaped(formula)
    try:
        tree = _expression_tree(escaped)
    except Exception as err:
        raise ValueError(f"The formula '{formula}' is not valid math: {err}") from err
    visitor = _FormCode(frozenset(knobs), time, names, tree)
    try:
        forms = []
        for when, ctx in visitor.branches(tree, None):
            part = visitor.visit(ctx)
            if part.terms is None:
                forms.append(LinearForm(constant=part.value, terms=(), when=when))
                continue
            constant = 0.0 if part.constant is None else part.constant
            forms.append(
                LinearForm(constant=constant, terms=tuple(part.terms), when=when)
            )
    except _NoForm as err:
        raise ValueError(
            f"The formula '{formula}' is no linear form of the state which the "
            f"engine evaluates as it is written: {err}"
        ) from err
    except RecursionError as err:
        raise ValueError(
            f"The formula '{formula}' nests its constants or its piecewise too "
            f"deeply to be read as a linear form; a sum of many terms is read "
            f"without nesting, a constant of many operations is not."
        ) from err
    return tuple(forms)


def form_constant_value(constant: FormConstant, knobs: Mapping[str, float]) -> float:
    """Compute a constant of a linear form at the numbers of the knobs.

    It computes the operations of the tree as `compile_formula` computes the
    formula they come from, with the doubles of numpy (a division by zero is
    infinite), a comparison and the logic 1 or 0, a number read as a truth
    value true when it is not 0 (`NaN` is), and `piecewise` the first value
    whose condition is true, else the last; it is the reference of a reader,
    which `linear_forms` computes the constants of numbers alone with. The
    operations are the ones of `_tree_value`, which `scalar_values` computes
    a scalar of a population with as well.

    Args:
        constant: the constant, see `FormConstant`.
        knobs: the number of every knob the constant reads, by its id.

    Returns:
        The value.

    Raises:
        ValueError: for a node which is no node of a constant.
    """

    def knob(node: list[Any]) -> Any:
        if node[0] != "knob":
            raise ValueError(f"{node!r} is no node of a constant of a linear form.")
        return np.float64(knobs[node[1]])

    with np.errstate(all="ignore"):
        return float(_tree_value(constant, knob))


def _truth(truth: Any) -> Any:
    """Get a truth value as the number 1 or 0, a double of numpy or an array."""
    return np.where(truth, 1.0, 0.0)[()]


def _compared(comparison: Callable[[Any, Any], Any], a: Any, b: Any) -> Any:
    """Get a comparison of numpy as the number 1 or 0."""
    return _truth(comparison(a, b))


def _ieee_power(a: Any, b: Any) -> Any:
    """Get the power `a ** b` of numpy with the values of IEEE `pow` on arrays.

    The power of two doubles of numpy is the `pow` of C (C99 Annex F), e.g.
    `(-inf) ** 0.5` is `inf`, `(-0.0) ** 0.5` is `0.0`, `x ** 0` is 1 for every
    `x`, `NaN` included, and `1 ** NaN` is 1. The power of an array to a
    number of 0.5 is the square root of numpy instead, whose `sqrt(-inf)` is
    `NaN` and `sqrt(-0.0)` is `-0.0`, so these two are set to the values of
    `pow`; every other value is the one of numpy, to the bit.

    Args:
        a: the base, a double of numpy or an array.
        b: the exponent, a double of numpy or an array.

    Returns:
        The power, a double of numpy or an array.
    """
    value = ops.pow(a, b)
    if np.ndim(value) == 0:
        return value
    root = np.asarray(b) == 0.5
    value = np.where(root & (np.asarray(a) == 0.0), 0.0, value)
    return np.where(root & np.isneginf(a), np.inf, value)


#: the operations of a tree (`FormConstant`, `FormulaTree` and the tree of a
#: scalar) on doubles of numpy or arrays of them, which numpy broadcasts, so
#: one operation serves a number and the values of every patient: the
#: arithmetic and the power of numpy, a comparison and the logic 1 or 0, a
#: number read as a truth value true when it is not 0 (`NaN` is)
_TREE_OPERATIONS: Final[dict[str, Callable[..., Any]]] = {
    "neg": ops.neg,
    "+": ops.add,
    "-": ops.sub,
    "*": ops.mul,
    "/": ops.truediv,
    "^": _ieee_power,
    **{
        symbol: functools.partial(_compared, getattr(np, name))
        for symbol, name in _COMPARISONS.items()
    },
    "&&": lambda a, b: _truth(np.logical_and(a != 0.0, b != 0.0)),
    "||": lambda a, b: _truth(np.logical_or(a != 0.0, b != 0.0)),
    "!": lambda a: _truth(a == 0.0),
}


def _tree_value(tree: FormConstant, leaf: Callable[[list[Any]], Any]) -> Any:
    """Compute a tree with the doubles of numpy, the one evaluator of its operations.

    A number is its double, an operation of `_TREE_OPERATIONS` and a function
    `["fn", name, ...]` of `TREE_FUNCTIONS` are computed by numpy on the
    values of their operands, which are doubles of numpy or arrays that numpy
    broadcasts, and `piecewise` is the first value whose condition is true,
    else the last, elementwise; a value is computed only where a condition
    chooses it, so a value no condition chooses is not computed. Every other
    node, e.g. `["knob", id]`, is the value `leaf` gives it. The caller sets
    `numpy.errstate`.

    Args:
        tree: the tree.
        leaf: the value of a node which is no operation, by the node.

    Returns:
        The value, a double of numpy or an array.
    """
    if isinstance(tree, (int, float)):
        return np.float64(tree)
    name, *operands = tree
    if name == "piecewise":
        return _piecewise_value(operands, leaf)
    if name == "fn":
        function, *arguments = operands
        return getattr(np, function)(*(_tree_value(a, leaf) for a in arguments))
    operation = _TREE_OPERATIONS.get(name)
    if operation is None:
        return leaf(tree)
    return operation(*(_tree_value(one, leaf) for one in operands))


def _piecewise_value(operands: list[Any], leaf: Callable[[list[Any]], Any]) -> Any:
    """Compute a `piecewise` elementwise, see `_tree_value`."""
    out: Any = None
    decided: Any = np.False_
    for value, condition in zip(operands[:-1:2], operands[1::2], strict=True):
        true = _tree_value(condition, leaf) != 0.0
        take = np.logical_and(true, np.logical_not(decided))
        if np.any(take):
            out = np.where(
                take, _tree_value(value, leaf), np.nan if out is None else out
            )
        decided = np.logical_or(decided, true)
        if np.all(decided):
            return out[()]
    otherwise = _tree_value(operands[-1], leaf)
    return otherwise if out is None else np.where(decided, out, otherwise)[()]


class _NoForm(Exception):
    """A formula which is no linear form, see `linear_forms`."""


def _finite(value: float, text: str) -> float:
    """Get a number of a formula which a page carries, refusing one which is not finite.

    Raises:
        _NoForm: naming the text, for a number which is infinite or `NaN`,
            e.g. `inf` or `1e400`, which no JSON of a bundle holds.
    """
    if not math.isfinite(value):
        raise _NoForm(f"its number '{text}' is not finite")
    return value


@dataclass(frozen=True)
class _FormPart:
    """A part of a formula as `_FormCode` reads it.

    Attributes:
        constant: the constant, `None` for a sum without one.
        terms: the terms of a sum, `None` for a constant.
        factored: whether the part is one term `c * x` of a factor of its own,
            which a product may not multiply again.
    """

    constant: FormConstant | None
    terms: list[tuple[str, FormConstant]] | None = None
    factored: bool = False

    @property
    def value(self) -> FormConstant:
        """The constant of a part which is a constant, `terms` `None`."""
        if self.constant is None:
            raise _NoForm("a sum is no constant")
        return self.constant


def _negated(constant: FormConstant) -> FormConstant:
    """Get the negation of a constant."""
    return -constant if isinstance(constant, float) else ["neg", constant]


def _combined(operator: str, a: FormConstant, b: FormConstant) -> FormConstant:
    """Get a constant of an operation of two, computed where both are numbers."""
    if isinstance(a, float) and isinstance(b, float):
        with np.errstate(all="ignore"):
            x, y = np.float64(a), np.float64(b)
            value = {"+": x + y, "-": x - y, "*": x * y, "/": x / y}[operator]
        if not math.isfinite(value):
            raise _NoForm(f"its constant {a!r} {operator} {b!r} is not finite")
        return float(value)
    return [operator, a, b]


def _unwrapped(ctx: _Node) -> _Node:
    """Read an expression without enclosing parentheses."""
    while ctx.kind == "ParenExpr":
        ctx = ctx.children[1]
    return ctx


def _reads_knobs(tree: FormConstant) -> bool:
    """Tell whether a constant reads a knob."""
    if not isinstance(tree, list):
        return False
    if tree[0] == "knob":
        return True
    return any(isinstance(one, list) and _reads_knobs(one) for one in tree[1:])


def _folded(tree: FormConstant) -> FormConstant:
    """Get a constant with every part of numbers alone computed, see `linear_forms`.

    Raises:
        _NoForm: for a part of numbers alone which is not finite, which no
            JSON of a bundle holds.
    """
    if not isinstance(tree, list):
        return float(tree)
    if not _reads_knobs(tree):
        value = form_constant_value(tree, {})
        if not math.isfinite(value):
            raise _NoForm(f"its constant {tree!r} is {value}, which is not finite")
        return value
    operator, *operands = tree
    if operator == "knob":
        return tree
    if operator == "fn":
        return ["fn", operands[0], *(_folded(one) for one in operands[1:])]
    if operator in ("&&", "||", "!"):
        return [operator, *(_folded_truth(one) for one in operands)]
    if operator == "piecewise":
        return _folded_piecewise(operands)
    return [operator, *(_folded(one) for one in operands)]


def _folded_truth(tree: FormConstant) -> FormConstant:
    """Get an operand read as a truth value, 1 or 0 where it is of numbers alone.

    Its value is read by its truth only, so a value which is not finite is
    true and no number a bundle has to hold.
    """
    if isinstance(tree, list) and not _reads_knobs(tree):
        return 1.0 if form_constant_value(tree, {}) != 0.0 else 0.0
    return _folded(tree)


def _folded_piecewise(operands: list[FormConstant]) -> FormConstant:
    """Get a `piecewise` of the knobs without the values which are never chosen.

    A condition of numbers alone is decided: a false one drops its value and a
    true one is the last value, so a value which is not finite is refused only
    where the knobs may choose it.
    """
    kept: list[FormConstant] = []
    for value, condition in zip(operands[:-1:2], operands[1::2], strict=True):
        truth = _folded_truth(condition)
        if truth == 0.0:
            continue
        if not isinstance(truth, list):
            return _folded(value) if not kept else ["piecewise", *kept, _folded(value)]
        kept += [_folded(value), truth]
    otherwise = _folded(operands[-1])
    return ["piecewise", *kept, otherwise] if kept else otherwise


def _negated_truth(condition: FormConstant) -> FormConstant:
    """Get the negation of a condition, computed where it is a number."""
    if isinstance(condition, float):
        return 0.0 if condition != 0.0 else 1.0
    return ["!", condition]


def _conjoined(a: FormConstant | None, b: FormConstant) -> FormConstant | None:
    """Get the conjunction of two conditions, `None` for one which is always true.

    A condition which is a number is decided here: a true one leaves the
    other, a false one is the conjunction 0.
    """
    if isinstance(b, float):
        return a if b != 0.0 else 0.0
    if a is None:
        return b
    if isinstance(a, float):
        return b if a != 0.0 else 0.0
    return ["&&", a, b]


class _FormCode:
    """Read the parse tree of a formula as linear forms, see `linear_forms`."""

    def __init__(
        self,
        knobs: frozenset[str],
        time: float,
        names: Mapping[str, str],
        tree: _Node,
    ):
        """Create the reader of one formula of the parse tree `tree`."""
        self.knobs = knobs
        self.time = time
        self.names = names
        self._state = self._reading(tree)

    def _reading(self, tree: _Node) -> set[int]:
        """Get the ids of the nodes of the tree which read a selection.

        The tree is walked once without recursion, a node after its children,
        so a sum of many terms, whose tree nests one level per term, is read
        in the depth of one and every node is visited once.
        """
        reading: set[int] = set()
        stack: list[tuple[Any, bool]] = [(tree, False)]
        while stack:
            node, done = stack.pop()
            if node.kind == "Var":
                name = node.source()
                if name not in self.knobs and name != "time":
                    reading.add(id(node))
                continue
            children = node.children
            if not done:
                stack.append((node, True))
                stack.extend((child, False) for child in children)
            elif any(id(child) in reading for child in children):
                reading.add(id(node))
        return reading

    def reads_state(self, ctx: _Node) -> bool:
        """Tell whether a node reads a selection: no knob and not `time`."""
        return id(ctx) in self._state

    def constant(self, ctx: _Node) -> FormConstant:
        """Read a node which reads no selection as a constant, see `linear_forms`."""
        tree = _TreeCode(self.knobs, self.names, time=self.time).visit(ctx)
        return _folded(tree)

    def condition(self, ctx: _Node) -> FormConstant:
        """Read a condition which reads no selection, decided where it is a number.

        A condition of numbers alone is 1 or 0 by its truth, so one whose value
        is not finite, e.g. `1/0`, is a condition and no number of a bundle.
        """
        tree = _TreeCode(self.knobs, self.names, time=self.time).visit(ctx)
        return _folded_truth(tree)

    def branches(
        self, ctx: _Node, when: FormConstant | None
    ) -> list[tuple[FormConstant | None, Any]]:
        """Get the values of a `piecewise` of the state under their conditions.

        Args:
            ctx: a node of the tree.
            when: the condition the node is under, `None` for none.

        Returns:
            The condition and the node of every value of a `piecewise` whose
            conditions read the knobs alone and whose values read a selection,
            in their order, a value which is no form left out; the node itself
            under `when` for any other node.
        """
        node = _unwrapped(ctx)
        if (
            node.kind != "FunctionCall"
            or node.children[0].source() != "piecewise"
            or not self.reads_state(node)
        ):
            return [(when, node)]
        arguments = node.children[2].children[::2] if len(node.children) >= 4 else []
        if len(arguments) % 2 != 1:
            raise _NoForm(f"'{node.source()}' is no piecewise of a value otherwise")
        out: list[tuple[FormConstant | None, Any]] = []
        before = when
        for value, condition in zip(arguments[:-1:2], arguments[1::2], strict=True):
            if self.reads_state(condition):
                raise _NoForm(
                    f"the condition '{condition.source()}' of its piecewise reads a "
                    f"selection; a page chooses the form of a change by its knobs"
                )
            chosen = self.condition(condition)
            clause = _conjoined(before, chosen)
            if clause != 0.0:
                out += self.branches(value, clause)
            before = _conjoined(before, _negated_truth(chosen))
            if before == 0.0:
                return out
        return out + self.branches(arguments[-1], before)

    def visit(self, ctx: _Node) -> _FormPart:
        """Read a node of the tree."""
        if not self.reads_state(ctx):
            return _FormPart(constant=self.constant(ctx))
        kind = ctx.kind
        if kind == "FunctionCall" and ctx.children[0].source() == "piecewise":
            raise _NoForm(
                f"its piecewise '{ctx.source()}' of a selection is part of an "
                f"operation; a piecewise of a selection is the whole formula or "
                f"a value of such a piecewise"
            )
        if kind == "ParenExpr":
            return self.visit(ctx.children[1])
        if kind == "Number":
            return _FormPart(constant=_finite(float(ctx.source()), ctx.source()))
        if kind == "Var":
            return self._symbol(ctx.source())
        if kind == "UnaryExpr":
            operand = self.visit(ctx.children[1])
            if ctx.children[0].source() == "+":
                return operand
            if operand.terms is None:
                return _FormPart(constant=_negated(operand.value))
            if len(operand.terms) == 1 and operand.constant is None:
                ((selection, factor),) = operand.terms
                return _FormPart(None, [(selection, _negated(factor))], factored=True)
            raise _NoForm(f"it negates the sum '{ctx.source()}'")
        if kind == "AddExpr":
            return self._sum(ctx)
        if kind == "MultExpr":
            return self._product(ctx)
        raise _NoForm(f"'{ctx.source()}' is no sum or product of a form")

    def _symbol(self, name: str) -> _FormPart:
        """Read an identifier of a selection; a knob and `time` are constants."""
        return _FormPart(None, [(_selection(name, self.names), 1.0)])

    def _spine(self, ctx: _Node) -> list[Any]:
        """Get the operands and operators of a chain which groups to the left."""
        spine = [ctx]
        kind = ctx.kind
        while spine[-1].children[0].kind == kind:
            spine.append(spine[-1].children[0])
        items: list[Any] = [spine[-1].children[0]]
        for node in reversed(spine):
            items += [node.children[1].source(), node.children[2]]
        return items

    def _sum(self, ctx: _Node) -> _FormPart:
        """Read `a + b - c ...`, from the left."""
        items = self._spine(ctx)
        acc = self.visit(items[0])
        for operator, node in zip(items[1::2], items[2::2], strict=True):
            if operator not in ("+", "-"):
                raise _NoForm(f"'{operator}' is no operator of a sum")
            part = self.visit(node)
            if part.terms is None:
                value = (
                    part.value
                    if operator == "+"
                    else _negated(part.value)  # a - k is a + (-k)
                )
                if acc.terms is None:
                    acc = _FormPart(constant=_combined(operator, acc.value, part.value))
                elif acc.constant is None and len(acc.terms) == 1:
                    # t + k is k + t, the constant first of a form
                    acc = _FormPart(value, list(acc.terms))
                else:
                    raise _NoForm(
                        f"it adds the constant '{node.source()}' after its second term"
                    )
                continue
            if part.constant is not None or len(part.terms) != 1:
                raise _NoForm(f"it adds the sum '{node.source()}' in parentheses")
            ((selection, factor),) = part.terms
            term = (selection, factor if operator == "+" else _negated(factor))
            if acc.terms is None:
                acc = _FormPart(acc.constant, [term])
            else:
                acc = _FormPart(acc.constant, [*acc.terms, term])
        return acc

    def _product(self, ctx: _Node) -> _FormPart:
        """Read `c * x`, `x * c` and products and quotients of constants, from the left."""
        items = self._spine(ctx)
        acc = self.visit(items[0])
        for operator, node in zip(items[1::2], items[2::2], strict=True):
            part = self.visit(node)
            if acc.terms is None and part.terms is None:
                acc = _FormPart(constant=_combined(operator, acc.value, part.value))
                continue
            if operator != "*":
                raise _NoForm(f"it divides '{ctx.source()}' by or into a selection")
            constant, term = (acc, part) if acc.terms is None else (part, acc)
            if (
                constant.terms is not None
                or term.constant is not None
                or term.terms is None
                or len(term.terms) != 1
                or term.factored
            ):
                raise _NoForm(f"'{ctx.source()}' is no constant times one selection")
            ((selection, factor),) = term.terms
            if factor != 1.0:
                raise _NoForm(f"'{ctx.source()}' multiplies a selection twice")
            acc = _FormPart(None, [(selection, constant.value)], factored=True)
        return acc


#: a tree of a formula of a live figure (`formula_tree`): a number,
#: `["sel", selection]`, `["knob", id]`, `["+" | "-" | "*" | "/" | "^", a, b]`,
#: `["neg", a]` and `["fn", name, a]` or `["fn", name, a, b]` of a function of
#: `TREE_FUNCTIONS`; a tree of a scalar of a population (`scalar_tree`) has
#: every node of a `FormConstant` and `["known", id]`, `["draw", name]`,
#: `["scalar", id]`, `["at", x, t]`, `["max", x]`, `["min", x]`,
#: `["loglinear_intercept", x, t0, t1]` and `["loglinear_slope", x, t0, t1]`,
#: whose `x` alone reads `["sel", selection]`
type FormulaTree = float | list[Any]

#: the functions of a tree of a formula, each the function of numpy of its name,
#: which `compile_formula` calls, and of one argument but `minimum` and
#: `maximum`; a reader computes them with the functions of its math library
TREE_FUNCTIONS: Final = frozenset(
    {
        *_NUMPY_FUNCTIONS.values(),
        *_RECIPROCALS.values(),
        *_OF_RECIPROCAL.values(),
        "minimum",
        "maximum",
    }
)


def formula_tree(formula: str, knobs: Iterable[str]) -> FormulaTree:
    """Get the tree of a formula of a live figure, which a page evaluates on its run.

    The tree is the parse tree `compile_formula` compiles, with the same
    operations in the same order: a number is the double of its text, an
    identifier a selection of the model or a knob, `a ^ b` the power of numpy,
    `sec(x)` is `1 / cos(x)`, `arcsec(x)` is `arccos(1 / x)` and so on for the
    other reciprocal functions, `log(x, b)` is `log10(x)` or `log2(x)` for the
    bases 10 and 2 and `log(x) / log(b)` for any other, `min` and `max` of two
    arguments the `minimum` and `maximum` of numpy. The arithmetic `+ - * /`
    and the negation of a tree are the ones of IEEE 754 in every reader, so a
    page computes what the service computes to the bit; the power `^` (the
    `pow` of numpy, with its values at the edges, `1 ^ NaN` is 1) and a
    function of `TREE_FUNCTIONS` are the ones of the math library of the
    reader, each call within 4 units in the last place of its value of numpy.

    Args:
        formula: the formula, with `[S]` the concentration of a species.
        knobs: the ids of the knobs a formula may read.

    Returns:
        The tree, see `FormulaTree`.

    Raises:
        ValueError: naming the formula and why, for a formula which is no math
            of PEtab and for one which reads the time, a truth value, a
            comparison, `piecewise`, a number which is not finite or a function
            of more arguments than its own.
    """
    escaped, names = _escaped(formula)
    try:
        tree = _expression_tree(escaped)
    except Exception as err:
        raise ValueError(f"The formula '{formula}' is not valid math: {err}") from err
    try:
        return _TreeCode(frozenset(knobs), names).visit(tree)
    except _NoForm as err:
        raise ValueError(
            f"The formula '{formula}' is no formula a page evaluates: {err}"
        ) from err


class _TreeCode:
    """Read the parse tree of a formula as a `FormulaTree`, see `formula_tree`.

    With a `time` it reads a constant of a linear form instead, a
    `FormConstant` (`linear_forms`): `time` is that number, and the truth
    values, the comparisons, the logic and `piecewise` are read as well,
    which `logic` reads without a time, as a scalar does (`_ScalarCode`).
    """

    def __init__(
        self,
        knobs: frozenset[str],
        names: Mapping[str, str],
        time: float | None = None,
        *,
        logic: bool = False,
    ):
        """Create the reader of one formula."""
        self.knobs = knobs
        self.names = names
        self.time = time
        self.logic = logic or time is not None

    def visit(self, ctx: _Node) -> FormulaTree:
        """Read a node of the tree."""
        kind = ctx.kind
        if kind == "ParenExpr":
            return self.visit(ctx.children[1])
        if kind == "Number":
            return _finite(float(ctx.source()), ctx.source())
        if kind == "Var":
            return self._variable(ctx.source())
        if self.logic:
            logic = self._logic(ctx)
            if logic is not None:
                return logic
        if kind == "UnaryExpr":
            operand = self.visit(ctx.children[1])
            return operand if ctx.children[0].source() == "+" else ["neg", operand]
        if kind in _CHAINED:
            return self._chain(ctx)
        if kind == "PowerExpr":
            return ["^", self.visit(ctx.children[0]), self.visit(ctx.children[2])]
        if kind == "FunctionCall":
            return self._call(ctx)
        raise _NoForm(f"'{ctx.source()}' is no arithmetic or function of numpy")

    def _variable(self, name: str) -> FormulaTree:
        """Read an identifier: a knob, the time of a constant or a selection."""
        if name in self.knobs:
            return ["knob", name]
        if name == "time":
            if self.time is not None:
                return float(self.time)
            raise _NoForm("it reads the time, which a live figure draws as its x")
        return ["sel", _selection(name, self.names)]

    def _logic(self, ctx: _Node) -> FormulaTree | None:
        """Read a truth value, a comparison or the logic, `None` for another node."""
        kind = ctx.kind
        if kind == "BooleanLiteral":
            return 1.0 if ctx.text == "true" else 0.0
        if kind == "ComparisonExpr":
            operator = ctx.children[1].source()
            if operator not in _COMPARISONS:
                raise _NoForm(f"'{operator}' is no comparison of a page")
            return [operator, self.visit(ctx.children[0]), self.visit(ctx.children[2])]
        if kind == "BooleanNotExpr":
            return ["!", self.visit(ctx.children[1])]
        if kind == "BooleanAndOrExpr":
            operator = "&&" if ctx.children[1].text == "&&" else "||"
            return [operator, self.visit(ctx.children[0]), self.visit(ctx.children[2])]
        if kind == "FunctionCall" and ctx.children[0].source() == "piecewise":
            arguments = (
                [self.visit(child) for child in ctx.children[2].children[::2]]
                if len(ctx.children) >= 4
                else []
            )
            if len(arguments) % 2 != 1:
                raise _NoForm(f"'{ctx.source()}' is no piecewise of a value otherwise")
            return ["piecewise", *arguments]
        return None

    def _chain(self, ctx: _Node) -> FormulaTree:
        """Read `a + b - c ...` or `a * b / c ...`, which group to the left."""
        spine = [ctx]
        while spine[-1].children[0].kind in _CHAINED:
            spine.append(spine[-1].children[0])
        acc = self.visit(spine[-1].children[0])
        for node in reversed(spine):
            operator = node.children[1].source()
            if operator not in _OPERATORS:
                raise _NoForm(f"'{operator}' is no operator of a page")
            acc = [operator, acc, self.visit(node.children[2])]
        return acc

    def _call(self, ctx: _Node) -> FormulaTree:
        """Read a call of a function, see `formula_tree`."""
        name = ctx.children[0].source()
        arguments = (
            [self.visit(child) for child in ctx.children[2].children[::2]]
            if len(ctx.children) >= 4
            else []
        )
        arity = 2 if name in ("pow", "min", "max") else 1
        if name == "log" and len(arguments) == 2:
            arity = 2
        if len(arguments) != arity or name == "piecewise":
            raise _NoForm(f"'{ctx.source()}' is no function of a page")
        if name in _NUMPY_FUNCTIONS or (name == "log" and arity == 1):
            return ["fn", _NUMPY_FUNCTIONS.get(name, "log"), arguments[0]]
        if name in _RECIPROCALS:
            return ["/", 1.0, ["fn", _RECIPROCALS[name], arguments[0]]]
        if name in _OF_RECIPROCAL:
            return ["fn", _OF_RECIPROCAL[name], ["/", 1.0, arguments[0]]]
        if name == "pow":
            return ["^", arguments[0], arguments[1]]
        if name in ("min", "max"):
            return ["fn", "minimum" if name == "min" else "maximum", *arguments]
        if name == "log":
            base = arguments[1]
            if isinstance(base, float) and base in _LOGARITHMS:
                return ["fn", _LOGARITHMS[base], arguments[0]]
            return ["/", ["fn", "log", arguments[0]], ["fn", "log", base]]
        raise _NoForm(f"'{ctx.source()}' is no function of a page")


#: a number literal of the window of a `loglinear_*` or the time of an `at`
_LITERAL = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def scalar_tree(
    formula: str,
    *,
    knobs: Iterable[str],
    optional: Iterable[str],
    draws: Iterable[str],
    scalars: Iterable[str],
    times: Sequence[float],
) -> FormulaTree:
    """Get the tree of a scalar of a population panel, see `scalar_values`.

    A scalar is a value per patient: a formula of the math of PEtab over the
    knobs (`["knob", id]`), the flags `known_<id>` of the optional knobs, 1
    for a knob whose value is known and 0 else (`["known", id]`), the draws
    of the population (`["draw", name]`), the earlier scalars in their
    derived unit, before the factor of their output (`["scalar", id]`), and
    the reductions of the curves of the run of a patient over its output
    rows, which alone read the selections of the model (`["sel", s]`, the
    value of `s` at the current row, `[S]` the concentration of a species):

    - `at(x, t)` (`["at", x, t]`): the value at the last output row whose
      time is `t`, the state after a change at `t`; `t` is a number literal
      and one of the output times;
    - `max(x)` and `min(x)` (`["max", x]`, `["min", x]`): the extremes over
      every output row, ignoring `NaN`, `NaN` when every row is (`max` and
      `min` of two or more arguments are the functions of numpy);
    - `loglinear_intercept(x, t0, t1)` and `loglinear_slope(x, t0, t1)`
      (`["loglinear_intercept", x, t0, t1]` and so on): the least-squares
      line of `log(x)` over the rows of `t0 <= time <= t1` whose value is
      positive and finite, `exp` of the line at the time 0 and its slope,
      `NaN` with fewer than 3 such rows; `t0 < t1` are number literals.

    The other nodes are the ones of a `FormConstant`, read as `linear_forms`
    reads a constant: the arithmetic, the power, a function of
    `TREE_FUNCTIONS`, the comparisons, the logic and `piecewise`. A
    reduction is the whole of `x`, which a reduction does not nest.

    Args:
        formula: the formula.
        knobs: the ids of the knobs, the knob of a scan among them.
        optional: the ids of the optional knobs, which have a flag.
        draws: the names of the draws.
        scalars: the ids of the earlier scalars.
        times: the output times of the run.

    Returns:
        The tree.

    Raises:
        ValueError: naming the formula and why, for a formula which is no
            math of PEtab, a name which is two of a knob, a draw and a
            scalar, an optional knob which is no knob, and for a formula
            which reads `time`, `mean`, a reduction inside a reduction, an
            `at` whose time is no number literal or no output time, a
            `loglinear_*` whose window is no number literals or not
            increasing, a selection outside of a reduction or the flag of a
            knob which is not optional.
    """
    code = _ScalarCode(
        knobs=frozenset(knobs),
        optional=frozenset(optional),
        draws=frozenset(draws),
        scalars=frozenset(scalars),
    )
    kinds = (code.knobs, code.draws, code.scalars)
    twice = sorted(
        name
        for k, one in enumerate(kinds)
        for other in kinds[k + 1 :]
        for name in one & other
    )
    if twice:
        raise ValueError(
            f"The scalar '{formula}' is read with {twice}, each of which is two "
            f"of a knob, a draw and a scalar."
        )
    if not code.optional <= code.knobs:
        raise ValueError(
            f"The scalar '{formula}' is read with the optional knobs "
            f"{sorted(code.optional - code.knobs)}, which are no knobs."
        )
    reduced = reduce_formula(formula, scalar=True)
    output = {float(t) for t in times}
    try:
        reductions = {
            r.symbol: _scalar_reduction(r, code, output) for r in reduced.reductions
        }
        return code.read(reduced.outer, reductions)
    except _NoForm as err:
        raise ValueError(
            f"The formula '{formula}' is no scalar of a population: {err}"
        ) from err


def _scalar_reduction(
    reduction: Reduction, code: _ScalarCode, times: set[float]
) -> FormulaTree:
    """Get the tree of a reduction of a scalar, see `scalar_tree`.

    Raises:
        _NoForm: for a reduction a scalar does not have, which nests a
            reduction or whose numbers are not as `scalar_tree` says.
    """
    function, (x, *numbers) = reduction.function, reduction.arguments
    call = f"{function}({', '.join(a.strip() for a in reduction.arguments)})"
    if function == "mean" or function.endswith("_from_zero"):
        raise _NoForm(
            f"'{call}' is no reduction of a scalar, which has at, max, min, "
            f"loglinear_intercept and loglinear_slope"
        )
    argument = code.read(x, None)
    values = [_literal(text, call) for text in numbers]
    if function == "at":
        if values[0] not in times:
            raise _NoForm(
                f"the time {values[0]} of '{call}' is no output time of the run, "
                f"{sorted(times)}"
            )
    elif function.startswith("loglinear_") and not values[0] < values[1]:
        raise _NoForm(f"the window of '{call}' does not increase, t0 < t1")
    return [function, argument, *values]


def _literal(text: str, call: str) -> float:
    """Read a number literal of a reduction.

    Raises:
        _NoForm: for a text which is no number literal.
    """
    if _LITERAL.fullmatch(text.strip()) is None:
        raise _NoForm(f"'{text.strip()}' of '{call}' is no number literal")
    return float(text)


class _ScalarCode(_TreeCode):
    """Read the parts of a scalar as trees, see `scalar_tree`."""

    def __init__(
        self,
        knobs: frozenset[str],
        optional: frozenset[str],
        draws: frozenset[str],
        scalars: frozenset[str],
    ):
        """Create the reader of one scalar."""
        super().__init__(knobs, {}, logic=True)
        self.optional = optional
        self.draws = draws
        self.scalars = scalars
        self.reductions: Mapping[str, FormulaTree] | None = None

    def read(
        self, part: str, reductions: Mapping[str, FormulaTree] | None
    ) -> FormulaTree:
        """Read a part of the formula without reductions.

        Args:
            part: the part, the formula outside of its reductions or the
                argument of a reduction.
            reductions: the trees of the reductions by their symbols outside
                of the reductions, `None` inside of one, where a selection is
                read.

        Returns:
            The tree.
        """
        escaped, self.names = _escaped(part)
        self.reductions = reductions
        return self.visit(_expression_tree(escaped))

    @override
    def _variable(self, name: str) -> FormulaTree:
        """Read an identifier of a scalar, see `scalar_tree`."""
        if name.startswith(_REDUCTION_PREFIX):
            if self.reductions is None:
                raise _NoForm("it nests a reduction inside of a reduction")
            return self.reductions[name]
        if name in self.knobs:
            return ["knob", name]
        if (
            name.startswith(KNOWN_PREFIX)
            and name.removeprefix(KNOWN_PREFIX) in self.knobs
        ):
            knob = name.removeprefix(KNOWN_PREFIX)
            if knob not in self.optional:
                raise _NoForm(
                    f"it reads the flag '{name}' of the knob '{knob}', which is not "
                    f"optional"
                )
            return ["known", knob]
        if name in self.draws:
            return ["draw", name]
        if name in self.scalars:
            return ["scalar", name]
        if name == "time":
            raise _NoForm(
                "it reads the time; a scalar reads the curves of a run in a reduction"
            )
        selection = _selection(name, self.names)
        if self.reductions is not None:
            raise _NoForm(
                f"it reads the selection '{selection}' outside of a reduction, "
                f"at, max, min, loglinear_intercept or loglinear_slope"
            )
        return ["sel", selection]


def tree_selections(tree: FormulaTree) -> frozenset[str]:
    """Get the selections a tree reads, the `s` of its nodes `["sel", s]`.

    Args:
        tree: the tree, see `scalar_tree`.

    Returns:
        The selections.
    """
    found: set[str] = set()
    stack: list[Any] = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, list):
            continue
        if node[0] == "sel":
            found.add(node[1])
        else:
            stack.extend(node[1:])
    return frozenset(found)


@dataclass(frozen=True)
class ScalarScope:
    """The values a scalar of a population reads, see `scalar_values`.

    Attributes:
        times: the output times of the run, `(rows,)`.
        curves: the selections of the run by their names, `(patients, rows)`
            in the units of the model, `NaN` for a patient whose run failed.
        knobs: the number of every knob, the knob of a scan at its scan value.
        known: the flag of every optional knob, 1 or 0.
        draws: the draws of every patient by their names, `(patients,)`.
        scalars: the earlier scalars by their ids, `(patients,)` in their
            derived unit, before the factor of their output, which applies to
            the delivered output only.
    """

    times: np.ndarray
    curves: Mapping[str, np.ndarray]
    knobs: Mapping[str, float]
    known: Mapping[str, float]
    draws: Mapping[str, np.ndarray]
    scalars: Mapping[str, np.ndarray]

    @property
    def patients(self) -> int:
        """Get the number of patients, of the first array of the scope.

        Raises:
            ValueError: for a scope without a curve, a draw or a scalar.
        """
        arrays = [*self.curves.values(), *self.draws.values(), *self.scalars.values()]
        if not arrays:
            raise ValueError(
                "A scope without a curve, a draw or a scalar has no patients."
            )
        return int(np.shape(arrays[0])[0])


def scalar_values(tree: FormulaTree, scope: ScalarScope) -> np.ndarray:
    """Compute a scalar of a population for every patient.

    Every node is computed as `form_constant_value` computes it, by the same
    operations (`_tree_value`) on the doubles of numpy over the patients,
    with `numpy.errstate(all="ignore")`: the arithmetic, the comparisons, the
    logic and `piecewise` of IEEE 754, the power `**` and the functions of
    numpy. A reduction computes its argument over `(patients, rows)`, where a
    value per patient is the same in every row, see `scalar_tree`; `max` and
    `min` are the reductions of numpy's `fmax` and `fmin` over the rows,
    which ignore `NaN`, `NaN` where every row is, and a zero they give is
    `0.0` (the result plus `0.0`), since which of `-0.0` and `0.0` the
    reductions of numpy keep depends on the length of a row and its SIMD
    blocks; the sums of
    the log-linear line are taken row after row in ascending order, `n`,
    `St = sum t`, `Sl = sum l`, `Stt = sum t*t` and `Stl = sum t*l` with
    `l = log(x)`, then `slope = (n*Stl - St*Sl) / (n*Stt - St*St)` and
    `intercept = exp((Sl - slope*St) / n)`, so every reader computes them
    with the same operations in the same order. It is the reference of the
    evaluator of the browser: to the bit for the arithmetic, the comparisons,
    the logic, `piecewise`, `at`, `max` and `min`, the functions and the
    power within their units in the last place, and a log-linear line within
    the bound of its closed form, whose sums cancel: an intercept within a
    relative 1e-12 and a slope within `1e-12 * max(|a|, |b|) + 1e-12 *
    max(|l|) / (t_last - t_first)` over the logarithms `l` and the times `t`
    of the rows of its window.

    Args:
        tree: the tree, see `scalar_tree`.
        scope: the values the tree reads.

    Returns:
        The value of every patient, `(patients,)`, an array of its own.

    Raises:
        ValueError: for a node the scope has no value of or which is no node
            of a scalar, a selection outside of a reduction, a reduction
            inside of one and an `at` of no output time.
    """
    patients = scope.patients
    with np.errstate(all="ignore"):
        value = _tree_value(tree, functools.partial(_scalar_leaf, scope, False))
    return np.array(np.broadcast_to(value, (patients,)), dtype=float)


def _scalar_leaf(scope: ScalarScope, rows: bool, node: list[Any]) -> Any:
    """Get the value of a leaf or a reduction of a scalar, see `scalar_values`.

    Args:
        scope: the values the tree reads.
        rows: whether the node is inside of a reduction, whose values are
            `(patients, rows)`.
        node: the node.

    Raises:
        ValueError: see `scalar_values`.
    """
    kind, *operands = node
    if kind in ("knob", "known"):
        return np.float64(
            _scope_value(scope.knobs if kind == "knob" else scope.known, node)
        )
    if kind in ("draw", "scalar"):
        values = np.asarray(
            _scope_value(scope.draws if kind == "draw" else scope.scalars, node),
            dtype=float,
        )
        return values[:, None] if rows else values
    if kind == "sel":
        if not rows:
            raise ValueError(f"The selection {node!r} is read outside of a reduction.")
        return np.asarray(_scope_value(scope.curves, node), dtype=float)
    reduce = _SCALAR_REDUCERS.get(kind)
    if reduce is None:
        raise ValueError(f"{node!r} is no node of a scalar.")
    if rows:
        raise ValueError(f"The reduction {node!r} is inside of a reduction.")
    times = np.asarray(scope.times, dtype=float)
    x = _tree_value(operands[0], functools.partial(_scalar_leaf, scope, True))
    x = np.broadcast_to(x, (scope.patients, times.size))
    return reduce(x, times, *operands[1:])


def _scope_value(values: Mapping[str, Any], node: list[Any]) -> Any:
    """Get the value of a leaf from its mapping of the scope.

    Raises:
        ValueError: for a leaf without a value.
    """
    if node[1] not in values:
        raise ValueError(f"The scope of a scalar has no value of {node!r}.")
    return values[node[1]]


def _at_row(x: np.ndarray, times: np.ndarray, time: float) -> np.ndarray:
    """Get the value at the last row of a time, see `scalar_tree`.

    Raises:
        ValueError: for a time which is no output time.
    """
    rows = np.flatnonzero(times == time)
    if rows.size == 0:
        raise ValueError(f"The time {time} of 'at' is no output time of the run.")
    return x[:, rows[-1]]


def _extreme_rows(function: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Get the extreme over the rows, the one of the observables (`_extreme`).

    A zero is `0.0`: `-0.0 + 0.0` is `0.0`, every other value is unchanged.
    """

    def extreme(x: np.ndarray, times: np.ndarray) -> np.ndarray:
        return np.asarray(_extreme(function, x, times))[:, -1] + 0.0

    return extreme


def _loglinear(
    x: np.ndarray, times: np.ndarray, t0: float, t1: float
) -> tuple[np.ndarray, np.ndarray]:
    """Get the log-linear line of every patient, its intercept and its slope.

    The sums are taken row after row in ascending order, see `scalar_values`;
    a patient of fewer than 3 positive finite rows in the window is `NaN`.
    """
    patients = x.shape[0]
    n, st, sl, stt, stl = (np.zeros(patients) for _ in range(5))
    for k, t in enumerate(times):
        if not t0 <= t <= t1:
            continue
        value = x[:, k]
        used = np.isfinite(value) & (value > 0.0)
        log = np.log(np.where(used, value, 1.0))
        n = np.where(used, n + 1.0, n)
        st = np.where(used, st + t, st)
        sl = np.where(used, sl + log, sl)
        stt = np.where(used, stt + t * t, stt)
        stl = np.where(used, stl + t * log, stl)
    slope = (n * stl - st * sl) / (n * stt - st * st)
    intercept = np.exp((sl - slope * st) / n)
    enough = n >= 3.0
    return np.where(enough, intercept, np.nan), np.where(enough, slope, np.nan)


#: the reductions of a scalar over the rows of every patient, by the node
_SCALAR_REDUCERS: Final[dict[str, Callable[..., np.ndarray]]] = {
    "at": _at_row,
    "max": _extreme_rows("max"),
    "min": _extreme_rows("min"),
    "loglinear_intercept": lambda x, times, t0, t1: _loglinear(x, times, t0, t1)[0],
    "loglinear_slope": lambda x, times, t0, t1: _loglinear(x, times, t0, t1)[1],
}
