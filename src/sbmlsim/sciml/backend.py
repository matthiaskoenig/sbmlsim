"""The backends the layers and functions of a network are written against.

A layer is implemented once. It uses the array operations of numpy (`@`,
`reshape`, `sum`, `concatenate`), which work on arrays of numbers and on
`object` arrays of expressions alike, and takes everything which differs
between the two from a `Backend`: the elementwise functions, the functions
with a condition and the normalization of `softmax`.

`NumpyBackend` works on `float` arrays and is the forward pass.
`SympyBackend` works on `object` arrays of sympy expressions and is the first
half of the compilation of a network into an SBML model, see
`sbmlsim.sciml.compiler`. The layers are the same for both.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from typing import Any, ClassVar

import numpy as np
import sympy


class BackendKind(StrEnum):
    """The kinds of backends a layer declares its support for."""

    NUMPY = "numpy"
    SYMPY = "sympy"


#: the backends of a layer which only uses the methods of `Backend`
ALL_BACKENDS: frozenset[BackendKind] = frozenset(BackendKind)

#: the backends of a layer which needs numbers, e.g. to find a maximum
NUMPY_ONLY: frozenset[BackendKind] = frozenset({BackendKind.NUMPY})


class Backend(ABC):
    """The elementwise functions and the array type of a forward pass.

    Every method takes and returns arrays of the `dtype` of the backend and
    works elementwise, with the broadcasting of numpy.

    Attributes:
        kind: the kind of the backend, which a layer declares its support for.
        dtype: the dtype of the arrays, `float` or `object`.
    """

    kind: ClassVar[BackendKind]
    dtype: ClassVar[type]

    def asarray(self, values: Any) -> np.ndarray:
        """Convert values to an array of the backend.

        Args:
            values: an array, a nested sequence or a scalar.

        Returns:
            The array with the dtype of the backend.
        """
        return np.asarray(values, dtype=self.dtype)

    @abstractmethod
    def exp(self, x: np.ndarray) -> np.ndarray:
        """Calculate the exponential function."""

    @abstractmethod
    def log(self, x: np.ndarray) -> np.ndarray:
        """Calculate the natural logarithm."""

    @abstractmethod
    def tanh(self, x: np.ndarray) -> np.ndarray:
        """Calculate the hyperbolic tangent."""

    @abstractmethod
    def sqrt(self, x: np.ndarray) -> np.ndarray:
        """Calculate the square root."""

    @abstractmethod
    def erf(self, x: np.ndarray) -> np.ndarray:
        """Calculate the error function."""

    @abstractmethod
    def absolute(self, x: np.ndarray) -> np.ndarray:
        """Calculate the absolute value."""

    @abstractmethod
    def select(
        self,
        x: np.ndarray,
        threshold: float,
        below: np.ndarray | float,
        above: np.ndarray | float,
    ) -> np.ndarray:
        """Choose between two values by a condition on `x`.

        This is the one function with a condition, every piecewise activation
        is written with it.

        Args:
            x: the values the condition is evaluated on.
            threshold: the threshold of the condition.
            below: the result where `x <= threshold`.
            above: the result where `x > threshold`.

        Returns:
            `above` where `x > threshold`, `NaN` where `x` is `NaN` and `below`
            elsewhere.
        """

    @abstractmethod
    def stabilizer(self, x: np.ndarray, axis: int) -> np.ndarray:
        """Get a shift which keeps the exponentials of `softmax` finite.

        `softmax` and `log_softmax` do not change when a value which is
        constant along `axis` is subtracted from `x`. Both backends return
        the maximum along the axis, a backend on expressions as the
        expression `Max`, so that a model with the network does not overflow
        where the forward pass does not.

        Args:
            x: the input of `softmax`.
            axis: the axis `softmax` normalizes over.

        Returns:
            The shift, which broadcasts against `x`.
        """

    def softmax(self, x: np.ndarray, axis: int) -> np.ndarray:
        """Evaluate `exp(x) / sum(exp(x))` along an axis.

        The exponentials are shifted by the `stabilizer`, which is what
        PyTorch does.

        Args:
            x: the values.
            axis: the axis the values are normalized over.

        Returns:
            The values of the softmax, of the shape of `x`.
        """
        exponential = self.exp(x - self.stabilizer(x, axis))
        return exponential / exponential.sum(axis=axis, keepdims=True)


class NumpyBackend(Backend):
    """The backend on arrays of numbers, i.e. the forward pass."""

    kind: ClassVar[BackendKind] = BackendKind.NUMPY
    dtype: ClassVar[type] = float

    def exp(self, x: np.ndarray) -> np.ndarray:
        """Calculate the exponential function.

        An overflow is `inf` and not a warning: the branch of a `select` which
        is not chosen is evaluated as well.
        """
        with np.errstate(over="ignore"):
            return np.exp(x)

    def log(self, x: np.ndarray) -> np.ndarray:
        """Calculate the natural logarithm."""
        return np.log(x)

    def tanh(self, x: np.ndarray) -> np.ndarray:
        """Calculate the hyperbolic tangent."""
        return np.tanh(x)

    def sqrt(self, x: np.ndarray) -> np.ndarray:
        """Calculate the square root."""
        return np.sqrt(x)

    def erf(self, x: np.ndarray) -> np.ndarray:
        """Calculate the error function, the one of sbmlsim-core, `scipy.special.erf`."""
        from sbmlsim.engine import import_core

        import_core()
        from sbmlsim_core import stats

        return np.asarray(stats.erf(x), dtype=float)

    def absolute(self, x: np.ndarray) -> np.ndarray:
        """Calculate the absolute value."""
        return np.abs(x)

    def select(
        self,
        x: np.ndarray,
        threshold: float,
        below: np.ndarray | float,
        above: np.ndarray | float,
    ) -> np.ndarray:
        """Choose between two values by a condition on `x`, as float64."""
        result = np.asarray(np.where(x > threshold, above, below), dtype=float)
        np.copyto(result, np.nan, where=np.isnan(x))
        return result

    def stabilizer(self, x: np.ndarray, axis: int) -> np.ndarray:
        """Get the maximum along the axis."""
        return np.max(x, axis=axis, keepdims=True)


def _elementwise(function: Callable[..., Any], n_args: int = 1) -> np.ufunc:
    """Get the function which applies a function to every element of arrays.

    Args:
        function: the function of `n_args` elements.
        n_args: the number of arrays the function takes an element of.

    Returns:
        The function of `object` arrays, with the broadcasting of numpy.
    """
    return np.frompyfunc(function, n_args, 1)


def _exact(value: Any) -> Any:
    """Get a number as the integer it is, which keeps the expressions short.

    Args:
        value: a number or an expression.

    Returns:
        The integer for a float without a fraction, e.g. `0` for `0.0`, the
        value otherwise.
    """
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return sympy.Integer(int(value))
    return value


class SympyBackend(Backend):
    """The backend on `object` arrays of sympy expressions.

    The elements of the arrays are symbols, numbers and expressions of them.
    A function with a condition is a `sympy.Piecewise`, which is the
    `piecewise` of the MathML of SBML. `erf` is evaluated as `sympy.erf`,
    which the MathML of SBML does not have: the compiler rejects an expression
    with it.
    """

    kind: ClassVar[BackendKind] = BackendKind.SYMPY
    dtype: ClassVar[type] = object

    def exp(self, x: np.ndarray) -> np.ndarray:
        """Calculate the exponential function."""
        return np.asarray(_elementwise(sympy.exp)(x), dtype=object)

    def log(self, x: np.ndarray) -> np.ndarray:
        """Calculate the natural logarithm."""
        return np.asarray(_elementwise(sympy.log)(x), dtype=object)

    def tanh(self, x: np.ndarray) -> np.ndarray:
        """Calculate the hyperbolic tangent."""
        return np.asarray(_elementwise(sympy.tanh)(x), dtype=object)

    def sqrt(self, x: np.ndarray) -> np.ndarray:
        """Calculate the square root."""
        return np.asarray(_elementwise(sympy.sqrt)(x), dtype=object)

    def erf(self, x: np.ndarray) -> np.ndarray:
        """Calculate the error function."""
        return np.asarray(_elementwise(sympy.erf)(x), dtype=object)

    def absolute(self, x: np.ndarray) -> np.ndarray:
        """Calculate the absolute value."""
        return np.asarray(_elementwise(sympy.Abs)(x), dtype=object)

    def select(
        self,
        x: np.ndarray,
        threshold: float,
        below: np.ndarray | float,
        above: np.ndarray | float,
    ) -> np.ndarray:
        """Choose between two values by a condition on `x`, as a `Piecewise`."""
        limit = _exact(threshold)

        def piecewise(value: Any, low: Any, high: Any) -> sympy.Basic:
            value = sympy.sympify(value)
            if value is sympy.nan:
                return sympy.nan
            if value.is_number:
                return sympy.Piecewise(
                    (_exact(high), value > limit), (_exact(low), True)
                )
            return sympy.Piecewise(
                (value, sympy.Ne(value, value, evaluate=False)),
                (_exact(high), value > limit),
                (_exact(low), True),
                evaluate=False,
            )

        return np.asarray(_elementwise(piecewise, 3)(x, below, above), dtype=object)

    def softmax(self, x: np.ndarray, axis: int) -> np.ndarray:
        """Evaluate the softmax as `1 / sum_j exp(x_j - x_i)` along an axis.

        The expression needs no maximum: an exponential overflows only in the
        sum of a unit whose value is below the smallest number, and the unit
        is its limit `0`. A maximum would be a part of every exponential, and
        roadrunner inlines the assignment rules: the rules of a softmax over
        `n` units would grow with `n**3` instead of `n**2`.

        Args:
            x: the expressions.
            axis: the axis the values are normalized over.

        Returns:
            The expressions of the softmax, of the shape of `x`.
        """
        moved = np.moveaxis(np.asarray(x, dtype=object), axis, -1)
        result = np.empty(moved.shape, dtype=object)
        for index in np.ndindex(moved.shape[:-1]):
            values = [sympy.sympify(value) for value in moved[index]]
            for i, value in enumerate(values):
                result[(*index, i)] = 1 / sympy.Add(
                    *(sympy.exp(other - value) for other in values)
                )
        return np.moveaxis(result, -1, axis)

    def stabilizer(self, x: np.ndarray, axis: int) -> np.ndarray:
        """Get the maximum along the axis, as the expression `Max`."""
        moved = np.moveaxis(np.asarray(x, dtype=object), axis, -1)
        maximum = np.empty(moved.shape[:-1], dtype=object)
        for index in np.ndindex(maximum.shape):
            maximum[index] = sympy.Max(*(sympy.sympify(v) for v in moved[index]))
        return np.expand_dims(maximum, axis)
