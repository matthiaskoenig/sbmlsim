"""The distributions of the sampler.

A distribution gives the values of a target at probabilities `u` of the unit
cube, `ppf(u, reference)`, the inverse of its cumulative distribution
function, so every design (random draws, Latin hypercubes, the designs of
the global analyses) works with every marginal. Its numbers are floats in the unit of the
target in the model or quantities; a plain number next to a quantity is in the
unit of the quantity. A distribution without a location (`Uniform(relative=)`,
`LogUniform(factor=)`, `Normal(cv=)`, `LogNormal(cv=)`) is relative to the
reference of its target, the value the model gives it after the
pre-initialization, see `sbmlsim.simulation.sampling.references`.

The values are a quantity when the distribution has a unit (of a quantity or
of its reference) and plain floats otherwise. The probabilities 0 and 1 of an
unbounded distribution are clipped to `EPS` from the bounds of the unit
interval, so its values are finite.

A distribution is the record of its fields; its checks, `ppf` and `cdf` are
the ones of sbmlsim-core (`sbmlsim_core.sampling`), which computes them from
its `to_dict` with the messages of sbmlsim, so the numbers are the same in
python and in the browser. A unit sbmlsim defines (`define_unit`, a unit of a
model whose factor is no prefix) is given with every call which names it
(`units_of_host`), so its quantities convert as pint converts them.
"""

from __future__ import annotations

import importlib
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, override

import numpy as np
from pint.errors import DimensionalityError

from sbmlsim.engine import import_core
from sbmlsim.simulation.definition import _decode, _encode
from sbmlsim.units import Quantity, host_units, ureg

#: the distance of the clipped probabilities 0 and 1 from the bounds
EPS: float = 1e-12

#: a number in the unit of a target in the model, or a quantity
Number = float | Quantity


def core_sampling() -> ModuleType:
    """Get the sampling of sbmlsim-core, the module `sbmlsim_core.sampling`."""
    return importlib.import_module(f"{import_core().__name__}.sampling")


def encode_number(value: Number | None) -> Any:
    """Encode a number or a quantity for sbmlsim-core, a quantity as `{value, unit}`."""
    if isinstance(value, Quantity):
        return {"value": float(value.magnitude), "unit": str(value.units)}
    return None if value is None else float(value)


def units_of_host(*values: Any) -> dict[str, Any]:
    """Get the keyword `units` of a call of sbmlsim-core of the units its values name.

    The units a host defines (`sbmlsim.units.define_unit`, the unit definitions of a
    model whose factor is no prefix) are no units of the registry of sbmlsim-core;
    the ones the values name are given with the call, see `sbmlsim.units.host_units`.

    Args:
        values: the values of the call, JSON types (any other value as its text).

    Returns:
        `{"units": {name: expression}}`, empty when the values name none.
    """
    units = host_units(json.dumps(values, default=repr))
    return {"units": units} if units else {}


def with_unit(magnitudes: np.ndarray, unit: str | None) -> np.ndarray | Quantity:
    """Give values their unit, plain floats without one."""
    return ureg.Quantity(magnitudes, unit) if unit else magnitudes


class Distribution(ABC):
    """A distribution of the values of a target, see the module."""

    @property
    def is_relative(self) -> bool:
        """Check whether the location is the reference of the target."""
        return False

    def _check(self) -> dict[str, Any]:
        """Check the definition as sbmlsim-core checks it.

        Returns:
            The dictionary of the distribution as sbmlsim-core normalizes it.

        Raises:
            ValueError: for a definition which is no distribution, with the
                message of sbmlsim.
        """
        d = self.to_dict()
        return core_sampling().normalize(d, **units_of_host(d))

    def _unit(self, reference: Number | None) -> str | None:
        """Get the unit of the values."""
        d, ref = self.to_dict(), encode_number(reference)
        return core_sampling().unit(d, ref, **units_of_host(d, ref))

    def ppf(self, u: Any, reference: Number | None = None) -> np.ndarray | Quantity:
        """Get the values at probabilities of the unit interval.

        Args:
            u: the probabilities, an array.
            reference: the reference of the target, which a relative
                distribution needs.

        Returns:
            The values, a quantity where the distribution has a unit.

        Raises:
            ValueError: if a relative distribution has no reference or its
                reference does not fit.
        """
        d, ref = self.to_dict(), encode_number(reference)
        values, unit = core_sampling().ppf(
            d, np.asarray(u, dtype=float), ref, **units_of_host(d, ref)
        )
        return with_unit(np.asarray(values, dtype=float), unit)

    def cdf(self, x: Any, reference: Number | None = None) -> np.ndarray:
        """Get the probabilities of values, the inverse of `ppf`.

        Args:
            x: the values, numbers in the unit of the distribution or quantities
                converted into it.
            reference: the reference of the target.

        Returns:
            The probabilities.

        Raises:
            ValueError: if the unit of a quantity does not fit the unit of the
                distribution.
        """
        if isinstance(x, Quantity):
            unit = self._unit(reference)
            if unit:
                try:
                    x = x.to(unit)
                except DimensionalityError as err:
                    raise ValueError(
                        f"{self!r}: the unit {x.units} does not fit the unit {unit}."
                    ) from err
            x = x.magnitude
        d, ref = self.to_dict(), encode_number(reference)
        return np.asarray(
            core_sampling().cdf(
                d, np.asarray(x, dtype=float), ref, **units_of_host(d, ref)
            )
        )

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Get the distribution as a dictionary of JSON types."""


@dataclass(frozen=True)
class Uniform(Distribution):
    """Uniform in `[lower, upper]`, or in the reference times `[1 - relative, 1 + relative]`.

    The values are `lower + u (upper - lower)`.

    Attributes:
        lower: the lower bound.
        upper: the upper bound, not below `lower`.
        relative: the relative half width around the reference.
    """

    lower: Number | None = None
    upper: Number | None = None
    relative: float | None = None

    def __post_init__(self) -> None:
        """Check the definition.

        Raises:
            ValueError: unless either both bounds or a positive `relative`
                are given, or if the bounds are no interval.
        """
        self._check()

    @property
    @override
    def is_relative(self) -> bool:
        """Check whether the bounds are relative to the reference."""
        return self.relative is not None

    @override
    def to_dict(self) -> dict[str, Any]:
        """Get the distribution as a dictionary of JSON types."""
        return {
            "type": "Uniform",
            "lower": _encode(self.lower),
            "upper": _encode(self.upper),
            "relative": self.relative,
        }


@dataclass(frozen=True)
class LogUniform(Distribution):
    """Uniform in the decadic logarithm, in `[lower, upper]` or in the reference divided and multiplied by `factor`.

    The values are `10 ** (log10(lower) + u (log10(upper) - log10(lower)))`.

    Attributes:
        lower: the positive lower bound.
        upper: the upper bound, not below `lower`.
        factor: the factor above 1 around the (positive) reference.
    """

    lower: Number | None = None
    upper: Number | None = None
    factor: float | None = None

    def __post_init__(self) -> None:
        """Check the definition.

        Raises:
            ValueError: unless either positive bounds or a `factor` above 1
                are given.
        """
        self._check()

    @property
    @override
    def is_relative(self) -> bool:
        """Check whether the bounds are relative to the reference."""
        return self.factor is not None

    @override
    def to_dict(self) -> dict[str, Any]:
        """Get the distribution as a dictionary of JSON types."""
        return {
            "type": "LogUniform",
            "lower": _encode(self.lower),
            "upper": _encode(self.upper),
            "factor": self.factor,
        }


@dataclass(frozen=True)
class Normal(Distribution):
    """Normal with a standard deviation or a coefficient of variation.

    Without a `mean` the mean is the reference of the target; the values are
    `mean + sd z(u)`.

    Attributes:
        mean: the mean.
        sd: the positive standard deviation.
        cv: the positive coefficient of variation, `sd = cv |mean|`.
    """

    mean: Number | None = None
    sd: Number | None = None
    cv: float | None = None

    def __post_init__(self) -> None:
        """Check the definition.

        Raises:
            ValueError: unless exactly one positive `sd` or `cv` is given.
        """
        self._check()

    @property
    @override
    def is_relative(self) -> bool:
        """Check whether the mean is the reference."""
        return self.mean is None

    @override
    def to_dict(self) -> dict[str, Any]:
        """Get the distribution as a dictionary of JSON types."""
        return {
            "type": "Normal",
            "mean": _encode(self.mean),
            "sd": _encode(self.sd),
            "cv": self.cv,
        }


@dataclass(frozen=True)
class LogNormal(Distribution):
    """Log-normal with a median and a coefficient of variation.

    Without a `median` the median is the reference of the target; the values
    are `median exp(sigma z(u))`.

    Attributes:
        median: the positive median.
        cv: the positive coefficient of variation of the distribution, the
            sigma of the logarithm is `sqrt(ln(1 + cv^2))`.
    """

    median: Number | None = None
    cv: float | None = None

    def __post_init__(self) -> None:
        """Check the definition.

        Raises:
            ValueError: without a positive `cv` or with a median which is
                not positive.
        """
        self._check()

    @property
    @override
    def is_relative(self) -> bool:
        """Check whether the median is the reference."""
        return self.median is None

    @override
    def to_dict(self) -> dict[str, Any]:
        """Get the distribution as a dictionary of JSON types."""
        return {"type": "LogNormal", "median": _encode(self.median), "cv": self.cv}


@dataclass(frozen=True)
class Truncated(Distribution):
    """Another distribution restricted to `[lower, upper]`.

    The probabilities are mapped onto the part of the inner distribution
    between the bounds, the inner `ppf` at `F(lower) + u (F(upper) -
    F(lower))`, so the values keep its shape. The bounds are numbers in the
    unit of the inner distribution or quantities.

    Attributes:
        distribution: the inner distribution.
        lower: the lower bound, unbounded below without.
        upper: the upper bound, unbounded above without.
    """

    distribution: Distribution
    lower: Number | None = None
    upper: Number | None = None

    def __post_init__(self) -> None:
        """Check the definition.

        Raises:
            ValueError: without a bound, with bounds which are no interval or
                an interval without probability.
        """
        self._check()

    @property
    @override
    def is_relative(self) -> bool:
        """Check whether the inner distribution is relative."""
        return self.distribution.is_relative

    @override
    def to_dict(self) -> dict[str, Any]:
        """Get the distribution as a dictionary of JSON types."""
        return {
            "type": "Truncated",
            "distribution": self.distribution.to_dict(),
            "lower": _encode(self.lower),
            "upper": _encode(self.upper),
        }


@dataclass(frozen=True)
class Empirical(Distribution):
    """The sorted values of a sample, each with the same probability.

    The value at a probability `u` is the one at the position `floor(u n)`.

    Attributes:
        values: the values, a sequence of numbers or a quantity array; sorted
            and kept as a tuple of floats.
        unit: the unit of the values, `None` for plain numbers.
    """

    values: Sequence[float] | Quantity
    unit: str | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        """Sort the values and keep their unit.

        Raises:
            ValueError: without values.
        """
        unit = str(self.values.units) if isinstance(self.values, Quantity) else None
        magnitudes = np.asarray(
            self.values.magnitude if isinstance(self.values, Quantity) else self.values,
            dtype=float,
        ).ravel()
        given = magnitudes.tolist()
        d = {
            "type": "Empirical",
            "values": {"value": given, "unit": unit} if unit else given,
        }
        checked = core_sampling().normalize(d, **units_of_host(unit))["values"]
        values = checked["value"] if isinstance(checked, dict) else checked
        object.__setattr__(self, "values", tuple(float(v) for v in values))
        object.__setattr__(self, "unit", unit)

    @override
    def to_dict(self) -> dict[str, Any]:
        """Get the distribution as a dictionary of JSON types."""
        values = list(self.values)  # ty: ignore[invalid-argument-type]
        return {
            "type": "Empirical",
            "values": _encode(ureg.Quantity(values, self.unit))
            if self.unit
            else values,
        }


@dataclass(frozen=True)
class Fixed(Distribution):
    """A single value, for a target which a design keeps at a value.

    Attributes:
        value: the value.
    """

    value: Number

    def __post_init__(self) -> None:
        """Check the definition.

        Raises:
            ValueError: for a value which is no number.
        """
        self._check()

    @override
    def to_dict(self) -> dict[str, Any]:
        """Get the distribution as a dictionary of JSON types."""
        return {"type": "Fixed", "value": _encode(self.value)}


def distribution_from_dict(d: dict[str, Any]) -> Distribution:
    """Create a distribution from its `to_dict`.

    Args:
        d: the dictionary, with the class of the distribution as `type`.

    Returns:
        The distribution.

    Raises:
        ValueError: for an unknown type.
    """
    classes: dict[str, type[Distribution]] = {
        cls.__name__: cls
        for cls in (Uniform, LogUniform, Normal, LogNormal, Truncated, Empirical, Fixed)
    }
    kind = d.get("type")
    if kind not in classes:
        raise ValueError(
            f"The distribution type {kind!r} is none of {sorted(classes)}."
        )
    kwargs: dict[str, Any] = {}
    for key, value in d.items():
        if key == "type":
            continue
        if key == "distribution":
            kwargs[key] = distribution_from_dict(value)
        else:
            kwargs[key] = _decode(value)
    return classes[kind](**kwargs)
