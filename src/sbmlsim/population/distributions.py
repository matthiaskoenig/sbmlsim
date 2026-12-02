"""The distribution objects of a virtual population.

A population panel draws the parameters of its virtual subjects from
distributions whose parameters may depend on the knobs. The objects here only
describe them: they import pydantic and the standard library, so a declaration
loads no numpy and no bindings. The compilation to formulas of the knobs and
seeded standard normal scores is `sbmlsim.population.compiler`, and the checks
which need a parser of formulas (the symbols a formula reads) are made there.
"""

import math
import re
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sbmlsim.population.symbols import KNOWN_SYMBOL, RESERVED_PREFIXES, SCORE_SYMBOL

__all__ = [
    "DEFAULT_BINS",
    "KNOWN_SYMBOL",
    "MAX_POPULATION_COORDINATES",
    "SCORE_SYMBOL",
    "Draw",
    "LogNormal",
    "Lookup",
    "Measured",
    "MultivariateNormal",
    "MvnTable",
    "Normal",
    "Parameter",
]

#: the most coordinates of one multivariate normal (2^3 = 8 subsets)
MAX_POPULATION_COORDINATES: Final = 3

#: the default bins of a histogram of a population, shared by `sbmlsim.panel`
#: and `sbmlsim.sensitivity.plots`
DEFAULT_BINS: Final = 20

_SID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _check_parameter(value: float | str, what: str, *, positive: bool) -> float | str:
    """Check a parameter: a finite number or a non-empty formula of knobs.

    Args:
        value: the parameter.
        what: its name, for the message.
        positive: whether a number must be positive.

    Returns:
        The value.

    Raises:
        ValueError: naming the parameter, for an empty formula, a number which
            is not finite or one which is not positive where it must be.
    """
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"The formula of '{what}' is empty.")
        try:
            value = float(value)
        except ValueError:
            return value
        # a formula which is a number is that number, so a declaration has one
        # canonical form and its annotation reads back as itself
    if not math.isfinite(value):
        raise ValueError(f"The number '{what}' is not finite: {value}.")
    if positive and value <= 0.0:
        raise ValueError(f"The number '{what}' must be positive, not {value}.")
    return value


def _check_name(name: str) -> str:
    """Check the name of a draw or a measured quantity.

    Args:
        name: the name, an SBML `SId`.

    Returns:
        The name.

    Raises:
        ValueError: for a name which is no `SId` or takes a reserved symbol.
    """
    if _SID.fullmatch(name) is None:
        raise ValueError(f"The name '{name}' is no SId.")
    if name.startswith(RESERVED_PREFIXES):
        raise ValueError(
            f"The name '{name}' is reserved: the symbols `{SCORE_SYMBOL}` and "
            f"`{KNOWN_SYMBOL}` belong to the compiled population."
        )
    return name


#: a finite number or a non-empty formula of knobs
Parameter = float | str


class Normal(BaseModel):
    """A normal distribution, compiled as `mean + sd * z`.

    Attributes:
        kind: the discriminator.
        name: the name of the drawn quantity, an `SId`.
        mean: the mean, a number or a formula of the knobs.
        sd: the standard deviation, a positive number or a formula.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["normal"] = "normal"
    name: str
    mean: Parameter
    sd: Parameter

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        """Check the name."""
        return _check_name(value)

    @field_validator("mean")
    @classmethod
    def _mean(cls, value: Parameter) -> Parameter:
        """Check the mean."""
        return _check_parameter(value, "mean", positive=False)

    @field_validator("sd")
    @classmethod
    def _sd(cls, value: Parameter) -> Parameter:
        """Check the standard deviation."""
        return _check_parameter(value, "sd", positive=True)


class LogNormal(BaseModel):
    """A log-normal distribution in the convention of scipy.

    Compiled as `scale * exp(s * z)`.

    Attributes:
        kind: the discriminator.
        name: the name of the drawn quantity, an `SId`.
        s: the standard deviation of the logarithm, a positive number or a
            formula of the knobs.
        scale: the median, a positive number or a formula.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["lognormal"] = "lognormal"
    name: str
    s: Parameter
    scale: Parameter

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        """Check the name."""
        return _check_name(value)

    @field_validator("s")
    @classmethod
    def _s(cls, value: Parameter) -> Parameter:
        """Check the shape."""
        return _check_parameter(value, "s", positive=True)

    @field_validator("scale")
    @classmethod
    def _scale(cls, value: Parameter) -> Parameter:
        """Check the scale."""
        return _check_parameter(value, "scale", positive=True)


class MvnTable(BaseModel):
    """The mean and covariance of a multivariate normal.

    Attributes:
        mean: the means of the coordinates.
        covariance: the covariance matrix, square and exactly symmetric.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]

    @model_validator(mode="after")
    def _is_a_covariance(self) -> MvnTable:
        """Check the dimensions and the symmetry.

        Raises:
            ValueError: naming the table, for a non-finite number, a covariance
                which is not square of the dimension of the mean or one which is
                not symmetric.
        """
        n = len(self.mean)
        if n == 0:
            raise ValueError("The table has no coordinates.")
        if len(self.covariance) != n or any(len(r) != n for r in self.covariance):
            raise ValueError(
                f"The covariance of the table is not square of the dimension "
                f"{n} of its mean."
            )
        numbers = [*self.mean, *(x for row in self.covariance for x in row)]
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError("The table has a number which is not finite.")
        for i in range(n):
            for j in range(i + 1, n):
                if self.covariance[i][j] != self.covariance[j][i]:
                    raise ValueError(
                        f"The covariance of the table is not symmetric at "
                        f"({i}, {j}): {self.covariance[i][j]} != "
                        f"{self.covariance[j][i]}."
                    )
        return self


class Lookup(BaseModel):
    """A table of a multivariate normal per class of a knob.

    Attributes:
        knob: the knob the class is looked up by.
        edges: the upper bounds of the classes, strictly increasing and
            right-closed (`value <= edge`), the last class is everything above.
        tables: one table per class, `len(edges) + 1` of them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    knob: str
    edges: tuple[float, ...]
    tables: tuple[MvnTable, ...]

    @model_validator(mode="after")
    def _has_a_table_per_class(self) -> Lookup:
        """Check the edges and the number of tables.

        Raises:
            ValueError: for edges which are not finite and strictly increasing
                or a number of tables other than `len(edges) + 1`.
        """
        if not all(math.isfinite(e) for e in self.edges):
            raise ValueError(f"The edges of '{self.knob}' are not finite.")
        if any(b <= a for a, b in zip(self.edges, self.edges[1:], strict=False)):
            raise ValueError(
                f"The edges {self.edges} of '{self.knob}' are not strictly increasing."
            )
        if len(self.tables) != len(self.edges) + 1:
            raise ValueError(
                f"The lookup of '{self.knob}' has {len(self.edges)} edges and needs "
                f"{len(self.edges) + 1} tables, not {len(self.tables)}."
            )
        return self


class MultivariateNormal(BaseModel):
    """A multivariate normal of several quantities, with a table or a lookup.

    Attributes:
        kind: the discriminator.
        names: the names of the coordinates, distinct `SId`s, at most
            `MAX_POPULATION_COORDINATES`.
        by: the tables by the class of a knob, or `None`.
        table: the one table, or `None`; exactly one of `by` and `table` is set.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["multivariate_normal"] = "multivariate_normal"
    names: tuple[str, ...]
    by: Lookup | None = None
    table: MvnTable | None = None

    @model_validator(mode="after")
    def _is_consistent(self) -> MultivariateNormal:
        """Check the names, the source and the dimensions of the tables.

        Raises:
            ValueError: for no or too many coordinates, a name which is no
                `SId`, reserved or repeated, both or neither of `by` and
                `table`, or a table of another dimension than the names.
        """
        n = len(self.names)
        if n == 0:
            raise ValueError("A multivariate normal needs at least one name.")
        if n > MAX_POPULATION_COORDINATES:
            raise ValueError(
                f"A multivariate normal has at most {MAX_POPULATION_COORDINATES} "
                f"coordinates (MAX_POPULATION_COORDINATES), not {n}."
            )
        for name in self.names:
            _check_name(name)
        if len(set(self.names)) != n:
            raise ValueError(f"The names {self.names} are not distinct.")
        if (self.by is None) == (self.table is None):
            raise ValueError(
                f"The multivariate normal of {self.names} needs exactly one of "
                "'by' and 'table'."
            )
        tables = self.by.tables if self.by is not None else (self.table,)
        for table in tables:
            assert table is not None
            if len(table.mean) != n:
                raise ValueError(
                    f"A table of the multivariate normal of {self.names} has "
                    f"{len(table.mean)} coordinates, not {n}."
                )
        return self


class Measured(BaseModel):
    """A quantity which is known with an error, drawn around its known value.

    Attributes:
        name: the name of the drawn quantity, an `SId`.
        value: the formula of the known value over the knobs.
        cv: the positive coefficient of variation of the measurement.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    value: str
    cv: float

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        """Check the name."""
        return _check_name(value)

    @field_validator("value")
    @classmethod
    def _value(cls, value: str) -> str:
        """Check the formula is not empty."""
        if not value.strip():
            raise ValueError("The formula of a measured value is empty.")
        return value

    @field_validator("cv")
    @classmethod
    def _cv(cls, value: float) -> float:
        """Check the coefficient of variation is finite and positive."""
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"The cv must be finite and positive, not {value}.")
        return value


Draw = Annotated[Normal | LogNormal | MultivariateNormal, Field(discriminator="kind")]
