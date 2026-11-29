"""The formulas of the distributions of the fitted parameters, without a simulator.

A fitted parameter carries the distribution of its draws as a formula of the
SBML package distrib: `normal(mean, sd[, lower, upper])`,
`lognormal(mu, sigma[, lower, upper])` (mu and sigma of the natural logarithm)
and `uniform(lower, upper)`, with numbers as arguments, truncated to the bounds
of the fit when they are given. This module is the one grammar of these
formulas: the draws of the fitted parameters parse them into the distributions
of `sbmlsim.simulation.sampling`, and a library which must not import a
simulator, e.g. the PBPK library of pkpdsim, reads their support to bound a
fitted fraction. Its import loads only the standard library, neither
roadrunner nor the sampler; the formulas are read by sbmlsim-core
(`sbmlsim_core.sampling`), whose bindings `parse` and `support` import.
"""

import importlib
from dataclasses import dataclass
from types import ModuleType

__all__ = [
    "ARGUMENTS",
    "UNCERTAINTY_DIMENSION",
    "DistribFormula",
    "check_band",
    "parse",
    "support",
]

ARGUMENTS: dict[str, tuple[int, ...]] = {
    "normal": (2, 4),
    "lognormal": (2, 4),
    "uniform": (2,),
}
"""The distributions and their numbers of arguments; the last two of four are
the bounds of a truncation."""

UNCERTAINTY_DIMENSION = "uncertainty"
"""The id of the dimension of the draws of the fitted parameters of a model, see
`sbmlsim.simulation.sampling.uncertainty_dimension`."""


def _sampling() -> ModuleType:
    """Get the sampling of sbmlsim-core, `sbmlsim_core.sampling`."""
    from sbmlsim.engine import import_core

    return importlib.import_module(f"{import_core().__name__}.sampling")


@dataclass(frozen=True)
class DistribFormula:
    """A formula of a distribution of distrib.

    Attributes:
        name: the distribution, a key of `ARGUMENTS`.
        args: the arguments.
    """

    name: str
    args: tuple[float, ...]

    @property
    def bounds(self) -> tuple[float, float] | None:
        """The bounds of a truncated or uniform distribution, `None` without."""
        if self.name == "uniform" or len(self.args) == 4:
            return self.args[-2], self.args[-1]
        return None


def parse(formula: str) -> DistribFormula:
    """Parse a formula of a distribution.

    Args:
        formula: e.g. `normal(0.3, 0.05, 0.01, 0.6)`.

    Returns:
        The distribution and its arguments.

    Raises:
        ValueError: if the formula is no function of numbers, or no
            distribution of `ARGUMENTS` with a supported number of arguments.
    """
    parsed = _sampling().parse_distrib(formula)
    return DistribFormula(parsed["name"], tuple(parsed["args"]))


def support(formula: str) -> tuple[float, float]:
    """Get the support of a distribution: the values its draws can take.

    Args:
        formula: the formula of the distribution.

    Returns:
        The bounds of a truncated or uniform distribution; without bounds
        `normal` is unbounded and `lognormal` positive; a formula which
        `parse` refuses is unbounded (its values cannot be bounded).
    """
    low, high = _sampling().support(formula)
    return float(low), float(high)


def check_band(draws: int, quantiles: tuple[float, ...]) -> tuple[float, float]:
    """Check the draws and the quantiles of the bands of a run over the draws.

    The one check of `sbmlsim.experiment.draws.UncertaintySettings` and of the
    draws of the kind `simulate` (`sbmlsim.run.scan_kinds.DrawsSpec`), which
    checks a spec without importing the experiments.

    Args:
        draws: the number of draws.
        quantiles: the lower and the upper quantile of the bands.

    Returns:
        The quantiles as floats.

    Raises:
        ValueError: for less than two draws or quantiles which are not an
            increasing pair within `(0, 1)`.
    """
    if draws < 2:
        raise ValueError(f"A band needs at least two draws, not {draws}.")
    if len(quantiles) != 2:
        raise ValueError(f"A band has a lower and an upper quantile, not {quantiles}.")
    low, high = (float(q) for q in quantiles)
    if not 0.0 < low < high < 1.0:
        raise ValueError(
            f"The quantiles of a band are increasing within (0, 1), not {quantiles}."
        )
    return low, high
