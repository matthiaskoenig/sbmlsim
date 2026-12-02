"""Virtual populations of a model whose distributions depend on knobs.

The distribution objects are light (pydantic only). The compiler names are
imported from `sbmlsim.population.compiler` on first use.
"""

from importlib import import_module
from typing import Any

from sbmlsim.population.distributions import (
    DEFAULT_BINS,
    KNOWN_SYMBOL,
    MAX_POPULATION_COORDINATES,
    SCORE_SYMBOL,
    Draw,
    LogNormal,
    Lookup,
    Measured,
    MultivariateNormal,
    MvnTable,
    Normal,
    Parameter,
)

_COMPILER = (
    "compile_population",
    "evaluate_population",
    "CompiledPopulation",
    "ScoreUse",
)

__all__ = [
    "DEFAULT_BINS",
    "KNOWN_SYMBOL",
    "MAX_POPULATION_COORDINATES",
    "SCORE_SYMBOL",
    "Draw",
    "Lookup",
    "LogNormal",
    "Measured",
    "MultivariateNormal",
    "MvnTable",
    "Normal",
    "Parameter",
    *_COMPILER,
]


def __getattr__(name: str) -> Any:
    """Give the names of the compiler, importing it on first use.

    Args:
        name: the attribute.

    Returns:
        The attribute of `sbmlsim.population.compiler`.

    Raises:
        AttributeError: for any other name.
    """
    if name in _COMPILER:
        return getattr(import_module("sbmlsim.population.compiler"), name)
    raise AttributeError(f"module 'sbmlsim.population' has no attribute '{name}'")
