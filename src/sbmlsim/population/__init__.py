"""Virtual populations of a model whose distributions depend on knobs.

Every name is imported from its module on first use, so importing the package,
or its reserved symbols (`sbmlsim.population.symbols`, standard library only),
loads neither pydantic nor numpy: the distribution objects are
`sbmlsim.population.distributions` (pydantic), the compiler
`sbmlsim.population.compiler` (numpy and the parser of formulas).
"""

from importlib import import_module
from typing import Any

#: the module of every name of the package
_MODULES: dict[str, str] = {
    **dict.fromkeys(("KNOWN_SYMBOL", "SCORE_SYMBOL"), "symbols"),
    **dict.fromkeys(
        (
            "DEFAULT_BINS",
            "MAX_POPULATION_COORDINATES",
            "Draw",
            "LogNormal",
            "Lookup",
            "Measured",
            "MultivariateNormal",
            "MvnTable",
            "Normal",
            "Parameter",
        ),
        "distributions",
    ),
    **dict.fromkeys(
        ("compile_population", "evaluate_population", "CompiledPopulation", "ScoreUse"),
        "compiler",
    ),
}

__all__ = list(_MODULES)


def __getattr__(name: str) -> Any:
    """Give a name of the package, importing its module on first use.

    Args:
        name: the attribute.

    Returns:
        The attribute of its module of the package.

    Raises:
        AttributeError: for any other name.
    """
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module 'sbmlsim.population' has no attribute '{name}'")
    return getattr(import_module(f"sbmlsim.population.{module}"), name)


def __dir__() -> list[str]:
    """List the names of the package, which are imported on first use."""
    return list(__all__)
