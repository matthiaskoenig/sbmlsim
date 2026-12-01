"""Package for simulator."""

from sbmlsim.engine import (
    UnsupportedModelError,
    import_amici,  # noqa: F401, removed, raises with its migration
    import_copasi,  # noqa: F401, removed, raises with its migration
    import_core,
)
from sbmlsim.model.model_sbml import IntegratorSettings

from .simulator import ScanError, Simulator

__all__ = [
    "IntegratorSettings",
    "ScanError",
    "Simulator",
    "UnsupportedModelError",
    "import_core",
]


def __getattr__(name: str) -> object:
    """Get a deprecated name of the package with a `FutureWarning`.

    `Engine`, `DEFAULT_ENGINE` and `resolve_engine` are the deprecated names
    of `sbmlsim.engine`.

    Raises:
        AttributeError: for a name which the package does not have.
    """
    from sbmlsim.engine import deprecated_name

    return deprecated_name(__name__, name)
