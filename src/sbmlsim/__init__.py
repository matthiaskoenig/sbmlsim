"""sbmlsim package."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

__author__ = "Matthias Koenig"
__version__ = "0.86.0"


BASE_PATH = Path(__file__).parent
RESOURCES_DIR = BASE_PATH / "resources"

if TYPE_CHECKING:
    from sbmlsim.units import Q


def __getattr__(name: str) -> Any:
    """Load the unit registry only when the caller uses quantities."""
    if name != "Q":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from sbmlsim.units import Q

    globals()[name] = Q
    return Q


__all__ = ["BASE_PATH", "RESOURCES_DIR", "Q"]
