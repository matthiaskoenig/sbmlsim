"""sbmlsim package."""

from pathlib import Path

__author__ = "Matthias Koenig"
__version__ = "0.63.0"


BASE_PATH = Path(__file__).parent
RESOURCES_DIR = BASE_PATH / "resources"

# the quantities of the unit registry of the package
from sbmlsim.units import Q  # noqa: E402

__all__ = ["BASE_PATH", "RESOURCES_DIR", "Q"]
