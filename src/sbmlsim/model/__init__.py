"""Package for encoding models."""

from typing import Any

from .model import AbstractModel
from .model_sbml import SBMLIds, SBMLModel, load_model

__all__ = [
    "AbstractModel",
    "SBMLIds",
    "SBMLModel",
    "load_model",
]


def __getattr__(name: str) -> Any:
    """Get a deprecated name of the package, or name the migration of a removed one.

    Raises:
        AttributeError: for a name which the package does not have, with the
            migration of the model of roadrunner.
    """
    if name == "JitOptimization":
        from sbmlsim.engine import deprecated_name

        return deprecated_name(__name__, name)
    if name == "RoadrunnerSBMLModel":
        from sbmlsim.engine import COMPARE

        raise AttributeError(
            "`sbmlsim.model.RoadrunnerSBMLModel` was removed in sbmlsim 0.61.0: "
            "sbmlsim simulates with the engine core, load a model with "
            f"`sbmlsim.model.load_model`; roadrunner moved to {COMPARE}."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
