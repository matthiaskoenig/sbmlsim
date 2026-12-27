"""Models.

Functions for model loading, model manipulation and settings on the integrator.
A model is described by its SBML, read from a file or given as a string.
"""

import logging
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path

from sbmlsim.model.model_resources import Source
from sbmlsim.serialization import relative_path
from sbmlsim.units import UnitsInformation

logger = logging.getLogger(__name__)


class AbstractModel:
    """Abstract base class to store a model in sbmlsim.

    Depending on the model language different subclasses are implemented.
    """

    class LanguageType(Enum):
        """Language types."""

        SBML = 1

    def __repr__(self) -> str:
        """Get string representation."""
        return f"{self.language_type.name}({self.source.source}, changes={len(self.changes)})"

    def __init__(
        self,
        source: str | Path | Source,
        sid: str | None = None,
        name: str | None = None,
        language: str | None = None,
        language_type: LanguageType | None = None,
        base_path: Path | None = None,
        changes: dict | None = None,
        selections: list[str] | None = None,
        parameters: Mapping[str, float] | None = None,
        clamps: Sequence[str] | None = None,
    ):
        """Initialize the model description.

        Args:
            source: path of the model, the SBML itself, or a resolved
                `Source`, e.g. the SBML of a loaded model with the path of its
                file, see `sbmlsim.model.model_sbml.description`.
            sid: id of the model.
            name: name of the model.
            language: language of the model, e.g. `sbml`.
            language_type: language of the model as `LanguageType`.
            base_path: directory a relative path is resolved against.
            changes: changes of the model, applied before the initialization
                of every simulation of it.
            selections: selections of the simulations.
            parameters: constant parameters which are added to the model, by
                their id and value, e.g. the parameters of the parameter
                table of a PEtab problem which are not entities of the model.
            clamps: the species a simulation can clamp, `[S]` for the
                concentration of the species `S` and `S` for its amount: the
                model gets the switch, the slope and the infusion of the
                clamp of each, see `sbmlsim.simulation.clamp`.
        """
        if not language and language_type is None:
            # SBML is the default language
            language_type = AbstractModel.LanguageType.SBML
        if language and language_type is not None:
            raise ValueError(
                "Either 'language' or 'language_type' can be set, but not both."
            )

        # parse language_type
        if language and isinstance(language, str):
            if "sbml" in language:
                language_type = AbstractModel.LanguageType.SBML
            else:
                raise ValueError(f"Unsupported model language: '{language}'")

        if language_type is None:
            raise ValueError("Either 'language' or 'language_type' is required.")
        self.sid = sid
        self.name = name
        self.language = language
        self.language_type: AbstractModel.LanguageType = language_type
        self.base_path = base_path
        self.source: Source = Source.from_source(source, base_dir=base_path)

        if changes is None:
            changes = {}
        self.changes = changes
        self.selections = selections
        self.parameters: dict[str, float] = dict(parameters or {})
        self.clamps: tuple[str, ...] = tuple(clamps or ())

        # normalize parameters at end of initialization

    def normalize(self, uinfo: UnitsInformation):
        """Normalize values to model units for all changes."""
        self.changes = UnitsInformation.normalize_changes(self.changes, uinfo=uinfo)

    def to_dict(self, relative_to: Path | None = None):
        """Convert to dictionary.

        Args:
            relative_to: the directory the paths are written relative to
                (`sbmlsim.serialization.relative_path`), `None` for the
                paths as they are.
        """
        return {
            "sid": self.sid,
            "name": self.name,
            "language": self.language_type,
            "language_type": self.language_type,
            "source": self.source.to_dict(relative_to),
            "base_path": (
                relative_path(self.base_path, relative_to)
                if self.base_path is not None
                else None
            ),
            "changes": self.changes,
            "selections": self.selections,
            "parameters": self.parameters,
            "clamps": list(self.clamps),
        }
