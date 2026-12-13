"""The source of a model, a file or the SBML itself."""

from dataclasses import dataclass
from pathlib import Path

from sbmlsim.serialization import relative_path


@dataclass
class Source:
    """Class for keeping track of the resolved sources."""

    source: str
    path: Path | None = None  # if source is a path
    content: str | None = None  # if source is the SBML itself

    def is_content(self) -> bool:
        """Check if the source is Content."""
        return self.content is not None

    def to_dict(self, relative_to: Path | None = None) -> dict[str, str | None]:
        """Convert to dict.

        Used for serialization. The content of a source with a file is the
        SBML of the file as it was loaded, see
        `sbmlsim.model.model_sbml.description`, which the path refers to.

        Args:
            relative_to: the directory the paths are written relative to
                (`sbmlsim.serialization.relative_path`), `None` for the
                paths as they are.
        """
        if self.path is None:
            return {"source": str(self.source), "path": None, "content": self.content}
        path = relative_path(self.path, relative_to)
        return {"source": path, "path": path, "content": None}

    @classmethod
    def from_source(
        cls, source: Source | str | Path, base_dir: Path | None = None
    ) -> Source:
        """Resolve the source string.

        Args:
            source: path of the model or the SBML itself.
            base_dir: directory a relative path is resolved against, the
                current working directory by default.

        Returns:
            The resolved source.

        Raises:
            OSError: if the path of the source does not exist.
        """
        if isinstance(source, Source):
            return source

        path: Path | None = None
        content: str | None = None

        if isinstance(source, str) and source.lstrip().startswith("<"):
            # the SBML itself
            content = source

        # is path
        if content is None:
            # without a base_dir the current working directory is the base
            path = Path(base_dir) / Path(source) if base_dir else Path(source)
            path = path.resolve()
            if not path.exists():
                raise OSError(
                    f"Path '{path}' for model source '{source}' does not exist."
                )

        return Source(str(source), path, content)
