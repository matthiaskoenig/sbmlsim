"""A project of a subclass which overrides `run_experiments` with another signature."""

from pathlib import Path
from typing import Any

import tests.project_toy as project_toy
from sbmlsim.project import Project


class LegacyProject(Project):
    """A project whose `run_experiments` has its own signature and result."""

    def run_experiments(  # ty: ignore[incompatible-method-override]
        self, experiments: Any = None, output_dir: Path | None = None
    ) -> Path:
        """Fail: the run layer must call the base implementation."""
        raise AssertionError("the override of the subclass was called")


def __getattr__(name: str) -> Any:
    """Get `LEGACY`, the project of the package as a `LegacyProject`.

    It is made when it is asked for, of the project of the package then,
    which a test may replace: a copy at the import would keep the project of
    the test which imported the module first.
    """
    if name != "LEGACY":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    project = project_toy.PROJECT
    return LegacyProject(
        **{field: getattr(project, field) for field in type(project).model_fields}
    )
