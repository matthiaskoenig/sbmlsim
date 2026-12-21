"""Installation hints at the point an optional feature is used."""

from collections.abc import Generator
from contextlib import contextmanager


@contextmanager
def optional(extra: str, *packages: str) -> Generator[None]:
    """Explain how to install missing packages while preserving other import errors."""
    try:
        yield
    except ModuleNotFoundError as exc:
        if exc.name not in packages:
            raise
        raise ModuleNotFoundError(
            f"Install 'sbmlsim[{extra}]' to use {exc.name}.", name=exc.name
        ) from exc
