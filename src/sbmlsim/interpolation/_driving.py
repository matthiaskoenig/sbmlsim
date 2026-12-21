"""Drive a model with interpolated data, directly or through comp.

The functions of this module implement `Interpolation.drive`,
`Interpolation.drive_comp` and `Interpolation.assignment_rules` of
`sbmlsim.interpolation`, which document the behaviour.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from sbmlutils.native import (
    RustDocument,
    inspect_sbml,
    open_document,
    validate_document,
)
from sbmlutils.validation import ValidationOptions

from sbmlsim.engine import core_module

if TYPE_CHECKING:
    from sbmlsim.interpolation._core import Interpolator

logger = logging.getLogger(__name__)
_OPTIONS = ValidationOptions(units_consistency=False)
type Source = Path | str | RustDocument


def check_sid(sid: str, what: str) -> None:
    """Check that a name used as an id is an SBML id.

    Args:
        sid: the name
        what: what the name is, for the message, e.g. "Column"

    Raises:
        ValueError: if the name is not an SBML id
    """
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", sid):
        raise ValueError(f"{what} '{sid}' is not an SBML id.")


def resolve_targets(
    interpolators: Sequence[Interpolator],
    xid: str,
    targets: Mapping[str, str] | None,
) -> dict[str, Interpolator]:
    """Map the id of every driven element to the interpolator of its column.

    Args:
        interpolators: the interpolators of the columns
        xid: the name of x
        targets: column to the id it drives, `None` for every column driving
            the element of its own id

    Returns:
        the id of every driven element to the interpolator of its column

    Raises:
        ValueError: for a column which is not in the data or is x, for two
            columns driving one id, for an id which is not an SBML id
    """
    by_column = {interpolator.yid: interpolator for interpolator in interpolators}
    if targets is None:
        targets = {column: column for column in by_column}
    driven: dict[str, Interpolator] = {}
    for column, target in targets.items():
        if column == xid:
            raise ValueError(
                f"'{column}' is x of the interpolation, it drives nothing."
            )
        if column not in by_column:
            raise ValueError(
                f"The data has no column '{column}', its columns are "
                f"{', '.join(repr(c) for c in by_column)}."
            )
        check_sid(target, "Target")
        if target in driven:
            raise ValueError(
                f"'{target}' is driven by two columns, '{driven[target].yid}' and "
                f"'{column}'."
            )
        driven[target] = by_column[column]
    return driven


def _source_path(source: Source) -> Path | None:
    """Get the file of a source when supplied."""
    if isinstance(source, Path) or (
        isinstance(source, str) and not source.lstrip().startswith("<")
    ):
        return Path(source).resolve()
    return None


def _drive(
    source: Source,
    driven: Mapping[str, Interpolator],
    xid: str,
    filepath: Path | None,
    *,
    compose: bool,
    reference: str | None = None,
    sources: dict[str, Path] | None = None,
) -> RustDocument:
    """Apply one native edit and validate the resulting Level 3 snapshot."""
    original = open_document(source) if isinstance(source, (str, Path)) else source
    rules = [(sid, interpolator.formula()) for sid, interpolator in driven.items()]
    xml, removed = core_module("sbml").drive(
        original.xml, rules, xid, compose, reference
    )
    doc = open_document(xml)
    if not compose:
        for sid in removed:
            logger.info(
                "The initial assignment of '%s' is removed, the interpolation of "
                "'%s' determines it.",
                sid,
                driven[sid].yid,
            )
    if compose or inspect_sbml(doc, summary=True)["level"] == 3:
        report = validate_document(doc, sources=sources, validation_options=_OPTIONS)
        for finding in report["findings"]:
            logger.warning("%s", finding)
    if filepath is not None:
        Path(filepath).write_text(doc.xml, encoding="utf-8")
    return doc


def drive(
    source: Source,
    interpolators: Sequence[Interpolator],
    xid: str,
    targets: Mapping[str, str] | None,
    filepath: Path | None,
) -> RustDocument:
    """Drive the model directly, keeping the source snapshot intact."""
    driven = resolve_targets(interpolators, xid, targets)
    return _drive(source, driven, xid, filepath, compose=False)


def drive_comp(
    source: Source,
    interpolators: Sequence[Interpolator],
    xid: str,
    targets: Mapping[str, str] | None,
    filepath: Path | None,
    embed: bool,
) -> RustDocument:
    """Drive through a comp model, by reference or embedded definition."""
    driven = resolve_targets(interpolators, xid, targets)
    if embed:
        return _drive(source, driven, xid, filepath, compose=True)
    source_path = _source_path(source)
    if source_path is None:
        raise ValueError(
            "An SBML string or a document is no file a comp model can reference; "
            "write it to a file or pass embed=True."
        )
    reference = source_path.as_posix()
    if filepath is not None:
        # Keep the absolute name for files on different Windows drives.
        with contextlib.suppress(ValueError):
            reference = Path(
                os.path.relpath(source_path, Path(filepath).resolve().parent)
            ).as_posix()
    return _drive(
        source,
        driven,
        xid,
        filepath,
        compose=True,
        reference=reference,
        sources={reference: source_path},
    )
