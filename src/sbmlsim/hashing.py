"""The hashes which identify a run, a scan or a file.

A hash of this module is persisted and compared across runs, e.g. the
`spec_hash` of the run layer in `run.json`, the hash of a scan in a planned
spec and the checksums of a provenance, so its serialization never changes.
The module imports only the standard library.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

#: a line of the SBML of a model with a date of its model history
HISTORY_DATE = re.compile(r"<dcterms:(created|modified)\b|<dcterms:W3CDTF>")


def without_history_dates(sbml: str) -> list[str]:
    """Get the lines of an SBML without the dates of its model history.

    A factory writes the dates of its run into the model history, so a rebuild
    of an unchanged model differs from the model only in these lines. The one
    rule of `Project.changed_outputs` and of the key of a population model.

    Args:
        sbml: the text of the SBML.

    Returns:
        The lines which carry no date of the history.
    """
    return [line for line in sbml.splitlines() if not HISTORY_DATE.search(line)]


def sbml_content_sha256(sbml: str) -> str:
    """Get the sha256 of the content of an SBML without its history dates.

    Args:
        sbml: the text of the SBML.

    Returns:
        The hexadecimal digest, equal for texts which differ only in the dates
        of their model history.
    """
    text = "\n".join(without_history_dates(sbml))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json_sha256(
    value: Any, default: Callable[[Any], Any] | None = None
) -> str:
    """Get the sha256 of the canonical JSON of a value.

    The canonical JSON has sorted keys, no whitespace (`separators=(",",
    ":")`), escapes every character which is not ASCII (`ensure_ascii`, the
    default of `json.dumps`) and writes `NaN` and the infinities as
    `NaN`/`Infinity`; it is encoded as UTF-8.

    Args:
        value: the value, of the types `json.dumps` writes.
        default: converts a value of another type, see `json.dumps`.

    Returns:
        The hexadecimal digest.
    """
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Get the sha256 of the bytes of a file.

    Args:
        path: the file.

    Returns:
        The hexadecimal digest.
    """
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
