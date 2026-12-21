"""The SBML of a model compiled to WebAssembly with sbmlsim-core.

The compiler of sbmlsim-core (`sbmlsim_core.compile_sbml`, the python package
`sbmlsim-core`) reads SBML core of every level, flat and without a required
package. `prepare_sbml` flattens hierarchical models using sbmlsim-core
and removes `distrib` uncertainties while preserving the original numeric
text. These uncertainties describe fitted parameters and do not affect
the simulation.

A distribution draw in an initial assignment (e.g. `k = normal(1, 0.1)`)
uses the same seed as the service. The compiler cannot reproduce draws in
other expressions, including functions called by initial assignments.
Preparation rejects those models and names the affected elements.

`compile_sbml` compiles the prepared model into `model.wasm` and its
description `model.json` (the contract `model/2` of sbmlsim-core), which
`write_compiled` writes into a directory, the layout of `sbmlsim-core compile`
which the JavaScript host loads. The compiled model is deterministic: the same
SBML and the same release of sbmlsim-core give the same bytes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from sbmlsim_core.sbml import strip_distrib
from sbmlutils.native import inspect_sbml

from sbmlsim.model.model_sbml import _flat
from sbmlsim.units import sbml_unit_kinds

__all__ = [
    "DESCRIPTION_FILE",
    "WASM_FILE",
    "CompiledModel",
    "WebAppError",
    "compile_sbml",
    "prepare_sbml",
    "write_compiled",
]

#: the module of a compiled model in its directory
WASM_FILE: Final = "model.wasm"
#: the description of a compiled model in its directory
DESCRIPTION_FILE: Final = "model.json"


class WebAppError(ValueError):
    """A model or a project the web app cannot be written of."""


@dataclass(frozen=True)
class CompiledModel:
    """A model compiled by sbmlsim-core.

    Attributes:
        wasm: the bytes of `model.wasm`.
        description: the text of `model.json`, its description `model/2`.
    """

    wasm: bytes
    description: str


def prepare_sbml(sbml: str, *, base_path: Path | None = None) -> str:
    """Prepare the SBML of a model for the compiler of sbmlsim-core.

    Args:
        sbml: the SBML of the model.
        base_path: the directory the external models of a hierarchical model
            are relative to, the current directory without.

    Returns:
        The SBML flattened and without `distrib`, in its level and version,
        see the module.

    Raises:
        WebAppError: if the compiler cannot read, flatten or convert the model, or
            if a math outside an initial assignment uses a distribution
            function of `distrib`.
    """
    try:
        sbml, _ = _flat(sbml, "model", None, base_path)
    except ValueError as err:
        raise WebAppError(str(err)) from err
    try:
        inspect_sbml(sbml, summary=True)
    except ValueError as exc:
        raise WebAppError("Cannot read the SBML model.") from exc
    if "/distrib/" not in sbml:
        return sbml
    try:
        return strip_distrib(sbml)
    except ValueError as exc:
        raise WebAppError(str(exc)) from exc


def compile_sbml(sbml: str, *, base_path: Path | None = None) -> CompiledModel:
    """Compile a model with sbmlsim-core after preparing it, see the module.

    Args:
        sbml: the SBML of the model.
        base_path: the directory of the external models of a hierarchical
            model, see `prepare_sbml`.

    Returns:
        The compiled model.

    Raises:
        WebAppError: if the model cannot be prepared or compiled, with the
            message of the compiler, which names the feature it refuses.
    """
    import sbmlsim_core

    prepared = prepare_sbml(sbml, base_path=base_path)
    try:
        compiled = sbmlsim_core.compile_sbml(sbml_unit_kinds(prepared))
    except sbmlsim_core.CompileError as err:
        raise WebAppError(f"sbmlsim-core cannot compile the model: {err}") from err
    description = json.dumps(
        compiled.description, indent=1, ensure_ascii=False, allow_nan=False
    )
    return CompiledModel(wasm=compiled.wasm, description=f"{description}\n")


def write_compiled(compiled: CompiledModel, directory: Path) -> Path:
    """Write a compiled model into a directory, `model.wasm` and `model.json`.

    Args:
        compiled: the compiled model.
        directory: the directory, created if it does not exist.

    Returns:
        The directory.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / WASM_FILE).write_bytes(compiled.wasm)
    (directory / DESCRIPTION_FILE).write_text(compiled.description, encoding="utf-8")
    return directory
