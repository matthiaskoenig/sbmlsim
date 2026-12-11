"""The SBML of a model compiled to WebAssembly with sbmlsim-core.

The compiler of sbmlsim-core (`sbmlsim_core.compile_sbml`, the python package
`sbmlsim-core`) reads SBML core of every level, flat and without a required
package. `prepare_sbml` brings a model there as sbmlsim simulates it: a
hierarchical model is flattened (`comp`, by sbmlsim-core), the uncertainties of `distrib` (the distributions
of the fitted parameters which a factory writes into a model) are stripped,
since they are metadata of the parameters and change no simulation, with the
DOM of the standard library, which keeps every number of the model as its
text (`_without_namespaces`), so the page simulates the SBML the service
simulates to the bit. A draw of a distribution function of `distrib` in an
initial assignment (e.g. `k = normal(1, 0.1)`) is compiled by sbmlsim-core,
which draws it from the seed of a request, the seed of its point of the run
of a panel or of the experiment of a live figure as the service draws it; a
math elsewhere which uses one, a function definition an initial assignment
calls among them, would change a simulation or is no draw sbmlsim-core reads,
so such a model is refused, naming the element.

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
from xml.dom import minidom

import libsbml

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
#: the URL of the csymbols of the distribution functions of `distrib`
_DISTRIB_SYMBOLS: Final = "http://www.sbml.org/sbml/symbols/distrib/"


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


def _element_name(element: libsbml.SBase) -> str:
    """Get the type and the id of an element, its target or its nearest parent with one."""
    kind = element.getElementName()
    for getter in ("getVariable", "getSymbol"):
        target = getattr(element, getter, None)
        if target is not None and target():
            return f"{kind} of '{target()}'"
    while element is not None:
        if element.isSetIdAttribute() and element.getIdAttribute():
            owner = element.getElementName()
            name = f"{owner} '{element.getIdAttribute()}'"
            return name if owner == kind else f"{kind} of {name}"
        element = element.getParentSBMLObject()
    return kind


def _in_distrib(element: libsbml.SBase | None) -> bool:
    """Check whether an element is one of `distrib` or inside one."""
    while element is not None:
        if element.getPackageName() == "distrib":
            return True
        element = element.getParentSBMLObject()
    return False


def _distrib_functions(doc: libsbml.SBMLDocument) -> list[str]:
    """Get the elements outside an initial assignment whose math draws from `distrib`.

    A draw in an initial assignment is compiled by sbmlsim-core, which draws it
    from the seed of a request, as the service draws it; a draw anywhere else
    would change the simulation at every step and is refused.
    """
    found = []
    elements: libsbml.SBaseList = doc.getListOfAllElements()
    for index in range(elements.getSize()):
        element: libsbml.SBase = elements.get(index)
        is_set = getattr(element, "isSetMath", None)
        if (
            is_set is None
            or not is_set()
            or _in_distrib(element)
            or element.getTypeCode() == libsbml.SBML_INITIAL_ASSIGNMENT
        ):
            continue
        mathml = libsbml.writeMathMLToString(element.getMath()) or ""  # ty: ignore[missing-attribute]
        position = mathml.find(_DISTRIB_SYMBOLS)
        if position >= 0:
            function = mathml[position + len(_DISTRIB_SYMBOLS) :].split('"', 1)[0]
            found.append(f"{_element_name(element)} ({function})")
    return found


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
        WebAppError: if libsbml cannot read, flatten or convert the model, or
            if a math outside an initial assignment uses a distribution
            function of `distrib`.
    """
    try:
        sbml, _ = _flat(sbml, "model", None, base_path)
    except ValueError as err:
        raise WebAppError(str(err)) from err
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml)
    if doc.getModel() is None:
        raise WebAppError("libsbml cannot read the model.")
    used = _distrib_functions(doc)
    if used:
        raise WebAppError(
            "A math of the model outside an initial assignment uses a distribution "
            f"function of distrib, which would change its simulation: {', '.join(used)}."
        )
    uris = {
        doc.getPlugin(index).getURI()
        for index in range(doc.getNumPlugins())
        if "/distrib/" in doc.getPlugin(index).getURI()
    }
    return _without_namespaces(sbml, uris) if uris else sbml


def _without_namespaces(sbml: str, uris: set[str]) -> str:
    """Get an SBML without the elements and attributes of the namespaces of packages.

    The text is edited with the DOM of the standard library, which keeps every
    other text of the SBML as it is, every number its digits: libsbml writes a
    double with 15 significant digits, so a model it wrote again would not be
    the model the service simulates, e.g. the 17 digits of the population SBML
    of a population panel (`sbmlsim.serve.population.population_sbml`).

    Args:
        sbml: the SBML.
        uris: the namespaces of the packages to strip, e.g. of `distrib`.

    Returns:
        The SBML without the elements of these namespaces, their attributes
        (`distrib:required` among them) and the declarations of their prefixes.
    """
    dom = minidom.parseString(sbml)
    root = dom.documentElement
    assert root is not None  # a document which parsed has its element
    stack: list[minidom.Element] = [root]
    while stack:
        element = stack.pop()
        for name, value in list(element.attributes.items()):
            attribute = element.getAttributeNode(name)
            namespace = None if attribute is None else attribute.namespaceURI
            if namespace in uris or (name.startswith("xmlns:") and value in uris):
                element.removeAttribute(name)
        for node in list(element.childNodes):
            if node.nodeType != node.ELEMENT_NODE:
                continue
            assert isinstance(node, minidom.Element)
            if node.namespaceURI in uris:
                element.removeChild(node).unlink()
            else:
                stack.append(node)
    return dom.toxml(encoding="UTF-8").decode("utf-8")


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
