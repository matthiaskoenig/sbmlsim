"""Model fields and formula references read by the native SBML parser."""

from collections.abc import Mapping
from typing import Any
from xml.etree import ElementTree

from sbmlutils.native import inspect_sbml

type ModelFields = Mapping[str, Any]


def model_fields(model: Any) -> ModelFields:
    """Accept an inspected model or a model object passed by an existing caller."""
    if isinstance(model, Mapping):
        return model
    from sbmlutils.io import write_sbml

    xml = write_sbml(model.getSBMLDocument())
    if xml is None:
        raise ValueError("The SBML document cannot be serialized.")
    return inspect_sbml(xml)


def entity_index(model: ModelFields) -> dict[str, dict[str, Any]]:
    """Index model entities, including the named references of reactions."""
    entities = {
        obj["id"]: obj
        for group in (
            "parameters",
            "compartments",
            "species",
            "reactions",
            "functions",
            "events",
        )
        for obj in model[group]
        if obj.get("id")
    }
    for reaction in model["reactions"]:
        for ref in (*reaction["reactants"], *reaction["products"]):
            if ref.get("id"):
                entities[ref["id"]] = ref
    return entities


def math_names(formula: str | None) -> set[str]:
    """Get the variables of a formula, excluding functions and units."""
    from sbmlsim_core.sbml import formula_mathml

    if not formula:
        return set()
    math = ElementTree.fromstring(formula_mathml(formula))
    calls = {node[0] for node in math.iterfind(".//{*}apply") if len(node)}
    return {
        (node.text or "").strip()
        for node in math.iterfind(".//{*}ci")
        if node not in calls
    }
