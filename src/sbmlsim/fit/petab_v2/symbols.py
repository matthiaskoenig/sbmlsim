"""Translate the selections into the math of PEtab v2.

`sbmlsim` names an observable and the target of a change with a selection,
where `S1` is the amount of a species and `[S1]` its concentration.
PEtab has no selections: an observable is a math expression over the entities
of the model and the target of a condition is the identifier of an entity, and
what the identifier of a species means is decided by the model:

- `hasOnlySubstanceUnits=true`, i.e. an amount based species, is an amount,
- `hasOnlySubstanceUnits=false`, i.e. a concentration based species, is a
  concentration,

for the math of the observables (PEtab v2, observable table) and for the value
a condition assigns (PEtab v2, reinitialization semantics). Dropping the
brackets of a selection is therefore only right when the two agree, and this
module converts between them instead: the concentration of an amount based
species is `S1 / compartment` and the amount of a concentration based species
is `S1 * compartment`.
"""

import logging
import re
from typing import Any

from sbmlsim._inspection import entity_index, model_fields

logger = logging.getLogger(__name__)

#: a selection of a concentration, i.e. `[S1]`
CONCENTRATION = re.compile(r"^\[(?P<sid>.+)\]$")


def split_selection(selection: str) -> tuple[str, bool]:
    """Split a selection into the entity and whether it is a concentration.

    Args:
        selection: selection, e.g. `[S1]` or `S1`.

    Returns:
        The identifier of the entity and whether the selection is the
        concentration of a species.
    """
    match = CONCENTRATION.match(selection)
    if match:
        return match.group("sid"), True
    return selection, False


def _species(sbml_model: Any, sid: str) -> Any | None:
    """Get the species of the model, `None` if the entity is not a species."""
    if sbml_model is None:
        return None
    return next(
        (sp for sp in model_fields(sbml_model)["species"] if sp["id"] == sid), None
    )


def observable_formula(selection: str, sbml_model: Any = None) -> str:
    """Get the PEtab math expression of a selection.

    Args:
        selection: selection, e.g. `[S1]` or `Aurine`.
        sbml_model: inspected SBML model of the problem. Without it the brackets are
            dropped, which is right when the selection and the model agree on
            amount and concentration.

    Returns:
        The expression which has the value of the selection, i.e. the
        identifier of the entity or the identifier scaled by its compartment.
    """
    sid, is_concentration = split_selection(selection)
    species = _species(sbml_model, sid)
    if species is None:
        # a parameter, a compartment or a reaction, which has one value
        return sid

    amount_based = bool(species["has_only_substance_units"])
    compartment = species["compartment"]
    if is_concentration and amount_based:
        # the model says amount, the fit wants the concentration
        return f"{sid} / {compartment}"
    if not is_concentration and not amount_based:
        # the model says concentration, the fit wants the amount
        return f"{sid} * {compartment}"
    return sid


def condition_target(selection: str, sbml_model: Any = None) -> str:
    """Get the target of a condition of a change of `sbmlsim`.

    The target of a condition is an identifier and not an expression, so a
    change whose selection means something else than the identifier does in the
    model cannot be written.

    Args:
        selection: selection which the change applies to.
        sbml_model: inspected SBML model of the problem.

    Returns:
        The identifier of the entity the condition changes.

    Raises:
        ValueError: if the change is the concentration of an amount based
            species or the amount of a concentration based species, which PEtab
            cannot assign.
    """
    sid, is_concentration = split_selection(selection)
    species = _species(sbml_model, sid)
    if species is None:
        return sid

    amount_based = bool(species["has_only_substance_units"])
    if is_concentration and amount_based:
        raise ValueError(
            f"The change '{selection}' sets the concentration of the amount "
            f"based species '{sid}' (hasOnlySubstanceUnits=true). A condition of "
            f"PEtab assigns the amount of such a species, i.e. the change has no "
            f"PEtab representation; change the amount, or the species."
        )
    if not is_concentration and not amount_based:
        raise ValueError(
            f"The change '{selection}' sets the amount of the concentration "
            f"based species '{sid}' (hasOnlySubstanceUnits=false). A condition of "
            f"PEtab assigns the concentration of such a species, i.e. the change "
            f"has no PEtab representation; change the concentration, or the "
            f"species."
        )
    return sid


def selection_of_formula(formula: str, sbml_model: Any = None) -> str:
    """Get the selection of a PEtab math expression.

    This is the way back for a problem which does not carry the `sbmlsim`
    extension, i.e. a problem of another tool. Only an expression which is the
    identifier of an entity is a selection.

    Args:
        formula: the `observableFormula` of an observable.
        sbml_model: inspected SBML model of the problem.

    Returns:
        The selection which has the value of the expression.

    Raises:
        ValueError: if the expression is not the identifier of an entity, i.e.
            an observable which is a formula over several entities.
    """
    sid = formula.strip()
    if not sid.isidentifier():
        raise ValueError(
            f"The observable formula '{formula}' is not the identifier of an "
            f"entity of the model. `sbmlsim` observes the entities of a model, "
            f"an observable which is a formula is not supported."
        )
    species = _species(sbml_model, sid)
    if species is not None and not species["has_only_substance_units"]:
        # a concentration based species is its concentration in the math of
        # SBML, which a selection names with brackets
        return f"[{sid}]"
    return sid


#: an identifier of the math of PEtab
IDENTIFIER = re.compile(r"(?<![\w\[])([A-Za-z_]\w*)(?![\w\]])")


def selection_of_target(target: str, sbml_model: Any = None) -> str:
    """Get the selection of the target of a condition of PEtab.

    The target of a condition means what the model means: the concentration
    of a concentration based species, the amount of an amount based one.

    Args:
        target: the `targetId` of a change of a condition.
        sbml_model: inspected SBML model of the problem.

    Returns:
        The selection, `[S]` for a concentration based species.
    """
    species = _species(sbml_model, target)
    if species is not None and not species["has_only_substance_units"]:
        return f"[{target}]"
    return target


def selections_of_formula(formula: str, sbml_model: Any = None) -> str:
    """Get a formula of PEtab in the selections.

    Every identifier of a concentration based species becomes its
    concentration `[S]`, which is what the identifier means in the math of the
    model and of PEtab; the other identifiers stay.

    Args:
        formula: a math expression of PEtab, e.g. a `targetValue`.
        sbml_model: inspected SBML model of the problem.

    Returns:
        The formula, see `sbmlsim.simulator.formula`.
    """
    return IDENTIFIER.sub(
        lambda m: selection_of_target(m.group(1), sbml_model), formula
    )


def is_entity(formula: str, sbml_model: Any = None) -> bool:
    """Check whether a formula is an entity of the model rather than math.

    Args:
        formula: the `observableFormula` of an observable.
        sbml_model: inspected SBML model of the problem.

    Returns:
        Whether the formula is the identifier of an entity, i.e. whether the
        fit observes a selection rather than a formula, see
        `sbmlsim.fit.objects.ObservableModel`.
    """
    sid = formula.strip()
    if not sid.isidentifier():
        return False
    if sbml_model is None:
        return True
    return sid in entity_index(model_fields(sbml_model))


#: a selection in a formula, i.e. `[S]` or an identifier
_SELECTION = re.compile(r"\[([A-Za-z_]\w*)\]|(?<![\w\[])([A-Za-z_]\w*)(?![\w\]])")


def formula_of_selections(formula: str, sbml_model: Any = None) -> str:
    """Get the math of PEtab of a formula of the selections.

    The way back of `selections_of_formula`: every selection of a species
    which means something else than its identifier in the model is the
    identifier scaled by its compartment, see `observable_formula`.

    Args:
        formula: a formula of selections, see `sbmlsim.simulator.formula`.
        sbml_model: inspected SBML model of the problem.

    Returns:
        The math expression of PEtab.
    """

    def replace(match: re.Match[str]) -> str:
        concentration, identifier = match.groups()
        selection = f"[{concentration}]" if concentration else identifier
        expression = observable_formula(selection, sbml_model)
        return expression if expression.isidentifier() else f"({expression})"

    return _SELECTION.sub(replace, formula)
