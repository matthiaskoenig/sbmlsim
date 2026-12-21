"""Constants and target checks shared by variant and population SBML exports."""

from collections.abc import Mapping
from typing import Any, Final

from sbmlsim._inspection import ModelFields

__all__ = ["KEY_DIGITS", "KNOB_PREFIX", "check_target"]

#: the prefix of the parameter of a knob which a formula reads, of a derived
#: target of a bundle (`sbmlsim.serve.export`) or of a population
#: (`sbmlsim.serve.population`)
KNOB_PREFIX: Final = "panel_knob__"
#: the length of the hash in the key of a model of derived targets or of a
#: population
KEY_DIGITS: Final = 12


def check_target(
    sbml_model: ModelFields, ruled: Mapping[str, str], target: str, subject: str
) -> dict[str, Any]:
    """Check that an initial assignment of a panel gives the value of a target.

    A target of an initial assignment a panel adds (a derived target of a
    bundle, a target of a population) is a parameter or a compartment of the
    model which no assignment or algebraic rule gives the value of; the
    variable of a rate rule is a target, whose initial assignment is the start
    of its integration.

    Args:
        sbml_model: the model.
        ruled: the variables of the rules of the model,
            `sbmlsim.panel_sbml.rule_variables`.
        target: the id of the target.
        subject: the target in the message of a refusal, e.g. "The derived
            target 'x' of the panel 'p'".

    Returns:
        The parameter or the compartment.

    Raises:
        ValueError: starting with `subject`, for a target which is no
            parameter and no compartment of the model or which a rule of
            `ruled` gives the value of.
    """
    element = next(
        (
            e
            for group in ("parameters", "compartments")
            for e in sbml_model[group]
            if e["id"] == target
        ),
        None,
    )
    if element is None:
        raise ValueError(
            f"{subject} is no parameter and no compartment of the model, so no "
            f"initial assignment sets it."
        )
    kind = ruled.get(target)
    if kind is not None:
        raise ValueError(
            f"{subject} is set by an {kind} of the model, so its initial assignment "
            f"is not its value."
        )
    return element
