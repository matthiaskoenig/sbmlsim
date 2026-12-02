"""The population SBML of a population panel and the scores of its patients.

A population panel (`sbmlsim.panel.PopulationPanel`) draws its patients from
formulas of its knobs, the flags of its optional knobs and independent
standard normal scores (`sbmlsim.population.compiler.compile_population`).
The service and the bundle simulate the patients on one SBML, the population
SBML of `population_sbml`: the SBML of the variant as sbmlsim loads it with a
constant parameter (`dimensionless`) per

- score, `panel_score__<k>` (`SCORE_PREFIX`), 0;
- knob a formula reads, `panel_knob__<id>` (`KNOB_PREFIX`), its default;
- flag of an optional knob, `panel_known__<id>` (`KNOWN_PREFIX`), 0;
- draw, `panel_draw__<name>` (`sbmlsim.panel.DRAW_PREFIX`), without a value;

and an initial assignment of every draw, every target of the population and
every derived target of the simulation to its formula, written as MathML from
the parse tree of the formula (`sbmlsim.simulator.formula.formula_mathml`),
every number the double of its text, into the text of the SBML with the DOM
of the standard library (`sbmlsim.serve.augment`), which keeps every number of
the model as its text. A patient is the model with its scores, the numbers of
its knobs and its flags set before the initialization, so the engine computes
its draws and targets as the formulas of the compiler compute them: the same
operations in the same order, bitwise for arithmetic, comparisons and
`piecewise`, and within the ulps of the elementary functions (`exp`) of the
engine and of numpy. A draw reads no other draw (the compiler writes a
measured value out as its expression of knobs and scores), so the initial
assignments form no cycle.

The ids are never renamed: an id of the population which the model has
already is refused, so a curve of a draw is `panel_draw__<name>` whatever the
model (`sbmlsim.panel.PopulationPanel.run_panel`).

The scores of the patients are the design `random` of `design/1` of the seed
of the population (`population_scores`), `n` points of `k` standard normal
marginals, which sbmlsim-core draws from the stream of the seed
(`sbmlsim.simulation.sampling.designs.random`), so every reader of the panel
has the same patients.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from xml.dom import minidom

import libsbml
import numpy as np

from sbmlsim.panel import DRAW_PREFIX
from sbmlsim.panel_sbml import rule_variables
from sbmlsim.population.symbols import KNOWN_SYMBOL, SCORE_SYMBOL
from sbmlsim.serve.augment import (
    KEY_DIGITS,
    KNOB_PREFIX,
    check_target,
    children,
    elements,
    model_dom,
)
from sbmlsim.simulator.formula import MATHML_NS, compile_formula, formula_mathml

if TYPE_CHECKING:
    from sbmlsim.panel import PopulationPanel

__all__ = [
    "KNOWN_PREFIX",
    "SCORE_PREFIX",
    "PopulationModel",
    "population_sbml",
    "population_scores",
]

#: the prefix of the parameter of a score of a population, with its index
SCORE_PREFIX: Final = "panel_score__"
#: the prefix of the parameter of the flag of an optional knob, with its id
KNOWN_PREFIX: Final = "panel_known__"
#: the id of the dimension of the design of the scores
_DESIGN_ID: Final = "population"


@dataclass(frozen=True)
class PopulationModel:
    """The population SBML of a population panel on a variant, see the module.

    Attributes:
        sbml: the SBML.
        sha256: the sha256 of the text of the SBML in UTF-8.
        key: the model key, `<variant>-<the first KEY_DIGITS of sha256>`.
        scores: the parameter of every score, in the order of the scores.
        knobs: the parameter of every knob a formula reads, by the id of the
            knob, in the order of the knobs.
        known: the parameter of the flag of every optional knob a formula
            reads, by its symbol in the formulas, `known_<id>`.
        draws: the parameter of every draw, by its name, in the order of the
            draws.
    """

    sbml: str
    sha256: str
    key: str
    scores: tuple[str, ...]
    knobs: Mapping[str, str]
    known: Mapping[str, str]
    draws: Mapping[str, str]


def population_sbml(
    variant_sbml: str, panel: PopulationPanel, variant: str
) -> PopulationModel:
    """Get the population SBML of a population panel, see the module.

    Args:
        variant_sbml: the SBML of the variant as sbmlsim loads it
            (`sbmlsim.model.model_sbml.SBMLModel.sbml`, flattened).
        panel: the population panel.
        variant: the name of the variant, the start of the model key.

    Returns:
        The population SBML with the parameters it adds.

    Raises:
        ValueError: for SBML without a model, the errors of
            `PopulationPanel.compiled`, naming the panel and the id for an id
            of the population which the model has already, and naming the
            panel and the target for a target of the population or a derived
            target of its simulation which is no parameter and no compartment
            of the model or which an assignment or an algebraic rule gives
            the value of (`sbmlsim.panel_sbml.rule_variables`); the variable
            of a rate rule is a target, whose initial assignment is the start
            of its integration; and naming the panel, the target and the
            cycle, for a target which reads itself through the initial
            assignments and the assignment rules of the model.
    """
    compiled = panel.compiled()
    derived = panel.simulation.derived
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(variant_sbml)
    sbml_model: libsbml.Model | None = doc.getModel()
    if sbml_model is None:
        raise ValueError("The SBML of the model has no model.")

    formulas = [*compiled.draws.values(), *compiled.targets.values(), *derived.values()]
    read = {s for formula in formulas for s in compile_formula(formula).symbols}
    scores = tuple(f"{SCORE_PREFIX}{k}" for k in range(compiled.scores))
    knobs = {k.id: f"{KNOB_PREFIX}{k.id}" for k in panel.knobs if k.id in read}
    known = {KNOWN_SYMBOL.format(k): f"{KNOWN_PREFIX}{k}" for k in compiled.optional}
    draws = {name: f"{DRAW_PREFIX}{name}" for name in compiled.draws}
    for sid in (*scores, *knobs.values(), *known.values(), *draws.values()):
        if sbml_model.getElementBySId(sid) is not None:
            raise ValueError(
                f"The id '{sid}' of the population panel '{panel.id}' is an id of "
                f"the model; the ids of a population are never renamed, so the "
                f"model must not take them."
            )
    targets = {**compiled.targets, **derived}
    ruled = rule_variables(sbml_model)
    for target in targets:
        check_target(
            sbml_model,
            ruled,
            target,
            f"The target '{target}' of the population panel '{panel.id}'",
        )

    names = {
        **knobs,
        **known,
        **draws,
        **{SCORE_SYMBOL.format(k): sid for k, sid in enumerate(scores)},
    }
    defaults = compiled.defaults
    parameters: list[tuple[str, float | None]] = [
        *((sid, 0.0) for sid in scores),
        *((sid, float(defaults[knob])) for knob, sid in knobs.items()),
        *((sid, 0.0) for sid in known.values()),
        *((sid, None) for sid in draws.values()),
    ]
    assignments = [
        *((draws[name], formula) for name, formula in compiled.draws.items()),
        *targets.items(),
    ]
    reads = {
        sid: {names.get(s, s) for s in compile_formula(formula).symbols}
        for sid, formula in assignments
    }
    initial = _initial_reads(sbml_model, reads)
    for target in targets:
        cycle = _cycle(initial, target)
        if cycle is not None:
            raise ValueError(
                f"The target '{target}' of the population panel '{panel.id}' reads "
                f"itself through the initial assignments and assignment rules of "
                f"the model ({' -> '.join(cycle)}), so its initial assignment has "
                f"no value."
            )
    sbml = _augmented(
        variant_sbml,
        parameters,
        [(sid, formula_mathml(formula, names)) for sid, formula in assignments],
    )
    sha256 = hashlib.sha256(sbml.encode("utf-8")).hexdigest()
    return PopulationModel(
        sbml=sbml,
        sha256=sha256,
        key=f"{variant}-{sha256[:KEY_DIGITS]}",
        scores=scores,
        knobs=MappingProxyType(knobs),
        known=MappingProxyType(known),
        draws=MappingProxyType(draws),
    )


def _augmented(
    sbml: str,
    parameters: list[tuple[str, float | None]],
    assignments: list[tuple[str, str]],
) -> str:
    """Add constant parameters and initial assignments to the text of an SBML.

    Args:
        sbml: the SBML.
        parameters: the id and the value of every parameter, `None` for a
            parameter without a value; each is `dimensionless`.
        assignments: the symbol and the MathML of every initial assignment;
            the math of an initial assignment of the symbol in the model is
            replaced.

    Returns:
        The SBML.

    Raises:
        ValueError: for SBML without a model.
    """
    written = model_dom(sbml)
    written.add_parameters(parameters)
    dom = written.dom
    listed = written.list_of("listOfInitialAssignments")
    existing = {
        one.getAttribute("symbol"): one for one in children(listed, "initialAssignment")
    }
    for symbol, mathml in assignments:
        parsed = minidom.parseString(mathml).documentElement
        if parsed is None:  # pragma: no cover
            raise ValueError(f"The MathML '{mathml}' has no element.")
        math = dom.importNode(parsed, True)
        assignment = existing.get(symbol)
        if assignment is None:
            assignment = written.element("initialAssignment")
            assignment.setAttribute("symbol", symbol)
            listed.appendChild(assignment)
        else:
            for old in elements(assignment):
                if old.localName == "math" and old.namespaceURI == MATHML_NS:
                    assignment.removeChild(old)
        assignment.appendChild(math)
    # with the encoding of the text in its declaration, which SBML requires
    return dom.toxml(encoding="UTF-8").decode("utf-8")


def _names(ast: libsbml.ASTNode) -> set[str]:
    """Get the identifiers a math of libsbml reads."""
    found: set[str] = set()
    stack = [ast]
    while stack:
        node = stack.pop()
        if node.isName():
            found.add(node.getName())
        stack.extend(node.getChild(k) for k in range(node.getNumChildren()))
    return found


def _initial_reads(
    sbml_model: libsbml.Model, added: Mapping[str, set[str]]
) -> dict[str, set[str]]:
    """Get the identifiers every initial value of a model reads.

    Args:
        sbml_model: the model of the variant.
        added: the identifiers every initial assignment the population adds
            reads, by its symbol; it replaces an initial assignment of the
            model of the same symbol.

    Returns:
        The identifiers the initial assignment or the assignment rule of an
        entity reads, by the entity, with the ones of `added`.
    """
    reads: dict[str, set[str]] = {}
    for k in range(sbml_model.getNumInitialAssignments()):
        assignment: libsbml.InitialAssignment = sbml_model.getInitialAssignment(k)
        if assignment.isSetMath():
            reads[assignment.getSymbol()] = _names(assignment.getMath())
    for k in range(sbml_model.getNumRules()):
        rule: libsbml.Rule = sbml_model.getRule(k)
        if rule.isAssignment() and rule.isSetMath():
            reads[rule.getVariable()] = _names(rule.getMath())
    reads.update(added)
    return reads


def _cycle(reads: Mapping[str, set[str]], target: str) -> list[str] | None:
    """Find a cycle of the initial values of a model through a target.

    Args:
        reads: the identifiers every initial value reads, `_initial_reads`.
        target: the target.

    Returns:
        The identifiers of the cycle from the target back to it, `None` for
        a target whose initial value does not read itself.
    """
    seen: set[str] = set()
    stack = [(target, [target])]
    while stack:
        node, path = stack.pop()
        for read in sorted(reads.get(node, ())):
            if read == target:
                return [*path, target]
            if read not in seen:
                seen.add(read)
                stack.append((read, [*path, read]))
    return None


def population_scores(panel: PopulationPanel) -> np.ndarray:
    """Get the scores of the patients of a population panel, see the module.

    Args:
        panel: the population panel.

    Returns:
        The scores, `(n, k)`: the `n` points of the design `random` of the
        seed of the population over `k` standard normal marginals, the
        column of every score in its order.
    """
    from sbmlsim.simulation.sampling.designs import random
    from sbmlsim.simulation.sampling.distributions import Normal as SamplingNormal

    names = [f"{SCORE_PREFIX}{k}" for k in range(panel.compiled().scores)]
    dimension = random(
        {name: SamplingNormal(mean=0.0, sd=1.0) for name in names},
        panel.population.n,
        seed=panel.population.seed,
        id=_DESIGN_ID,
    )
    return np.column_stack(
        [np.asarray(dimension.values[name], dtype=float) for name in names]
    )
