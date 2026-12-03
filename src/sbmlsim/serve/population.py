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

A run of the service is one value of the scan
(`sbmlsim.serve.runner.PanelRunner.population`): the state of the knobs
(`population_state`, an optional knob left out or `None` unknown), the
patients one dimension of their scores on the warm model of the population
SBML, the scalars of every patient computed from the selections they read at
the output rows (`scalar_times`) and the draws at the first row
(`population_scalars`), each in its derived unit, which a later scalar reads,
and then delivered in its declared unit by the factor of `scalar_units`
(`PopulationResult`).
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

from sbmlsim.hashing import sbml_content_sha256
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
from sbmlsim.simulator.formula import (
    MATHML_NS,
    ScalarScope,
    compile_formula,
    formula_mathml,
    reduce_formula,
    scalar_values,
)

if TYPE_CHECKING:
    from sbmlsim.model.model_sbml import SBMLModel
    from sbmlsim.panel import Knob, PopulationPanel
    from sbmlsim.serve.runner import DeliveredUnit

__all__ = [
    "KNOWN_PREFIX",
    "SCORE_PREFIX",
    "PopulationModel",
    "PopulationResult",
    "PopulationState",
    "population_sbml",
    "population_scalars",
    "population_scores",
    "population_state",
    "scalar_times",
    "scalar_units",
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
        key: the model key, `<variant>-<the first KEY_DIGITS of the sha256 of the SBML without the
            dates of its model history>`.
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
    # the key names the content, so a rebuild which only dates its history keeps it
    content = sbml_content_sha256(sbml)
    return PopulationModel(
        sbml=sbml,
        sha256=sha256,
        key=f"{variant}-{content[:KEY_DIGITS]}",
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
    return written.text()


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


@dataclass(frozen=True)
class PopulationState:
    """The state of the knobs of a run of a population, see `population_state`.

    Attributes:
        numbers: the number of every knob by its id, in the unit of the knob:
            the knob of the scan at the value of the run, a knob of a value
            its value and every other knob its default, an unknown optional
            knob among them.
        known: the flag of every optional knob by its id, 1 for a knob whose
            value is given and 0 for an unknown one.
    """

    numbers: Mapping[str, float]
    known: Mapping[str, float]


def population_state(
    panel: PopulationPanel, values: Mapping[str, float | None], scan: float
) -> PopulationState:
    """Get the state of the knobs of a run of a population at a value of its scan.

    A knob which is left out takes its default, and an optional knob which
    is left out or `None` is unknown: its flag is 0 and the formulas read its
    default. It is a check of a request, which needs no model, so a service
    refuses a request before anything is loaded or answered from a cache.

    Args:
        panel: the population panel.
        values: the value of a knob by its id, in the unit of the knob, `None`
            for an optional knob which is unknown.
        scan: the value of the knob of the scan, one of `scan.values`.

    Returns:
        The state.

    Raises:
        sbmlsim.serve.runner.UnknownKnob: naming the ids, for an id of no
            knob of the panel.
        sbmlsim.serve.runner.KnobValueError: naming the knob, for the knob of
            the scan in `values`, for `None` of a knob which is not optional
            and for a value the knob does not take
            (`sbmlsim.serve.runner.check_values`); naming the value and the
            values of the scan, for a value of the scan which is none of them,
            compared as doubles.
    """
    from sbmlsim.serve.runner import KnobValueError, UnknownKnob, check_values

    knobs = {knob.id: knob for knob in panel.knobs}
    unknown = sorted(set(values).difference(knobs))
    if unknown:
        raise UnknownKnob(
            f"{unknown} are no knobs of the population panel '{panel.id}', which "
            f"has {sorted(knobs)}."
        )
    axis = panel.scan.knob
    if axis in values:
        raise KnobValueError(
            f"The knob '{axis}' of the population panel '{panel.id}' is the knob "
            f"of its scan, whose value a run takes from the value of the scan."
        )
    if float(scan) not in (float(value) for value in panel.scan.values):
        raise KnobValueError(
            f"The value {scan!r} of the scan of the knob '{axis}' of the "
            f"population panel '{panel.id}' is none of its values "
            f"{list(panel.scan.values)}."
        )
    for knob_id, value in values.items():
        if value is None and not knobs[knob_id].optional:
            raise KnobValueError(
                f"The knob '{knob_id}' of the population panel '{panel.id}' is not "
                f"optional, so its value is never unknown (`None`)."
            )
    given = {k: float(v) for k, v in values.items() if v is not None}
    check_values(panel.run_panel(), given, {})
    numbers = {
        knob.id: float(scan) if knob.id == axis else given.get(knob.id, knob.default)
        for knob in panel.knobs
    }
    known = {
        knob.id: 1.0 if knob.id in given else 0.0
        for knob in panel.knobs
        if knob.optional
    }
    return PopulationState(
        numbers=MappingProxyType(numbers), known=MappingProxyType(known)
    )


def scalar_times(panel: PopulationPanel) -> np.ndarray:
    """Get the times of the output rows of a run of a population.

    They are the explicit output times of its simulation, the ones its scalar
    trees are read against (`PopulationPanel.scalar_trees`), a time of a
    change after the start twice, the rows of the state before and after the
    change, in the time of the simulation, so an `at` of a scalar reads the
    row of its time: the rows of `sbmlsim.serve.runner.simulation_rows` of
    the run of the panel.

    Args:
        panel: the population panel.

    Returns:
        The times, `(rows,)`.
    """
    from sbmlsim.serve.runner import simulation_rows

    rows = simulation_rows(panel.run_panel())
    # a population outputs its explicit times, never the steps
    assert rows is not None
    return rows


def scalar_units(
    model: SBMLModel, panel: PopulationPanel
) -> dict[str, tuple[DeliveredUnit, float]]:
    """Get the unit every scalar of a population panel is delivered in and its factor.

    The derived unit of a scalar is the one `derive_unit` derives for its
    formula: a selection in its unit in the model, a knob in the unit it
    declares, since a formula reads the number of a knob in that unit, and
    dimensionless without one, a flag and a draw dimensionless, an earlier
    scalar in its derived unit, and a reduction in the unit of its argument,
    `loglinear_slope` per time of the model. A scalar which declares a unit
    is delivered in it, its values times the factor from its derived unit;
    one which declares none is delivered in its derived unit, without a
    unit when it is dimensionless or cannot be derived.

    Args:
        model: the model of the population, whose unit ids a declaration
            may name.
        panel: the population panel.

    Returns:
        The delivered unit and the factor of every scalar, by its id, in the
        order of the scalars; the factor is 1 for a scalar which declares no
        unit.

    Raises:
        ValueError: naming the knob and the panel, for a unit of a knob which
            is no unit; naming the scalar and the panel, for a declared unit
            which is no unit (`sbmlsim.serve.runner.delivered_unit`), which the
            derived unit does not convert to
            (`sbmlsim.serve.runner.unit_factor`), and for a declared unit of a
            scalar whose unit cannot be derived.
    """
    from sbmlsim.serve.runner import UNITLESS, delivered_unit, unit_factor

    units: dict[str, str | None] = {
        **{knob.id: _knob_unit(model, panel, knob) for knob in panel.knobs},
        **{KNOWN_SYMBOL.format(knob.id): "" for knob in panel.knobs if knob.optional},
        **dict.fromkeys(panel.population.names, ""),
    }
    delivered: dict[str, tuple[DeliveredUnit, float]] = {}
    for scalar in panel.scalars:
        what = f"the scalar '{scalar.id}' of the population panel '{panel.id}'"
        derived = _scalar_unit(model, scalar.formula, units)
        units[scalar.id] = derived
        if scalar.unit is None:
            unit = (
                UNITLESS
                if derived in (None, "dimensionless")
                else delivered_unit(model, str(derived), what)
            )
            delivered[scalar.id] = (unit, 1.0)
            continue
        unit = delivered_unit(model, scalar.unit, what, declared=True)
        if derived is None:
            raise ValueError(
                f"The unit of {what} cannot be derived from its formula "
                f"'{scalar.formula}', so it is not delivered in its unit "
                f"'{scalar.unit}'."
            )
        delivered[scalar.id] = (unit, unit_factor(model, derived, unit, what))
    return delivered


def _knob_unit(model: SBMLModel, panel: PopulationPanel, knob: Knob) -> str:
    """Get the unit a scalar reads a knob in, see `scalar_units`.

    Args:
        model: the model of the population, whose unit ids the unit of the
            knob may name.
        panel: the population panel of the knob.
        knob: the knob.

    Returns:
        The unit the knob declares as pint writes it, empty for a knob which
        declares none, whose number is dimensionless.

    Raises:
        ValueError: naming the knob and the panel, for a unit which is no unit
            of pint and no unit of the model.
    """
    from sbmlsim.serve.runner import delivered_unit

    if knob.unit is None:
        return ""
    unit = delivered_unit(
        model, knob.unit, f"the knob '{knob.id}' of the population panel '{panel.id}'"
    ).unit
    return "" if unit is None else str(unit)


def _scalar_unit(
    model: SBMLModel, formula: str, units: Mapping[str, str | None]
) -> str | None:
    """Derive the unit of a scalar, see `scalar_units`.

    Args:
        model: the model of the population.
        formula: the formula of the scalar.
        units: the unit of every knob, flag, draw and earlier scalar, `None`
            for an earlier scalar whose unit cannot be derived.

    Returns:
        The unit as pint writes it, `None` where it cannot be derived.
    """
    from sbmlsim.serve.runner import time_unit
    from sbmlsim.simulator.observables import derive_unit

    reduced = reduce_formula(formula, scalar=True)
    known: dict[str, str] = {}
    for reduction in reduced.reductions:
        if reduction.function == "loglinear_slope":
            time = time_unit(model)
            known[reduction.symbol] = f"1/({time})" if time else "dimensionless"
            continue
        argument = reduction.arguments[0]
        # inside of a reduction a name of the panel wins over a selection
        derived = derive_unit(
            argument,
            {
                symbol: (
                    units[symbol]
                    if symbol in units
                    else model.uinfo.get(symbol, "") or ""
                )
                or ""
                for symbol in compile_formula(argument).symbols
            },
        )
        if derived is None:
            return None
        known[reduction.symbol] = derived
    outer: dict[str, str] = {}
    for symbol in compile_formula(reduced.outer).symbols:
        unit = known.get(symbol, units.get(symbol, ""))
        if unit is None:
            return None
        outer[symbol] = unit
    return derive_unit(reduced.outer, outer)


def population_scalars(
    panel: PopulationPanel,
    state: PopulationState,
    curves: Mapping[str, np.ndarray],
    draws: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute the scalars of the patients of a run, in their derived units.

    Every scalar is computed by `scalar_values` from its tree
    (`PopulationPanel.scalar_trees`) in the order of the scalars, over the
    output rows of `scalar_times`, the knobs at the numbers of the state, the
    knob of the scan among them, the flags, the draws and the earlier scalars
    in their derived units, before the factor of their output.

    Args:
        panel: the population panel.
        state: the state of the knobs of the run, see `population_state`.
        curves: the selections of the scalars by their names, `(patients,
            rows)` in the units of the model.
        draws: the draws of every patient by their names, `(patients,)`.

    Returns:
        The values of every scalar by its id, `(patients,)`, in its derived
        unit.
    """
    scalars: dict[str, np.ndarray] = {}
    times = scalar_times(panel)
    for scalar, tree in panel.scalar_trees():
        scope = ScalarScope(
            times=times,
            curves=curves,
            knobs=state.numbers,
            known=state.known,
            draws=draws,
            scalars=scalars,
        )
        scalars[scalar.id] = scalar_values(tree, scope)
    return scalars


@dataclass(frozen=True)
class PopulationResult:
    """The run of a population at one value of its scan, see `PanelRunner.population`.

    Attributes:
        scan: the value of the knob of the scan.
        scalars: the values of every scalar by its id, `(patients,)`, in its
            delivered unit (`units`), `NaN` for a patient in `failed`; a
            scalar may be `NaN` (`null` on the wire) for a patient which is
            not in `failed` as well, where its reduction is undefined, e.g.
            no positive value in the window of a loglinear fit, so a reader
            never takes a `NaN` alone for a failed patient.
        draws: the drawn value of every patient by the name of the draw,
            `(patients,)`, `NaN` for a patient in `failed`.
        failed: the indices of the patients which did not integrate.
        patients: the patients of the run, the `n` of the population.
        units: the unit every scalar is delivered in, by its id, see
            `scalar_units`.
        model_sha256: the sha256 of the population SBML which ran.
        variant: the name of the variant of the model.
        seconds: the seconds of the run, from the state to the scalars.
        interrupted: whether a patient may have failed by the wall clock
            deadline of the service (`sbmlsim.serve.runner.interrupted`), so
            the answer of the run is kept in no cache.
    """

    scan: float
    scalars: dict[str, np.ndarray]
    draws: dict[str, np.ndarray]
    failed: tuple[int, ...]
    patients: int
    units: dict[str, DeliveredUnit]
    model_sha256: str
    variant: str
    seconds: float
    interrupted: bool = False
