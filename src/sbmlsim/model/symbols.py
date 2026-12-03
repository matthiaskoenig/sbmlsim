"""The symbols of a model which a simulation can change.

A target of a change is named like a selection: `S` is the
amount of a species, `[S]` its concentration, a parameter or a compartment is
its id. `ModelSymbols` reads what the targets of a model are from its SBML once
and answers what kind a target is, which the compile step and the executor
need: a compartment change keeps the concentration of the species in it, a
parameter with an initial assignment cannot be set before the initialization
without deriving the model, and the target of an assignment rule cannot be set
at all.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import libsbml

#: the prefix of the id sbmlsim gives an event of a model without one, by its
#: position among the events of the model, see `EventSymbols.eid`
EVENT_PREFIX = "__sbmlsim_event_"


@dataclass(frozen=True)
class EventSymbols:
    """An event of a model in the selections.

    An event whose trigger a change of a simulation makes true fires right
    after the change (PEtab v2).

    Attributes:
        eid: id of the event, `EVENT_PREFIX` and the position of the event
            among the events of the model for an event without an id, the
            id the engines give it and the messages name it by.
        trigger: the trigger, MathML of selections which
            `sbmlsim.sbml_math.compile_math` compiles, `None` without a
            trigger. A trigger which it does not compile, one with `rateOf`
            or `delay`, is reported by the executor and a change does not
            fire its event.
        delayed: whether the event has a delay.
        assignments: the selection and the MathML of every assignment.
        priority: the MathML of the priority, or `None` without a priority.
        use_values_from_trigger_time: evaluate assignments when triggered.
        persistent: keep the event when its trigger becomes false.
        initial_value: the value of the trigger before the time 0, an event
            whose trigger is false then and true at the start fires at the
            start.
    """

    eid: str
    trigger: str | None
    delayed: bool
    assignments: tuple[tuple[str, str], ...]
    priority: str | None = None
    use_values_from_trigger_time: bool = True
    persistent: bool = True
    initial_value: bool = True


class TargetKind(StrEnum):
    """The kind of a target of a change."""

    PARAMETER = "parameter"
    COMPARTMENT = "compartment"
    SPECIES_AMOUNT = "species amount"
    SPECIES_CONCENTRATION = "species concentration"


class _LastRead(threading.local):
    """The SBML read last by a thread and its document, see `read_document`.

    A document of libsbml is not safe to share between threads (libsbml frees
    its elements with it and fills caches on a read), and the service loads
    models from the threads of its server, so every thread keeps its own.
    """

    value: tuple[str, libsbml.SBMLDocument] | None = None


#: the SBML read last by this thread and its document, see `read_document`
_LAST_READ = _LastRead()


def read_document(sbml: str) -> libsbml.SBMLDocument:
    """Read the document of SBML text, once for the reads of a model.

    The load of a model reads its SBML for its level, the package `comp`, its
    symbols, its units, its name and its selections, and the key of a run of
    experiments reads it for `comp` again: every read of a large model took
    a tenth of a second (0.11 s for the HCTZ model of pkdb_models), half the
    load of a model in the engine core. The document of the SBML read last
    is kept, so these reads parse the text once; the text is compared, not
    its path, so a file which changed is read again. One document is kept,
    so the memory of the documents of a thread stays that of one model
    (about twenty times its text).

    The document is shared within the thread which read it: a caller reads it and never changes it, e.g. a
    conversion of its level or the parameters added to a model work on a
    document of their own (`libsbml.readSBMLFromString`). A caller keeps the
    document while it uses an element of it, e.g. the model, since libsbml
    frees the elements with their document.

    Args:
        sbml: the SBML.

    Returns:
        The document of the SBML, with the errors libsbml reported reading it.
    """
    doc = kept_document(sbml)
    if doc is None:
        doc = libsbml.readSBMLFromString(sbml)
        keep_document(sbml, doc)
    return doc


def kept_document(sbml: str) -> libsbml.SBMLDocument | None:
    """Get the document `read_document` keeps for SBML text, `None` if it keeps another.

    Args:
        sbml: the SBML.

    Returns:
        The kept document of the SBML, which a caller must not change.
    """
    last = _LAST_READ.value
    return last[1] if last is not None and last[0] == sbml else None


def keep_document(sbml: str, doc: libsbml.SBMLDocument) -> None:
    """Keep the document of SBML text as `read_document` keeps the one it read.

    A caller which read a document with `libsbml.readSBMLFromString` and did
    not change it hands it over, so the next read of the same text does not
    parse it again, e.g. `sbmlsim.model.model_sbml.to_level3` for a document of
    level 3, which it reads for its level and does not convert.

    Args:
        sbml: the SBML.
        doc: its document as `libsbml.readSBMLFromString` read it, unchanged.
    """
    _LAST_READ.value = (sbml, doc)


@dataclass(frozen=True)
class ModelSymbols:
    """The entities of a model a simulation refers to.

    Attributes:
        parameters: ids of the global parameters.
        compartments: ids of the compartments.
        species: ids of the species.
        species_compartment: species -> its compartment.
        only_substance: species with `hasOnlySubstanceUnits=true`.
        initial_assignments: entities with an initial assignment.
        assignment_rules: entities which are the variable of an assignment
            rule.
        rate_rules: entities which are the variable of a rate rule.
        initial_assignment_order: the keys of
            `initial_assignment_dependencies`, an entity after the ones it
            depends on.
        initial_assignment_dependencies: entity whose initial value the
            initialization evaluates again -> the entities it depends on,
            through assignment rules: the math of an initial assignment, and
            for a species in a compartment of an assignment rule, whose
            initial value is converted with the size of the compartment at
            the initialization, the compartment (#344). Such a species is a
            key also without an initial assignment.
        initial_concentration: species whose initial value is a
            concentration, which a change of their compartment before the
            initialization keeps.
        initial_concentration_values: species without an initial assignment
            -> its initial concentration, which the initialization sets again
            when the size of its compartment of an assignment rule changed.
        events: the symbols of the events.
        time_dependent: whether a math of the model reads the csymbol time or
            delay, or an event has a delay: such a model is integrated in
            absolute time, an event with a delay is pending at a time of the
            clock of the model.
    """

    parameters: frozenset[str]
    compartments: frozenset[str]
    species: frozenset[str]
    species_compartment: dict[str, str]
    only_substance: frozenset[str]
    initial_assignments: frozenset[str]
    assignment_rules: frozenset[str]
    rate_rules: frozenset[str]
    initial_assignment_order: tuple[str, ...] = ()
    initial_assignment_dependencies: dict[str, frozenset[str]] | None = None
    initial_concentration: frozenset[str] = frozenset()
    initial_concentration_values: dict[str, float] = field(default_factory=dict)
    events: tuple[EventSymbols, ...] = ()
    time_dependent: bool = False

    @classmethod
    def from_sbml(cls, sbml: str | Path) -> ModelSymbols:
        """Read the symbols of a model.

        The symbols of what sbmlsim-core reads of the model, see `from_info`;
        a hierarchical model has the symbols of its flattened SBML.

        Args:
            sbml: path of the SBML file or the SBML itself.

        Returns:
            The symbols of the model.
        """
        # the model package imports this module
        from sbmlsim.model.model_sbml import _flat, model_info, read_sbml_file

        text = str(sbml)
        path: Path | None = None
        if not text.lstrip().startswith("<"):
            path = Path(text)
            text = read_sbml_file(path)
        flat, _ = _flat(text, str(path or "model"), path=path)
        return cls.from_info(model_info(flat))

    @classmethod
    def from_info(
        cls, info: Mapping[str, Any], parameters: Iterable[str] = ()
    ) -> ModelSymbols:
        """Get the symbols of a model from what sbmlsim-core reads of it.

        `info` is the answer of `sbmlsim_core.model_info` (`modelinfo/1`), the
        entities, rules, initial assignments and events of the model in the
        order of its SBML, from which the symbols are derived as `from_sbml`
        derives them; the maths of the events are MathML of selections, see
        `selection_math`.

        Args:
            info: the information of the model.
            parameters: the ids of the parameters added to the model, see
                `sbmlsim.model.AbstractModel`.

        Returns:
            The symbols of the model.
        """
        species: list[Mapping[str, Any]] = info["species"]
        rules: list[Mapping[str, Any]] = info["rules"]
        rule_symbols = {
            r["variable"]: set(r["reads"]) for r in rules if r["kind"] == "assignment"
        }
        compartment_of = {
            sp["id"]: sp["compartment"]
            for sp in species
            if not sp["has_only_substance_units"]
        }
        assigned = frozenset(a["symbol"] for a in info["initial_assignments"])
        dependencies: dict[str, frozenset[str]] = {}
        for assignment in info["initial_assignments"]:
            reads = _expand(set(assignment["reads"]), rule_symbols)
            # the concentration of a species depends on its compartment
            reads |= {compartment_of[s] for s in reads if s in compartment_of}
            dependencies[assignment["symbol"]] = frozenset(reads)
        # the initial value of a concentration species is converted into its
        # amount with the size of its compartment at the initialization (#344)
        for sid, compartment in compartment_of.items():
            if compartment in rule_symbols and sid not in rule_symbols:
                dependencies[sid] = dependencies.get(sid, frozenset()) | frozenset(
                    _expand({compartment}, rule_symbols)
                )
        events = tuple(
            EventSymbols(
                eid=event["id"] or f"{EVENT_PREFIX}{k}",
                trigger=event["trigger"],
                delayed=event["delayed"],
                assignments=tuple(
                    (target, math) for target, math in event["assignments"]
                ),
                priority=event["priority"],
                use_values_from_trigger_time=event["use_values_from_trigger_time"],
                persistent=event["persistent"],
                initial_value=event["initial_value"],
            )
            for k, event in enumerate(info["events"])
        )
        return cls(
            time_dependent=info["time_dependent"],
            events=events,
            initial_assignment_order=_order(dependencies),
            initial_assignment_dependencies=dependencies,
            initial_concentration_values={
                sp["id"]: sp["initial_concentration"]
                for sp in species
                if sp["id"] in dependencies
                and sp["initial_concentration"] is not None
                and sp["id"] not in assigned
            },
            initial_concentration=frozenset(
                sp["id"]
                for sp in species
                if (
                    sp["initial_concentration"] is not None
                    or (
                        sp["initial_amount"] is None
                        and not sp["has_only_substance_units"]
                    )
                )
                or (sp["id"] in assigned and not sp["has_only_substance_units"])
            ),
            parameters=frozenset([*(p["id"] for p in info["parameters"]), *parameters]),
            compartments=frozenset(c["id"] for c in info["compartments"]),
            species=frozenset(sp["id"] for sp in species),
            species_compartment={sp["id"]: sp["compartment"] for sp in species},
            only_substance=frozenset(
                sp["id"] for sp in species if sp["has_only_substance_units"]
            ),
            initial_assignments=assigned,
            assignment_rules=frozenset(
                r["variable"] for r in rules if r["kind"] == "assignment"
            ),
            rate_rules=frozenset(r["variable"] for r in rules if r["kind"] == "rate"),
        )

    @staticmethod
    def entity(target: str) -> str:
        """Get the entity of a target, the species of a concentration `[S]`."""
        if target.startswith("[") and target.endswith("]"):
            return target[1:-1]
        return target

    def kind(self, target: str) -> TargetKind:
        """Get the kind of a target.

        Args:
            target: `S` for the amount of a species, `[S]` for its
                concentration, or the id of a parameter or a compartment.

        Returns:
            The kind of the target.

        Raises:
            ValueError: if the model has no such entity, if a concentration is
                not one of a species, or if the entity is the variable of an
                assignment rule, which a change cannot set.
        """
        entity = self.entity(target)
        if entity in self.assignment_rules:
            raise ValueError(
                f"'{target}' is the variable of an assignment rule, its value "
                f"is the rule and a change cannot set it."
            )
        if entity != target:
            if entity not in self.species:
                raise ValueError(
                    f"'{target}' is a concentration, but '{entity}' is no "
                    f"species of the model."
                )
            return TargetKind.SPECIES_CONCENTRATION
        if entity in self.species:
            return TargetKind.SPECIES_AMOUNT
        if entity in self.compartments:
            return TargetKind.COMPARTMENT
        if entity in self.parameters:
            return TargetKind.PARAMETER
        raise ValueError(
            f"'{target}' is not a parameter, a compartment or a species of the model."
        )


def _expand(names: set[str], rules: dict[str, set[str]]) -> set[str]:
    """Expand identifiers through the assignment rules which set them."""
    expanded: set[str] = set()
    stack = list(names)
    while stack:
        name = stack.pop()
        if name in expanded:
            continue
        expanded.add(name)
        stack.extend(rules.get(name, ()))
    return expanded


def _order(dependencies: dict[str, frozenset[str]]) -> tuple[str, ...]:
    """Order the initial assignments, an assignment after the ones it reads.

    Raises:
        ValueError: if the initial assignments read each other in a cycle.
    """
    order: list[str] = []
    done: set[str] = set()
    remaining = dict(dependencies)
    while remaining:
        ready = sorted(
            target
            for target, reads in remaining.items()
            if not (reads & set(remaining)) - {target}
        )
        if not ready:
            raise ValueError(
                f"The initial assignments of {sorted(remaining)} read each other "
                f"in a cycle."
            )
        for target in ready:
            order.append(target)
            done.add(target)
            del remaining[target]
    return tuple(order)


def selection_math(
    math: libsbml.ASTNode | None,
    concentrations: frozenset[str],
    functions: libsbml.ListOfFunctionDefinitions,
) -> str | None:
    """Get the math of a model as MathML of selections.

    A species whose value is a concentration in the math of the model, i.e. a
    species without only substance units, is its concentration `[S]`, every
    other identifier its id. The function definitions of the model are
    expanded, the units of the numbers removed, see
    `sbmlsim.sbml_math.compile_math`.

    Args:
        math: the math.
        concentrations: the species which are concentrations in the math.
        functions: the function definitions of the model.

    Returns:
        The MathML, `None` without math.
    """
    if math is None:
        return None
    node: libsbml.ASTNode = math.deepCopy()
    if functions.size():
        libsbml.SBMLTransforms.replaceFD(node, functions)
    stack = [node]
    while stack:
        n = stack.pop()
        stack.extend(n.getChild(k) for k in range(n.getNumChildren()))
        # `isName` and not the type, see `_names`; a csymbol has a definition
        if (
            n.isName()
            and not n.getDefinitionURLString()
            and n.getName() in concentrations
        ):
            n.setName(f"[{n.getName()}]")
        if n.isSetUnits():
            n.unsetUnits()
    return str(libsbml.writeMathMLToString(node))
