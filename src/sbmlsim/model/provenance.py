"""The record of what was derived from a model.

`sbmlsim` writes models which are derived from the model of a problem, i.e.
the model with the compiled networks of a hybrid problem
(`sbmlsim.sciml.compiler.compile_network`). A fit simulates the derived model, an export writes the model the problem was
defined with. The derived model therefore carries what was added to it, as an
element of the annotation of the model in the namespace `NAMESPACE`:

    <derived xmlns="https://github.com/matthiaskoenig/sbmlsim/derived" source="lv.xml">
      <created>net1__layer1__weight__0_0 net1__output0__0</created>
      <target id="gamma" constant="true"/>
    </derived>

`created` lists the parameters which were added, with their rules, and
`target` lists the parameters of the source which got a rule, with the value
of `constant` they had. `strip_derivation` undoes both, which gives the source
model. A derivation of a derived model extends the record, so the source is
always the model the problem was defined with.

Only the derivation element is changed in an existing annotation. Other
namespaces, in particular RDF, are preserved.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from xml.dom.minidom import Element, Text, parseString
from xml.parsers.expat import ExpatError
from xml.sax.saxutils import escape, quoteattr

from sbmlutils.native import RustDocument, open_document

from sbmlsim.engine import core_module

logger = logging.getLogger(__name__)

#: the namespace of the record
NAMESPACE = "https://github.com/matthiaskoenig/sbmlsim/derived"

#: the element of the record
ELEMENT = "derived"


@dataclass(frozen=True)
class Derivation:
    """What was added to a model.

    Attributes:
        source: name of the file of the model the derivation started from.
        created: ids of the parameters which were added, in the order they
            were added; a rule of such a parameter was added with it.
        targets: the parameters of the source which got a rule, as pairs of
            the id and whether it was constant before, in the order they got
            it; `dict(derivation.targets)` is the lookup. Pairs and not a
            mapping, so the record is a value which hashes, pickles and copies.
    """

    source: str
    created: tuple[str, ...] = ()
    targets: tuple[tuple[str, bool], ...] = ()

    def __post_init__(self) -> None:
        """Freeze the attributes, a list becomes a tuple."""
        object.__setattr__(self, "created", tuple(self.created))
        object.__setattr__(
            self,
            "targets",
            tuple((str(sid), bool(constant)) for sid, constant in self.targets),
        )

    def xml(self) -> str:
        """Get the record as the element of the annotation."""
        targets = "".join(
            f"<target id={quoteattr(sid)} "
            f'constant="{"true" if constant else "false"}"/>'
            for sid, constant in self.targets
        )
        return (
            f'<{ELEMENT} xmlns="{NAMESPACE}" source={quoteattr(self.source)}>'
            f"<created>{escape(' '.join(self.created))}</created>{targets}"
            f"</{ELEMENT}>"
        )


def model_element(source: Path | str | RustDocument) -> Element:
    """Open SBML natively and expose the model for annotation-preserving edits."""
    if isinstance(source, Path):
        xml = source.read_bytes()
    else:
        xml = source if isinstance(source, str) else source.xml
    try:
        root = parseString(xml).documentElement
    except ExpatError as err:
        raise ValueError(f"Invalid SBML XML: {err}") from err
    if (
        root is None
        or root.localName != "sbml"
        or root.getAttribute("level") not in {"2", "3"}
    ):
        raise ValueError("No Level 2 or Level 3 SBML document")
    model = child(root, "model")
    if model is None:
        raise ValueError("No SBML model")
    if root.getAttribute("level") == "3":
        open_document(root.ownerDocument.toxml())
    return model


def children(parent: Element, name: str | None = None) -> Iterator[Element]:
    """Iterate direct children in the parent's namespace."""
    for node in parent.childNodes:
        if (
            isinstance(node, Element)
            and node.namespaceURI == parent.namespaceURI
            and (name is None or node.localName == name)
        ):
            yield node


def child(parent: Element, name: str) -> Element | None:
    """Get the first SBML child of a given name."""
    return next(children(parent, name), None)


def entries(model: Element, group: str) -> Iterator[Element]:
    """Iterate a model's list of SBML elements."""
    container = child(model, group)
    if container is not None:
        yield from children(container)


def _record(model: Element) -> Element | None:
    annotation = child(model, "annotation")
    if annotation is not None:
        for node in annotation.childNodes:
            if (
                isinstance(node, Element)
                and node.namespaceURI == NAMESPACE
                and node.localName == ELEMENT
            ):
                return node
    return None


def derivation_of(model: Path | str | RustDocument | Element) -> Derivation | None:
    """Read the record of a model.

    Args:
        model: the model.

    Returns:
        The derivation, `None` for a model which is not derived.

    Raises:
        ValueError: if the record is not valid.
    """
    if not isinstance(model, Element):
        model = model_element(model)
    record = _record(model)
    if record is None:
        return None
    source = record.getAttribute("source")
    if not source:
        raise ValueError(
            f"The model '{model.getAttribute('id')}' has a record of its derivation without "
            f"the source"
        )
    created: list[str] = []
    targets: dict[str, bool] = {}
    for item in children(record):
        if item.localName == "created":
            created.extend(_text(item).split())
        elif item.localName == "target":
            sid = item.getAttribute("id")
            constant = item.getAttribute("constant")
            if not sid or constant not in ("true", "false"):
                raise ValueError(
                    f"The model '{model.getAttribute('id')}' has a record of its derivation "
                    f"with the target '{sid}' and constant '{constant}'"
                )
            targets[sid] = constant == "true"
    return Derivation(
        source=source, created=tuple(created), targets=tuple(targets.items())
    )


def record_derivation(
    model: Element,
    source: Path,
    created: Iterable[str],
    targets: Mapping[str, bool],
) -> Derivation:
    """Build the record to write with a model's new network elements.

    A record the model has is extended: the source stays, the created ids
    and the targets are added. A target which the earlier record created is
    a created id and not a target.

    Args:
        model: the derived model.
        source: the file of the model the derivation started from.
        created: ids of the parameters which were added.
        targets: id of a parameter which got a rule -> whether it was
            constant.

    Returns:
        The record to supply to the native network edit.

    Raises:
        ValueError: if an existing record is malformed.
    """
    earlier = derivation_of(model)
    if earlier is None:
        derivation = Derivation(
            source=Path(source).name,
            created=tuple(created),
            targets=tuple(targets.items()),
        )
    else:
        derivation = Derivation(
            source=earlier.source,
            created=(*earlier.created, *created),
            targets=tuple(
                {
                    **dict(earlier.targets),
                    **{
                        sid: constant
                        for sid, constant in targets.items()
                        if sid not in earlier.created
                    },
                }.items()
            ),
        )
    return derivation


def _text(element: Element) -> str:
    return "".join(node.data for node in element.childNodes if isinstance(node, Text))


def _symbols_of(element: Element) -> set[str]:
    return {
        _text(node).strip()
        for node in element.getElementsByTagNameNS(
            "http://www.w3.org/1998/Math/MathML", "ci"
        )
    }


def _check_target_rule(model: Element, sid: str, created: set[str], name: str) -> None:
    """Check that the rule of a target is the one the derivation wrote.

    The rule of a target sets it to an output of a network, i.e. to a
    parameter the derivation created. Any other rule was written by hand,
    and removing it would drop it without notice.

    Args:
        model: the derived model.
        sid: id of the target.
        created: ids of the parameters the derivation created.
        name: the file of the model, for the messages.

    Raises:
        ValueError: if the target has no rule, or its rule does not refer to
            an output of a network only.
    """
    rule = next(
        (r for r in entries(model, "listOfRules") if r.getAttribute("variable") == sid),
        None,
    )
    if rule is None:
        raise ValueError(
            f"The model '{name}' has no rule for the target '{sid}', which its "
            f"derivation set"
        )
    symbols = _symbols_of(rule)
    if not symbols:
        raise ValueError(
            f"The rule of the target '{sid}' of the model '{name}' does not refer "
            f"to an output of a network, it was changed after the derivation"
        )
    for symbol in sorted(symbols - created):
        raise ValueError(
            f"The rule of the target '{sid}' of the model '{name}' refers to "
            f"'{symbol}', which its derivation did not create, it was changed "
            f"after the derivation"
        )


def _math_elements(model: Element) -> Iterator[tuple[str, Element]]:
    """Identify references in the SBML core model after removing network rules."""
    for rule in entries(model, "listOfRules"):
        yield f"{rule.localName} '{rule.getAttribute('variable')}'", rule
    for assignment in entries(model, "listOfInitialAssignments"):
        yield f"initialAssignment of '{assignment.getAttribute('symbol')}'", assignment
    for constraint in entries(model, "listOfConstraints"):
        yield "constraint", constraint
    for function in entries(model, "listOfFunctionDefinitions"):
        yield f"functionDefinition '{function.getAttribute('id')}'", function
    for reaction in entries(model, "listOfReactions"):
        law = child(reaction, "kineticLaw")
        if law is not None:
            yield f"kineticLaw of the reaction '{reaction.getAttribute('id')}'", law
    for k, event in enumerate(entries(model, "listOfEvents"), 1):
        label = event.getAttribute("id") or f"#{k}"
        for part in ("trigger", "delay", "priority"):
            element = child(event, part)
            if element is not None:
                yield f"{part} of the event '{label}'", element
        for assignment in entries(event, "listOfEventAssignments"):
            yield (
                f"eventAssignment of '{assignment.getAttribute('variable')}' of the event '{label}'",
                assignment,
            )


def _check_references(model: Element, removed: set[str], name: str) -> None:
    """Check that nothing in the model refers to a removed parameter.

    Args:
        model: the model, after the removal.
        removed: ids of the parameters which were removed.
        name: the file of the model, for the messages.

    Raises:
        ValueError: if a rule, kinetic law, initial assignment, event,
            constraint or function refers to a removed parameter, which
            happens if the model was changed by hand after the derivation.
    """
    for what, element in _math_elements(model):
        names = _symbols_of(element)
        names.update(element.getAttribute(key) for key in ("variable", "symbol"))
        for sid in sorted(names & removed):
            raise ValueError(
                f"The {what} of the model '{name}' refers to '{sid}', which its "
                f"derivation created, it was changed after the derivation"
            )


def strip_derivation(sbml_path: Path) -> tuple[str, Derivation]:
    """Undo the derivation of a model.

    Args:
        sbml_path: the derived model.

    Returns:
        The XML of the source model, i.e. the model without the
        parameters and rules which were added and without the record, and
        the record.

    Raises:
        ValueError: if the model cannot be read, is not derived, a created
            parameter or a target is not in it, the rule of a target is not
            the one of the network, or the model refers to a created
            parameter outside of the parts the derivation wrote, i.e. it was
            changed by hand after the derivation.
    """
    try:
        source_xml = Path(sbml_path).read_bytes().decode("utf-8")
        model = model_element(source_xml)
    except ValueError as err:
        raise ValueError(f"'{sbml_path}' is not an SBML model") from err
    parameters = {p.getAttribute("id"): p for p in entries(model, "listOfParameters")}
    derivation = derivation_of(model)
    if derivation is None:
        raise ValueError(f"The model '{sbml_path}' is not derived from a model")
    for sid in derivation.created:
        if sid not in parameters:
            raise ValueError(
                f"The model '{sbml_path}' has no parameter '{sid}', which its "
                f"derivation created"
            )
    created = set(derivation.created)
    for sid, _ in derivation.targets:
        if sid not in parameters:
            raise ValueError(
                f"The model '{sbml_path}' has no parameter '{sid}', which its "
                f"derivation set"
            )
        _check_target_rule(model, sid, created, Path(sbml_path).name)
    targets = dict(derivation.targets)
    xml = core_module("sbml").network_edit(
        source_xml,
        {
            "remove_rules": sorted(created | targets.keys()),
            "remove_parameters": list(derivation.created),
            "constants": targets,
        },
    )
    _check_references(model_element(xml), created, Path(sbml_path).name)
    logger.info(
        "The model '%s' is the model '%s' without %d parameters",
        Path(sbml_path).name,
        derivation.source,
        len(derivation.created),
    )
    return xml, derivation
