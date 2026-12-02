"""The DOM writer of an SBML which the panels of a model add to.

The bundle of the panels (`sbmlsim.serve.export`) and the population SBML of
a population panel (`sbmlsim.serve.population`) add constant parameters and
initial assignments to the SBML of a variant. They write into the text of the
SBML with the DOM of the standard library, which keeps every number of it as
its text: libsbml writes a double with 15 significant digits, which is not
the double of a number of 17 digits. The helpers here find the elements of a
model, add a list at its place in the schema and write MathML and numbers;
they read and write no file and load no model.
"""

import math
from collections.abc import Callable
from typing import Final
from xml.dom import minidom

from sbmlsim.simulator.formula import MATHML_NS

__all__ = [
    "KEY_DIGITS",
    "KNOB_PREFIX",
    "MODEL_LISTS",
    "child",
    "children",
    "elements",
    "list_of",
    "math_body",
    "model_value",
    "number",
]

#: the prefix of the parameter of a knob which a formula reads, of a derived
#: target of a bundle (`sbmlsim.serve.export`) or of a population
#: (`sbmlsim.serve.population`)
KNOB_PREFIX: Final = "panel_knob__"
#: the length of the hash in the key of a model of derived targets or of a
#: population
KEY_DIGITS: Final = 12

#: the lists of a model of SBML Level 3 in the order its schema gives them
MODEL_LISTS: Final = (
    "notes",
    "annotation",
    "listOfFunctionDefinitions",
    "listOfUnitDefinitions",
    "listOfCompartments",
    "listOfSpecies",
    "listOfParameters",
    "listOfInitialAssignments",
    "listOfRules",
    "listOfConstraints",
    "listOfReactions",
    "listOfEvents",
)


def elements(parent: minidom.Element) -> list[minidom.Element]:
    """Get the child elements of an element."""
    return [node for node in parent.childNodes if isinstance(node, minidom.Element)]


def children(parent: minidom.Element, name: str) -> list[minidom.Element]:
    """Get the child elements of a local name in the namespace of their parent."""
    return [
        node
        for node in elements(parent)
        if node.localName == name and node.namespaceURI == parent.namespaceURI
    ]


def child(parent: minidom.Element, name: str) -> minidom.Element | None:
    """Get the first child element of a local name in the namespace of its parent."""
    return next(iter(children(parent, name)), None)


def list_of(
    dom: minidom.Document,
    model: minidom.Element,
    name: str,
    element: Callable[[str], minidom.Element],
) -> minidom.Element:
    """Get a list of a model, which is added at its place in the model if it has none."""
    found = child(model, name)
    if found is not None:
        return found
    created = element(name)
    before = MODEL_LISTS[: MODEL_LISTS.index(name)]
    previous = [
        node
        for node in elements(model)
        if node.namespaceURI == model.namespaceURI and node.localName in before
    ]
    nodes = elements(model)
    if previous:
        after = nodes.index(previous[-1]) + 1
        following = nodes[after] if after < len(nodes) else None
    else:
        following = nodes[0] if nodes else None
    model.insertBefore(created, following)
    return created


def math_body(dom: minidom.Document, mathml: str) -> minidom.Element:
    """Get the body of a `math` element of MathML as an element of a document."""
    root = minidom.parseString(mathml).documentElement
    if root is None:
        raise ValueError(f"The MathML '{mathml}' has no element.")
    body = dom.importNode(elements(root)[0], True)
    if not isinstance(body, minidom.Element):
        raise TypeError(f"The body of the MathML '{mathml}' is no element.")
    return body


def number(dom: minidom.Document, value: float) -> minidom.Element:
    """Get a number of MathML which is the double of a value."""
    if math.isnan(value):
        text = "<notanumber/>"
    elif math.isinf(value):
        text = "<infinity/>" if value > 0 else "<apply><minus/><infinity/></apply>"
    else:
        text = f'<cn type="real"> {value!r} </cn>'
    return math_body(dom, f'<math xmlns="{MATHML_NS}">{text}</math>')


def model_value(model: minidom.Element, target: str) -> float:
    """Get the value of a parameter or the size of a compartment as its text gives it.

    Args:
        model: the element of the model.
        target: the id of the parameter or the compartment.

    Returns:
        The double of the text of its `value` or `size`, `NaN` for none, the
        value of an entity whose value is not set.
    """
    for lists, kind, attribute in (
        ("listOfParameters", "parameter", "value"),
        ("listOfCompartments", "compartment", "size"),
    ):
        found = child(model, lists)
        for element in [] if found is None else children(found, kind):
            if element.getAttribute("id") == target:
                text = element.getAttribute(attribute)
                return float(text) if text else math.nan
    raise ValueError(f"'{target}' is no parameter and no compartment of the model.")
