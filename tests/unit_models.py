"""Small XML fixtures for unit tests across SBML levels."""

from lxml import etree
from sbmlsim_core.sbml import formula_mathml


def document(level: int, version: int) -> etree._Element:
    """An empty SBML fixture at the specified level and version."""
    ns = f"http://www.sbml.org/sbml/level{level}"
    if level == 3 or (level == 2 and version > 1):
        ns += f"/version{version}"
    if level == 3:
        ns += "/core"
    return etree.Element(
        "sbml", nsmap={None: ns}, level=str(level), version=str(version)
    )


def group(parent: etree._Element, name: str) -> etree._Element:
    """Get or create a list on a model, reaction or unit definition."""
    node = parent.find(name)
    if node is None:
        node = etree.SubElement(parent, name)
    return node


def mathml(formula: str) -> etree._Element:
    """Generate MathML through the native formula parser."""
    return etree.fromstring(formula_mathml(formula).encode())


def xml(root: etree._Element) -> str:
    """Serialize a fixture using its default namespace."""
    return etree.tostring(root, encoding="unicode")


def find_element(root: etree._Element, path: str) -> etree._Element:
    """Require the selected node and report its path on fixture failures."""
    node = root.find(path)
    assert node is not None, path
    return node
