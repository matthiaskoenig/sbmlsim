"""The models the tests of driving a model with data use."""

from pathlib import Path

from lxml import etree
from sbmlutils.factory import (
    Compartment,
    Document,
    Model,
    Parameter,
    Reaction,
    Species,
)
from sbmlutils.native import use_rust
from sbmlutils.validation import ValidationOptions

#: the uptake model is written without units, the unit check is not the subject
OPTIONS = ValidationOptions(units_consistency=False)


def uptake_model() -> Model:
    """Glucose uptake: `glc_ext` in `ext` taken up into `glc` in `cell`."""
    return Model(
        "uptake",
        compartments=[Compartment("ext", 2.0), Compartment("cell", 1.0)],
        species=[
            Species("glc_ext", initialConcentration=5.0, compartment="ext"),
            Species("glc", initialConcentration=0.0, compartment="cell"),
        ],
        parameters=[Parameter("k", 0.5), Parameter("f", 1.0)],
        reactions=[
            Reaction("UPTAKE", "glc_ext -> glc", formula="f * k * glc_ext"),
            Reaction("USE", "glc -> ", formula="0.1 * glc"),
        ],
    )


def write_model(model: Model, path: Path, level: int = 3, version: int = 1) -> Path:
    """Write a model, converted to the level and version, and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with use_rust(allow_fallback=False):
        xml = Document(model, sbml_version=version if level == 3 else 1).get_sbml()
    if level == 2:
        # This small fixture has no Level 3 constructs except required flags.
        root = etree.fromstring(xml.encode())
        root.set("level", "2")
        root.set("version", str(version))
        for ref in root.findall(".//{*}speciesReference"):
            ref.attrib.pop("constant", None)
        xml = etree.tostring(root, encoding="unicode").replace(
            "level3/version1/core", f"level2/version{version}"
        )
    path.write_text(xml, encoding="utf-8")
    return path
