"""The toy lobule of the map panel demo: oxygen and ATP along 20 zones.

The perfusate flows from the periportal zone 1 to the pericentral zone 20 of
a liver lobule; every zone consumes oxygen and makes ATP from it, so the
oxygen falls and the ATP follows it along the zones. It is no model of a
liver: it is the smallest model a map of 20 zones has something to show on,
which `examples.panels.lobule` serves and the tests of the map panels run.

    python -m examples.panels.lobule_model

writes `lobule.xml` next to this module, which is committed; the test of the
example checks that it is the file this module writes.
"""

from pathlib import Path
from typing import Final

#: the number of zones from periportal to pericentral
ZONES: Final = 20
#: the SBML of the model next to this module
MODEL_PATH: Final = Path(__file__).parent / "lobule.xml"

#: the parameters as (id, value, unit, name)
_PARAMETERS: Final = (
    ("Q", 1e-3, "l_per_min", "perfusate flow"),
    ("O2_in", 0.2, "mM", "oxygen of the inflow"),
    ("vmax", 1.2e-5, "mmol_per_min", "oxygen uptake of a zone"),
    ("Km", 0.01, "mM", "oxygen of half the uptake"),
    ("kprod", 1e-3, "mmol_per_min", "ATP synthesis of a zone"),
    ("kdeg", 0.5, "per_min", "ATP turnover"),
)


def _apply(operator: str, *arguments: str) -> str:
    """Get the MathML of an operator applied to arguments."""
    return f"<apply><{operator}/>{''.join(arguments)}</apply>"


def _ci(name: str) -> str:
    """Get the MathML of an identifier."""
    return f"<ci> {name} </ci>"


def _law(math: str) -> str:
    """Get a kinetic law of a MathML expression."""
    return (
        '<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">'
        f"{math}</math></kineticLaw>"
    )


def _reaction(
    sid: str, name: str, reactants: str, products: str, math: str, modifier: str = ""
) -> str:
    """Get an irreversible reaction of one reactant, product and modifier each."""
    parts = ""
    if reactants:
        parts += (
            f'<listOfReactants><speciesReference species="{reactants}" '
            'stoichiometry="1" constant="true"/></listOfReactants>'
        )
    if products:
        parts += (
            f'<listOfProducts><speciesReference species="{products}" '
            'stoichiometry="1" constant="true"/></listOfProducts>'
        )
    if modifier:
        parts += (
            f'<listOfModifiers><modifierSpeciesReference species="{modifier}"/>'
            "</listOfModifiers>"
        )
    return (
        f'<reaction id="{sid}" name="{name}" reversible="false" fast="false">'
        f"{parts}{_law(math)}</reaction>"
    )


def model_sbml() -> str:
    """Get the SBML of the toy lobule, see the module."""
    units = (
        '<unitDefinition id="min"><listOfUnits>'
        '<unit kind="second" exponent="1" scale="0" multiplier="60"/>'
        "</listOfUnits></unitDefinition>"
        '<unitDefinition id="mmol"><listOfUnits>'
        '<unit kind="mole" exponent="1" scale="-3" multiplier="1"/>'
        "</listOfUnits></unitDefinition>"
        '<unitDefinition id="mM"><listOfUnits>'
        '<unit kind="mole" exponent="1" scale="-3" multiplier="1"/>'
        '<unit kind="litre" exponent="-1" scale="0" multiplier="1"/>'
        "</listOfUnits></unitDefinition>"
        '<unitDefinition id="per_min"><listOfUnits>'
        '<unit kind="second" exponent="-1" scale="0" multiplier="60"/>'
        "</listOfUnits></unitDefinition>"
        '<unitDefinition id="l_per_min"><listOfUnits>'
        '<unit kind="litre" exponent="1" scale="0" multiplier="1"/>'
        '<unit kind="second" exponent="-1" scale="0" multiplier="60"/>'
        "</listOfUnits></unitDefinition>"
        '<unitDefinition id="mmol_per_min"><listOfUnits>'
        '<unit kind="mole" exponent="1" scale="-3" multiplier="1"/>'
        '<unit kind="second" exponent="-1" scale="0" multiplier="60"/>'
        "</listOfUnits></unitDefinition>"
    )
    compartments = "".join(
        f'<compartment id="V_z{k}" name="zone {k}" spatialDimensions="3" '
        f'size="0.001" units="litre" constant="true"/>'
        for k in range(1, ZONES + 1)
    )
    species = "".join(
        f'<species id="{name}_z{k}" name="{name} zone {k}" compartment="V_z{k}" '
        f'initialConcentration="{value}" substanceUnits="mmol" '
        'hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
        for k in range(1, ZONES + 1)
        for name, value in (("O2", 0.2), ("ATP", 2.0))
    )
    parameters = "".join(
        f'<parameter id="{sid}" name="{name}" value="{value!r}" units="{unit}" '
        'constant="true"/>'
        for sid, value, unit, name in _PARAMETERS
    )
    reactions = [
        _reaction(
            "inflow",
            "oxygen of the inflow",
            "",
            "O2_z1",
            _apply("times", _ci("Q"), _ci("O2_in")),
        )
    ]
    for k in range(1, ZONES + 1):
        o2, atp = f"O2_z{k}", f"ATP_z{k}"
        saturation = _apply("divide", _ci(o2), _apply("plus", _ci("Km"), _ci(o2)))
        following = f"O2_z{k + 1}" if k < ZONES else ""
        reactions += [
            _reaction(
                f"flow_z{k}",
                f"flow out of zone {k}",
                o2,
                following,
                _apply("times", _ci("Q"), _ci(o2)),
            ),
            _reaction(
                f"uptake_z{k}",
                f"oxygen uptake of zone {k}",
                o2,
                "",
                _apply("times", _ci("vmax"), saturation),
            ),
            _reaction(
                f"synthesis_z{k}",
                f"ATP synthesis of zone {k}",
                "",
                atp,
                _apply("times", _ci("kprod"), saturation),
                modifier=o2,
            ),
            _reaction(
                f"turnover_z{k}",
                f"ATP turnover of zone {k}",
                atp,
                "",
                _apply("times", _ci("kdeg"), _ci(atp), _ci(f"V_z{k}")),
            ),
        ]
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" '
        'version="1">\n'
        '<model id="lobule" name="toy lobule" substanceUnits="mmol" timeUnits="min" '
        'volumeUnits="litre" extentUnits="mmol">'
        f"<listOfUnitDefinitions>{units}</listOfUnitDefinitions>"
        f"<listOfCompartments>{compartments}</listOfCompartments>"
        f"<listOfSpecies>{species}</listOfSpecies>"
        f"<listOfParameters>{parameters}</listOfParameters>"
        f"<listOfReactions>{''.join(reactions)}</listOfReactions>"
        "</model>\n</sbml>\n"
    )


def write_model(path: Path = MODEL_PATH) -> Path:
    """Write the SBML of the toy lobule.

    Args:
        path: the file, `lobule.xml` next to this module by default.

    Returns:
        The file.
    """
    path.write_text(model_sbml(), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_model())
