"""The toy model of the population panel demo: the clearance of a dye by the liver.

A dose of a dye (`DOSE`, mg) is given into the plasma (`plasma`, 0.04 l per
kg body weight `BW`), and the liver takes the concentration of the dye in
the plasma (`C`, mg/l) up at a rate proportional to the liver volume per kg
(`FVli`), to the factors of the blood flow (`f_bloodflow`) and of the uptake
(`f_uptake`) of a patient and to the liver left after a resection of the
fraction `resection_rate`:

    dC/dt = -kup * f_uptake * f_bloodflow * (1 - resection_rate) * FVli * BW / plasma * C

The concentration is a parameter of a rate rule and no species, so its
selection `C` is the concentration a population panel reduces (the selection
of a species is its amount). The cardiac output per kg (`COBW`, ml/s/kg) and
the fraction of it which reaches the liver (`FQh`) are the constants the
population panel turns a drawn hepatic blood flow per kg into the factor of
the blood flow with. It is no model of a liver: it is the smallest model a
population panel has something to show on, which `examples.panels.population`
serves and the tests of the population panels run.

    python -m examples.panels.population_model

writes `population.xml` next to this module, which is committed; the test of
the example checks that it is the file this module writes.
"""

from pathlib import Path
from typing import Final

from sbmlsim.simulator.formula import formula_mathml

#: the SBML of the model next to this module
MODEL_PATH: Final = Path(__file__).parent / "population.xml"

#: the constant parameters as (id, value, unit, name)
_PARAMETERS: Final = (
    ("BW", 75.0, "kg", "body weight"),
    ("FVli", 0.0021, "l_per_kg", "liver volume per kg body weight"),
    ("f_bloodflow", 1.0, "dimensionless", "factor of the hepatic blood flow"),
    ("f_uptake", 1.0, "dimensionless", "factor of the uptake of the dye"),
    ("COBW", 1.5, "ml_per_s_kg", "cardiac output per kg body weight"),
    ("FQh", 0.25, "dimensionless", "fraction of the cardiac output to the liver"),
    ("DOSE", 37.5, "mg", "dose of the dye"),
    ("resection_rate", 0.0, "dimensionless", "resected fraction of the liver"),
    ("kup", 0.3, "per_min", "uptake of the dye by the liver"),
)

#: the units as (id, the units of its definition as (kind, exponent, scale,
#: multiplier))
_UNITS: Final = (
    ("min", (("second", 1, 0, 60),)),
    ("per_min", (("second", -1, 0, 60),)),
    ("mg", (("gram", 1, -3, 1),)),
    ("kg", (("gram", 1, 3, 1),)),
    ("mg_per_l", (("gram", 1, -3, 1), ("litre", -1, 0, 1))),
    ("l_per_kg", (("litre", 1, 0, 1), ("gram", -1, 3, 1))),
    (
        "ml_per_s_kg",
        (("litre", 1, -3, 1), ("second", -1, 0, 1), ("gram", -1, 3, 1)),
    ),
)

#: the initial assignments as (symbol, formula)
_ASSIGNMENTS: Final = (("plasma", "0.04*BW"), ("C", "DOSE/plasma"))

#: the rate of change of the concentration of the dye in the plasma
_RATE: Final = "-(kup*f_uptake*f_bloodflow*(1 - resection_rate)*FVli*BW/plasma*C)"


def model_sbml() -> str:
    """Get the SBML of the toy model, see the module."""
    units = "".join(
        f'<unitDefinition id="{sid}"><listOfUnits>'
        + "".join(
            f'<unit kind="{kind}" exponent="{exponent}" scale="{scale}" '
            f'multiplier="{multiplier}"/>'
            for kind, exponent, scale, multiplier in parts
        )
        + "</listOfUnits></unitDefinition>"
        for sid, parts in _UNITS
    )
    parameters = "".join(
        f'<parameter id="{sid}" name="{name}" value="{value!r}" units="{unit}" '
        'constant="true"/>'
        for sid, value, unit, name in _PARAMETERS
    )
    parameters += (
        '<parameter id="C" name="dye in the plasma" units="mg_per_l" constant="false"/>'
    )
    assignments = "".join(
        f'<initialAssignment symbol="{symbol}">{formula_mathml(formula)}'
        "</initialAssignment>"
        for symbol, formula in _ASSIGNMENTS
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" '
        'version="1">\n'
        '<model id="population" name="toy clearance of a dye" timeUnits="min">'
        f"<listOfUnitDefinitions>{units}</listOfUnitDefinitions>"
        '<listOfCompartments><compartment id="plasma" name="plasma" '
        'spatialDimensions="3" units="litre" constant="true"/></listOfCompartments>'
        f"<listOfParameters>{parameters}</listOfParameters>"
        f"<listOfInitialAssignments>{assignments}</listOfInitialAssignments>"
        f'<listOfRules><rateRule variable="C">{formula_mathml(_RATE)}</rateRule>'
        "</listOfRules>"
        "</model>\n</sbml>\n"
    )


def write_model(path: Path = MODEL_PATH) -> Path:
    """Write the SBML of the toy model.

    Args:
        path: the file, `population.xml` next to this module by default.

    Returns:
        The file.
    """
    path.write_text(model_sbml(), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_model())
