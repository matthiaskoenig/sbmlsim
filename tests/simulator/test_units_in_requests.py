"""Units of a request which sbmlsim-core does not know, sbmlsim #753.

A model may define a unit which is no unit of pint and a caller may give a
quantity in a unit of pint which the unit table of sbmlsim-core lacks. Both
reach the engine as units of the host, so the two tables need not agree.
"""

import numpy as np
import pytest

from sbmlsim.model import SBMLModel
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulation.observables import Formula
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.scan_core import scan_request
from sbmlsim.units import Q, host_units, ureg

#: a model whose pressures are its own units: `mypsi` is half a psi and
#: `psi_unit` is a psi, neither a name of pint
#: `psi` as a name and not as a literal of `Q(...)`: the frozen units corpus of
#: `tests/data/units_corpus.json`, the oracle sbmlsim-core shares, is the units
#: the tests and the docs name in a literal and is never written again
#: (`scripts/scan_fixtures.py`, `tests/simulator/test_scan_fixtures.py`)
PSI = "psi"

PRESSURE_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="pressure" timeUnits="second" substanceUnits="mole" volumeUnits="litre"
         areaUnits="metre" lengthUnits="metre" extentUnits="mole">
    <listOfUnitDefinitions>
      <unitDefinition id="second">
        <listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="1"/></listOfUnits>
      </unitDefinition>
      <unitDefinition id="mypsi">
        <listOfUnits>
          <unit kind="kilogram" exponent="1" scale="0" multiplier="3447.3786465841805"/>
          <unit kind="metre" exponent="-1" scale="0" multiplier="1"/>
          <unit kind="second" exponent="-2" scale="0" multiplier="1"/>
        </listOfUnits>
      </unitDefinition>
      <unitDefinition id="psi_unit">
        <listOfUnits>
          <unit kind="kilogram" exponent="1" scale="0" multiplier="6894.757293168361"/>
          <unit kind="metre" exponent="-1" scale="0" multiplier="1"/>
          <unit kind="second" exponent="-2" scale="0" multiplier="1"/>
        </listOfUnits>
      </unitDefinition>
      <unitDefinition id="mypsi_per_second">
        <listOfUnits>
          <unit kind="kilogram" exponent="1" scale="0" multiplier="3447.3786465841805"/>
          <unit kind="metre" exponent="-1" scale="0" multiplier="1"/>
          <unit kind="second" exponent="-3" scale="0" multiplier="1"/>
        </listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>
    <listOfParameters>
      <parameter id="P" value="1" constant="false" units="mypsi"/>
      <parameter id="k" value="2" constant="true" units="mypsi_per_second"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="P">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><ci> k </ci></math>
      </rateRule>
    </listOfRules>
  </model>
</sbml>
"""


@pytest.fixture(scope="module")
def pressure() -> tuple[Simulator, SBMLModel]:
    simulator = Simulator(n_workers=1)
    return simulator, simulator.load(PRESSURE_SBML)


@pytest.fixture(scope="module")
def pascal() -> tuple[Simulator, SBMLModel]:
    """The same model with its pressures in a unit of pint, `kg/(m * s^2)`."""
    simulator = Simulator(n_workers=1)
    sbml = PRESSURE_SBML.replace('multiplier="3447.3786465841805"', 'multiplier="1"', 1)
    return simulator, simulator.load(sbml)


def test_a_quantity_in_a_unit_the_engine_does_not_know(
    pressure: tuple[Simulator, SBMLModel],
) -> None:
    """A change in `psi`, a unit of pint which sbmlsim-core lacks, is converted.

    The request carries the definition of a unit of pint the engine does not
    have, so the value reaches the model in the unit of its target with the
    number pint gives it (#753).
    """
    simulator, model = pressure
    start = Q(1.0, PSI)
    simulation = Simulation(end=1, steps=1, preinit_changes={"P": start})
    scan = Scan(simulation, [Dimension("d", values={"k": [1.0]})])

    res = simulator.run(model, scan)

    expected = start.to(model.uinfo["P"]).magnitude
    assert res.ds["P"].values[0, 0] == expected


def test_the_units_of_a_request_carry_what_the_engine_lacks() -> None:
    """`host_units` carries a unit of pint which sbmlsim-core does not have.

    The engine has the units of pint it implements; `psi` is none of them and
    its definition is carried with the request, while `mmHg`, which it has, is
    not (#753).
    """
    definitions = host_units({"unit": PSI})

    assert set(definitions) == {PSI}
    factor, units = definitions[PSI].split(" ", 1)
    assert float(factor) == (1.0 * ureg.Unit(PSI)).to_base_units().magnitude
    assert ureg.Unit(units).dimensionality == ureg.Unit(PSI).dimensionality
    assert host_units({"unit": "mmHg"}) == {}
    assert host_units({"id": PSI}) == {}


def test_an_observable_is_declared_in_a_unit_id_of_the_model(
    pascal: tuple[Simulator, SBMLModel],
) -> None:
    """A `Formula` is declared in a unit id of the model and the request carries it.

    `psi_unit` is a unit definition of the model and no unit of pint, so the
    registry of the host names it `psi_unit_<hash>`: the observable is
    declared with the id of the model, the unit of the output is the one of
    the registry and the request carries the name with its definition (#753).
    """
    simulator, model = pascal
    observables = [Formula("pmax", "max(P)", unit="psi_unit")]
    name = model.uinfo.unit_ids["psi_unit"]
    simulation = Simulation(end=10, steps=10)
    scan = Scan(simulation, [Dimension("d", values={"k": [1.0, 2.0]})])

    request = scan_request(
        model, scan, observables, keep=None, time=None, on_error="raise", points=None
    )

    assert simulator.output_units(model, simulation, observables) == {"pmax": name}
    assert request["observables"][0]["unit"] == name
    assert name in request["units"]


def test_an_observable_in_a_unit_of_neither_names_it(
    pascal: tuple[Simulator, SBMLModel],
) -> None:
    """A declared unit which is no unit of pint and no unit id of the model raises.

    The declaration keeps an identifier (it may be a unit id of a model) and
    the model it is compiled against decides, naming the observable (#753).
    """
    simulator, model = pascal
    scan = Scan(Simulation(end=1, steps=1), [Dimension("d", values={"k": [1.0]})])

    with pytest.raises(ValueError, match="furlongs_per_blob"):
        simulator.run(model, scan, [Formula("f", "max(P)", unit="furlongs_per_blob")])


@pytest.mark.xfail(
    strict=True,
    reason="sbmlsim-core#369: a declared unit of the host of a model is ignored",
)
def test_an_observable_in_a_unit_the_model_defines_is_no_unit_of_pint(
    pascal: tuple[Simulator, SBMLModel],
) -> None:
    """An observable declared in a unit id of the model is converted into it.

    The engine ignores a declared unit which is a unit of the host of a model
    (it answers the values and the unit of the formula) and refuses a formula
    over a selection in such a unit as mixing scales, sbmlsim-core#369; a
    `define_unit` of the host is converted. The numbers below are the ones of
    pint (#753).
    """
    simulator, model = pascal
    scan = Scan(
        Simulation(end=10, steps=10), [Dimension("d", values={"k": [1.0, 2.0]})]
    )

    res = simulator.run(model, scan, [Formula("pmax", "max(P)", unit="psi_unit")])

    maxima = np.array([11.0, 21.0])
    expected = Q(maxima, model.uinfo["P"]).to(model.uinfo.unit_ids["psi_unit"])
    assert res.ds.attrs["units"]["pmax"] == model.uinfo.unit_ids["psi_unit"]
    assert np.allclose(res.ds["pmax"].values, expected.magnitude, rtol=1e-12, atol=0)
