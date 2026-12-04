"""Resolved model descriptions and compiled plans preserve their meaning.

The chunks of the workers of roadrunner, which checked the units of their
model before they executed, left with that code.
"""

from pathlib import Path

import numpy as np
import pytest

import sbmlsim.simulator.plan as plan_module
import sbmlsim.simulator.plans as plans_module
from sbmlsim.model import AbstractModel, SBMLModel
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.plan import Plan, model_units
from sbmlsim.units import UnitsInformation, ureg
from tests.simulator.models import PROBE, sbml, sbml_minutes


def test_loading_a_description_keeps_its_resolved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for directory, rate in [("first", 0.8), ("second", 0.1)]:
        path = tmp_path / directory
        path.mkdir()
        (path / "model.xml").write_text(
            sbml(PROBE.replace("k1 = 0.8", f"k1 = {rate}")), encoding="utf-8"
        )
    monkeypatch.chdir(tmp_path / "first")
    description = AbstractModel("model.xml", selections=["time", "k1"])
    monkeypatch.chdir(tmp_path / "second")
    model = Simulator(n_workers=1).load(description)
    assert model.source.path == description.source.path
    assert model.selections == description.selections
    result = Simulator(n_workers=1).simulate(description, Simulation(end=1, steps=1))
    np.testing.assert_array_equal(result["k1"], [0.8, 0.8])


def test_explicit_selections_override_model_description() -> None:
    description = AbstractModel(sbml(), selections=["time", "A"])
    model = SBMLModel.from_abstract_model(description, selections=["time", "B"])
    assert model.selections == ["time", "B"]


def test_a_plan_cannot_change_time_units_when_reused() -> None:
    simulator = Simulator(n_workers=1)
    seconds = simulator.load(sbml())
    minutes = simulator.load(sbml_minutes())
    definition = Simulation(end=ureg.Quantity(60, "second"), steps=1)
    plan = simulator.compile(seconds, definition)
    assert plan.units is not None
    with pytest.raises(ValueError, match="different model units"):
        simulator.simulate(minutes, plan)
    np.testing.assert_array_equal(simulator.simulate(minutes, definition).time, [0, 1])


def test_immediate_simulation_converts_units_without_building_a_plan_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml_minutes())

    def unexpected_contract(uinfo: UnitsInformation) -> None:
        pytest.fail("An immediately executed simulation built a reusable unit contract")

    monkeypatch.setattr(plans_module, "model_units", unexpected_contract)
    monkeypatch.setattr(plan_module, "model_units", unexpected_contract)
    result = simulator.simulate(model, Simulation(end=ureg.Quantity(60, "s"), steps=1))
    np.testing.assert_array_equal(result.time, [0, 1])


@pytest.mark.parametrize("override", ["instance", "base_class", "subclass"])
def test_immediate_simulation_uses_the_compile_override(
    override: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml())
    definition = Simulation(end=1, steps=1)
    replacement = simulator.compile(model, Simulation(end=3, steps=1))

    def custom_compile(
        self: Simulator, model: SBMLModel, simulation: Simulation
    ) -> Plan:
        return replacement

    if override == "instance":
        monkeypatch.setattr(simulator, "compile", custom_compile.__get__(simulator))
    elif override == "base_class":
        monkeypatch.setattr(Simulator, "compile", custom_compile)
    else:

        class CustomSimulator(Simulator):
            compile = custom_compile

        simulator = CustomSimulator(n_workers=1)

    np.testing.assert_array_equal(simulator.simulate(model, definition).time, [0, 3])


def test_a_plan_cannot_change_target_kinds_when_reused() -> None:
    simulator = Simulator(n_workers=1)
    amount = simulator.load(sbml())
    concentration = simulator.load(
        sbml(PROBE.replace("substanceOnly species X", "species X"))
    )
    plan = simulator.compile(amount, Simulation(end=1, steps=1))
    with pytest.raises(ValueError, match="different model symbols"):
        simulator.simulate(concentration, plan)


def test_compatible_plans_can_run_other_parameter_values() -> None:
    simulator = Simulator(n_workers=1)
    first = simulator.load(sbml())
    other = simulator.load(sbml(PROBE.replace("k1 = 0.8", "k1 = 0.1")))
    definition = Simulation(end=1, steps=1)
    plan = simulator.compile(first, definition).with_values({"a0": 2})
    result = simulator.simulate(other, plan)
    assert result["k1"][0] == 0.1
    assert result["A"][0] == 4


#: a model in years, a year in seconds: its reaction has the unit
#: `item/(31557600.0*s)`, a unit with a factor (Rahman_MBS2016 of the PEtab
#: benchmark collection)
YEAR_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="years" substanceUnits="item" timeUnits="year" extentUnits="item">
    <listOfUnitDefinitions>
      <unitDefinition id="year">
        <listOfUnits>
          <unit kind="second" exponent="1" scale="0" multiplier="31557600"/>
        </listOfUnits>
      </unitDefinition>
      <unitDefinition id="per_year">
        <listOfUnits>
          <unit kind="second" exponent="-1" scale="0" multiplier="31557600"/>
        </listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments>
      <compartment id="c" spatialDimensions="3" size="1" units="dimensionless"
                   constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="c" initialAmount="10" substanceUnits="item"
               hasOnlySubstanceUnits="true" boundaryCondition="false"
               constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.5" units="per_year" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="v" reversible="false">
        <listOfReactants>
          <speciesReference species="S" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci> k </ci><ci> S </ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""


def test_a_unit_with_a_factor_has_the_factor_in_its_scale() -> None:
    simulator = Simulator(n_workers=1)
    model = simulator.load(YEAR_SBML)
    assert model.uinfo["v"] == "item/(31557600.0*s)"
    plan = simulator.compile(model, Simulation(end=1, steps=1))
    assert plan.units is not None
    units = {key: (unit, scale) for key, unit, scale in plan.units}
    assert units["S"] == ("count", 1.0)
    # the unit of a reaction is derived from math and no part of the contract
    assert "v" in model.uinfo.derived and "v" not in units
    (contract,) = model_units(UnitsInformation({"v": model.uinfo["v"]}, ureg))
    assert contract == ("v", "count / second", pytest.approx(1 / 31557600))
    result = simulator.simulate(model, plan)
    assert result["S"][-1] == pytest.approx(10 * np.exp(-0.5), rel=1e-4)


def test_a_unit_pint_does_not_normalize_is_compared_as_it_is() -> None:
    uinfo = UnitsInformation({"x": "mole/(", "y": "mmol"}, ureg)
    assert model_units(uinfo) == (("x", "mole/(", None), ("y", "mole", 0.001))


def test_the_units_of_a_model_are_computed_once_per_content() -> None:
    uinfo = UnitsInformation({"x": "mmol", "y": "l"}, ureg)
    contract = model_units(uinfo)
    assert model_units(uinfo) is contract
    uinfo["x"] = "mol"
    assert model_units(uinfo) == (
        ("x", "mole", 1.0),
        ("y", "meter ** 3", pytest.approx(1e-3)),
    )
    uinfo.udict["y"] = "ml"
    assert model_units(uinfo)[1] == ("y", "meter ** 3", pytest.approx(1e-6))
    other = UnitsInformation(dict(uinfo.udict), ureg)
    assert model_units(other) == model_units(uinfo)


def test_a_simulation_checks_the_units_of_its_model_from_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml())
    plan = simulator.compile(model, Simulation(end=1, steps=1))
    calls: list[str] = []
    base_unit = plan_module._base_unit
    monkeypatch.setattr(
        plan_module,
        "_base_unit",
        lambda registry, unit: calls.append(unit) or base_unit(registry, unit),
    )
    simulator.simulate(model, plan)
    simulator.simulate(model, Simulation(end=1, steps=1))
    assert calls == []
