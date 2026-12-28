"""The references of the targets of a design."""

from pathlib import Path

import libsbml
import numpy as np
import pytest

from sbmlsim import Q
from sbmlsim.model import SBMLModel
from sbmlsim.sensitivity.parameters import parameters_from_sbml
from sbmlsim.simulation import Scan, Simulation, sampling
from sbmlsim.simulation.sampling import parameters_of, references
from sbmlsim.simulator import Simulator
from sbmlsim.units import Quantity, UnitRegistry, host_units
from tests.simulator.models import (
    SPECIES_KINDS,
    VOLUME_OF_THE_REST,
    sbml,
    sbml_minutes,
    sbml_pk,
)


def test_the_references_are_the_values_after_the_preinitialization() -> None:
    model = Simulator().load(sbml())
    refs = references(model, ["k1", "pinit", "X"])
    assert refs == {"k1": 0.8, "pinit": 4.0, "X": 12.0}
    changed = references(
        model, ["k1", "pinit"], Simulation(end=1, preinit_changes={"f": 5.0, "k1": 2.0})
    )
    # pinit = 2 f is an initial assignment of the changed f
    assert changed == {"k1": 2.0, "pinit": 10.0}


def test_the_changes_of_the_model_are_defaults() -> None:
    model = SBMLModel(source=sbml(), changes={"f": 3.0})
    assert references(model, ["pinit"])["pinit"] == pytest.approx(6.0)


def test_a_reference_has_the_unit_of_its_target() -> None:
    refs = references(Simulator().load(sbml_minutes()), ["f"])
    assert refs["f"] == Q(2.0, "mg")


def test_an_unknown_target_raises() -> None:
    with pytest.raises(ValueError, match="'nope'"):
        references(Simulator().load(sbml()), ["nope"])


def test_the_parameters_of_a_model() -> None:
    model = Simulator().load(sbml())
    parameters = parameters_of(model)
    assert {"a0", "b0", "k1", "k2", "f"} <= set(parameters)
    assert not any(p.endswith("__initial") for p in parameters)
    assert "k1" not in parameters_of(model, exclude={"k1"})
    assert "k1" not in parameters_of(model, exclude="k1")
    assert "k2" in parameters_of(model, exclude="k1")
    assert "k1" not in parameters_of(model, exclude=lambda pid: pid.startswith("k"))
    assert {"A", "B", "X"} <= set(parameters_of(model, species=True))
    zero = SBMLModel(source=sbml(), changes={"k2": 0.0})
    assert "k2" not in parameters_of(zero)
    assert "k2" in parameters_of(zero, exclude_zero=False)


def test_the_ids_of_the_sbml_are_read_once_per_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ids of a model are the ones sbmlsim-core read at its load, kept (#332)."""
    model = Simulator().load(sbml())

    def refused(*args: object, **kwargs: object) -> None:
        raise AssertionError("a document of libsbml is read")

    monkeypatch.setattr(libsbml, "readSBMLFromString", refused)
    first = parameters_of(model, species=True)
    for _ in range(3):
        assert parameters_of(model, species=True) == first
    assert model.sbml_ids() is model.sbml_ids()


def test_the_ids_of_the_sbml_are_the_same_for_every_engine() -> None:
    """The ids are read from the SBML of the model, whatever its engine."""
    rr = Simulator().load(sbml_pk())
    core = Simulator().load(sbml_pk())
    assert rr.sbml_ids() == core.sbml_ids()
    assert "ke" in core.sbml_ids().constant_parameters
    assert parameters_of(rr, exclude_zero=False) == parameters_of(
        core, exclude_zero=False
    )


def test_a_species_of_an_assignment_rule_is_no_parameter() -> None:
    """The species of an assignment rule are not listed, a change cannot set them (#300).

    A design of all parameters and species then runs.
    """
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml(SPECIES_KINDS))
    targets = parameters_of(model, species=True)
    assert targets == ["B", "BW", "F", "I", "N", "RR", "k"]
    design = sampling.local(targets, delta=0.1, model=model)
    result = simulator.run(model, Scan(Simulation(end=1, steps=2), [design]))
    assert result.ds.sizes["local"] == 2 * len(targets) + 1


def test_a_model_path_is_loaded() -> None:
    assert references(sbml(), ["k1"]) == {"k1": 0.8}


def test_the_references_leave_the_model_as_loaded() -> None:
    """The references of a design leave no pre-initialization in the model (#315).

    A fit reads the start values of its parameters from the model.
    """
    model = Simulator().load(sbml())
    refs = references(
        model, ["k1", "pinit"], Simulation(end=1, preinit_changes={"f": 5.0, "k1": 2.0})
    )
    assert refs == {"k1": 2.0, "pinit": 10.0}
    values = [model.value(sid) for sid in ("k1", "f", "pinit")]
    assert values == [0.8, 2.0, 4.0]
    parameters_of(model, simulation=Simulation(end=1, preinit_changes={"k1": 3.0}))
    assert model.value("k1") == 0.8


@pytest.mark.parametrize(
    "fraction, concentration", [(0.0611, 3.67), (0.0144, 3.64), (0.04, 4.96)]
)
def test_a_simulation_after_the_references_is_the_simulation_alone(
    fraction: float, concentration: float
) -> None:
    """The references of a volume and a concentration leave no trace (#322).

    The references are read after the pre-initialization of a simulation
    which sets a parameter of the volume of `S` and the concentration of
    `S`; the simulation after them on the same model equals the simulation
    on a fresh model, bitwise.
    """
    simulation = Simulation(end=10, steps=20, preinit_changes={"FVpa": 0.005})

    def run(model: SBMLModel) -> np.ndarray:
        model.set_selections(["time", "S", "[S]"])
        # the trace the references could leave is the state of the instance of
        # roadrunner, so the model of roadrunner is the one which is simulated
        # and a simulator of another engine would load one of its own (#607)
        result = Simulator(n_workers=1).run(model, simulation)
        return np.stack([np.asarray(result[k].values) for k in ("S", "[S]")])

    model = SBMLModel(source=sbml(VOLUME_OF_THE_REST))
    references(
        model,
        ["S"],
        Simulation(end=1, preinit_changes={"FVpa": fraction, "[S]": concentration}),
    )
    np.testing.assert_array_equal(
        run(model), run(SBMLModel(source=sbml(VOLUME_OF_THE_REST)))
    )


ANGLE = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="angles" timeUnits="second">
    <listOfUnitDefinitions>
      <unitDefinition id="degree">
        <listOfUnits>
          <unit kind="radian" exponent="1" scale="0" multiplier="0.0174532925199433"/>
        </listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>
    <listOfParameters>
      <parameter id="alpha" value="80" units="degree" constant="true"/>
    </listOfParameters>
  </model>
</sbml>
"""


def test_compiler_and_pint_can_name_the_same_angle_differently(tmp_path: Path) -> None:
    path = tmp_path / "angle.xml"
    path.write_text(ANGLE, encoding="utf-8")
    alpha = references(path, ["alpha"])["alpha"]
    assert isinstance(alpha, Quantity)
    assert alpha.m_as("radian") == pytest.approx(np.deg2rad(80))
    (parameter,) = parameters_from_sbml(path)
    assert (parameter.uid, parameter.value) == ("alpha", 80)
    model = SBMLModel(source=path)
    name = model.description["units"]["alpha"]
    assert Q(80, name).m_as("degree") == pytest.approx(80)
    if name in model.description.get("unit_definitions", {}):
        assert name in host_units(name)


@pytest.mark.parametrize(
    ("uid", "kind", "scale"),
    [("degree", "radian", 0.02), ("picosecond", "second", 2.5e-12)],
)
def test_reference_uses_the_model_registry_and_scale(
    uid: str, kind: str, scale: float
) -> None:
    xml = (
        ANGLE.replace("degree", uid)
        .replace("radian", kind)
        .replace("0.0174532925199433", str(scale))
    )
    registry = UnitRegistry()
    model = SBMLModel(source=xml, ureg=registry)
    alpha = references(model, ["alpha"])["alpha"]
    assert isinstance(alpha, Quantity)
    assert isinstance(alpha, registry.Quantity)
    assert alpha.m_as(kind) == pytest.approx(80 * scale, rel=1e-12, abs=0)
    assert alpha.units == registry.Unit(model.uinfo["alpha"])


def test_reference_matrix_matches_scalar_defaults_and_independent_changes() -> None:
    model = SBMLModel(source=sbml(), changes={"f": 3.0})
    targets = ["pinit", "k1", "pinit"]
    rows = [
        Simulation(end=1),
        Simulation(end=1, preinit_changes={"f": 5.0, "k1": 2.0}),
        Simulation(end=1),
    ]
    expected = [[6.0, 0.8, 6.0], [10.0, 2.0, 10.0], [6.0, 0.8, 6.0]]
    np.testing.assert_array_equal(
        sampling.reference_matrix(model, targets, rows), expected
    )
    assert sampling.reference_matrix(model, targets, []).shape == (0, 3)
    varied = [Simulation(end=1, seed=i) for i in (0, 1)]
    np.testing.assert_array_equal(
        sampling.reference_matrix(model, targets, varied), [expected[0], expected[0]]
    )
