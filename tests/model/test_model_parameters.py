"""Parameters which a problem adds to a model, e.g. of the parameter table of PEtab."""

import pytest

from sbmlsim.model import AbstractModel
from sbmlsim.model.model_core import CoreSBMLModel
from sbmlsim.model.symbols import TargetKind
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator
from tests.simulator.models import sbml


def test_added_parameters_are_parameters_of_the_model() -> None:
    """An added parameter has its value, is a target and is not selected by default."""
    model = CoreSBMLModel(source=sbml(), parameters={"scale": 2.0})
    assert model.loaded_value("scale") == pytest.approx(2.0)
    assert model.symbols.kind("scale") is TargetKind.PARAMETER
    assert model.selections is not None
    assert "scale" not in model.selections
    simulation = Simulation(end=1, times=[0.0, 1.0], preinit_changes={"scale": 3.0})
    model.set_selections(["time", "scale"])
    assert Simulator().simulate(model, simulation)["scale"][0] == pytest.approx(3.0)


def test_an_added_parameter_must_be_new() -> None:
    """An id of an entity of the model is not added."""
    with pytest.raises(ValueError, match="'k1'"):
        CoreSBMLModel(source=sbml(), parameters={"k1": 1.0})


def test_the_abstract_model_carries_the_parameters() -> None:
    """The parameters of an abstract model reach the loaded model."""
    abstract = AbstractModel(source=sbml(), parameters={"offset": 0.5})
    model = CoreSBMLModel.from_abstract_model(abstract)
    assert model.loaded_value("offset") == pytest.approx(0.5)
