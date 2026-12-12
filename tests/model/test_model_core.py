"""The model of an SBML model in sbmlsim-core.

The states, values as loaded and tolerances are compared with the ones of
roadrunner on the HCTZ model, recorded before the switch to the engine core
(`tests/data/before_switch/model_core.json`).
"""

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("sbmlsim_core")

from sbmlsim.engine import UnsupportedModelError, import_core
from sbmlsim.model import AbstractModel, SBMLModel, load_model, model_core, model_sbml
from sbmlsim.model.model_core import (
    COMPILED,
    DEFAULT_SETTINGS,
    INTEGRATOR,
)
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.resources import DEMO_SBML, HCTZ_SBML, REPRESSILATOR_SBML
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator
from tests.simulator.models import ALGEBRAIC, sbml

#: a model with a cycle of assignment rules, which the compiler of the engine
#: refuses: `x` reads `y` and `y` reads `x`
CYCLIC = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="cyclic">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
      <parameter id="y" value="2" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <assignmentRule variable="x">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><ci>y</ci></math>
      </assignmentRule>
      <assignmentRule variable="y">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><ci>x</ci></math>
      </assignmentRule>
    </listOfRules>
  </model>
</sbml>
"""

#: a model whose rate rule draws from a distribution of distrib, which the
#: compiler of the engine refuses: since sbmlsim-core 0.78.0 it compiles a draw
#: in an initial assignment only, from the seed of a request
DRAWN = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core"
  xmlns:distrib="http://www.sbml.org/sbml/level3/version1/distrib/version1"
  level="3" version="2" distrib:required="true">
  <model id="drawn">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><csymbol encoding="text"
            definitionURL="http://www.sbml.org/sbml/symbols/distrib/normal">normal
            </csymbol><cn>0</cn><cn>1</cn></apply>
        </math>
      </rateRule>
    </listOfRules>
  </model>
</sbml>
"""


def per_state(model: SBMLModel) -> list[float]:
    """Get the absolute tolerance of every state of a request of a model."""
    tolerance = model.request_settings()["absolute_tolerance"]
    assert isinstance(tolerance, dict), tolerance
    return [float(value) for value in tolerance["per_state"]]


#: the states, values as loaded and absolute tolerances of CVODE of the HCTZ
#: model in roadrunner, recorded before the switch to the engine core
ROADRUNNER: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[1] / "data" / "before_switch" / "model_core.json"
    ).read_text(encoding="utf-8")
)["data"]


def tolerance_vector(name: str) -> list[float]:
    """Get the recorded absolute tolerance of every state of CVODE in roadrunner."""
    return ROADRUNNER["tolerance_vectors"][name]


@pytest.fixture
def hctz_core() -> SBMLModel:
    """Get the HCTZ model in sbmlsim-core."""
    model = load_model(HCTZ_SBML)
    assert isinstance(model, SBMLModel)
    return model


def test_a_core_model_loads_and_reports_its_states(hctz_core: SBMLModel) -> None:
    """The model is loaded by the engine and its states are entities of the model."""
    assert hctz_core.engine == "core"
    assert "time" not in hctz_core.state_ids()
    assert set(hctz_core.state_ids()) <= set(hctz_core.symbols.species) | set(
        hctz_core.symbols.rate_rules
    )


def test_the_states_are_the_states_of_roadrunner(hctz_core: SBMLModel) -> None:
    """The states are the ones of roadrunner in its order, which the tolerances follow."""
    assert hctz_core.state_ids() == ROADRUNNER["state_ids"]


def test_loaded_value_is_the_model_as_loaded(hctz_core: SBMLModel) -> None:
    """A value of the model as loaded is the one of roadrunner."""
    for sid, value in ROADRUNNER["loaded_values"].items():
        assert hctz_core.loaded_value(sid) == pytest.approx(value, rel=1e-12)
    with pytest.raises(KeyError):
        hctz_core.loaded_value("no_such_entity")


def test_value_is_the_value_as_loaded(hctz_core: SBMLModel) -> None:
    """The engine is stateless, so a current value is the value as loaded."""
    assert hctz_core.value("Vli") == hctz_core.loaded_value("Vli")
    assert hctz_core.value("time") == 0.0
    with pytest.raises(RuntimeError, match="no_such_entity"):
        hctz_core.value("no_such_entity")


def test_has_selection_covers_the_default_selections(hctz_core: SBMLModel) -> None:
    """Every default selection of the model is one the engine delivers."""
    assert all(hctz_core.has_selection(s) for s in hctz_core.default_selections())
    assert hctz_core.has_selection("time")
    assert not hctz_core.has_selection("no_such_entity")


def test_the_selections_are_set_and_checked(hctz_core: SBMLModel) -> None:
    """The selections are the default ones, given ones are checked against the model."""
    assert hctz_core.selections == hctz_core.default_selections()
    assert not hctz_core.selections_given
    hctz_core.set_selections(["time", "[Cve_hctz]"])
    assert hctz_core.selections == ["time", "[Cve_hctz]"]
    assert hctz_core.selections_given
    with pytest.raises(ValueError, match="no_such_entity"):
        hctz_core.set_selections(["no_such_entity"])


def test_two_models_of_one_sbml_share_the_compiled_model() -> None:
    """A model is compiled and loaded once per SBML in a process."""
    a = load_model(AbstractModel(source=HCTZ_SBML))
    b = load_model(AbstractModel(source=HCTZ_SBML))
    assert isinstance(a, SBMLModel)
    assert isinstance(b, SBMLModel)
    assert a.loaded is b.loaded
    assert a is not b
    assert any(loaded is a.loaded for loaded in COMPILED.values())


def test_a_model_is_loaded_without_the_derivatives_in_its_parameters() -> None:
    """`model_jac_p` is compiled for the forward sensitivities only, at their first run.

    The model with it simulates every timecourse bitwise as the one without
    it, and its sensitivities are the ones of a model compiled with it; their
    run has the states of the plain run within the tolerances.
    """
    import numpy as np

    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

    model = load_model(AbstractModel(source=REPRESSILATOR_SBML, parameters={"jp": 1.0}))
    assert isinstance(model, SBMLModel)
    assert model.loaded.description.get("jacobian_p") is None
    assert model._sensitivity_model is None
    simulator = Simulator()
    simulation = Simulation(end=50, steps=25)
    without = simulator.simulate(model, simulation).values
    sensitivities = simulator.sensitivities(model, simulation, parameters=["KM"])
    with_p = model.sensitivity_model()
    assert with_p is not model.loaded
    assert with_p.description.get("jacobian_p") is not None
    again = load_model(AbstractModel(source=REPRESSILATOR_SBML, parameters={"jp": 1.0}))
    assert isinstance(again, SBMLModel)
    assert again.sensitivity_model() is with_p

    # the descriptions are the same but for the derivatives in the parameters
    def without_p(description: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in description.items()
            if k not in ("jacobian_p", "n_constants")
        }

    # the descriptions are the same but for the derivatives in the parameters
    # and the constants of the module they read
    assert without_p(with_p.description) == without_p(model.loaded.description)
    # a timecourse of the model with them is the one of the model without them
    model.loaded, loaded = with_p, model.loaded
    model._instance = None
    try:
        with_jacobian = simulator.simulate(model, simulation).values
    finally:
        model.loaded = loaded
        model._instance = None
    assert np.array_equal(with_jacobian.view(np.uint64), without.view(np.uint64))
    # the sensitivities take part in the error test of a step (sbmlsim-core
    # 0.83.1), so the states of their run are the ones of other steps than
    # the plain run: the two differ by their global errors at the relative
    # tolerance 1e-10 of the simulator, 4.9e-10 of a state at most
    np.testing.assert_allclose(sensitivities.result.values, without, rtol=1e-8, atol=0)
    assert np.isfinite(sensitivities.values).all()


def test_a_model_with_added_parameters_is_compiled_on_its_own() -> None:
    """The compiled model is the SBML with the added parameters, see `COMPILED`."""
    plain = load_model(AbstractModel(source=REPRESSILATOR_SBML))
    added = load_model(
        AbstractModel(source=REPRESSILATOR_SBML, parameters={"noise": 2.0})
    )
    assert isinstance(plain, SBMLModel)
    assert isinstance(added, SBMLModel)
    assert plain.loaded is not added.loaded
    assert added.loaded_value("noise") == 2.0
    assert not plain.has_selection("noise")


@pytest.mark.parametrize(
    ("sbml", "match"),
    [
        (CYCLIC, "cycle of assignment rules"),
        (DRAWN, "the draw normal of distrib in rateRule"),
    ],
)
def test_a_model_the_compiler_refuses_names_its_feature(sbml: str, match: str) -> None:
    """A model the compiler of the engine refuses raises with its message."""
    with pytest.raises(UnsupportedModelError, match=match):
        load_model(AbstractModel(source=sbml))


def test_a_model_with_an_algebraic_rule_loads() -> None:
    """An algebraic rule was refused until sbmlsim-core 0.10.0, which solves it.

    The matched unknown `y` is appended to the state vector as the algebraic
    suffix, so both parameters of the model are selections of it.
    """
    model = load_model(AbstractModel(source=ALGEBRAIC))
    assert isinstance(model, SBMLModel)
    assert model.has_selection("x")
    assert model.has_selection("y")


def test_a_model_the_engine_cannot_load_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `LoadError` of the engine is an `UnsupportedModelError` as a `CompileError` is.

    Nothing of the bindings reaches a caller of `load_model`, which knows the
    errors of sbmlsim only.
    """
    core = import_core()

    class _Runtime:
        def load_compiled(self, compiled: Any) -> Any:
            raise core.LoadError("the module does not match its description")

    monkeypatch.setattr(model_core, "runtime", lambda *args, **kwargs: _Runtime())
    # an SBML of its own, so that the compiled model of another test is not read
    model = AbstractModel(source=REPRESSILATOR_SBML, parameters={"refused_load": 1.0})
    with pytest.raises(UnsupportedModelError, match="cannot load"):
        load_model(model)
    assert not any("refused_load" in key[0] for key in COMPILED), (
        "a model which was not loaded is no entry of the cache"
    )


def test_an_interrupted_read_of_the_loaded_values_names_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The values of a model as loaded are read in the engine, which a deadline interrupts.

    The read follows the load of the module and is part of the load of the
    model: a deadline which fired in it reached the caller of `load_model` as
    the `LoadError` of the bindings with the trap of the engine, which named
    no deadline, under the load of a machine (#668). Any other failure of it
    is a model the engine cannot load, as one of the load of the module.
    """
    core = import_core()
    loaded = load_model(REPRESSILATOR_SBML)
    assert isinstance(loaded, SBMLModel)
    description = loaded.description

    class _Loaded:
        """A loaded model whose values as loaded fail with the given message."""

        def __init__(self, message: str) -> None:
            self.message = message
            self.description = description

        def initial_values(self) -> dict[str, float]:
            raise core.LoadError(self.message)

    def compiled(message: str) -> Any:
        return lambda sbml, label, **kwargs: _Loaded(message)

    monkeypatch.setattr(model_sbml, "compiled_model", compiled("wasm trap: interrupt"))
    with pytest.raises(RuntimeError, match="wall clock deadline") as caught:
        load_model(REPRESSILATOR_SBML)
    assert model_core.TIMEOUT_VARIABLE in str(caught.value)

    monkeypatch.setattr(model_sbml, "compiled_model", compiled("out of memory"))
    with pytest.raises(UnsupportedModelError, match="cannot load"):
        load_model(REPRESSILATOR_SBML)


def test_the_absolute_tolerance_is_a_vector_in_the_state_order(
    hctz_core: SBMLModel,
) -> None:
    """The tolerance of every state is the one roadrunner sets on CVODE."""
    tolerance = AbsoluteTolerance(amount=1e-10, concentration=1e-9, other=1e-8)
    hctz_core.set_integrator_settings(absolute_tolerance=tolerance)
    tolerances = per_state(hctz_core)
    assert len(tolerances) == len(hctz_core.state_ids())
    assert tolerances == pytest.approx(tolerance_vector("per_kind"), rel=1e-12)
    assert len(set(tolerances)) > 1


@pytest.mark.parametrize(
    ("tolerance", "expected"),
    [
        (AbsoluteTolerance(), [1e-10, 1e-10, 1e-9]),
        (AbsoluteTolerance(ids={"A": 1e-8}), [1e-6, 1e-10, 1e-9]),
        (AbsoluteTolerance(relative=1e-7), [2e-7, 1e-9, 3e-6]),
        (AbsoluteTolerance(relative=1e-7, scales={"A": 5}), [5e-5, 1e-9, 3e-6]),
    ],
)
def test_a_concentration_rate_rule_gets_a_concentration_weight(
    tolerance: AbsoluteTolerance, expected: list[float]
) -> None:
    """A is integrated as a concentration in a growing compartment, B as an amount."""
    source = sbml("""
        model varying
          compartment V0 = 0.01, V1 = 10
          species A in V0 = 2, B in V1 = 3
          V0' = 0.01
          A' = -0.2 * A
          decay: B -> ; 0.2 * B * V1
        end
    """)
    simulator = Simulator(absolute_tolerance=tolerance)
    model = simulator.load(source)
    result = simulator.run(model, Simulation(end=1, steps=4))
    assert model.state_ids() == ["A", "V0", "B"]
    assert model.stored_concentrations() == {"A"}
    assert per_state(model) == pytest.approx(expected, rel=1e-14, abs=0)
    assert model.tolerances()["absolute_tolerance"].tolist() == pytest.approx(
        expected, rel=1e-14, abs=0
    )
    assert result["[A]"].values.ravel()[-1] == pytest.approx(
        2 * math.exp(-0.2), rel=5e-5
    )


def test_zero_initial_concentration_uses_the_per_kind_tolerance() -> None:
    """A fixed non-unit volume leaves the concentration fallback unchanged."""
    xml = """<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core"
                   level="3" version="2">
      <model id="fixed"><listOfCompartments>
        <compartment id="V" size="10" spatialDimensions="3" constant="true"/>
      </listOfCompartments><listOfSpecies>
        <species id="S" compartment="V" initialConcentration="0"
          hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      </listOfSpecies><listOfRules><rateRule variable="S">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math>
      </rateRule></listOfRules></model></sbml>"""
    simulator = Simulator(
        absolute_tolerance=AbsoluteTolerance(concentration=3e-9, relative=1e-4)
    )
    model = simulator.load(xml)
    assert model.stored_concentrations() == {"S"}
    assert per_state(model) == [3e-9]
    result = simulator.run(model, Simulation(end=1, steps=4))
    assert result["[S]"].values.ravel()[-1] == pytest.approx(1.0)


def test_a_relative_tolerance_scales_every_state_as_in_roadrunner(
    hctz_core: SBMLModel,
) -> None:
    """A tolerance relative to the scale of a state reads the values as loaded."""
    tolerance = AbsoluteTolerance(relative=1e-8)
    hctz_core.set_integrator_settings(absolute_tolerance=tolerance)
    assert per_state(hctz_core) == pytest.approx(
        tolerance_vector("relative"), rel=1e-12
    )


def test_a_float_absolute_tolerance_is_the_vector_of_roadrunner(
    hctz_core: SBMLModel,
) -> None:
    """A float absolute tolerance is the tolerance of every kind, as in roadrunner.

    The engine integrates with the tolerances of the states and not with one
    number for all of them, which the `scalar` of its contract would be: the
    tolerance of a species of a concentration is scaled by the volume of its
    compartment, so a float gives the vector roadrunner sets on CVODE.
    """
    hctz_core.set_integrator_settings(absolute_tolerance=1e-9)
    assert hctz_core.absolute_tolerance == AbsoluteTolerance.of(1e-9)
    assert per_state(hctz_core) == pytest.approx(tolerance_vector("float"), rel=1e-12)
    # the state of the integrator carries the tolerance as given
    settings = dict(hctz_core.integrator_state()[1])
    assert settings["absolute_tolerance"] == AbsoluteTolerance.of(1e-9)


def test_the_settings_of_a_request_are_complete_and_accepted() -> None:
    """The settings of a request are the ones of the model and the engine takes them."""
    model = load_model(REPRESSILATOR_SBML)
    assert isinstance(model, SBMLModel)
    model.set_integrator_settings(
        relative_tolerance=1e-10,
        maximum_num_steps=10000,
        maximum_time_step=0.5,
        initial_time_step=1e-3,
        stiff=False,
    )
    settings = model.request_settings()
    assert settings["relative_tolerance"] == 1e-10
    assert settings["maximum_num_steps"] == 10000
    assert settings["maximum_time_step"] == 0.5
    assert settings["initial_time_step"] == 1e-3
    assert settings["stiff"] is False
    output = model.loaded.instance().simulate(
        {
            "contract": "simulation/1",
            "start": 0.0,
            "end": 10.0,
            "output": {"uniform": {"steps": 5}},
            "preinit": [],
            "changes": [],
            "steady_state": None,
            "selections": ["time", "PX"],
            "seed": 1,
            "settings": settings,
        }
    )
    assert output.columns == ["time", "PX"]
    assert output.values.shape == (6, 2)


def test_the_order_of_the_method_reaches_the_request_and_the_engine() -> None:
    """`maximum_bdf_order` is a setting of the engine and bounds its steps."""
    model = load_model(REPRESSILATOR_SBML)
    assert isinstance(model, SBMLModel)
    assert {"maximum_bdf_order", "maximum_adams_order", "minimum_time_step"} <= (
        model_core.REQUEST_SETTINGS
    )
    assert not hasattr(model_core, "IGNORED_SETTINGS")
    model.set_integrator_settings(relative_tolerance=1e-10, maximum_bdf_order=2)
    settings = model.request_settings()
    # a whole number, which the `u8` of the request takes and `2.0` would not
    assert settings["maximum_bdf_order"] == 2
    assert isinstance(settings["maximum_bdf_order"], int)
    request = {
        "contract": "simulation/1",
        "start": 0.0,
        "end": 200.0,
        "output": {"uniform": {"steps": 20}},
        "preinit": [],
        "changes": [],
        "steady_state": None,
        "selections": ["time", "PX"],
        "seed": 1,
        "settings": settings,
    }
    instance = model.loaded.instance()
    instance.simulate(request)
    capped = instance.stats()
    free = dict(settings)
    del free["maximum_bdf_order"]
    instance.simulate({**request, "settings": free})
    unbounded = instance.stats()
    assert capped["last_order"] <= 2
    assert unbounded["last_order"] > 2
    assert capped["steps"] > unbounded["steps"]


def test_an_order_which_is_no_whole_number_is_refused() -> None:
    """The order of a method is a whole number which is not negative."""
    model = load_model(REPRESSILATOR_SBML)
    assert isinstance(model, SBMLModel)
    with pytest.raises(ValueError, match="the order of a method"):
        model.set_integrator_settings(maximum_bdf_order=2.5)
    with pytest.raises(ValueError, match="the order of a method"):
        model.set_integrator_settings(maximum_adams_order=-1)
    # 0 is the default of the solver
    model.set_integrator_settings(maximum_bdf_order=0)
    assert model.request_settings()["maximum_bdf_order"] == 0


@pytest.mark.parametrize(
    "name",
    [
        "variable_step_size",
        "jacobian",
        "linear_solver",
        "multiple_steps",
        "max_output_rows",
    ],
)
def test_a_setting_the_request_has_no_field_for_is_refused(name: str) -> None:
    """A setting of roadrunner which the request has no field for is no setting."""
    with pytest.raises(ValueError, match=rf"no settings \['{name}'\]"):
        SBMLModel(source=REPRESSILATOR_SBML, settings={name: True})
    model = SBMLModel(source=REPRESSILATOR_SBML, settings={"initial_time_step": 0.1})
    with pytest.raises(ValueError, match=rf"no settings \['{name}'\]"):
        model.set_integrator_settings(**{name: False, "relative_tolerance": 1e-9})
    # the settings are as they were
    assert model.request_settings()["initial_time_step"] == 0.1
    assert model.request_settings()["relative_tolerance"] == 1e-6


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"no_such_setting": 1.0}, "no settings"),
        ({"absolute_tolerance": True}, "The absolute tolerance is a number"),
        ({"absolute_tolerance": 0.0}, "finite and positive"),
        ({"maximum_num_steps": 0}, "positive integer"),
        ({"maximum_num_steps": 1.5}, "positive integer"),
        ({"relative_tolerance": -1.0}, "is a number"),
        ({"stiff": 2}, "is a boolean"),
    ],
)
def test_a_setting_which_is_not_valid_raises(
    settings: dict[str, Any], match: str
) -> None:
    """A name which is no setting of roadrunner and a value which is not valid raise."""
    model = load_model(REPRESSILATOR_SBML)
    assert isinstance(model, SBMLModel)
    before = model.request_settings()
    with pytest.raises(ValueError, match=match):
        model.set_integrator_settings(**{"maximum_time_step": 0.25, **settings})
    assert model.request_settings() == before


@pytest.mark.parametrize("order", ["first", "last"])
def test_an_absolute_tolerance_which_is_not_valid_sets_nothing(order: str) -> None:
    """A tolerance of a scale of no state leaves the model as it was.

    The tolerances of the states are computed before anything is set, so the
    other settings of the call are not set either, whatever their order, and
    the model keeps simulating with its tolerance.
    """
    model = load_model(REPRESSILATOR_SBML)
    assert isinstance(model, SBMLModel)
    before = model.request_settings()
    tolerance = model.absolute_tolerance
    refused = AbsoluteTolerance(relative=1e-6, scales={"nope": 1.0})
    settings: dict[str, Any] = {"absolute_tolerance": refused}
    settings = (
        {**settings, "maximum_time_step": 0.25}
        if order == "first"
        else {"maximum_time_step": 0.25, **settings}
    )
    with pytest.raises(ValueError, match="nope"):
        model.set_integrator_settings(**settings)
    assert model.absolute_tolerance == tolerance
    assert model.request_settings() == before
    integrator, state = model.integrator_state()
    with pytest.raises(ValueError, match="nope"):
        model.set_integrator_state(
            (integrator, (*state[:1], ("absolute_tolerance", refused)))
        )
    assert model.request_settings() == before


def test_the_state_of_the_integrator_is_complete_and_round_trips(
    hctz_core: SBMLModel,
) -> None:
    """Every setting of a request is in the state, which is set again as it is."""
    tolerance = AbsoluteTolerance(other=1e-9)
    hctz_core.set_integrator_settings(
        absolute_tolerance=tolerance, relative_tolerance=1e-11, stiff=False
    )
    integrator, settings = hctz_core.integrator_state()
    assert integrator == INTEGRATOR
    assert dict(settings) == {
        **DEFAULT_SETTINGS,
        "absolute_tolerance": tolerance,
        "relative_tolerance": 1e-11,
        "stiff": False,
    }
    other = load_model(HCTZ_SBML)
    assert isinstance(other, SBMLModel)
    # the state replaces the settings of a model which carries its own
    other.set_integrator_settings(relative_tolerance=1e-5, maximum_num_steps=100)
    other.set_integrator_state((integrator, settings))
    assert other.integrator_state() == (integrator, settings)
    assert other.request_settings() == hctz_core.request_settings()
    # a setting which the state has not is dropped, the state is the state
    other.set_integrator_settings(maximum_bdf_order=2)
    assert other.integrator_state() != (integrator, settings)
    other.set_integrator_state((integrator, settings))
    assert other.integrator_state() == (integrator, settings)
    assert other.request_settings() == hctz_core.request_settings()
    with pytest.raises(ValueError, match="cvode"):
        other.set_integrator_state(("lsoda", settings))


def test_a_model_is_compiled_once_however_many_threads_ask_for_it() -> None:
    """The caches of the engine are filled once under a lock (#607).

    The service answers the panels of a model in the threads of its server,
    so a model of sbmlsim-core is loaded from several threads at once. The
    bindings were imported through `sys.modules` without the check that the
    module is initialized, which handed a thread a module whose attributes do
    not exist yet while another thread imported it, and the process crashed in
    the compiler of the engine; `COMPILED` is filled under a lock per key, so
    one SBML is compiled once while two are compiled at the same time.
    """
    import concurrent.futures as futures

    sbmls = [str(path) for path in (REPRESSILATOR_SBML, DEMO_SBML)]

    def load(index: int) -> tuple[int, int]:
        model = SBMLModel(source=sbmls[index % len(sbmls)], sid=f"m{index}")
        assert model.state_ids()
        return index % len(sbmls), id(model.loaded)

    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        loaded = list(pool.map(load, range(16)))

    assert len(loaded) == 16
    # every model of one SBML shares the compiled model of `COMPILED`, so the
    # SBML was compiled once whichever thread got there first
    for which in range(len(sbmls)):
        shared = {address for index, address in loaded if index == which}
        assert len(shared) == 1, shared


#: imports the bindings of the engine on a thread which then exits and
#: compiles a model on another thread, which crashed the process before #607,
#: see `sbmlsim.engine._imported_lastingly`; a subprocess, because the
#: bindings of this process are imported already
_DYING_THREAD = """
import concurrent.futures as futures

from sbmlsim.engine import import_core
from sbmlsim.model import SBMLModel
from sbmlsim.resources import REPRESSILATOR_SBML

with futures.ThreadPoolExecutor(max_workers=1) as first:
    first.submit(import_core).result()
with futures.ThreadPoolExecutor(max_workers=1) as second:
    model = second.submit(
        SBMLModel, source=str(REPRESSILATOR_SBML), sid="m"
    ).result()
assert model.state_ids()
print("compiled")
"""


def test_the_bindings_outlive_the_thread_which_imported_them() -> None:
    """The bindings are imported on a thread which lasts (#607).

    They do not outlive the thread which imported them: a process which
    imported them on a thread which then exited crashed with a segmentation
    fault when another thread compiled a model, which is what the service did
    when the threads of its server came and went (`sbmlsim.serve.runner`).
    """
    done = subprocess.run(
        [sys.executable, "-c", _DYING_THREAD],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert done.returncode == 0, (
        f"the process exited with {done.returncode}\n{done.stderr[-2000:]}"
    )
    assert "compiled" in done.stdout
