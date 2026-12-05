"""User-facing native Rust/PyO3 simulation without a Wasm execution route."""

from pathlib import Path

import numpy as np
import pytest

from sbmlsim.engine import import_core
from sbmlsim.model import SBMLModel, load_model
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

DECAY = """<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="decay">
<listOfParameters><parameter id="k" value="0.5" constant="true"/><parameter id="y" value="1" constant="false"/></listOfParameters>
<listOfRules><rateRule variable="y"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><apply><times/><ci>k</ci><ci>y</ci></apply></apply></math></rateRule></listOfRules>
</model></sbml>"""


def test_native_is_the_default_and_forward_sensitivities_stay_native():
    assert import_core().Runtime().backend == "native-c"
    simulator = Simulator()
    model = SBMLModel(DECAY)
    assert model.backend == model.loaded.backend == "native-c"
    assert load_model(DECAY).loaded is model.loaded
    proof = model.loaded.native_c_provenance
    assert proof and Path(proof["library_path"]).is_file()
    simulation = Simulation(end=2, steps=8)
    result = simulator.run(model, simulation)
    time = result.q["time"].magnitude
    np.testing.assert_allclose(result.q["y"].magnitude, np.exp(-0.5 * time), rtol=1e-7)
    assert load_model(model) is model
    assert load_model(model, reload=True).backend == "native-c"
    sensitivities = simulator.sensitivities(model, simulation, parameters=["k"])
    assert model.sensitivity_model().backend == "native-c"
    assert model.sensitivity_model().description["jacobian_p"] is not None
    assert np.isfinite(sensitivities.values).all()
    stats = model.sensitivity_instance().stats()
    assert stats["sensitivity_jac_p_evals"] > 0
    assert stats["sensitivity_model_rhs_evals"] == 0


@pytest.mark.parametrize("backend", ["", "auto", "other", "wasmtime-jit"])
def test_unknown_or_wasm_backend_is_never_an_implicit_choice(backend):
    with pytest.raises(ValueError, match="backend"):
        load_model(REPRESSILATOR_SBML, backend=backend)


def test_native_delay_uses_history_without_a_vm():
    delayed = DECAY.replace(
        "<ci>k</ci><ci>y</ci>",
        '<cn>1</cn><apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/delay">delay</csymbol><ci>y</ci><cn>1</cn></apply>',
    )
    model = SBMLModel(delayed)
    result = Simulator().run(model, Simulation(end=2, steps=8))
    time = result.q["time"].magnitude
    expected = 1 - time + np.maximum(time - 1, 0) ** 2 / 2
    np.testing.assert_allclose(result.q["y"].magnitude, expected, atol=1e-7)
    assert model.loaded.backend == "native-c"


def test_simulator_eager_derivatives_preserve_compiled_choices():
    native = Simulator(parameter_jacobian=True)
    model = native.load(REPRESSILATOR_SBML)
    assert model.loaded.backend == "native-c"
    assert model.parameter_jacobian and model.loaded.description["jacobian_p"]
    assert Simulator().load(model) is model
    with pytest.raises(ValueError, match="differ"):
        native.load(SBMLModel(REPRESSILATOR_SBML))
    with pytest.raises(ValueError, match="backend"):
        Simulator(backend="wasmtime-jit")


def test_runtime_default_is_canonical_and_created_once_across_threads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from sbmlsim.model import model_core

    created = []

    def create(**kwargs):
        value = object()
        created.append(value)
        return value

    model_core.runtime.cache_clear()
    try:
        monkeypatch.setattr(
            model_core, "import_core", lambda: SimpleNamespace(Runtime=create)
        )
        with ThreadPoolExecutor(max_workers=8) as pool:
            handles = list(
                pool.map(
                    lambda i: (
                        model_core.runtime()
                        if i % 2
                        else model_core.runtime("native-c")
                    ),
                    range(32),
                )
            )
        assert len(created) == 1 and all(handle is created[0] for handle in handles)
    finally:
        model_core.runtime.cache_clear()
