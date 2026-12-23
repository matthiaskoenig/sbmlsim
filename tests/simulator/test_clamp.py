"""A clamp end to end: the clamped model and its simulations, see `clamp_model`."""

import numpy as np
import pytest

from sbmlsim import Q
from sbmlsim.model import AbstractModel, SBMLModel
from sbmlsim.model.model_sbml import description, load_model
from sbmlsim.simulation import Change, Clamp, Dimension, Scan, Simulation
from sbmlsim.simulator import Simulator
from tests.simulator.clamp_model import CL, CLAMP_SBML, Q_D, VC, VP

#: the settings of the integrations, tight enough for the analytical values
SETTINGS = {"relative_tolerance": 1e-10, "absolute_tolerance": 1e-12}


@pytest.fixture(scope="module")
def model() -> SBMLModel:
    """The model with the clamp of the central concentration."""
    return SBMLModel(source=CLAMP_SBML, clamps=["[C]"], settings=SETTINGS)


def test_clamped_model_has_switch_slope_and_infusion(model: SBMLModel) -> None:
    """The clamp adds three selections with their units, the switch is off."""
    assert model.clamps == ("[C]",)
    assert model.selections is not None
    for sid in ("C__clamp", "C__clamp_slope", "C__clamp_rate"):
        assert sid in model.selections
    assert model.loaded_value("C__clamp") == 0.0
    assert model.loaded_value("C__clamp_slope") == 0.0
    units = model.uinfo
    assert Q(1, units["C__clamp_rate"]).to("mmol/min").magnitude == pytest.approx(1)
    assert Q(1, units["C__clamp_slope"]).to(
        "mmol/(l * min)"
    ).magnitude == pytest.approx(1)


def test_model_is_unchanged_while_the_clamp_is_off(model: SBMLModel) -> None:
    """With the switch off the clamped model simulates as the model itself."""
    plain = SBMLModel(source=CLAMP_SBML, settings=SETTINGS)
    simulation = Simulation(
        end=100,
        changes=[Change(0, {"Ri": 2.0})],
        times=np.linspace(0, 100, 21).tolist(),
    )
    simulator = Simulator()
    clamped = simulator.simulate(model, simulation)
    reference = simulator.simulate(plain, simulation)
    for sid in ("[C]", "[P]", "ELIMINATION"):
        np.testing.assert_array_equal(clamped[sid], reference[sid])
    np.testing.assert_array_equal(clamped["C__clamp_rate"], 0.0)


def test_clamp_is_reached_and_held_with_the_analytical_infusion(
    model: SBMLModel,
) -> None:
    """The concentration is on its target, the infusion the analytical one."""
    target = 2.0
    clamp = Clamp("[C]", 0, Q(target, "mM"))
    times = np.linspace(0, 200, 41)
    simulation = Simulation(
        end=200, time_unit="min", changes=clamp.changes(), times=times.tolist()
    )
    res = Simulator().simulate(model, simulation)
    # the output has the time of the change twice, before and after it
    after = slice(1, None)
    time = res["time"][after]
    np.testing.assert_allclose(res["[C]"][after], target, rtol=1e-12)
    decay = np.exp(-Q_D * time / VP)
    np.testing.assert_allclose(
        res["[P]"][after], target * (1 - decay), rtol=1e-7, atol=1e-9
    )
    np.testing.assert_allclose(
        res[clamp.rate][after],
        CL * target + Q_D * target * decay,
        rtol=1e-7,
    )
    # the steady state: what the elimination takes
    assert res[clamp.rate][-1] == pytest.approx(CL * target, rel=1e-7)
    assert res["ELIMINATION"][-1] == pytest.approx(res[clamp.rate][-1], rel=1e-7)


def test_released_clamp_leaves_the_model_to_itself(model: SBMLModel) -> None:
    """After its last time the clamp infuses nothing and the substance decays."""
    clamp = Clamp("[C]", Q([10, 200], "min"), Q(2, "mM"))
    simulation = Simulation(
        end=300,
        time_unit="min",
        changes=clamp.changes(),
        times=[0, 5, 10, 100, 200, 250, 300],
    )
    res = Simulator().simulate(model, simulation)
    time, c, rate = res["time"], res["[C]"], res[clamp.rate]
    before = time < 10
    assert np.all(c[before] == 0.0)
    assert np.all(rate[before] == 0.0)
    during = (time > 10) & (time < 200)
    np.testing.assert_allclose(c[during], 2.0, rtol=1e-12)
    assert np.all(rate[during] > 0.0)
    after = time > 200
    assert np.all(rate[after] == 0.0)
    assert np.all(np.diff(c[after]) < 0.0)
    assert c[-1] < 2.0


def test_time_course_of_the_target_is_followed(model: SBMLModel) -> None:
    """A ramp of the target is followed, the infusion carries its slope."""
    clamp = Clamp(
        "[C]",
        Q([0, 0.5, 2], "hr"),
        [Q(1, "mM"), Q(4000, "µM"), Q(4, "mM")],
    )
    times = np.linspace(0, 120, 25)
    simulation = Simulation(
        end=120, time_unit="min", changes=clamp.changes(), times=times.tolist()
    )
    res = Simulator().simulate(model, simulation)
    time, c, p, rate = res["time"], res["[C]"], res["[P]"], res[clamp.rate]
    expected = np.where(time <= 30, 1.0 + 0.1 * time, 4.0)
    np.testing.assert_allclose(c[1:], expected[1:], rtol=1e-9)
    # the balance of the central compartment: Vc d[C]/dt = rate - CL C - Q (C - P)
    ramp = (time > 0) & (time < 30)
    np.testing.assert_allclose(
        rate[ramp], VC * 0.1 + CL * c[ramp] + Q_D * (c[ramp] - p[ramp]), rtol=1e-9
    )
    hold = (time > 30) & (time < 120)
    np.testing.assert_allclose(
        rate[hold], CL * c[hold] + Q_D * (c[hold] - p[hold]), rtol=1e-9
    )


def test_clamp_at_the_value_of_the_start(model: SBMLModel) -> None:
    """Without a value the species is held where the simulation has it."""
    clamp = Clamp("[C]", [20, 100])
    simulation = Simulation(
        end=100,
        changes=[Change(0, {"C": Q(15, "mmole")}), *clamp.changes()],
        times=[0, 20, 60, 99],
    )
    res = Simulator().simulate(model, simulation)
    held = res["[C]"][res["time"] >= 20]
    assert 0.0 < held[0] < 3.0
    np.testing.assert_allclose(held, held[0], rtol=1e-12)


def test_amount_clamp() -> None:
    """A clamp of the amount holds the amount, its slope is an amount per time."""
    model = SBMLModel(source=CLAMP_SBML, clamps=["C"], settings=SETTINGS)
    assert Q(1, model.uinfo["C__clamp_slope"]).to("mmol/min").magnitude == (
        pytest.approx(1)
    )
    clamp = Clamp("C", 0, Q(10, "mmole"))
    simulation = Simulation(end=200, changes=clamp.changes(), times=[0, 100, 200])
    res = Simulator().simulate(model, simulation)
    np.testing.assert_allclose(res["C"][1:], 10.0, rtol=1e-12)
    assert res[clamp.rate][-1] == pytest.approx(CL * 10.0 / VC, rel=1e-6)


def test_clamp_beside_an_infusion_of_the_model(model: SBMLModel) -> None:
    """The clamp gives what the other inputs of the species leave open."""
    clamp = Clamp("[C]", 0, Q(2, "mM"))
    simulation = Simulation(
        end=300,
        time_unit="min",
        changes=[*clamp.changes(), Change(0, {"Ri": Q(0.3, "mmol/min")})],
        times=[0, 300],
    )
    res = Simulator().simulate(model, simulation)
    assert res[clamp.rate][-1] == pytest.approx(CL * 2.0 - 0.3, rel=1e-7)
    # more than the elimination takes: the clamp removes the rest
    simulation = Simulation(
        end=300,
        time_unit="min",
        changes=[*clamp.changes(), Change(0, {"Ri": Q(1.5, "mmol/min")})],
        times=[0, 300],
    )
    res = Simulator().simulate(model, simulation)
    assert res[clamp.rate][-1] == pytest.approx(CL * 2.0 - 1.5, rel=1e-7)


def test_scan_of_the_target(model: SBMLModel) -> None:
    """A dimension of a scan replaces the target of the clamp."""
    clamp = Clamp("[C]", 0, Q(2, "mM"))
    scan = Scan(
        Simulation(end=300, time_unit="min", changes=clamp.changes()),
        [Dimension("target", values={"[C]": Q([1, 2, 4], "mM")})],
    )
    res = Simulator().run(model, scan, time=Q([0, 300], "min"))
    rate = res.q[clamp.rate].to("mmol/min").magnitude[:, -1]
    np.testing.assert_allclose(rate, CL * np.array([1.0, 2.0, 4.0]), rtol=1e-6)


def test_description_loads_the_clamped_model_again(model: SBMLModel) -> None:
    """The description of a loaded model carries its clamps."""
    abstract = description(model)
    assert abstract.clamps == ("[C]",)
    assert abstract.to_dict()["clamps"] == ["[C]"]
    assert "C__clamp_rate" not in str(abstract.source.content)
    again = load_model(model, reload=True)
    assert again is not model
    assert again.clamps == ("[C]",)
    assert again.sbml == model.sbml
    assert "C__clamp_rate" in again.sbml


def test_abstract_model_carries_the_clamps() -> None:
    """The clamps of an abstract model reach the loaded model."""
    abstract = AbstractModel(source=CLAMP_SBML, clamps=["[C]", "P"])
    model = SBMLModel.from_abstract_model(abstract)
    assert model.clamps == ("[C]", "P")
    assert model.has_selection("P__clamp_rate")
    assert AbstractModel(source=CLAMP_SBML).clamps == ()


def test_what_cannot_be_clamped_is_refused() -> None:
    """A target which is no species of the model is refused, naming it."""
    with pytest.raises(ValueError, match="'Vc' is no species"):
        SBMLModel(source=CLAMP_SBML, clamps=["Vc"])
    with pytest.raises(ValueError, match="'C' is clamped twice"):
        SBMLModel(source=CLAMP_SBML, clamps=["C", "[C]"])


def test_clamp_needs_the_clamped_model() -> None:
    """A simulation with a clamp of a model without it names the switch."""
    plain = SBMLModel(source=CLAMP_SBML)
    simulation = Simulation(end=10, changes=Clamp("[C]", 0, 1.0).changes())
    with pytest.raises(ValueError, match="'C__clamp'"):
        Simulator().simulate(plain, simulation)
