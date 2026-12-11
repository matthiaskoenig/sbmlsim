"""The draws of distrib in initial assignments, drawn from the seed of a simulation.

sbmlsim-core draws a draw of distrib in an initial assignment from the seed of
its request and refuses a model with draws without one (since sbmlsim-core
0.78.0). The seed of a simulation is the seed of its request, the seed of a
scan the one of its simulation, whose point `i` draws from `child_seed(seed,
i)` of sbmlsim-core.
"""

from pathlib import Path

import numpy as np
import pytest

from sbmlsim.model import SBMLModel
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulator import Simulator
from tests.simulator.models import DRAWS, sbml

#: the mask of a seed of 64 bits
MASK = 2**64 - 1


def _mix(value: int) -> int:
    """Get the SplitMix64 finalizer of a value of 64 bits."""
    z = value & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def child_seed(seed: int, index: int) -> int:
    """Get `child_seed` of `sbmlsim_abi::draws` of sbmlsim-core, written again.

    The seed itself for the simulation 0, otherwise the SplitMix64 finalizer
    of the seed plus the one of the index times the golden ratio of 64 bits;
    the bindings of python do not export it, so the test writes it as
    sbmlsim-core does and its JavaScript tests write it.
    """
    if index == 0:
        return seed
    return _mix(seed + _mix(index * 0x9E3779B97F4A7C15))


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> SBMLModel:
    """Get the loaded model with a draw of `k`."""
    path = Path(tmp_path_factory.mktemp("draws")) / "draws.xml"
    path.write_text(sbml(DRAWS), encoding="utf-8")
    return Simulator().load(path)


def _k(model: SBMLModel, simulation: Simulation) -> float:
    """Get the drawn `k` of a simulation."""
    result = Simulator().simulate(model, simulation)
    return float(result.values[0, result.columns.index("k")])


def test_child_seed_is_the_one_of_sbmlsim_core() -> None:
    """The reference of the tests gives the seeds sbmlsim-core gives."""
    assert child_seed(7, 0) == 7
    assert child_seed(7, 1) != child_seed(7, 2) != child_seed(8, 1)
    assert 0 <= child_seed(2**64 - 1, 3) < 2**64


def test_the_model_lists_its_draws(model: SBMLModel) -> None:
    """The draws of the model are the ids of the description of sbmlsim-core."""
    assert model.draws == ("k__0",)


def test_the_same_seed_gives_the_same_draws(model: SBMLModel) -> None:
    """A seed draws the same values in every simulation, a scan and a run."""
    simulation = Simulation(end=1.0, steps=4, seed=7)
    first = Simulator().simulate(model, simulation)
    again = Simulator().simulate(model, Simulation(end=1.0, steps=4, seed=7))
    np.testing.assert_array_equal(first.values, again.values)
    k = first.values[0, first.columns.index("k")]
    assert first.values[0, first.columns.index("k2")] == 2 * k
    run = Simulator().run(model, simulation)
    assert float(run.ds["k"].isel(time=0)) == k


def test_different_seeds_give_different_draws(model: SBMLModel) -> None:
    """Another seed draws another value, of the distribution `normal(1, 0.1)`."""
    draws = [_k(model, Simulation(end=1.0, seed=seed)) for seed in range(20)]
    assert len(set(draws)) == len(draws)
    assert min(draws) > 0.6
    assert max(draws) < 1.4
    assert np.mean(draws) == pytest.approx(1.0, abs=0.1)


def test_a_seed_of_64_bits_reaches_the_engine(model: SBMLModel) -> None:
    """A seed past 2^53 is a seed of its own, not the double next to it."""
    big = 2**64 - 1
    assert _k(model, Simulation(end=1.0, seed=big)) != _k(
        model, Simulation(end=1.0, seed=big - 1)
    )


def test_the_points_of_a_scan_draw_from_the_child_seeds(model: SBMLModel) -> None:
    """The point `i` of a scan draws from `child_seed(seed, i)`, point 0 from the seed."""
    seed = 2**60 + 11
    x0 = [1.0, 2.0, 3.0]
    scan = Scan(
        Simulation(end=1.0, steps=2, seed=seed),
        [Dimension("rep", values={"x0": x0})],
    )
    assert scan.seed == seed
    result = Simulator().run(model, scan)
    k = result.ds["k"].isel(time=0).values
    for i, value in enumerate(x0):
        alone = Simulation(
            end=1.0, steps=2, preinit_changes={"x0": value}, seed=child_seed(seed, i)
        )
        assert k[i] == _k(model, alone), i
    assert len(set(k.tolist())) == len(x0)


def test_a_block_of_a_scan_draws_what_the_whole_scan_draws(model: SBMLModel) -> None:
    """The child seed of a point is the one of its flat index, also in a block."""
    scan = Scan(
        Simulation(end=1.0, steps=2, seed=3),
        [
            Dimension("a", values={"x0": [1.0, 2.0]}),
            Dimension("b", values={"k2": [0.0, 1.0, 2.0]}),
        ],
    )
    whole = Simulator().run(model, scan)
    block = Simulator().run(model, scan, points=range(2, 5))
    flat = whole.ds["k"].isel(time=0).values.reshape(-1)
    np.testing.assert_array_equal(block.ds["k"].isel(time=0).values, flat[2:5])


def test_the_sensitivities_draw_from_the_seed(model: SBMLModel) -> None:
    """A run of the forward sensitivities draws what the simulation draws."""
    simulation = Simulation(end=1.0, steps=2, seed=7)
    run = Simulator().sensitivities(model, simulation, ["x0"], selections=["k", "x"])
    assert run.result.values[0, run.result.columns.index("k")] == _k(model, simulation)


def test_without_a_seed_a_model_with_draws_is_refused(model: SBMLModel) -> None:
    """The refusal names the draws and says how to give a seed."""
    simulator = Simulator()
    simulation = Simulation(end=1.0)
    for run in (
        lambda: simulator.simulate(model, simulation),
        lambda: simulator.run(model, simulation),
        lambda: simulator.run(
            model, Scan(simulation, [Dimension("a", values={"x0": [1.0, 2.0]})])
        ),
        lambda: simulator.sensitivities(model, simulation, ["x0"]),
    ):
        with pytest.raises(
            ValueError, match=r"k__0.*Simulation\(\.\.\., seed=\.\.\.\)"
        ):
            run()


def test_a_model_without_draws_needs_no_seed(tmp_path: Path) -> None:
    """A seed changes nothing of a model without draws."""
    path = tmp_path / "probe.xml"
    path.write_text(sbml(), encoding="utf-8")
    model = Simulator().load(path)
    assert model.draws == ()
    plain = Simulator().simulate(model, Simulation(end=1.0, steps=2))
    seeded = Simulator().simulate(model, Simulation(end=1.0, steps=2, seed=5))
    np.testing.assert_array_equal(plain.values, seeded.values)


def test_a_drawn_value_has_no_value_as_loaded(model: SBMLModel) -> None:
    """What the draws move has no value as loaded, everything else has one."""
    assert model.value("x0") == 1.0
    assert model.loaded_value("x") == 1.0
    for drawn in ("k", "k2"):
        with pytest.raises(ValueError, match="draws of distrib k__0"):
            model.value(drawn)
        with pytest.raises(ValueError, match="draws of distrib k__0"):
            model.loaded_value(drawn)


@pytest.mark.parametrize("seed", [-1, 2**64, 1.0, True, "1"])
def test_a_seed_is_an_integer_of_64_bits(seed: object) -> None:
    """A seed is an integer in [0, 2^64), a boolean is none."""
    with pytest.raises(ValueError, match=r"\[0, 2\^64\)"):
        Simulation(end=1.0, seed=seed)  # ty: ignore[invalid-argument-type]


def test_the_seed_is_kept_with_the_simulation() -> None:
    """The seed survives a copy and the dictionary, which the planner reads without it."""
    simulation = Simulation(end=1.0, seed=2**63)
    assert Simulation.from_dict(simulation.to_dict()).seed == 2**63
    assert simulation.with_values({"x0": 2.0}).seed == 2**63
    assert simulation.nominal().seed == 2**63
    assert "seed" not in simulation.definition()
    assert "seed" not in Simulation(end=1.0).to_dict()
    scan = Scan(simulation, [Dimension("a", values={"x0": [1.0]})])
    assert scan.to_dict()["simulation"]["seed"] == 2**63
    assert "seed" not in scan.definition()["simulation"]


def test_a_simulation_of_a_scan_has_the_seed_of_the_scan() -> None:
    """A simulation of a dimension of simulations draws from the child seed of its point."""
    base = Simulation(end=1.0, seed=1)
    Scan(base, [Dimension("s", simulations={"a": base, "b": Simulation(end=2.0)})])
    with pytest.raises(ValueError, match="the seed 2, the scan the seed 1"):
        Scan(base, [Dimension("s", simulations={"a": Simulation(end=1.0, seed=2)})])
    scan = Scan(base, [Dimension("s", simulations={"a": base})])
    assert "seed" not in scan.definition()["dimensions"][0]["simulations"]["a"]


#: what draws move through a threshold, a difference and a compartment
MOVED = """
model moved
  k = normal(1, 0.1)
  a = normal(0, 1)
  b = normal(0, 1)
  flag = piecewise(1, k > 1, 0)
  c = a - b
  r := 3 * c
  compartment V = uniform(1, 2)
  species S in V
  S = 1
  y = 2
end
"""


def test_what_the_draws_move_is_read_off_the_structure(tmp_path: Path) -> None:
    """A threshold and a difference of draws have no value as loaded, the rest has."""
    path = tmp_path / "moved.xml"
    path.write_text(sbml(MOVED), encoding="utf-8")
    model = Simulator().load(path)
    for drawn in ("k", "a", "flag", "c", "r", "V", "S", "[S]"):
        with pytest.raises(ValueError, match="draws of distrib"):
            model.value(drawn)
    assert model.value("y") == 2.0


def test_the_references_of_a_model_with_draws_need_a_seed(model: SBMLModel) -> None:
    """The references of a design are refused without a seed, as a simulation is."""
    from sbmlsim.simulation.sampling.references import references

    with pytest.raises(ValueError, match=r"Simulation\(\.\.\., seed=\.\.\.\)"):
        references(model, ["k"])
    assert references(model, ["k"], Simulation(end=1.0, seed=7))["k"] == _k(
        model, Simulation(end=1.0, seed=7)
    )
