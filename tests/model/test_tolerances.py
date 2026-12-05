"""The absolute tolerances of the integrator, one per state of a model."""

import math

import pytest

from sbmlsim.model.symbols import ModelSymbols
from sbmlsim.model.tolerances import (
    VOLUME_FLOOR,
    AbsoluteTolerance,
    StateKind,
    state_kinds,
    state_tolerances,
)
from tests.simulator.models import TOLERANCE_PROBE, sbml

#: the states of the probe
STATES = ["A", "S", "X", "D"]
VOLUMES = {"C": 2.0, "U": 1e-12}


@pytest.fixture(scope="module")
def symbols() -> ModelSymbols:
    """Get the symbols of the tolerance probe."""
    return ModelSymbols.from_sbml(sbml(TOLERANCE_PROBE))


def test_kinds(symbols: ModelSymbols) -> None:
    """Amount species, concentration species and other states are told apart."""
    assert state_kinds(STATES, symbols) == {
        "A": StateKind.CONCENTRATION,
        "S": StateKind.CONCENTRATION,
        "X": StateKind.AMOUNT,
        "D": StateKind.OTHER,
    }


def test_tolerance_per_state(symbols: ModelSymbols) -> None:
    """A concentration species gets its tolerance times the reference volume."""
    tolerance = AbsoluteTolerance(amount=1e-9, concentration=1e-8, other=1e-7)
    by_id = {t.sid: t for t in state_tolerances(STATES, symbols, VOLUMES, tolerance)}
    assert by_id["A"].absolute_tolerance == pytest.approx(1e-8 * 2.0)
    assert by_id["A"].compartment == "C"
    assert by_id["X"].absolute_tolerance == pytest.approx(1e-9)
    assert by_id["X"].volume is None
    assert by_id["D"].absolute_tolerance == pytest.approx(1e-7)


def test_degenerate_volume_is_raised(symbols: ModelSymbols) -> None:
    """A tiny compartment does not collapse the tolerance of its species."""
    by_id = {
        t.sid: t
        for t in state_tolerances(STATES, symbols, VOLUMES, AbsoluteTolerance())
    }
    assert by_id["S"].volume_raised
    assert by_id["S"].volume == pytest.approx(VOLUME_FLOOR * 2.0)
    assert by_id["S"].absolute_tolerance == pytest.approx(1e-10 * VOLUME_FLOOR * 2.0)
    assert not by_id["A"].volume_raised


def test_no_finite_volume(symbols: ModelSymbols) -> None:
    """Without a finite positive volume the reference volume is the floor of 1."""
    volumes = {"C": math.nan, "U": 0.0}
    by_id = {
        t.sid: t
        for t in state_tolerances(STATES, symbols, volumes, AbsoluteTolerance())
    }
    assert by_id["A"].volume == pytest.approx(VOLUME_FLOOR)
    assert by_id["A"].volume_raised


@pytest.mark.parametrize("volume", [0.0, math.nan, 1e-12])
def test_stored_concentration_override_uses_a_floored_volume(
    symbols: ModelSymbols, volume: float
) -> None:
    """An amount override uses the positive reference volume of the loaded model."""
    (state,) = state_tolerances(
        ["S"],
        symbols,
        {"C": 2.0, "U": volume},
        AbsoluteTolerance(ids={"S": 2e-8}),
        stored_concentrations=frozenset({"S"}),
    )
    assert state.volume_raised
    assert state.absolute_tolerance == pytest.approx(0.01)


def test_a_subnormal_volume_keeps_a_positive_reference(symbols: ModelSymbols) -> None:
    """The relative volume floor itself may underflow when all volumes are tiny."""
    smallest = math.ulp(0.0)
    (state,) = state_tolerances(
        ["S"],
        symbols,
        {"C": smallest, "U": 0.0},
        AbsoluteTolerance(ids={"S": smallest}),
        stored_concentrations=frozenset({"S"}),
    )
    assert state.volume == smallest
    assert state.volume_raised
    assert state.absolute_tolerance == 1.0


def test_override_by_id(symbols: ModelSymbols) -> None:
    """An override is the tolerance of the state, not multiplied by a volume."""
    tolerance = AbsoluteTolerance(ids={"A": 1e-14})
    by_id = {t.sid: t for t in state_tolerances(STATES, symbols, VOLUMES, tolerance)}
    assert by_id["A"].absolute_tolerance == pytest.approx(1e-14)


def test_override_of_no_state(symbols: ModelSymbols) -> None:
    """An override of an id which is not a state names the states."""
    with pytest.raises(ValueError, match=r"not a state.*'A'"):
        state_tolerances(STATES, symbols, VOLUMES, AbsoluteTolerance(ids={"Y": 1e-9}))


@pytest.mark.parametrize("value", [0.0, -1e-9, math.nan, math.inf])
def test_invalid_tolerance(value: float) -> None:
    """A tolerance is finite and positive."""
    with pytest.raises(ValueError, match="finite and positive"):
        AbsoluteTolerance(amount=value)
    with pytest.raises(ValueError, match="finite and positive"):
        AbsoluteTolerance(ids={"A": value})


def test_of_a_float() -> None:
    """A float is the same tolerance for every kind."""
    tolerance = AbsoluteTolerance.of(1e-6)
    assert tolerance == AbsoluteTolerance(amount=1e-6, concentration=1e-6, other=1e-6)
    assert AbsoluteTolerance.of(tolerance) is tolerance


def test_round_trip() -> None:
    """A tolerance is a dictionary and back; a float of stored settings is refused."""
    tolerance = AbsoluteTolerance(amount=1e-9, ids={"b": 1e-12, "a": 1e-13})
    assert AbsoluteTolerance.from_dict(tolerance.to_dict()) == tolerance
    with pytest.raises(TypeError, match="migrate"):
        AbsoluteTolerance.from_dict(1e-6)  # ty: ignore[invalid-argument-type]
    stored = {k: v for k, v in tolerance.to_dict().items() if k != "scales"}
    with pytest.raises(KeyError, match="scales"):
        AbsoluteTolerance.from_dict(stored)
    assert tolerance.overrides == {"a": 1e-13, "b": 1e-12}
    # the overrides are sorted, so equal tolerances are equal and hash alike
    assert hash(tolerance) == hash(
        AbsoluteTolerance(amount=1e-9, ids={"a": 1e-13, "b": 1e-12})
    )
    assert "2 by id" in str(tolerance)


def test_relative_tolerance_scales_by_the_initial_value(symbols: ModelSymbols) -> None:
    """A state is scaled by its initial value, a state at 0 keeps its kind (#435)."""
    tolerance = AbsoluteTolerance(amount=1e-9, relative=1e-8)
    initial = {"A": 4.0, "S": 0.0, "X": -3.0, "D": math.nan}
    by_id = {
        t.sid: t for t in state_tolerances(STATES, symbols, VOLUMES, tolerance, initial)
    }
    assert by_id["A"].absolute_tolerance == pytest.approx(1e-8 * 4.0)
    assert by_id["A"].scale == 4.0
    assert by_id["X"].absolute_tolerance == pytest.approx(1e-8 * 3.0)
    # no initial value: the tolerance of the kind, times the volume
    assert by_id["S"].scale is None
    assert by_id["S"].absolute_tolerance == pytest.approx(1e-10 * VOLUME_FLOOR * 2.0)
    assert by_id["D"].scale is None
    assert by_id["D"].absolute_tolerance == pytest.approx(1e-10)


def test_a_scale_wins_over_the_initial_value_and_an_override_over_both(
    symbols: ModelSymbols,
) -> None:
    """A given scale replaces the initial value, an override is the tolerance."""
    tolerance = AbsoluteTolerance(
        relative=1e-10, scales={"A": 1e-6, "S": 2.0}, ids={"X": 1e-14}
    )
    initial = {"A": 4.0, "S": 0.0, "X": 5.0, "D": 0.0}
    by_id = {
        t.sid: t for t in state_tolerances(STATES, symbols, VOLUMES, tolerance, initial)
    }
    assert by_id["A"].absolute_tolerance == pytest.approx(1e-16)
    assert by_id["S"].absolute_tolerance == pytest.approx(2e-10)
    assert by_id["X"].absolute_tolerance == pytest.approx(1e-14)
    assert by_id["X"].scale is None


def test_a_scale_of_no_state(symbols: ModelSymbols) -> None:
    """A scale of an id which is not a state names the states."""
    tolerance = AbsoluteTolerance(relative=1e-10, scales={"Y": 1.0})
    with pytest.raises(ValueError, match=r"scales of \['Y'\].*not a state"):
        state_tolerances(STATES, symbols, VOLUMES, tolerance)


def test_scales_need_a_relative_tolerance() -> None:
    """Scales without `relative` are refused, invalid ones too."""
    with pytest.raises(ValueError, match="relative"):
        AbsoluteTolerance(scales={"A": 1.0})
    with pytest.raises(ValueError, match="finite and positive"):
        AbsoluteTolerance(relative=1e-10, scales={"A": 0.0})
    with pytest.raises(ValueError, match="finite and positive"):
        AbsoluteTolerance(relative=-1.0)


def test_round_trip_of_a_scaled_tolerance() -> None:
    """The relative tolerance and the scales are a dictionary and back."""
    tolerance = AbsoluteTolerance(relative=1e-10, scales={"b": 2.0, "a": 1e-6})
    assert AbsoluteTolerance.from_dict(tolerance.to_dict()) == tolerance
    assert tolerance.state_scales == {"a": 1e-6, "b": 2.0}
    assert "1.0e-10 of the scale of a state (2 scales)" in str(tolerance)
    # the scales are no tolerance of COPASI and AMICI
    assert tolerance.smallest() == 1e-10
