"""The protocol of a clamp: `Clamp` and the changes it writes."""

import pytest

from sbmlsim import Q
from sbmlsim.simulation import Change, Clamp
from sbmlsim.simulation.clamp import clamped_species, rate_id, slope_id, switch_id
from sbmlsim.units import Quantity


def _values(changes: list[Change]) -> list[tuple[tuple, dict]]:
    return [(change.times, change.values) for change in changes]


def test_ids_of_a_clamp() -> None:
    """A target is a species or its concentration, the ids follow the species."""
    assert clamped_species("[Cve_glc]") == "Cve_glc"
    assert clamped_species("Ave_glc") == "Ave_glc"
    clamp = Clamp("[Cve_glc]", 0, 5.0)
    assert clamp.species == "Cve_glc"
    assert clamp.switch == switch_id("[Cve_glc]") == "Cve_glc__clamp"
    assert clamp.slope == slope_id("Cve_glc") == "Cve_glc__clamp_slope"
    assert clamp.rate == rate_id("[Cve_glc]") == "Cve_glc__clamp_rate"


@pytest.mark.parametrize("target", ["[S", "S]", "1S", "[S] ", "a-b", ""])
def test_target_must_be_a_species_or_concentration(target: str) -> None:
    """Anything else than `S` and `[S]` is refused."""
    with pytest.raises(ValueError, match="no species"):
        Clamp(target, 0, 1.0)


def test_clamp_of_one_time_is_not_released() -> None:
    """A clamp of one time sets the species and the switch and stays on."""
    clamp = Clamp("[S]", 10, Q(5, "mM"))
    assert _values(clamp.changes()) == [
        ((10,), {"S__clamp": 1.0, "[S]": Q(5, "mM"), "S__clamp_slope": 0.0})
    ]


def test_constant_clamp_is_released_at_its_last_time() -> None:
    """A constant clamp of two times switches on and off."""
    clamp = Clamp("[S]", Q([0, 120], "min"), Q(11, "mM"))
    assert _values(clamp.changes()) == [
        (
            (Q(0, "min"),),
            {"S__clamp": 1.0, "[S]": Q(11, "mM"), "S__clamp_slope": 0.0},
        ),
        ((Q(120, "min"),), {"S__clamp": 0.0, "S__clamp_slope": 0.0}),
    ]


def test_clamp_at_the_value_of_the_start_sets_no_value() -> None:
    """Without values the species keeps the value it has at the start."""
    clamp = Clamp("S", [0, 60])
    assert clamp.values is None
    assert _values(clamp.changes()) == [
        ((0,), {"S__clamp": 1.0, "S__clamp_slope": 0.0}),
        ((60,), {"S__clamp": 0.0, "S__clamp_slope": 0.0}),
    ]


def test_time_course_sets_the_slopes() -> None:
    """A time course is linear between its times, with the unit of its slope."""
    clamp = Clamp(
        "[S]",
        Q([0, 30, 240], "min"),
        [Q(5, "mM"), Q(11, "mM"), Q(11, "mM")],
    )
    first, second, last = clamp.changes()
    assert first.values["[S]"] == Q(5, "mM")
    assert first.values["S__clamp"] == 1.0
    slope = first.values["S__clamp_slope"]
    assert isinstance(slope, Quantity)
    assert slope.to("mmol/(l * min)").magnitude == pytest.approx(0.2)
    assert second.times == (Q(30, "min"),)
    assert second.values == {"[S]": Q(11, "mM"), "S__clamp_slope": 0.0}
    assert last.values == {"S__clamp": 0.0, "S__clamp_slope": 0.0}


def test_quantity_of_several_values() -> None:
    """A quantity of several values is one value per time."""
    clamp = Clamp("[S]", [0, 10], Q([1, 2], "mM"), time_unit="min")
    assert clamp.values == (Q(1, "mM"), Q(2, "mM"))
    assert [c.times for c in clamp.changes()] == [(Q(0, "min"),), (Q(10, "min"),)]
    slope = clamp.changes()[0].values["S__clamp_slope"]
    assert isinstance(slope, Quantity)
    assert slope.to("mmol/(l * min)").magnitude == pytest.approx(0.1)


def test_numbers_give_a_slope_in_the_units_of_the_model() -> None:
    """Values and times as numbers give the slope as a number."""
    clamp = Clamp("[S]", [0, 10, 20], [1.0, 3.0, 3.0])
    assert clamp.changes()[0].values["S__clamp_slope"] == pytest.approx(0.2)


def test_time_given_twice_is_a_jump() -> None:
    """The target jumps at a time which is given twice."""
    clamp = Clamp("[S]", [0, 60, 60, 120], [5.0, 5.0, 11.0, 11.0])
    assert _values(clamp.changes()) == [
        ((0,), {"S__clamp": 1.0, "[S]": 5.0, "S__clamp_slope": 0.0}),
        ((60,), {"[S]": 11.0, "S__clamp_slope": 0.0}),
        ((120,), {"S__clamp": 0.0, "S__clamp_slope": 0.0}),
    ]


def test_slope_needs_units_on_both_sides() -> None:
    """A slope of quantities over numbers is refused, also the reverse."""
    with pytest.raises(ValueError, match="slope needs"):
        Clamp("[S]", [0, 10], [Q(1, "mM"), Q(2, "mM")])
    with pytest.raises(ValueError, match="slope needs"):
        Clamp("[S]", Q([0, 10], "min"), [1.0, 2.0])
    with pytest.raises(ValueError, match="slope needs"):
        Clamp("[S]", [0, 10], [1.0, 2.0], time_unit="min")
    # constant values need no slope
    assert Clamp("[S]", [0, 10], [Q(1, "mM"), Q(1, "mM")]).changes()


def test_invalid_clamps() -> None:
    """The times and the values are checked."""
    with pytest.raises(ValueError, match="no times"):
        Clamp("[S]", [], 1.0)
    with pytest.raises(ValueError, match="decrease"):
        Clamp("[S]", [10, 0], 1.0)
    with pytest.raises(ValueError, match="numbers and quantities"):
        Clamp("[S]", [0, Q(10, "min")], 1.0)
    with pytest.raises(ValueError, match="2 values for 3 times"):
        Clamp("[S]", [0, 10, 20], [1.0, 2.0])
    with pytest.raises(ValueError, match="starts and ends"):
        Clamp("[S]", [5, 5], 1.0)
    with pytest.raises(ValueError, match="formula"):
        Clamp("[S]", 0, "2 * k")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "clamp",
    [
        Clamp("[S]", 0, 5.0),
        Clamp("S", [0, 60]),
        Clamp("[S]", Q([0, 30, 240], "min"), [Q(5, "mM"), Q(11, "mM"), Q(11, "mM")]),
        Clamp("[S]", [0, 10], Q([1, 2], "mM"), time_unit="min"),
    ],
)
def test_round_trip(clamp: Clamp) -> None:
    """A clamp is its dictionary of JSON types."""
    import json

    again = Clamp.from_dict(json.loads(json.dumps(clamp.to_dict())))
    assert again == clamp
    assert _values(again.changes()) == _values(clamp.changes())
