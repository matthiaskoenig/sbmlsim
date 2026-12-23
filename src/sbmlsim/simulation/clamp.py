"""The clamp: a species held on a target by an infusion, whose rate is a result.

In a clamp experiment a quantity is held on a target by an infusion which is
adjusted as needed, and the infusion rate is what is measured: the
hyperinsulinemic euglycemic clamp holds the plasma glucose at its fasting
value while insulin is infused and reads the glucose infusion rate, the
hyperglycemic clamp holds the glucose at a raised value.

A `Clamp` is the protocol of such an experiment, not a part of the model. It
is an ideal clamp: the species follows its target exactly and the infusion
is the one which that takes, at every time. It has two sides:

- **The model** is loaded with the clamped species, `AbstractModel(source,
  clamps=["[S]"])`, which adds the machinery of the clamp to its SBML
  (`sbmlsim_core.sbml.clamp`): the switch `S__clamp`, the slope of the target
  `S__clamp_slope` and the reaction `S__clamp_rate`, the infusion `S__clamp *
  (slope - net)`, where `net` is the rate the other reactions of the model
  change `S` with. While the switch is 0 the model is the one it was.
- **The simulation** switches the clamp with `Change` objects, which
  `Clamp.changes` writes: at the start of the clamp the species is set to its
  target and the switch to 1, at a time of the time course of the target the
  slope is set, at the end the switch is set to 0.

The result is `Clamp.rate`, the selection `S__clamp_rate`: the infusion in
the unit of the reactions of the model (the extent per time), positive for an
infusion and negative where the model would have to lose the species to stay
on the target.

The clamp differentiates its constraint once, `d[S]/dt = slope`, which is an
ordinary differential equation and no algebraic constraint: this is exact
because the infusion enters the species which is clamped, as the intravenous
infusion of a physiologically based model enters the venous plasma whose
concentration a clamp holds. A target which the infusion reaches only
through the model, e.g. an arterial concentration held by a venous infusion,
is no ideal clamp of this form; clamp the species the infusion enters.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sbmlsim.simulation.definition import (
    Change,
    Time,
    Times,
    Value,
    _decode,
    _encode,
    _times,
)
from sbmlsim.units import Quantity, ureg

#: a target of a clamp: a number in the unit of the species or a quantity
Target = float | Quantity


def clamped_species(target: str) -> str:
    """Get the id of the species of a clamp target.

    Args:
        target: `S`, the amount of a species, or `[S]`, its concentration.

    Returns:
        The id of the species.

    Raises:
        ValueError: if the target is neither.
    """
    species = (
        target[1:-1] if target.startswith("[") and target.endswith("]") else target
    )
    if not species.isidentifier() or not species.isascii():
        raise ValueError(
            f"The clamp target '{target}' is no species 'S' (its amount) or "
            f"'[S]' (its concentration)."
        )
    return species


def switch_id(target: str) -> str:
    """Get the id of the switch of the clamp of a target, 0 off and 1 on."""
    return f"{clamped_species(target)}__clamp"


def slope_id(target: str) -> str:
    """Get the id of the rate of change of the clamped target."""
    return f"{clamped_species(target)}__clamp_slope"


def rate_id(target: str) -> str:
    """Get the id of the reaction of a clamp, whose rate is its infusion."""
    return f"{clamped_species(target)}__clamp_rate"


@dataclass(frozen=True, init=False)
class Clamp:
    """A species held on a target, see the module.

    A clamp from a time to the end of the simulation, at a value:

        Clamp("[Cve_glc]", 0, Q(5, "mM"))

    A clamp which is released, here after 120 minutes:

        Clamp("[Cve_glc]", Q([0, 120], "min"), Q(11, "mM"))

    A clamp at the value the species has when the clamp starts, e.g. the
    fasting glucose of a euglycemic clamp:

        Clamp("[Cve_glc]", 0)

    A time course of the target, linear between its times, e.g. the measured
    glucose of a study; a time which is given twice is a jump of the target:

        Clamp(
            "[Cve_glc]",
            Q([0, 30, 240], "min"),
            [Q(5, "mM"), Q(11, "mM"), Q(11, "mM")],
        )

    The changes of the clamp are part of the changes of a simulation of a
    model which was loaded with the clamp, and the infusion is the selection
    `rate`:

        model = AbstractModel(source, clamps=[clamp.target])
        simulation = Simulation(end=240, changes=clamp.changes())

    Attributes:
        target: what is held, `[S]` the concentration of the species `S` or
            `S` its amount, as the model was loaded with it.
        times: the times of the clamp, numbers in the `time_unit` or
            quantities: the start, the times of the time course of the target
            and the end. A clamp of one time is not released.
        values: the target at every time, numbers in the unit of the target
            in the model or quantities, `None` for a clamp at the value the
            species has at the start.
        time_unit: the unit of the times which are numbers; without one they
            are in the `time_unit` of the simulation the changes are part of,
            in the time unit of the model if it has none.
    """

    target: str
    times: tuple[Time, ...]
    values: tuple[Target, ...] | None
    time_unit: str | None

    def __init__(
        self,
        target: str,
        times: Times,
        values: Target | Sequence[Target] | None = None,
        *,
        time_unit: str | None = None,
    ) -> None:
        """Create a clamp, see the class.

        Args:
            target: what is held, see the attributes.
            times: the times of the clamp, see the attributes.
            values: one target for a clamp at a constant value, one target per
                time for a time course, `None` for the value at the start.
            time_unit: the unit of the times which are numbers.

        Raises:
            ValueError: if the target is no species or concentration, if
                there are no times, if the times decrease or are numbers and
                quantities, if the clamp ends when it starts, if it has
                not one value per time, or if
                the slope of a time course cannot be computed, see `changes`.
        """
        clamped_species(target)
        resolved = _times(times)
        if not resolved:
            raise ValueError(f"The clamp of '{target}' has no times.")
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "times", resolved)
        object.__setattr__(self, "time_unit", time_unit)
        object.__setattr__(self, "values", self._values(values, len(resolved)))
        elapsed = self._elapsed()
        if any(b < a for a, b in itertools.pairwise(elapsed)):
            raise ValueError(
                f"The times of the clamp of '{target}' decrease: {list(resolved)}."
            )
        if len(elapsed) > 1 and elapsed[0] == elapsed[-1]:
            raise ValueError(
                f"The clamp of '{target}' starts and ends at the time "
                f"{resolved[0]}; a clamp of one time is not released."
            )
        # the slopes of the time course, which raise what `changes` would raise
        self.changes()

    def _values(self, values: Any, n_times: int) -> tuple[Target, ...] | None:
        """Get the target at every time."""
        if values is None:
            return None
        if isinstance(values, str):
            raise ValueError(
                f"The value '{values}' of the clamp of '{self.target}' is a "
                f"formula; a clamp holds a number or a quantity."
            )
        if isinstance(values, Quantity):
            magnitudes = np.asarray(values.magnitude, dtype=float)
            if magnitudes.ndim == 0:
                return (values,) * n_times
            resolved: tuple[Target, ...] = tuple(
                ureg.Quantity(float(m), values.units) for m in magnitudes
            )
        elif isinstance(values, int | float | np.integer | np.floating):
            return (float(values),) * n_times
        else:
            resolved = tuple(v if isinstance(v, Quantity) else float(v) for v in values)
        if len(resolved) != n_times:
            raise ValueError(
                f"The clamp of '{self.target}' has {len(resolved)} values for "
                f"{n_times} times; a time course has one value per time, a "
                f"constant clamp one value."
            )
        return resolved

    def _elapsed(self) -> list[float]:
        """Get the times as numbers of one unit, for their order."""
        quantities = [t for t in self.times if isinstance(t, Quantity)]
        if not quantities:
            return [float(t) for t in self.times if not isinstance(t, Quantity)]
        if len(quantities) != len(self.times):
            raise ValueError(
                f"The times of the clamp of '{self.target}' are numbers and "
                f"quantities: {list(self.times)}; give all of them one way."
            )
        unit = quantities[0].units
        return [float(t.to(unit).magnitude) for t in quantities]

    @property
    def species(self) -> str:
        """The id of the clamped species."""
        return clamped_species(self.target)

    @property
    def switch(self) -> str:
        """The id of the switch of the clamp, 0 off and 1 on."""
        return switch_id(self.target)

    @property
    def slope(self) -> str:
        """The id of the rate of change of the target."""
        return slope_id(self.target)

    @property
    def rate(self) -> str:
        """The selection of the infusion of the clamp, the result."""
        return rate_id(self.target)

    def _slope(self, index: int) -> Value:
        """Get the slope of the target from a time to the next one."""
        if self.values is None:
            return 0.0
        rise = self.values[index + 1] - self.values[index]
        if float(getattr(rise, "magnitude", rise)) == 0.0:
            return 0.0
        run = self.times[index + 1] - self.times[index]
        if not isinstance(run, Quantity) and self.time_unit is not None:
            run = ureg.Quantity(run, self.time_unit)
        if isinstance(rise, Quantity) != isinstance(run, Quantity):
            raise ValueError(
                f"The target of the clamp of '{self.target}' changes from "
                f"{self.values[index]} at {self.times[index]} to "
                f"{self.values[index + 1]} at {self.times[index + 1]}: its "
                f"slope needs the values and the times with units (quantities, "
                f"or numbers as times with the `time_unit` of the clamp), or "
                f"both as numbers in the units of the model."
            )
        return rise / run

    def changes(self) -> list[Change]:
        """Get the changes of a simulation which run the clamp.

        One change per time of the clamp, a number as a time with the
        `time_unit` of the clamp a quantity: the first sets the species to its
        target (unless the clamp holds the value at the start) and the switch
        to 1, every time sets the slope of the target to the next time, a time
        which is given twice sets the species to the second value, and the
        last time of a clamp of several times sets the switch to 0.

        The slope of a time course is the difference of two values over the
        difference of their times. Values and times with units give it with
        its unit; numbers give it in the units of the model, which is correct
        only when the times are in the time unit of the model, so a clamp with
        a `time_unit` needs quantities as values.

        Returns:
            The changes, in the order of their times.

        Raises:
            ValueError: for a slope of values with a unit over times without
                one, or the reverse.
        """
        elapsed = self._elapsed()
        last = len(self.times) - 1
        changes: list[Change] = []
        index = 0
        while index <= last:
            # the last of the equal times: the target after a jump
            at = index
            while at < last and elapsed[at + 1] == elapsed[index]:
                at += 1
            values: dict[str, Value] = {}
            released = at == last and last > 0
            if released:
                values[self.switch] = 0.0
                values[self.slope] = 0.0
            else:
                if index == 0:
                    values[self.switch] = 1.0
                if self.values is not None:
                    values[self.target] = self.values[at]
                values[self.slope] = self._slope(at) if at < last else 0.0
            time = self.times[at]
            if self.time_unit is not None and not isinstance(time, Quantity):
                time = ureg.Quantity(time, self.time_unit)
            changes.append(Change(time, values))
            index = at + 1
        return changes

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON types."""
        return {
            "type": self.__class__.__name__,
            "target": self.target,
            "times": [_encode(t) for t in self.times],
            "values": None
            if self.values is None
            else [_encode(v) for v in self.values],
            "time_unit": self.time_unit,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Clamp:
        """Create a clamp from its dictionary, see `to_dict`."""
        values = d.get("values")
        return cls(
            target=d["target"],
            times=[_decode(t) for t in d["times"]],
            values=None if values is None else [_decode(v) for v in values],
            time_unit=d.get("time_unit"),
        )
