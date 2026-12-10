"""A scan: a simulation and the dimensions of its changes.

A `Scan` runs its `Simulation` for every point of its dimensions; several
dimensions span their cartesian product, whose points are enumerated in C
order of the dimensions, the last dimension fastest. A `Dimension` varies one
of three things:

- `values`: targets to arrays of values. The arrays of a dimension have one
  length and are coupled, i.e. point `k` sets the `k`-th value of every
  target. A value replaces its target wherever the simulation sets it and is
  a pre-initialization change otherwise, see `Simulation.with_values`; with
  `at` the values are a `Change` at that time instead. A sampled design, e.g.
  a Latin hypercube or a virtual population, is one dimension with coupled
  values. A value is a number in the unit of its target in the model or a
  quantity; a formula per point is a dimension of simulations.
- `simulations`: labels to simulations. Every point simulates its own
  simulation, which replaces the simulation of the scan.
- `models`: labels to models (an `AbstractModel`, a `SBMLModel` or
  a path). Every point simulates its own model, which replaces the model of
  the run.

A model with draws of distrib in its initial assignments draws them from the
seed of the scan, `Scan.seed`, which is the seed of its simulation
(`Simulation(seed=...)`): sbmlsim-core gives every point its own seed, the
point of the flat index `i` in C order draws from `child_seed(seed, i)` and the
point 0 from the seed itself, so a block of points draws what the whole scan
draws. A simulation of a dimension of simulations draws from the seed of its
point too and has no seed of its own other than the one of the scan.

A dimension and a scan are validated when they are created and never change:
the values are copied into read-only arrays, and running a scan never
changes the objects of the user. `sbmlsim.simulator.Simulator.run` runs a
scan.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np

from sbmlsim.result.scan import INDEX, POINT, STATISTIC, STATUS, TIME
from sbmlsim.simulation.definition import Simulation, Time, _encode
from sbmlsim.units import DimensionalityError, Quantity, ureg

logger = logging.getLogger(__name__)

#: the generator of the draws of every design and propagation, the field
#: `generator` of their records: the streams of sbmlsim-core
GENERATOR = "sbmlsim-core"

#: the names of the dimensions and variables of a result, which no dimension of
#: a scan takes
RESERVED: frozenset[str] = frozenset({TIME, POINT, INDEX, STATISTIC, STATUS})


class DimensionKind(StrEnum):
    """What a dimension varies."""

    VALUES = "values"
    SIMULATIONS = "simulations"
    MODELS = "models"


def _array(target: str, values: Any) -> np.ndarray | Quantity:
    """Copy the values of a target into a read-only array.

    Raises:
        ValueError: if the values are a string, a scalar, empty or not one
            dimensional numbers.
    """
    if isinstance(values, str):
        raise ValueError(
            f"The values of '{target}' are the string '{values}': the values of a "
            f"dimension are numbers, a formula per point is a dimension of "
            f"simulations."
        )
    magnitude = values.magnitude if isinstance(values, Quantity) else values
    try:
        array = np.array(magnitude, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError(f"The values of '{target}' are not numbers: {err}") from err
    if array.ndim != 1:
        raise ValueError(
            f"The values of '{target}' must be an array of one value per point, "
            f"not of the shape {array.shape}; a scalar is a change of the "
            f"simulation."
        )
    if array.size == 0:
        raise ValueError(f"The values of '{target}' are empty.")
    array.setflags(write=False)
    if isinstance(values, Quantity):
        return ureg.Quantity(array, values.units)
    return array


def _not_empty(mapping: object) -> bool:
    """Check whether an argument of a dimension is no empty mapping."""
    return not isinstance(mapping, Mapping) or len(mapping) > 0


def _model_text(model: Any) -> str:
    """Get the path of a model, or its id, for the provenance of a scan."""
    source = getattr(model, "source", None)
    if source is None:
        return str(model)
    if source.path is not None:
        return str(source.path)
    return str(getattr(model, "sid", None) or "<sbml>")


@dataclass(frozen=True, eq=False)
class Design:
    """The record of the design of a dimension, see `sbmlsim.simulation.sampling`.

    It is made of JSON types, so `Dimension.to_dict` writes it into the
    provenance of a result and an analysis reads it from there, also from a
    result stored as netCDF. Two records are equal when their contents are.

    Attributes:
        method: the design, e.g. `local`, `random`, `lhs`, `sobol`, `fast`,
            `morris`, `fit_parameters`, `profile_parameters`, `fit_repeats`
            or `population`.
        distributions: target -> its distribution as a dictionary.
        options: the options of the design, e.g. `n` and `seed`.
        references: target -> `{"value": ..., "unit": ...}`, the references
            the design resolved.
        generator: the generator of the draws, `sbmlsim-core`, which draws
            every design and every propagation (`GENERATOR`).
    """

    method: str
    distributions: dict[str, dict[str, Any]] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    references: dict[str, dict[str, Any]] = field(default_factory=dict)
    generator: str = GENERATOR

    def __post_init__(self) -> None:
        """Check that the record is made of JSON types.

        Raises:
            ValueError: if a part of the record is no JSON type.
        """
        try:
            json.dumps(self.to_dict())
        except TypeError as err:
            raise ValueError(
                f"The record of the design '{self.method}' must be made of JSON "
                f"types: {err}"
            ) from err

    def __eq__(self, other: object) -> bool:
        """Compare two records by their contents."""
        return isinstance(other, Design) and self.to_dict() == other.to_dict()

    def to_dict(self) -> dict[str, Any]:
        """Get the record as a dictionary of JSON types."""
        return {
            "method": self.method,
            "distributions": self.distributions,
            "options": self.options,
            "references": self.references,
            "generator": self.generator,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Design:
        """Create a record from its dictionary.

        Args:
            d: the dictionary of `to_dict`.

        Returns:
            The record.

        Raises:
            ValueError: for a record without its generator, of sbmlsim 0.56 or
                earlier, whose points came from the generators of numpy and
                scipy and which this version does not read.
        """
        if d.get("generator") is None:
            raise ValueError(
                f"The record of the design '{d.get('method')}' names no generator, "
                f"a record of sbmlsim 0.56 or earlier: run the design again."
            )
        return cls(
            method=str(d["method"]),
            distributions=dict(d["distributions"]),
            options=dict(d["options"]),
            references=dict(d["references"]),
            generator=str(d["generator"]),
        )


@dataclass(frozen=True, init=False, eq=False)
class Dimension:
    """A dimension of a scan, see the module.

    Attributes:
        id: the id of the dimension, its name in the result.
        kind: what the dimension varies.
        values: target -> a quantity or a read-only array of numbers in the
            unit of the target in the model (typed `Any`, so callers index it
            and take its `magnitude` without a check); empty unless `kind` is `VALUES`.
        simulations: label -> simulation; empty unless `kind` is
            `SIMULATIONS`.
        models: label -> model; empty unless `kind` is `MODELS`.
        at: the time of the values, `None` for the rule of
            `Simulation.with_values`.
        labels: the read-only coordinate of the dimension.
        design: the record of the design which created the dimension, `None`
            for a dimension given by hand, see `sbmlsim.simulation.sampling`.
        coordinates: name -> a read-only array or quantity along the
            dimension, which the result carries as a coordinate and which is
            never set on a model, e.g. the covariates of a population.
    """

    id: str
    # follows from the mapping which is given, see `__init__`
    kind: DimensionKind = field(init=False)
    values: Mapping[str, Any]
    simulations: Mapping[str, Simulation]
    models: Mapping[str, Any]
    at: Time | None
    labels: np.ndarray
    design: Design | None
    coordinates: Mapping[str, Any]

    def __init__(
        self,
        id: str,
        *,
        values: Mapping[str, Any] | None = None,
        simulations: Mapping[str, Simulation] | None = None,
        models: Mapping[str, Any] | None = None,
        at: Time | None = None,
        labels: Sequence[Any] | np.ndarray | None = None,
        design: Design | None = None,
        coordinates: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a dimension, see the class.

        `dataclasses.replace` creates a dimension with other fields, e.g.
        another `at`; it passes the empty mappings of the other kinds, which
        count as not given next to a mapping which is not empty. Its labels
        are the given ones, `labels=None` takes the default ones.

        Raises:
            ValueError: if not exactly one of `values`, `simulations` and
                `models` is given, if it is empty, if the arrays of the values
                differ in their length or are no arrays of numbers, if a
                dimension which is no dimension of values has `at`, or if the
                labels do not fit; a design or coordinates of a dimension which
                is no dimension of values; coordinates of another length than
                the dimension or with the name of a target.
            TypeError: if the design is no `Design`.
        """
        mappings = {"values": values, "simulations": simulations, "models": models}
        given = [name for name, mapping in mappings.items() if mapping is not None]
        if len(given) > 1:
            given = [name for name in given if _not_empty(mappings[name])] or given
        if len(given) != 1:
            raise ValueError(
                f"The dimension '{id}' needs exactly one of 'values', "
                f"'simulations' and 'models', it has {given or 'none'}."
            )
        kind = DimensionKind(given[0])
        chosen = mappings[given[0]]
        if not isinstance(chosen, Mapping):
            raise ValueError(
                f"The {kind} of the dimension '{id}' must be a mapping, not {chosen!r}."
            )
        if isinstance(at, Quantity) and not at.check("[time]"):
            raise ValueError(
                f"The time 'at' of the dimension '{id}' must have a time "
                f"unit, not '{at.units}'."
            )
        arrays: dict[str, Any] = {}
        sims: dict[str, Simulation] = {}
        mods: dict[str, Any] = {}
        if kind is DimensionKind.VALUES:
            if not values:
                raise ValueError(f"The dimension '{id}' has no values.")
            arrays = {target: _array(target, v) for target, v in values.items()}
            lengths = {target: len(array) for target, array in arrays.items()}
            if len(set(lengths.values())) > 1:
                raise ValueError(
                    f"The values of the dimension '{id}' have different lengths "
                    f"{lengths}: point k sets the k-th value of every target."
                )
            keys: list[Any] = list(range(next(iter(lengths.values()))))
        else:
            if at is not None:
                raise ValueError(
                    f"The dimension '{id}' of {kind} has a time 'at', which only "
                    f"a dimension of values has."
                )
            if kind is DimensionKind.SIMULATIONS:
                sims = dict(simulations or {})
                for label, simulation in sims.items():
                    if not isinstance(simulation, Simulation):
                        raise ValueError(
                            f"'{label}' of the dimension '{id}' is no Simulation: "
                            f"{simulation!r}."
                        )
            else:
                mods = dict(models or {})
            keys = list(sims or mods)
            if not keys:
                raise ValueError(f"The dimension '{id}' has no {kind}.")
        if labels is not None and (
            isinstance(labels, str) or not isinstance(labels, Iterable)
        ):
            raise ValueError(
                f"The labels {labels!r} of the dimension '{id}' must be a "
                f"sequence of {len(keys)} labels."
            )
        try:
            coordinate = np.array(keys if labels is None else list(labels))
        except TypeError as err:
            # e.g. an array of zero dimensions
            raise ValueError(
                f"The labels {labels!r} of the dimension '{id}' must be a "
                f"sequence of {len(keys)} labels."
            ) from err
        if coordinate.ndim != 1 or coordinate.size != len(keys):
            raise ValueError(
                f"The dimension '{id}' has {len(keys)} points, its labels "
                f"{coordinate.tolist()} do not fit."
            )
        if len(set(coordinate.tolist())) != coordinate.size:
            raise ValueError(
                f"The labels {coordinate.tolist()} of the dimension '{id}' are "
                f"not unique."
            )
        coordinate.setflags(write=False)
        if design is not None and not isinstance(design, Design):
            raise TypeError(
                f"The design of the dimension '{id}' is a Design, not {design!r}."
            )
        extra: dict[str, Any] = {}
        if (design is not None or coordinates) and kind is not DimensionKind.VALUES:
            raise ValueError(
                f"The dimension '{id}' of {kind} has a design or coordinates, which "
                f"only a dimension of values has."
            )
        for name, column in (coordinates or {}).items():
            if name in arrays:
                raise ValueError(
                    f"The coordinate '{name}' of the dimension '{id}' is a target of "
                    f"its values; a coordinate is never set on a model."
                )
            array: Any = _array(name, column)
            if len(array) != len(keys):
                raise ValueError(
                    f"The coordinate '{name}' of the dimension '{id}' has the length "
                    f"{len(array)}, the dimension has {len(keys)} points."
                )
            extra[name] = array
        object.__setattr__(self, "id", id)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "values", MappingProxyType(arrays))
        object.__setattr__(self, "simulations", MappingProxyType(sims))
        object.__setattr__(self, "models", MappingProxyType(mods))
        object.__setattr__(self, "at", at)
        object.__setattr__(self, "labels", coordinate)
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "coordinates", MappingProxyType(extra))

    def __getstate__(self) -> dict[str, Any]:
        """Get the state, the read-only mappings as plain dictionaries."""
        state = dict(self.__dict__)
        for name in ("values", "simulations", "models", "coordinates"):
            state[name] = dict(state[name])
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Set the state, the dictionaries become read-only mappings again."""
        for name, value in state.items():
            if name in ("values", "simulations", "models", "coordinates"):
                value = MappingProxyType(value)
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        """Get the number of points."""
        return int(self.labels.size)

    def __repr__(self) -> str:
        """Get the representation."""
        what = list(self.values or self.simulations or self.models)
        at = "" if self.at is None else f", at={self.at}"
        design = "" if self.design is None else f", design={self.design.method}"
        return f"Dimension({self.id}[{len(self)}], {self.kind}={what}{at}{design})"

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON types."""
        return {
            "id": self.id,
            "kind": str(self.kind),
            "labels": self.labels.tolist(),
            "values": {
                target: _encode(values)
                if isinstance(values, Quantity)
                else values.tolist()
                for target, values in self.values.items()
            },
            "simulations": {
                label: simulation.to_dict()
                for label, simulation in self.simulations.items()
            },
            "models": {
                label: _model_text(model) for label, model in self.models.items()
            },
            "at": _encode(self.at),
            "design": None if self.design is None else self.design.to_dict(),
            "coordinates": {
                name: _encode(values)
                if isinstance(values, Quantity)
                else values.tolist()
                for name, values in self.coordinates.items()
            },
        }


def _validate(simulation: Simulation, dimensions: tuple[Dimension, ...]) -> None:
    """Check the dimensions of a scan, see `Scan`.

    Raises:
        ValueError: see `Scan`.
    """
    ids = [dimension.id for dimension in dimensions]
    duplicates = sorted({sid for sid in ids if ids.count(sid) > 1})
    if duplicates:
        raise ValueError(
            f"The dimensions {duplicates} appear more than once in the scan."
        )
    reserved = sorted(set(ids) & RESERVED)
    if reserved:
        raise ValueError(
            f"The dimension ids {reserved} are names of the result "
            f"({sorted(RESERVED)}), choose other ids."
        )
    targets = {target for dimension in dimensions for target in dimension.values}
    clash = sorted(set(ids) & targets)
    if clash:
        raise ValueError(
            f"The dimension ids {clash} are changed targets, which are "
            f"coordinates of the result, choose other ids."
        )
    for kind in (DimensionKind.SIMULATIONS, DimensionKind.MODELS):
        count = sum(dimension.kind is kind for dimension in dimensions)
        if count > 1:
            raise ValueError(
                f"A scan has at most one dimension of {kind}, this one has {count}."
            )
    simulations = next(
        (
            list(dimension.simulations.values())
            for dimension in dimensions
            if dimension.kind is DimensionKind.SIMULATIONS
        ),
        [simulation],
    )
    seen: dict[tuple[str, Any], str] = {}
    for dimension in dimensions:
        # the same time in another spelling, e.g. 60 min and 1 hr, is one time
        key = (
            None
            if dimension.at is None
            else tuple(round(sim._magnitude(dimension.at), 9) for sim in simulations)
        )
        for target in dimension.values:
            other = seen.get((target, key))
            if other is not None:
                when = (
                    "before the initialization"
                    if dimension.at is None
                    else f"at {dimension.at}"
                )
                raise ValueError(
                    f"The target '{target}' is set {when} by the dimensions "
                    f"'{other}' and '{dimension.id}': a point sets a target once."
                )
            seen[(target, key)] = dimension.id
    for dimension in dimensions:
        if dimension.at is None:
            continue
        for sim in simulations:
            at = sim._magnitude(dimension.at)
            if not sim._magnitude(sim.start) <= at <= sim._magnitude(sim.end):
                raise ValueError(
                    f"The time {dimension.at} of the dimension '{dimension.id}' is "
                    f"outside of the simulation [{sim.start}, {sim.end}]."
                )
    _warn_replaced_targets(simulations, dimensions)
    for dimension in dimensions:
        for label, sim in dimension.simulations.items():
            if sim.seed is not None and sim.seed != simulation.seed:
                scan_seed = (
                    "no seed"
                    if simulation.seed is None
                    else f"the seed {simulation.seed}"
                )
                raise ValueError(
                    f"The simulation '{label}' of the dimension '{dimension.id}' "
                    f"has the seed {sim.seed}, the scan {scan_seed}: every point "
                    f"of a scan draws from the child seed of the seed of the "
                    f"scan, give the seed to the simulation of the scan."
                )


def _same_value(a: Any, b: Any) -> bool:
    """Check whether two values of a change are equal as given.

    A quantity is equal to a quantity of the same dimension after the
    conversion, a formula is equal to the same string, and values which cannot
    be compared are different: arrays of different shapes (`ValueError`) and
    the mixes of quantities and numbers pint rejects, e.g. a temperature with
    an offset and zero (`DimensionalityError` and the other errors of pint,
    which are `TypeError`).
    """
    try:
        equal = a == b
        if isinstance(equal, np.ndarray) or isinstance(
            getattr(equal, "magnitude", None), np.ndarray
        ):
            return bool(np.all(equal))
        return bool(equal)
    except DimensionalityError, TypeError, ValueError:
        return False


def _warn_replaced_targets(
    simulations: Sequence[Simulation], dimensions: Sequence[Dimension]
) -> None:
    """Warn about a dimension which replaces a target set to different values.

    A dimension without `at` replaces its target wherever the simulation sets
    it (`Simulation.with_values`), so a scan over the rate of an infusion also
    replaces the stop of the infusion. This is one warning per dimension and
    target, naming the values of the simulation with their times, for the
    first simulation which sets them to different values.
    """
    for dimension in dimensions:
        if dimension.at is not None:
            continue
        for target in dimension.values:
            for sim in simulations:
                entries: list[tuple[Any, str]] = []
                if target in sim.preinit_changes:
                    entries.append(
                        (sim.preinit_changes[target], "before the initialization")
                    )
                if sim.presimulation is not None:
                    steady = sim.presimulation.preinit_changes
                    if target in steady:
                        entries.append((steady[target], "in the presimulation"))
                for change in sim.changes:
                    if target in change.values:
                        entries.extend(
                            (change.values[target], f"at {time}")
                            for time in change.times
                        )
                if len(entries) < 2 or all(
                    _same_value(entries[0][0], value) for value, _ in entries[1:]
                ):
                    continue
                logger.warning(
                    "The dimension '%s' replaces the target '%s' in every place "
                    "the simulation sets it, which sets it to different values "
                    "(%s), so the point has one value of '%s' at all of these "
                    "times. Use Dimension(..., at=<time>) to set the values at "
                    "one time and keep the others.",
                    dimension.id,
                    target,
                    ", ".join(f"{value} {when}" for value, when in entries),
                    target,
                )
                break


@dataclass(frozen=True, init=False, eq=False)
class Scan:
    """A simulation over the points of its dimensions, see the module.

    Attributes:
        simulation: the simulation, which a dimension of simulations replaces;
            its seed is the seed of the scan, see `seed`.
        dimensions: the dimensions, the last one fastest.
    """

    simulation: Simulation
    dimensions: tuple[Dimension, ...]

    def __init__(
        self, simulation: Simulation, dimensions: Sequence[Dimension] = ()
    ) -> None:
        """Create a scan, see the class.

        Raises:
            ValueError: if two dimensions have one id; if an id is in
                `RESERVED` or a changed target; if a target is set by two
                dimensions without `at` or by two with the same `at`; if there
                is more than one dimension of simulations or of models; if
                the `at` of a dimension is outside of a simulation it applies
                to; or if a simulation of a dimension of simulations has a seed
                other than the one of the scan.
        """
        if not isinstance(simulation, Simulation):
            raise ValueError(f"A scan needs a Simulation, not {simulation!r}.")
        dims = tuple(dimensions)
        _validate(simulation, dims)
        object.__setattr__(self, "simulation", simulation)
        object.__setattr__(self, "dimensions", dims)

    @classmethod
    def of(cls, scan: Scan | Simulation) -> Scan:
        """Get a scan, a simulation is a scan without dimensions."""
        return scan if isinstance(scan, Scan) else cls(scan)

    def __repr__(self) -> str:
        """Get the representation."""
        return f"Scan({self.simulation!r}, {list(self.dimensions)})"

    @property
    def seed(self) -> int | None:
        """Get the seed of the draws of distrib, the seed of the simulation.

        The point of the flat index `i` draws from `child_seed(seed, i)` of
        sbmlsim-core, the point 0 from the seed itself, see the module.
        """
        return self.simulation.seed

    @property
    def shape(self) -> tuple[int, ...]:
        """Get the number of points of every dimension."""
        return tuple(len(dimension) for dimension in self.dimensions)

    @property
    def size(self) -> int:
        """Get the number of points of the scan."""
        return math.prod(self.shape)

    def __len__(self) -> int:
        """Get the number of points of the scan."""
        return self.size

    @property
    def dims(self) -> tuple[str, ...]:
        """Get the ids of the dimensions."""
        return tuple(dimension.id for dimension in self.dimensions)

    def dimension(self, kind: DimensionKind) -> Dimension | None:
        """Get the dimension of simulations or of models, `None` without one."""
        return next((d for d in self.dimensions if d.kind is kind), None)

    def simulations(self) -> list[Simulation]:
        """Get the simulations of the points, those of a dimension of simulations."""
        dimension = self.dimension(DimensionKind.SIMULATIONS)
        if dimension is None:
            return [self.simulation]
        return list(dimension.simulations.values())

    def points(self) -> Iterator[tuple[int, ...]]:
        """Get the index of every point along every dimension, in C order."""
        return iter(np.ndindex(*self.shape))

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON types, the provenance of a result."""
        return {
            "type": self.__class__.__name__,
            "simulation": self.simulation.to_dict(),
            "dimensions": [dimension.to_dict() for dimension in self.dimensions],
        }

    def definition(self) -> dict[str, Any]:
        """Get the scan as the planner of sbmlsim-core reads it.

        The dictionary of `to_dict` with every simulation as its
        `Simulation.definition`, without its seed: the request of a scan
        carries the seed of the scan as its own field `seed`, see
        `sbmlsim.simulator.scan_core.scan_request`.
        """
        dimensions = []
        for dimension in self.dimensions:
            d = dimension.to_dict()
            d["simulations"] = {
                label: simulation.definition()
                for label, simulation in dimension.simulations.items()
            }
            dimensions.append(d)
        return {
            "type": self.__class__.__name__,
            "simulation": self.simulation.definition(),
            "dimensions": dimensions,
        }
