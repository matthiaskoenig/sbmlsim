"""Result of a single timecourse simulation.

The simulator answers every `Simulation` with a `TimecourseResult`: the
array of the selections which the engine returns, with a row per time point and
a column per selection, and the names of the columns.
`sbmlsim.simulator.Simulator.run` places the results of the simulations of a
scan into a `ScanResult`.

`TimecourseSensitivities` is such a result with the forward sensitivities of
its columns, which `sbmlsim.simulator.Simulator.sensitivities` answers and
`sbmlsim.sensitivity.forward` reads as the local sensitivities of the
simulation.

It is deliberately not a data frame. A fit simulates its groups on every
evaluation of the residuals and a scan simulates every combination of its
dimensions, so building a frame per simulation, concatenating the frames and
looking their columns up took a third of the time of the residuals and half of
the time of a scan; the columns of a `TimecourseResult` are views into the
array the engine returned.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, NamedTuple

import numpy as np


@dataclass(frozen=True, eq=False)
class TimecourseResult:
    """Values of the selections of a timecourse simulation.

    Attributes:
        columns: names of the columns, i.e., the timecourse selections.
        values: values with a row per time point and a column per selection.
    """

    columns: tuple[str, ...]
    values: np.ndarray
    _index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the shape and index the columns by name.

        Raises:
            ValueError: if the values are not 2 dimensional or do not have one
                column per name.
        """
        if self.values.ndim != 2:
            raise ValueError(
                f"The values of a timecourse must be 2 dimensional, "
                f"but have the shape {self.values.shape}."
            )
        if self.values.shape[1] != len(self.columns):
            raise ValueError(
                f"The values have {self.values.shape[1]} columns, but "
                f"{len(self.columns)} columns are named: {self.columns}."
            )
        # a name which appears twice refers to its first column
        index: dict[str, int] = {}
        for k, column in enumerate(self.columns):
            index.setdefault(column, k)
        object.__setattr__(self, "_index", index)

    @classmethod
    def concatenate(cls, results: Sequence[TimecourseResult]) -> TimecourseResult:
        """Concatenate the results of consecutive timecourses.

        Args:
            results: results with the same columns, in the order of their time.

        Returns:
            The rows of all results.

        Raises:
            ValueError: if there are no results or their columns differ.
        """
        if not results:
            raise ValueError("No results to concatenate.")
        if len(results) == 1:
            return results[0]
        columns = results[0].columns
        for result in results[1:]:
            if result.columns != columns:
                raise ValueError(
                    f"Results with different columns cannot be concatenated: "
                    f"{columns} and {result.columns}."
                )
        return cls(
            columns=columns,
            values=np.concatenate([result.values for result in results], axis=0),
        )

    def __getitem__(self, key: str) -> np.ndarray:
        """Get the values of a column.

        Args:
            key: name of the column.

        Returns:
            The values of the column, a view into `values`.

        Raises:
            KeyError: if there is no column of that name.
        """
        try:
            k = self._index[key]
        except KeyError:
            raise KeyError(
                f"'{key}' is not a column of the result, the columns are "
                f"{self.columns}."
            ) from None
        return self.values[:, k]

    def __len__(self) -> int:
        """Get the number of time points."""
        return int(self.values.shape[0])

    @property
    def time(self) -> np.ndarray:
        """Get the time points, i.e., the column `time`."""
        return self["time"]


@dataclass(frozen=True, eq=False)
class TimecourseSensitivities:
    """The forward sensitivities of the columns of a timecourse.

    The derivatives of the values of a simulation in the values its
    parameters had at its start, which sbmlsim-core integrates along with
    the states of the model (`Simulator.sensitivities`): one simulation
    answers what a central difference answers with two simulations per
    parameter, and to the tolerance of the integration instead of the step of
    a difference.

    Attributes:
        result: the values of the simulation.
        parameters: the ids the derivatives are taken in, in their order.
        values: the derivatives over `(row, column, parameter)`, the rows and
            columns of `result`; the derivatives of `time` are 0.
    """

    result: TimecourseResult
    parameters: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        """Validate the shape against the result and the parameters.

        Raises:
            ValueError: if the derivatives do not have a row per row of the
                result, a column per column of it and one value per
                parameter.
        """
        shape = (*self.result.values.shape, len(self.parameters))
        if self.values.shape != shape:
            raise ValueError(
                f"The derivatives have the shape {self.values.shape}, the result and "
                f"the parameters {shape}."
            )

    def __getitem__(self, key: tuple[str, str]) -> np.ndarray:
        """Get the derivatives of a column in a parameter, a view into `values`.

        Args:
            key: the column and the parameter, e.g. `("PX", "n")`.

        Returns:
            The derivative at every row.

        Raises:
            KeyError: if there is no such column or no such parameter.
        """
        column, parameter = key
        if column not in self.result.columns:
            raise KeyError(
                f"'{column}' is not a column of the result, the columns are "
                f"{self.result.columns}."
            )
        if parameter not in self.parameters:
            raise KeyError(
                f"No parameter '{parameter}' of the sensitivities, they are "
                f"{list(self.parameters)}."
            )
        # the first column of a name, as `TimecourseResult.__getitem__` reads it
        return self.values[
            :, self.result.columns.index(column), self.parameters.index(parameter)
        ]


class GridWeights(NamedTuple):
    """The linear interpolation from a common time axis onto a grid."""

    lower: np.ndarray
    upper: np.ndarray
    weight: np.ndarray
    valid: np.ndarray


def grid_weights(
    time: np.ndarray,
    grid: np.ndarray,
    tolerance: float = 0.0,
    changes: np.ndarray | None = None,
    left: np.ndarray | None = None,
) -> GridWeights:
    """Get the indices and weights which interpolate `time` onto `grid` once.

    The output of a simulation has two time points at the time of a change
    after the start, the states before and after the change, and two at the
    time of an event of the model, the states before and after the event:
    a jump. Two time points of an event which are a little apart, e.g. the
    rows an integrator reports around the root of a trigger, are a jump as
    well. A chain of jumps starts at a jump and has the
    time points after it at most `tolerance` apart, e.g. a change and an
    event closer than the resolution of the time and the first steps of
    CVODE after the last jump. A time of the grid sees:

    - before a chain, the value interpolated toward the state before it,
      also within `tolerance` before it if its first jump is a change, and
      whether or not a step of the integrator is that close to it;
    - at a change, at an event and inside a chain, the state after the last
      jump of the chain, not a step of the integrator after it;
    - at most `tolerance` before a chain whose first jump is an event, the
      state after the chain: CVODE locates an event a little after its
      time, at the end of the interval in which it finds the root of the
      trigger.

    A time of the grid in `left` sees the state before the jump at it
    instead, the state before the chain, e.g. a data point of a fit which
    takes the state before a change; by default the first of two equal
    times of the grid, so a grid of the time points of a timecourse gives
    every row of it. The fit interpolates its data by the same rule.

    Args:
        time: the time points, sorted; the ones which are not finite are no
            time points.
        grid: the times of the result.
        tolerance: the resolution of the time of the simulation, see
            `sbmlsim.simulator.plan.time_tolerance`; `0` takes only a time
            point which appears twice as a jump.
        changes: the times of the changes after the start in the time of the
            time points, `None` for none.
        left: whether a time of the grid takes the state before a jump at
            it, a mask of the grid; `None` for the first of two equal times.

    Returns:
        The indices and weights.
    """
    grid = np.asarray(grid, dtype=float)
    finite = np.flatnonzero(np.isfinite(time))
    t = time[finite]
    if t.size == 0:
        zeros = np.zeros(grid.size, dtype=int)
        return GridWeights(zeros, zeros, np.zeros(grid.size), np.zeros(grid.size, bool))
    n = t.size
    valid = (grid >= t[0]) & (grid <= t[-1])
    if left is None:
        left = np.zeros(grid.size, dtype=bool)
        left[:-1] = grid[:-1] == grid[1:]
    changes = np.empty(0) if changes is None else np.asarray(changes, dtype=float)
    rows = np.arange(n)
    # the jumps: a time point which appears twice, its second point
    twice = np.zeros(n, dtype=bool)
    twice[1:] = t[1:] == t[:-1]
    # the chains: time points at most the tolerance apart, which start at
    # their first jump, the steps of the integrator before it are no part of
    # them; the first and the last point of the chain of every time point
    split = np.diff(t) > tolerance
    close = np.concatenate([[0], np.cumsum(split)])
    first_jump = np.full(close[-1] + 1, n)
    np.minimum.at(first_jump, close[twice], rows[twice] - 1)
    split |= rows[1:] == first_jump[close[1:]]
    chain = np.concatenate([[0], np.cumsum(split)])
    first = np.flatnonzero(np.concatenate([[True], split]))[chain]
    last = np.flatnonzero(np.concatenate([split, [True]]))[chain]
    # the state after the last jump of a chain, or after the chain of an
    # event a little apart
    last_jump = np.full(chain[-1] + 1, -1)
    np.maximum.at(last_jump, chain[twice], rows[twice])
    end = np.where(last_jump[chain] >= 0, last_jump[chain], last)

    # the last time point at or before every time of the grid
    i = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, n - 1)
    upper = np.minimum(i + 1, n - 1)
    span = t[upper] - t[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(span > 0.0, (grid - t[i]) / span, 0.0)
    at = t[i] == grid
    own = at & (twice[i] | np.isin(t[i], changes))
    inside = ~own & (end[i] > i)
    following = upper
    ahead = (
        ~own
        & ~inside
        & (following > i)
        & (first[following] == following)
        & (last[following] > following)
        & (t[following] - grid <= tolerance)
        & ~np.isin(t[following], changes)
    )
    # at a time point: the state after the last jump of its chain, the time
    # point itself if it is after it or its chain has no jump
    at_own = np.where(last_jump[chain[i]] >= 0, np.maximum(end[i], i), i)
    to = np.where(own, at_own, np.where(inside, end[i], end[following]))
    after = ~left & (own | inside | ahead)
    # the state before the jump at a time of the grid: the first point of a
    # time which appears twice, or of the chain the time is inside
    before = left & ((at & twice[i]) | inside)
    to = np.where(
        before,
        np.where(at & twice[i], np.searchsorted(t, grid, side="left"), first[i]),
        to,
    )
    fixed = after | before
    lower = np.where(fixed, to, i)
    upper = np.where(fixed, to, upper)
    weight = np.where(fixed, 0.0, weight)
    return GridWeights(finite[lower], finite[upper], weight, valid)


#: the values of one block of `apply_weights`: the two rows it gathers and the
#: block it blends them into are about 1 MB each, so the three stay in the cache
#: of a core and only the result of a block is written to the memory. A result of
#: 50 million values (a scan of 190 selections over 260000 times) moved about 2 GB
#: through the memory when every step of the blend was a full array of its own
CHUNK_VALUES: Final[int] = 1 << 17


def apply_weights(w: GridWeights, values: np.ndarray) -> np.ndarray:
    """Interpolate the last axis of values with the weights, `NaN` outside.

    Values without a time point, e.g. of a ragged scan whose points all
    failed, are `NaN` at every time of the grid.

    The blend is `lower * (1 - weight) + upper * weight` of the two rows the
    weights name, in that order: the curves of a fit interpolate by the same
    rule in sbmlsim-core and the bands of a figure by this one, so the
    arithmetic is fixed and a block computes the same bits as a whole array
    would (`tests/result/test_timecourse.py`). The blocks are the one freedom
    taken: a large result is interpolated in blocks of about `CHUNK_VALUES`
    values, which keeps the gathered rows and the blend in the cache instead
    of writing each of them to the memory in full.
    """
    rows = math.prod(values.shape[:-1])
    out_shape = (*values.shape[:-1], w.weight.size)
    if values.shape[-1] == 0:
        return np.full(out_shape, np.nan)
    zero, one = w.weight == 0.0, w.weight == 1.0
    step = max(1, CHUNK_VALUES // max(1, rows))
    # a result which is one block is the block: no buffer to write it into and no
    # copy, so a small interpolation costs what it did before the blocks
    single = step >= w.weight.size
    out = None if single else np.empty(out_shape, dtype=float)
    for start in range(0, w.weight.size, step):
        block = slice(start, min(start + step, w.weight.size))
        weight = w.weight[block]
        lower = values[..., w.lower[block]]
        upper = values[..., w.upper[block]]
        with np.errstate(invalid="ignore"):
            blend = lower * (1.0 - weight)
            blend += upper * weight
        # An exact endpoint needs only that endpoint: NaN or infinity in its
        # unused neighbor must not contaminate the value through multiplication by 0.
        np.copyto(blend, lower, where=zero[block])
        np.copyto(blend, upper, where=one[block])
        if out is None:
            out = blend
        else:
            out[..., block] = blend
    assert out is not None
    # one pass over the mask, and the positions outside the time points written
    # only when there are any: a result of a grid inside them is already done
    if not w.valid.all():
        out[..., ~w.valid] = np.nan
    return out


def interpolate(
    time: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    tolerance: float = 0.0,
    changes: np.ndarray | None = None,
) -> np.ndarray:
    """Interpolate a timecourse linearly onto a grid of times.

    The time points of a simulation increase, a time of a change after the
    start appears twice, with the states before and after the change, and so
    does an event of the model. A time of the grid before a change is
    interpolated toward the state before it and the time of a change sees
    the state after it, the first of two equal times of the grid the state
    before it, see `grid_weights`. The padding (`NaN`) and the steady state
    after the end (`inf`) are no time points of the interpolation.

    Args:
        time: the time points.
        values: the values, a row per time point, one or two dimensional.
        grid: the times of the result.
        tolerance: time points at most this apart are a jump, see
            `grid_weights`.
        changes: the times of the changes after the start, see
            `grid_weights`.

    Returns:
        The values at the times of the grid, a row per time; `NaN` outside of
        the finite time points and for a timecourse without any.
    """
    weights = grid_weights(
        np.asarray(time, dtype=float),
        np.asarray(grid, dtype=float),
        tolerance,
        changes,
    )
    return np.moveaxis(apply_weights(weights, np.moveaxis(values, 0, -1)), -1, 0)


def without_states_before(
    time: np.ndarray, values: np.ndarray, changes: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Leave out the state before every change after the start.

    The output of a simulation has the state before and the state after a
    change at its time; a timecourse of samples, e.g. of pkpdutils, has a
    time once, the state after the change. The first of the two rows at the
    time of a change is left out, the two rows of an event of the model stay.

    Args:
        time: the time points `(n, n_rows)`, padded with `NaN`.
        values: the timecourses, of the shape of `time`.
        changes: the times of the changes after the start of every
            timecourse, in the time of the time points.

    Returns:
        The time points and the timecourses without the states before the
        changes, padded with `NaN`, which is the padding of every time point
        which is not finite as well.
    """
    keep = np.isfinite(time)
    if len(changes) == time.shape[0] and _same(changes):
        # every row has the same changes, e.g. the draws of a point of a
        # scan: the rows are checked at once
        if len(changes[0]):
            keep &= ~_before(time, changes[0])
    else:
        for r, at in enumerate(changes):
            if len(at):
                keep[r] &= ~_before(time[r], at)
    counts = keep.sum(axis=1)
    width = int(counts.max(initial=0))
    if time.shape[0] and np.all(counts == width):
        # no row is padded: the kept values of every row, row by row
        shape = (time.shape[0], width)
        return (
            time[keep].astype(float, copy=False).reshape(shape),
            values[keep].astype(float, copy=False).reshape(shape),
        )
    out_time = np.full((time.shape[0], width), np.nan)
    out_values = np.full(out_time.shape, np.nan)
    for r in range(time.shape[0]):
        out_time[r, : counts[r]] = time[r, keep[r]]
        out_values[r, : counts[r]] = values[r, keep[r]]
    return out_time, out_values


def _same(changes: Sequence[np.ndarray]) -> bool:
    """Check whether every row has the same times of the changes."""
    first = np.asarray(changes[0]) if len(changes) else np.empty(0)
    return all(
        at is changes[0] or np.array_equal(np.asarray(at), first) for at in changes
    )


def _before(time: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Get the states before a change: the first of two rows at the time of a change.

    Along the last axis, every row on its own.
    """
    first = np.ones(time.shape, dtype=bool)
    first[..., 1:] = time[..., 1:] != time[..., :-1]
    twice = np.zeros(time.shape, dtype=bool)
    twice[..., :-1] = time[..., :-1] == time[..., 1:]
    return first & twice & np.isin(time, at)


#: the number of time points of a figure of simulations with their own time
#: points, see `plot_times`
PLOT_POINTS = 500


def plot_times(
    times: np.ndarray, n: int = PLOT_POINTS, keep: Sequence[float] = ()
) -> np.ndarray:
    """Get the time points of a figure of simulations with their own time points.

    The steps of the integrator are dense where the state changes, e.g. after a
    dose, and sparse where it does not; the union of the steps of many
    simulations has far more time points than a curve needs. `n` time points
    from the first to the last time are enough: three quarters at the
    quantiles of all time points together, so that they are dense where the
    simulations stepped densely, and a quarter equidistant, so that no phase
    without a change is left out. The times `keep`, e.g. of the changes, are
    added. Fewer distinct time points than `n` are returned as they are.

    Args:
        times: the time points of all simulations, any shape, padded with
            `NaN`.
        n: the number of time points.
        keep: times which are added, within the first and the last time.

    Returns:
        The time points, sorted and distinct.

    Raises:
        ValueError: if `n` is smaller than 2.
    """
    if n < 2:
        raise ValueError(f"A figure needs at least 2 time points, not {n}.")
    pooled = np.sort(np.asarray(times, dtype=float).ravel())
    pooled = pooled[np.isfinite(pooled)]
    # the distinct times of the sorted ones, which `np.unique` would sort again
    distinct = (
        pooled[np.append(True, pooled[1:] != pooled[:-1])] if pooled.size else pooled
    )
    if distinct.size <= n:
        return distinct
    first, last = distinct[0], distinct[-1]
    n_uniform = max(n // 4, 2)
    dense = np.quantile(pooled, np.linspace(0.0, 1.0, n - n_uniform))
    uniform = np.linspace(first, last, n_uniform)
    extra = np.asarray([t for t in keep if first <= t <= last], dtype=float)
    return np.unique(np.concatenate([dense, uniform, extra]))
