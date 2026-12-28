"""Module handling data (experiment and simulation)."""

from __future__ import annotations

import logging
import re
from collections.abc import Hashable, Iterable, Mapping, MutableMapping, Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pandas as pd
import pint
import xarray as xr
from pint.facets.plain import PlainUnit

from sbmlsim.result import ScanResult
from sbmlsim.result.scan import POINT, TIME
from sbmlsim.simulation import Scan
from sbmlsim.simulator.formula import compile_formula, reduce_formula
from sbmlsim.units import (
    DimensionalityError,
    Quantity,
    UnitRegistry,
    UnitsInformation,
    core_units_registry,
    international_unit_note,
)
from sbmlsim.units import ureg as package_ureg

if TYPE_CHECKING:
    from sbmlsim.experiment import SimulationExperiment

logger = logging.getLogger(__name__)


#: the dimension of the rows of a dataset
ROW = "row"

#: the dimensions a reduction of data runs along: the first one an array has
REDUCED_DIMS = (TIME, POINT, ROW)


def to_quantity(array: xr.DataArray, ureg: UnitRegistry | None = None) -> Quantity:
    """Get the values of data as a quantity.

    Args:
        array: the values of a `Data`, see `Data.get_data`.
        ureg: the registry of the quantity, e.g. the one of the experiment,
            the one of the package by default.

    Returns:
        The values with the unit of `attrs["units"]`.

    Raises:
        ValueError: if the array holds labels or has no unit.
    """
    return _quantity(array.values, array.attrs.get("units"), array.name, ureg)


def _quantity(
    values: np.ndarray,
    unit: str | None,
    name: Hashable | None,
    ureg: UnitRegistry | None,
) -> Quantity:
    if values.dtype.kind not in "fiub":
        raise ValueError(f"'{name}' holds labels, not values, so it is no quantity.")
    if unit is None:
        raise ValueError(f"'{name}' has no unit, so it is no quantity.")
    registry = ureg if ureg is not None else package_ureg
    return registry.Quantity(np.array(values, dtype=float), unit)


def evaluate_function(
    formula: str,
    variables: Mapping[str, xr.DataArray | float],
    ureg: UnitRegistry | None = None,
) -> xr.DataArray:
    """Evaluate the formula of a `Data` of type FUNCTION on its data.

    The formula is the math of PEtab, see `sbmlsim.simulator.formula`. The
    arrays are broadcast by the names of their dimensions, so `y / dose` over
    `(dose, time)` and `(dose,)` needs no reshaping; two arrays must have the
    same coordinates of a dimension they share. `max` and `min` of a single
    argument reduce it along its time (`time`, or `_point` of a ragged
    result) or, without one, along the rows of a dataset, ignoring `NaN`, the
    padding of a scan; the other dimensions stay, so `Y/max(Y)` normalizes
    every simulation of a scan to its own maximum. With two or more arguments
    they are the elementwise maximum and minimum of PEtab. `mean` and `at`
    need the time points of a simulation, they are reductions of the
    observables of a scan. An array without a unit is evaluated as plain
    numbers, a formula without units is dimensionless.

    Args:
        formula: the formula.
        variables: the arrays of the data and the numbers of the parameters,
            by the identifiers of the formula.
        ureg: the registry of the units, the one of the package by default.

    Returns:
        The value of the formula over the broadcast dimensions, with its unit.

    Raises:
        ValueError: if the formula is not valid math, reads an identifier
            which is not a variable, uses `mean` or `at`, or combines arrays
            with different coordinates of one dimension.
    """
    if ureg is None:
        ureg = package_ureg
    reduced = reduce_formula(formula)
    scope: dict[str, xr.DataArray | float] = dict(variables)
    for reduction in reduced.reductions:
        if reduction.function not in ("min", "max"):
            raise ValueError(
                f"'{reduction.function}' in the formula '{formula}' needs the time "
                f"points of a simulation: it is a reduction of the observables of a "
                f"scan, see sbmlsim.simulation.observables."
            )
        x = _evaluate_part(reduction.arguments[0], scope, formula, ureg)
        scope[reduction.symbol] = _extreme(reduction.function, x)
    return _evaluate_part(reduced.outer, scope, formula, ureg)


def _evaluate_part(
    part: str,
    scope: Mapping[str, xr.DataArray | float],
    formula: str,
    ureg: UnitRegistry,
) -> xr.DataArray:
    """Evaluate a part of a formula without reductions, broadcasting by name.

    Raises:
        ValueError: if the part reads an identifier without a value, or two
            arrays have different coordinates of one dimension.
    """
    compiled = compile_formula(part)
    missing = [symbol for symbol in compiled.symbols if symbol not in scope]
    if missing:
        raise ValueError(
            f"The formula '{formula}' reads {missing}, which have no values."
        )
    arrays = {
        symbol: value
        for symbol in compiled.symbols
        if isinstance(value := scope[symbol], xr.DataArray)
    }
    try:
        aligned = xr.align(*arrays.values(), join="exact") if arrays else ()
    except ValueError as err:
        raise ValueError(
            f"The data of the formula '{formula}' has different coordinates of a "
            f"dimension: {err}"
        ) from err
    broadcast = dict(zip(arrays, xr.broadcast(*aligned), strict=True)) if arrays else {}
    if broadcast:
        # one order for all: the reduced dimensions (time, points, rows) last,
        # the others as the broadcast has them, so the time stays last
        first = next(iter(broadcast.values()))
        order = [d for d in first.dims if d not in REDUCED_DIMS] + [
            d for d in REDUCED_DIMS if d in first.dims
        ]
        broadcast = {k: v.transpose(*order) for k, v in broadcast.items()}
    arguments = [
        _argument(broadcast[symbol], ureg) if symbol in broadcast else scope[symbol]
        for symbol in compiled.symbols
    ]
    value = compiled.apply(arguments)
    if isinstance(value, Quantity):
        magnitude, unit = np.asarray(value.magnitude, dtype=float), str(value.units)
    else:
        magnitude, unit = np.asarray(value, dtype=float), "dimensionless"
    template = next(iter(broadcast.values()), None)
    if template is None:
        return xr.DataArray(magnitude, attrs={"units": unit})
    return xr.DataArray(
        np.broadcast_to(magnitude, template.shape).copy(),
        dims=template.dims,
        coords=template.coords,
        attrs={"units": unit},
    )


def _argument(array: xr.DataArray, ureg: UnitRegistry) -> Any:
    """Get the value of an array for a formula: a quantity, plain numbers without a unit."""
    if array.attrs.get("units") is None:
        return np.asarray(array.values, dtype=float)
    return to_quantity(array, ureg)


def _extreme(function: str, x: xr.DataArray) -> xr.DataArray:
    """Reduce data to its largest or smallest value along its reduced dimension.

    The dimension is the first of `REDUCED_DIMS` the array has; an array
    without one is a value per simulation and stays. `NaN`, the padding of a
    ragged result, is ignored, and only `NaN` gives `NaN`.
    """
    dim = next((d for d in REDUCED_DIMS if d in x.dims), None)
    if dim is None:
        return x
    ufunc = np.fmax if function == "max" else np.fmin
    reduced = x.reduce(lambda values, axis: ufunc.reduce(values, axis=axis), dim=dim)
    reduced.attrs = dict(x.attrs)
    return reduced


def check_sel(
    data: Data,
    sel: Mapping[str, Any],
    labels: Mapping[str, list[Any] | None],
) -> None:
    """Check that a selection names dimensions and labels of its source.

    Args:
        data: the data of the selection, named in the error.
        sel: the selection, see `Data`.
        labels: the labels of every dimension of the source, `None` for a
            dimension whose labels are not checked, e.g. the time of a task
            before it ran.

    Raises:
        ValueError: if a dimension is not one of the source, or a label is not
            one of its dimension; the message names the ones which exist.
    """
    for dim, label in sel.items():
        if dim not in labels:
            raise ValueError(
                f"{data} selects the dimension '{dim}', which its source has not: "
                f"{list(labels)}."
            )
        known = labels[dim]
        if known is None:
            continue
        wanted = (
            list(label) if isinstance(label, list | tuple | np.ndarray) else [label]
        )
        unknown = [w for w in wanted if w not in known]
        if unknown:
            raise ValueError(
                f"{data} selects {unknown} of the dimension '{dim}', whose labels "
                f"are {known}."
            )


def _select(
    array: xr.DataArray,
    sel: Mapping[str, Any],
    data: Data,
    source: xr.Dataset | xr.DataArray,
) -> xr.DataArray:
    """Select the labels of `sel` from data, see `Data`.

    A dimension of the source (the result of a task, or the array itself for
    a function) which the array has not is skipped: the array is constant
    along it. A dimension without labels is selected by position.

    Raises:
        ValueError: if a dimension is not one of the source, or a label is not
            one of its dimension, see `check_sel`.
    """
    by_label, by_position = _indexers(array, sel, data, source)
    if by_label:
        array = array.sel(by_label)
    if by_position:
        array = array.isel(by_position)
    return array


def _indexers(
    array: xr.DataArray,
    sel: Mapping[str, Any],
    data: Data,
    source: xr.Dataset | xr.DataArray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Get the labels `sel` selects by label and the positions it selects, see `_select`.

    Returns:
        The labels to select with `sel` and the positions to select with
        `isel`, by their dimensions.

    Raises:
        ValueError: if a dimension is not one of the source, or a label is not
            one of its dimension, see `check_sel`.
    """
    # the labels of the dimensions the selection names: every dimension of
    # the source has its name, the time of a long result thousands of labels,
    # which a selection of a scan point does not need (sbmlsim#664)
    check_sel(
        data,
        sel,
        {
            str(dim): (
                None
                if dim not in sel
                else source[dim].values.tolist()
                if dim in source.coords
                else list(range(size))
            )
            for dim, size in source.sizes.items()
        },
    )
    by_label: dict[str, Any] = {}
    by_position: dict[str, Any] = {}
    for dim, label in sel.items():
        labelled = dim in source.coords
        if dim in array.dims:
            value = list(label) if isinstance(label, tuple | np.ndarray) else label
            position = _position(array, dim, value) if labelled else None
            if position is not None:
                by_position[dim] = position
            else:
                (by_label if labelled else by_position)[dim] = value
    return by_label, by_position


def _position(array: xr.DataArray, dim: str, label: Any) -> int | None:
    """Get the position of a single label of a dimension, `None` if it has none.

    `sel` of a label builds a dataset of the array and indexes it, about ten
    times the time of `isel` of its position, which is what it selects: the
    line of every draw of a figure over the draws selects one (sbmlsim#664).
    A list of labels, a dimension without a plain index of distinct labels
    and a label which is not one of them are left to `sel`.
    """
    if isinstance(label, list):
        return None
    index = array.indexes.get(dim)
    if index is None or isinstance(index, pd.MultiIndex) or not index.is_unique:
        return None
    try:
        position = index.get_loc(label)
    except KeyError, TypeError:
        return None
    return int(position) if isinstance(position, int | np.integer) else None


def matching_rows(
    column: pd.Series, values: Iterable[Any], *, text: bool = False
) -> pd.Series:
    """Get the mask of the rows of a column which have one of the values.

    A value `None` selects the rows whose value is missing, `NaN`, `None` or
    `pandas.NA` in a column of any dtype. In the text mode no other value
    selects a missing value: the text `"nan"` is none, which `astype(str)` of
    the string dtype of pandas 3 does not write for one either. In the mode of
    the values a `NaN` among the values selects the missing values of a column
    of floats as well, since `pandas.Series.isin` takes `NaN` for equal.

    Args:
        column: the column of a dataset.
        values: the values of the rows to select, `None` for a missing value.
        text: whether a value is compared with the text of the values of the
            column which are present (`astype(str)`, so e.g. a float is
            `"2.0"`), as the series of a panel declare them
            (`sbmlsim.panel.PanelData.sel`), else with the values themselves
            (`pandas.Series.isin`).

    Returns:
        The boolean mask of the rows, on the index of the column.
    """
    values = list(values)
    missing = column.isna().to_numpy(dtype=bool)
    present = [value for value in values if value is not None]
    if text:
        found = np.zeros(len(column), dtype=bool)
        texts = column[~missing].astype(str)
        found[~missing] = texts.isin(present).to_numpy(dtype=bool)
    else:
        found = column.isin(present).to_numpy(dtype=bool)
    mask = found | missing if any(value is None for value in values) else found
    return pd.Series(mask, index=column.index)


def _rows(dset: pd.DataFrame, sel: Mapping[str, Any], data: Data) -> pd.DataFrame:
    """Select the rows of a dataset whose columns have the values of `sel`.

    A value `None` selects the rows whose column is missing (`matching_rows`).

    Raises:
        ValueError: if a column is not one of the dataset, or no row is left.
    """
    rows = dset
    for column, value in sel.items():
        if column not in dset.columns:
            raise ValueError(
                f"{data} selects rows by the column '{column}', which the dataset "
                f"has not: {list(dset.columns)}."
            )
        values = (
            list(value) if isinstance(value, list | tuple | np.ndarray) else [value]
        )
        rows = rows[matching_rows(rows[column], values)]
    if sel and rows.empty:
        raise ValueError(
            f"{data} selects {dict(sel)}, which no row of the dataset has."
        )
    return rows


def _dimension_values(
    experiment: SimulationExperiment, task_id: str, result: ScanResult
) -> dict[str, str]:
    """Get the values of the dimensions which a result stores under a plain name.

    The scan core stores the values a dimension sets to a target as a
    coordinate `<target>` when the target is no variable of the result and as
    `<dimension>.<target>` when it is; every array of a task names them
    `<dimension>.<target>`, so that the name does not depend on what else the
    task keeps.

    Args:
        experiment: the experiment of the task.
        task_id: the task of the result.
        result: the result of the task.

    Returns:
        The plain name of every such coordinate and its qualified name.
    """
    simulation = experiment._simulations[experiment._tasks[task_id].simulation_id]
    if not isinstance(simulation, Scan):
        return {}
    values: dict[str, str] = {}
    for dimension in simulation.dimensions:
        for target in dimension.values:
            if (
                target not in values
                and target in result.ds.coords
                and result.ds[target].dims == (dimension.id,)
            ):
                values[target] = f"{dimension.id}.{target}"
    return values


class Data:
    """Data of a simulation experiment.

    A column of a dataset, a selection of the results of a task or a function
    of other data. It is a promise which is fulfilled when the experiment runs.
    """

    class Types(Enum):
        """Data types."""

        TASK = 1
        DATASET = 2
        FUNCTION = 3

    def __init__(
        self,
        index: str,
        task: str | None = None,
        dataset: str | None = None,
        function: str | None = None,
        variables: dict[str, Data] | None = None,
        parameters: dict[str, float] | None = None,
        sid: str | None = None,
        sel: Mapping[str, Any] | None = None,
    ):
        """Construct data.

        Args:
            index: what the data is called, i.e., a selection of the results of
                a task (`"S"` is the amount, `"[S]"` the concentration and
                `"time"` the time), a column of a dataset or the name of a
                function.
            task: id of the task whose results are selected.
            dataset: id of the dataset whose column is selected.
            function: formula of the data, a function of `variables` and
                `parameters`.
            variables: the data the function reads, by the identifier in the
                formula.
            parameters: the numbers the function reads, by the identifier in
                the formula.
            sid: id of the data, if not given `<task or dataset>__<index>` for
                an amount and `<task or dataset>__conc__<index>` for a
                concentration (`"[S]"`), with `__` for a dot of the index
                (`pk.cmax` is `<task>__pk__cmax`) and `_x<hex>_` for every
                other character which is no letter, digit or underscore (the
                rate of change `X'` is `<task>__X_x27_`), so it is a valid SId.
            sel: labels of dimensions to select, `{dim: label}` keeps one point
                and drops the dimension, `{dim: [labels]}` keeps the dimension;
                for a dataset the values of columns whose rows are kept, see
                `get_data`. The sid does not depend on it, give `sid` to tell
                apart two data of one index with different selections.

        Raises:
            ValueError: if none of `task`, `dataset` and `function` is given.
        """
        #: the selection as given, `"[S]"` selects the concentration of `S`
        self.selection: str = index
        #: the name of the data, the selection without the brackets
        self.index: str = (
            index[1:-1] if index.startswith("[") and index.endswith("]") else index
        )
        self.task_id: str | None = task
        self.dset_id: str | None = dataset
        self.function: str | None = function
        self.variables: dict[str, Data] = variables if variables is not None else {}
        self.parameters: dict[str, float] = parameters if parameters is not None else {}
        self.unit: str | None = None
        self._sid = sid
        self.sel: dict[str, Any] = dict(sel) if sel else {}

        if (not self.task_id) and (not self.dset_id) and (not self.function):
            raise ValueError(
                "Either 'task_id', 'dset_id' or 'function' required for Data."
            )

    def __repr__(self) -> str:
        """Get string."""
        s: str
        if self.is_task():
            s = f"Data(Task|selection={self.selection}, task_id={self.task_id})"
        elif self.is_dataset():
            s = f"Data(DataSet|selection={self.selection}, dset_id={self.dset_id})"
        elif self.is_function():
            s = f"Data(Function|selection={self.selection}, function={self.function})"
        return s

    @property
    def sid(self) -> str:
        """Get id."""
        sid: str
        if self._sid:
            return self._sid
        name = _sid_part(self.index)
        if self.selection != self.index:
            name = f"conc__{name}"
        if self.task_id:
            sid = f"{self.task_id}__{name}"
        elif self.dset_id:
            sid = f"{self.dset_id}__{name}"
        else:
            sid = name

        return sid

    def is_task(self) -> bool:
        """Check if task."""
        return self.task_id is not None

    def is_dataset(self) -> bool:
        """Check if dataset."""
        return self.dset_id is not None

    def is_function(self):
        """Check if function."""
        return self.function is not None

    @property
    def name(self) -> str:
        """Get name."""
        name: str
        dtype = self.dtype
        if dtype in [Data.Types.TASK, Data.Types.DATASET]:
            name = self.index
        elif dtype == Data.Types.FUNCTION:
            if len(self.variables) == 1:
                name = next(iter(self.variables.values())).index
            else:
                name = self.index
        return name

    @property
    def dtype(self) -> Data.Types:
        """Get data type."""
        if self.task_id:
            dtype = Data.Types.TASK
        elif self.dset_id:
            dtype = Data.Types.DATASET
        elif self.function:
            dtype = Data.Types.FUNCTION
        else:
            raise ValueError("DataType could not be determined!")
        return dtype

    # TODO: calculations
    # TODO: conversion factors for units, necessary to store
    # TODO: storage of definitions on simulation.

    def to_dict(self):
        """Convert to dictionary."""
        # FIXME: ensure that the data is evaluated (via get_data) before
        #        it is serialized. Currently only the plotted variables are
        #        evaluated (-> units can not be resolved for the remainder).

        return {
            "type": self.dtype,
            "sid": self.sid,
            "index": self.index,
            # the selection tells an amount `S` and a concentration `[S]` apart
            "selection": self.selection,
            "unit": self.unit,
            "task": self.task_id,
            "dataset": self.dset_id,
            "function": self.function,
            "variables": self.variables if self.variables else None,
            "parameters": dict(self.parameters),
            "sel": self.sel or None,
        }

    def get_data(
        self,
        experiment: SimulationExperiment,
        to_units: str | None = None,
        *,
        arrays: MutableMapping[Hashable, tuple[xr.DataArray, str | None]] | None = None,
    ) -> xr.DataArray:
        """Get the values of the data from an experiment which ran.

        The values are a labelled array named by the sid of the data, with the
        unit in `attrs["units"]` (`None` for labels), see `to_quantity`:

        - a task: the variable or coordinate of its `ScanResult` with its
          coordinates, a timecourse over `(*dims, time)` or `(*dims, _point)`
          for a ragged result padded with `NaN`, a value per simulation over
          `(*dims)`; `time` is the time, the plain name of a symbol its
          timecourse, also when the scan changes it, `<dimension>.<target>`
          the values a dimension sets and a coordinate of a dimension are
          over the dimension, and a dimension id gives its labels; every
          array of a task names the values of a dimension
          `<dimension>.<target>` among its coordinates;
        - a dataset: the column over the dimension `row`, whose coordinate is
          the index of the dataset;
        - a function: its formula on its variables and parameters, see
          `evaluate_function`.

        `sel` selects labels of the dimensions of a task or a function (a
        dimension of the scan which the data has not is skipped) and the rows
        of a dataset by the values of its columns. `unit` is set to the unit of
        the values.

        With `arrays` the data of a task is a selection of the whole array
        of its task, which is read, renamed and converted once: a figure over
        the draws of the fitted parameters draws a line per draw of a curve
        (`sbmlsim.experiment.draws`), the data of each a selection of one
        array, which was read and converted for every draw, and a band per
        variable of a task, whose x is the time of the task. The values are
        the ones without `arrays`, a conversion is elementwise; they are
        shared by the data of an array and are not changed.

        Args:
            experiment: the experiment whose datasets and results are read.
            to_units: the unit to convert the values to, their own unit
                without.
            arrays: the whole arrays of the tasks of their data, in the
                unit they are converted to, with the unit of the result, by
                the task, the selection and the unit; filled as the data reads
                them. The caller keeps it for data of the same results, e.g.
                the curves of a figure.

        Returns:
            The values.

        Raises:
            KeyError: if the dataset has no column of the index or no unit of
                it, or the result of the task has no variable or coordinate of
                the selection, e.g. the timecourse of a changed target which
                no data of the experiment read.
            ValueError: if the dataset is no `DataSet`, the result of the task
                is no `ScanResult` or its selection has no unit, a function has
                no formula, or `sel` names a dimension, label or column which
                does not exist.
            DimensionalityError: if the values cannot be converted to
                `to_units`.
        """
        if arrays is not None and self.dtype == Data.Types.TASK:
            return self._selected_task_array(experiment, to_units, arrays)
        if self.dtype == Data.Types.DATASET:
            array = self._dataset_array(experiment)
        elif self.dtype == Data.Types.TASK:
            array = self._task_array(experiment)
        else:
            array = self._function_array(experiment)
        array.name = self.sid
        self.unit = array.attrs.get("units")
        if to_units is not None:
            try:
                quantity = to_quantity(array, experiment.ureg).to(to_units)
            except DimensionalityError:
                logger.error("Could not convert '%s' to units '%s'.", self, to_units)
                raise
            array = array.copy(data=np.asarray(quantity.magnitude, dtype=float))
            array.attrs = {"units": to_units}
        return array

    def _selected_task_array(
        self,
        experiment: SimulationExperiment,
        to_units: str | None,
        arrays: MutableMapping[Hashable, tuple[xr.DataArray, str | None]],
    ) -> xr.DataArray:
        """Get the data of a task from the whole array of the task.

        The selection is a view of the whole array, as the data of a task
        without a unit is a view of its result.
        """
        values, unit = self._whole_task_array(experiment, to_units, arrays)
        source = experiment.results[str(self.task_id)].ds
        array = _select(values, self.sel, self, source)
        if array is values:
            # nothing selected, e.g. a dimension the data has not: the name
            # is set on a copy, not on the whole array of the others
            array = array.copy(deep=False)
        array.name = self.sid
        self.unit = unit
        return array

    def selected_values(
        self,
        experiment: SimulationExperiment,
        to_units: str | None,
        arrays: MutableMapping[Hashable, tuple[xr.DataArray, str | None]],
    ) -> tuple[np.ndarray, tuple[str, ...]] | None:
        """Get the values of a task with `sel` of one point, indexed with numpy.

        The values of `get_data` with `arrays`, without the labelled array
        around them: the line of every draw of a figure over the draws
        (`sbmlsim.experiment.draws`) selects one draw of the whole array of
        its task, and `isel` selects every coordinate of the array with it,
        e.g. the values of the fitted parameters in every draw, which was
        most of the time of these lines (sbmlsim#664). `unit` is set as
        `get_data` sets it.

        Args:
            experiment: the experiment whose results are read.
            to_units: the unit to convert the values to, their own unit
                without.
            arrays: the whole arrays of the tasks, see `get_data`.

        Returns:
            The values, a view of the whole array, and their dimensions;
            `None` for data which is no selection of one position along every
            dimension it selects of a task, e.g. of a list of labels, which
            `get_data` gives.

        Raises:
            ValueError: if `sel` names a dimension or a label which does not
                exist, see `check_sel`.
        """
        if not self.sel or self.dtype != Data.Types.TASK:
            return None
        values, unit = self._whole_task_array(experiment, to_units, arrays)
        source = experiment.results[str(self.task_id)].ds
        by_label, by_position = _indexers(values, self.sel, self, source)
        if by_label or not all(
            isinstance(p, int | np.integer) and not isinstance(p, bool)
            for p in by_position.values()
        ):
            return None
        dims = [str(d) for d in values.dims]
        index = tuple(by_position.get(d, slice(None)) for d in dims)
        self.unit = unit
        return (
            np.asarray(values.values[index]),
            tuple(d for d in dims if d not in by_position),
        )

    def _whole_task_array(
        self,
        experiment: SimulationExperiment,
        to_units: str | None,
        arrays: MutableMapping[Hashable, tuple[xr.DataArray, str | None]],
    ) -> tuple[xr.DataArray, str | None]:
        """Get the whole array of the task of the data and its unit, read once."""
        key = (str(self.task_id), self.selection, to_units)
        cached = arrays.get(key)
        if cached is None:
            whole = Data(self.selection, task=self.task_id)
            cached = (whole.get_data(experiment, to_units), whole.unit)
            arrays[key] = cached
        return cached

    def _dataset_array(self, experiment: SimulationExperiment) -> xr.DataArray:
        """Get the labelled column of a dataset over its rows."""
        rows, unit = self._dataset_rows(experiment)
        return xr.DataArray(
            np.asarray(rows[self.index].values),
            dims=(ROW,),
            coords={ROW: np.asarray(rows.index.values)},
            attrs={"units": unit},
        )

    def dataset_values(
        self, experiment: SimulationExperiment, to_units: str | None
    ) -> np.ndarray:
        """Read a column directly when a curve shares the rows of one dataset."""
        rows, self.unit = self._dataset_rows(experiment)
        values = np.asarray(rows[self.index].values)
        if to_units is None:
            return values
        try:
            quantity = _quantity(values, self.unit, self.sid, experiment.ureg).to(
                to_units
            )
        except DimensionalityError:
            logger.error("Could not convert '%s' to units '%s'.", self, to_units)
            raise
        return np.asarray(quantity.magnitude, dtype=float)

    def _dataset_rows(
        self, experiment: SimulationExperiment
    ) -> tuple[pd.DataFrame, str | None]:
        """Validate a dataset column and select its rows and original unit."""
        if not experiment._datasets:
            experiment._datasets = experiment.datasets()
        dset = experiment._datasets[str(self.dset_id)]
        if not isinstance(dset, DataSet):
            raise ValueError(
                f"DataSet '{self.dset_id}' is not a DataSet, but type '{type(dset)}'"
            )
        if dset.empty:
            logger.error("Adding empty dataset '%s' for '%s'.", dset, self.dset_id)
        uindex = self.index[:-3] if self.index.endswith(("_se", "_sd")) else self.index
        if self.index not in dset.columns:
            error_msg = (
                f"Data column with key '{self.index}' does not exist in dataset: "
                f"'{self.dset_id}'."
            )
            logger.error(error_msg)
            raise KeyError(error_msg)
        try:
            unit = dset.uinfo[uindex]
        except KeyError:
            logger.error(
                "Units missing for key '%s' in dataset: '%s'. Add missing units to "
                "dataset.",
                uindex,
                self.dset_id,
            )
            raise
        return _rows(dset, self.sel, self), unit

    def _task_array(self, experiment: SimulationExperiment) -> xr.DataArray:
        """Get the variable or coordinate of the result of the task, see `get_data`."""
        result = experiment.results[str(self.task_id)]
        if not isinstance(result, ScanResult):
            raise ValueError(
                f"The result of the task '{self.task_id}' is no ScanResult: "
                f"{type(result)}."
            )
        values = _dimension_values(experiment, str(self.task_id), result)
        name = self._qualified_name(result, values)
        if name not in result:
            if self.selection == TIME:
                raise KeyError(
                    f"The task '{self.task_id}' keeps no time: its data read only "
                    f"values per simulation; a timecourse of it read in data(), a "
                    f"figure or a fit mapping keeps the time."
                )
            raise KeyError(
                f"'{self.selection}' is not in the result of the task "
                f"'{self.task_id}', its variables are {result.variables}: the "
                f"data a task keeps is the data read in data(), the figures and "
                f"the fit mappings of the experiment."
            )
        array = result[name]
        numeric = array.dtype.kind in "fiub"
        unit = result.units.get(name) if numeric else None
        if unit == "":
            unit = "dimensionless"
        if unit is None and numeric:
            raise ValueError(
                f"'{self.selection}' of the task '{self.task_id}' has no unit in "
                f"the result."
            )
        array = _select(array, self.sel, self, result.ds)
        out = xr.DataArray(
            array.values, dims=array.dims, coords=array.coords, attrs={"units": unit}
        )
        renamed = {p: q for p, q in values.items() if p in array.coords}
        return out.rename(renamed) if renamed else out

    def _qualified_name(self, result: ScanResult, values: Mapping[str, str]) -> str:
        """Get the name in the result of the data, resolving `<dimension>.<target>`.

        The values a dimension sets to a target are `<dimension>.<target>`,
        which the result stores under that name when the target is also a
        variable, else under the plain `<target>`; `<dimension>.<coordinate>`
        is a coordinate of the dimension.

        Args:
            result: the result of the task.
            values: the plain names of the values of the dimensions in the
                result and their qualified names, see `_dimension_values`.

        Raises:
            KeyError: if the index is the plain name of a target whose values
                the result has but not its timecourse, or names a dimension
                and a target it does not change.
        """
        index = self.selection
        plain = {qualified: name for name, qualified in values.items()}
        if index in plain:
            return plain[index]
        if index in values:
            raise KeyError(
                f"'{index}' is not in the result of the task '{self.task_id}': "
                f"the values its scan sets are Data('{values[index]}'), and the "
                f"timecourse of '{index}' needs the data to be registered in the "
                f"experiment, read in data(), a figure or a fit mapping."
            )
        if index in result:
            return index
        dimension, _, target = index.partition(".")
        if target and dimension in result.ds.dims:
            if target in result.ds.coords and result[target].dims == (dimension,):
                return target
            changed = [
                values.get(str(t), str(t))
                for t in result.ds.coords
                if t != dimension and result.ds[t].dims == (dimension,)
            ]
            raise KeyError(
                f"'{index}' is not in the result of the task '{self.task_id}': "
                f"the dimension '{dimension}' has the values {sorted(changed)}."
            )
        return index

    def _function_array(self, experiment: SimulationExperiment) -> xr.DataArray:
        """Evaluate the function on its variables and parameters, see `get_data`."""
        if self.function is None:
            raise ValueError(f"Data '{self}' has no function.")
        variables: dict[str, xr.DataArray | float] = {}
        for key, variable in self.variables.items():
            d = experiment._data[variable] if isinstance(variable, str) else variable
            variables[key] = d.get_data(experiment=experiment)
        variables.update(self.parameters)
        array = evaluate_function(self.function, variables, experiment.ureg)
        return _select(array, self.sel, self, array)


#: a character which a generated sid encodes
_NOT_IN_SID = re.compile(r"[^a-zA-Z0-9_]")


def _sid_part(index: str) -> str:
    """Encode an index for a sid: a dot as `__`, any other character as `_x<hex>_`.

    Every character which is no letter, digit or underscore is encoded, so a
    selection (`X'`, `eigenReal(X)`, `X[1]`) gives a valid SId.
    """
    return _NOT_IN_SID.sub(
        lambda m: "__" if m.group() == "." else f"_x{ord(m.group()):x}_", index
    )


def _own_units[T: DataSet | DataSeries](result: T) -> T:
    """Give a new DataSet or DataSeries a copy of its units information."""
    uinfo = getattr(result, "uinfo", None)
    if isinstance(uinfo, UnitsInformation):
        result.uinfo = uinfo.copy()
    return result


def _column_units(column: pd.Series) -> tuple[object, ...]:
    """Get the distinct units of a unit column, in the order they appear.

    Args:
        column: the unit column of a data frame.

    Returns:
        The distinct values of the rows which carry a unit, empty if no row
        carries one.
    """
    values = column.to_numpy()
    return tuple(dict.fromkeys(values[~pd.isna(values)].tolist()))


def _unify_units(
    df: pd.DataFrame,
    value_keys: Sequence[str],
    unit_key: str,
    ureg: UnitRegistry,
    error_keys: Sequence[str],
    name: str,
) -> str | None:
    """Convert the rows of a unit column to the unit of its first row with a value.

    The unit column `unit_key` is the unit of the numbers of a row: the values
    `value_keys` and the columns `error_keys` (sd, se, min, max). The rows without
    a value or without a unit are ignored (a column without any value uses the rows
    which have a unit). Rows with another unit are converted in place, all their
    numbers at once and the unit column, and the unit of the first row is returned
    (None if no row has a unit). A numeric factor of a unit (`ml/min/(1.73*m^2)`,
    `micromol/(0.5*hr)`, as PK-DB writes them) is a number of the values: the rows
    of such a unit are multiplied by it, and if the unit of the first row has one,
    the column gets the unit without the factor.

    A column whose rows carry one unit is answered from the unit column alone
    and no row of it is converted, so it needs none of the masks of the values
    and of the errors below: the data of a model is thousands of frames of a
    few rows each, where those masks are most of the cost of reading it (#653).

    :raises ValueError: naming the column `name` and its units, if a unit cannot be
        read (no string, undefined, a factor which is no positive number) or
        converted into the first unit by a factor, or if a column which is
        converted has values which are no numbers
    """
    present = _column_units(df[unit_key])
    if not present:
        # no row carries a unit: the rows below are the rows which do, so they
        # would give no unit of the column whichever of the three masks selects
        # them
        return None
    if len(present) == 1:
        # one unit for every row which carries one, so it is the target unit
        # whichever mask selects the rows and no row is converted into it. The
        # unit is read here as well, so one the registry does not define raises
        # where the data is read and not where it is used, and a unit with a
        # numeric factor, which multiplies the values, takes the full path.
        factor, _ = _parse_unit(name, present[0], present, ureg)
        if factor == 1.0:
            return str(present[0])
    value_keys = [key for key in value_keys if key in df.columns]
    has_unit = df[unit_key].notna()
    values = pd.Series(False, index=df.index)
    for key in value_keys:
        values = values | df[key].notna()
    present = has_unit & values
    # a row which carries a number (a value, an sd, an se, a min or a max) needs its
    # unit, the unit of an empty row is ignored
    numbers = values
    for key in error_keys:
        if key in df.columns:
            numbers = numbers | df[key].notna()
    carries = has_unit & numbers
    rows = present if present.any() else (carries if carries.any() else has_unit)
    units = df.loc[rows, unit_key].unique()
    if len(units) == 0:
        return None
    target = units[0]
    # the units of all rows with a number are converted, also of those without a value
    other = df.loc[carries, unit_key].unique()
    units = np.concatenate([[target], other[other != target]])

    # every unit is read once, so an error names the unit which is wrong; the
    # unit is read also if it is the only one, so a unit the registry does not
    # define raises here and not when the data is used
    parsed = {unit: _parse_unit(name, unit, units, ureg) for unit in units}
    target_factor, target_unit = parsed[target]
    # the unit of the column: the first unit, without its factor if it has one
    column_unit = str(target) if target_factor == 1.0 else _unit_string(target_unit)
    # the number every row of a unit is multiplied by
    scales: dict[str, float] = {}
    if target_factor != 1.0:
        scales[target] = target_factor
    for unit in units[1:]:
        factor, plain = parsed[unit]
        try:
            zero = float(ureg.Quantity(0.0, plain).to(target_unit).magnitude)
            scales[unit] = factor * float(
                ureg.Quantity(1.0, plain).to(target_unit).magnitude
            )
        except pint.errors.PintError as err:
            dimensions = {u: str(parsed[u][1].dimensionality) for u in units}
            raise ValueError(
                f"Column '{name}' has the units {list(units)}, which cannot "
                f"be converted into '{target}' (dimensions {dimensions}): {err}"
            ) from err
        if zero != 0.0:
            raise ValueError(
                f"Column '{name}' has the units {list(units)}, the unit "
                f"'{unit}' has an offset to '{target}' (e.g. degC) and cannot be "
                "converted by a factor, use one unit for the column"
            )
    if not scales:
        return column_unit

    logger.info(
        "Column '%s' has the units %s, the rows are converted to '%s'",
        name,
        list(units),
        column_unit,
    )
    keys = [key for key in [*value_keys, *error_keys] if key in df.columns]
    for key in keys:
        try:
            df[key] = df[key].astype(float)
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"Column '{key}' has the units {list(units)}, which are converted "
                f"to '{column_unit}', but values which are no numbers: {err}"
            ) from err
    # Keep errors with their value, including an sd in a row without a mean.
    # Convert whole rows in one buffer rather than assigning each masked column.
    selected = df[unit_key].where(carries)
    rows = [
        np.flatnonzero((selected == unit).to_numpy(dtype=bool, na_value=False))
        for unit in scales
    ]
    positions = np.concatenate(rows)
    if len(positions) and keys:
        values = np.column_stack(
            [df[key].to_numpy(dtype=float)[positions] for key in keys]
        )
        lengths = [len(indices) for indices in rows]
        converted = _convert_groups(values, lengths, scales, column_unit, ureg)
        df.iloc[positions, df.columns.get_indexer(keys)] = converted
    df.loc[has_unit, unit_key] = column_unit
    return column_unit


def _convert_groups(
    values: np.ndarray,
    lengths: list[int],
    scales: dict[str, float],
    target: str,
    ureg: UnitRegistry,
) -> np.ndarray:
    """Convert consecutive groups of rows, keeping the host's exact scaling rules."""
    if ureg is package_ureg:
        registry = core_units_registry()
        convert = getattr(registry, "convert_groups", None)
        if convert is not None:
            from sbmlsim.engine import core_module

            # Pint may define extra units or parse a numeric prefix differently.
            # Only use the native path when the validated factors agree exactly.
            try:
                if all(
                    registry.factor(unit, target) == scale
                    for unit, scale in scales.items()
                ):
                    offsets = np.cumsum([0, *lengths]) * values.shape[1]
                    pairs = [(unit, target) for unit in scales]
                    return convert(values.ravel(), offsets.tolist(), pairs).reshape(
                        values.shape
                    )
            except core_module("units").UnitError:
                pass
    return values * np.repeat(list(scales.values()), lengths)[:, None]


#: the suffixes of the columns of the uncertainty of a column, e.g. `cp_sd`
UNCERTAINTY_SUFFIXES: tuple[str, ...] = ("sd", "se", "min", "max", "cv")


def ordered_columns(columns: Sequence[str]) -> list[str]:
    """Order the columns of a dataset: every quantity with its uncertainty and unit.

    A quantity is followed by the columns of its uncertainty, in the order of
    `UNCERTAINTY_SUFFIXES`, and then by its unit, e.g. `time`, `time_unit`,
    `cp`, `cp_sd`, `cp_se`, `cp_unit`. The quantities keep their order, and a
    unit column without its quantity comes last.

    Args:
        columns: the columns of the dataset.

    Returns:
        The columns in that order.
    """
    present = set(columns)
    grouped = {
        f"{base}_{suffix}"
        for base in columns
        for suffix in (*UNCERTAINTY_SUFFIXES, "unit")
        if f"{base}_{suffix}" in present and f"{base}_{suffix}" != base
    }
    order: list[str] = []
    for column in columns:
        if column in grouped or column.endswith("_unit"):
            continue
        order.append(column)
        order += [
            f"{column}_{suffix}"
            for suffix in UNCERTAINTY_SUFFIXES
            if f"{column}_{suffix}" in present
        ]
        if f"{column}_unit" in present:
            order.append(f"{column}_unit")
    placed = set(order)
    return order + [column for column in columns if column not in placed]


#: the statistics of a row the column `unit` of a dataset is the unit of, as in
#: the tables of PK-DB; their sd, se, min and max and the columns `sd`, `se`,
#: `min` and `max` have it too, the relative `cv`, `gsd` and `gcv` not
UNIT_STATISTICS: tuple[str, ...] = ("mean", "value", "median", "gmean")

#: the columns of a dataset which are dimensionless without a unit column of
#: their own: the counts and the geometric SD, a factor (#403)
DIMENSIONLESS_COLUMNS: tuple[str, ...] = ("count", "n", "gsd")


#: the metric prefixes a unit of the data can have, the longest first
_PREFIXES: tuple[str, ...] = (
    "da", "Y", "Z", "E", "P", "T", "G", "M", "k", "h", "d", "c", "m",
    "µ", "μ", "u", "n", "p", "f", "a", "z", "y",
)  # fmt: skip


def rename_units(df: pd.DataFrame, names: Mapping[str, str]) -> pd.DataFrame:
    """Rename units in the unit columns of a table of the data.

    A name is replaced where it is a unit of a unit expression, alone or after a
    metric prefix: with `{"IU": "IU_x"}`, `IU/ml` is `IU_x/ml` and `µIU/ml` is
    `µIU_x/ml`; `IU_per_ml` and `2IU` stay. The unit columns are `unit` and
    every column whose name ends with `_unit`; a missing value stays missing.
    With `sbmlsim.units.define_unit` it gives the international unit of the
    data the name of its substance before `DataSet.from_df` reads the table.

    Args:
        df: the table, changed in place.
        names: the name in the data -> the new name.

    Returns:
        The table.
    """
    if not names:
        return df
    prefixes = "|".join(re.escape(prefix) for prefix in _PREFIXES)
    patterns = [
        (
            re.compile(rf"(?<!\w)({prefixes})?{re.escape(old)}(?!\w)"),
            r"\g<1>" + new.replace("\\", "\\\\"),
        )
        for old, new in names.items()
    ]

    def rename(value: object) -> object:
        if not isinstance(value, str):
            return value
        for pattern, replacement in patterns:
            value = pattern.sub(replacement, value)
        return value

    for column in df.columns:
        if column == "unit" or str(column).endswith("_unit"):
            df[column] = df[column].map(rename)
    return df


def _missing_unit(
    df: pd.DataFrame, keys: Sequence[str], message: str, *args: object
) -> None:
    """Report the missing unit of columns, an error only if they have a number.

    A column without any number has nothing a unit would apply to, e.g. the
    time of a table of PK-DB which does not report it, written as an empty
    `time` and an empty `time_unit` in every row (#310): it gets no unit and
    is logged as a debug message.

    Args:
        df: the data.
        keys: the columns the unit applies to, those which are missing are
            ignored.
        message: the message, with lazy `%s` arguments.
        args: the arguments of the message.
    """
    numbers = any(df[key].notna().any() for key in keys if key in df.columns)
    logger.log(logging.ERROR if numbers else logging.DEBUG, message, *args)


def _same_values(first: pd.Series, second: pd.Series) -> bool:
    """Check that two columns have the same values, a missing value in both rows."""
    both_missing = first.isna() & second.isna()
    return bool(((first == second) | both_missing).all())


def _unit_string(unit: PlainUnit) -> str:
    """Get the string of a unit as a dataset keeps it, e.g. `milliliter/hour`."""
    return str(unit).replace("**", "^").replace(" ", "")


def _parse_unit(
    value_key: str, unit: object, units: Iterable[object], ureg: UnitRegistry
) -> tuple[float, PlainUnit]:
    """Read a unit of a column.

    A unit with a numeric factor, which PK-DB writes as the unit of a
    publication (`ml/min/(1.73*m^2)`, `micromol/(0.5*hr)`, `(10*ml)/hr`,
    `10^9/l`), is the factor and the unit without it: pint does not read a unit
    with a factor, the factor is a number of the values.

    Args:
        value_key: the column.
        unit: the unit of some of its rows.
        units: all units of the column, for the message.
        ureg: the unit registry.

    Returns:
        The factor, `1.0` for a unit without one, and the unit without it.

    Raises:
        ValueError: naming the column, its units and the unit, if the unit is
            no string, not a unit of the registry, or has a factor which is no
            positive number or a factor of a unit with an offset (e.g. degC);
            for an international unit the message says how to define one.
    """
    if not isinstance(unit, str):
        raise ValueError(
            f"Column '{value_key}' has the units {list(units)}, the unit "
            f"{unit!r} is no string"
        )
    try:
        return 1.0, ureg.Quantity(1.0, unit).units
    # pint raises errors of many kinds for a unit it cannot read: its own, a
    # ValueError for a factor, a TypeError or the TokenError of its parser
    except Exception as err:
        # only a unit expression with a factor is read below: pint's
        # `parse_units` raises a ValueError on its scaling factor, while other
        # errors stay errors, e.g. the TypeError of `mg + g`, which is no unit
        # expression
        if not (isinstance(err, ValueError) and "scaling factor" in str(err)):
            raise _unit_error(value_key, unit, units, err) from err
    try:
        quantity = ureg.Quantity(ureg.parse_expression(unit))
        factor = float(quantity.magnitude)
        plain: PlainUnit = quantity.units
    # pint refuses a factor of a unit with an offset, e.g. `10*degC`
    except Exception as err:
        raise _unit_error(value_key, unit, units, err) from err
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(
            f"Column '{value_key}' has the units {list(units)}, the unit '{unit}' "
            f"has the factor {factor:g}, which is no positive number"
        )
    return factor, plain


def _unit_error(
    value_key: str, unit: str, units: Iterable[object], err: Exception
) -> ValueError:
    """Get the error of a unit of a column which cannot be read, see `_parse_unit`."""
    note = international_unit_note(err)
    return ValueError(
        f"Column '{value_key}' has the units {list(units)}, the unit '{unit}' "
        f"cannot be read: {err}" + (f". {note}" if note else "")
    )


class DataSeries(pd.Series):
    """DataSet - a pd.Series with additional unit information."""

    # additional properties
    _metadata = ["uinfo"]  # noqa: RUF012 -- pandas declares it as an instance variable

    @property
    def _constructor(self):
        return DataSeries

    @property
    def _constructor_expanddim(self):
        return DataSet

    def __finalize__(  # ty: ignore[override-of-final-method]
        self, other: object, method: str | None = None, **kwargs: Any
    ) -> Self:
        """Finalize and give the new object its own unit information."""
        # pandas hands the metadata on by reference and only __finalize__ (final in
        # the typing of pandas, not enforced) sees the new object with its metadata;
        # the results of concat and merge have no uinfo at all
        return _own_units(super().__finalize__(other, method=method, **kwargs))


class DataSet(pd.DataFrame):
    """DataSet, a pd.DataFrame with additional unit information."""

    # additional properties
    _metadata = ["uinfo", "Q_"]  # noqa: RUF012 -- pandas declares it as an instance variable

    # a column of a DataSet is a DataSeries; pandas declares the constructor of
    # the columns as an attribute, a property would be read-only
    _constructor_sliced = DataSeries

    @property
    def _constructor(self):
        return DataSet

    def __finalize__(  # ty: ignore[override-of-final-method]
        self, other: object, method: str | None = None, **kwargs: Any
    ) -> Self:
        """Finalize and give the new object its own unit information."""
        # pandas hands the metadata on by reference and only __finalize__ (final in
        # the typing of pandas, not enforced) sees the new object with its metadata;
        # the results of concat and merge have no uinfo at all
        return _own_units(super().__finalize__(other, method=method, **kwargs))

    def get_quantity(self, key: str):
        """Return quantity for given key.

        Requires using the numpy data instead of the series.
        """
        return self.uinfo.ureg.Quantity(
            self[key].values,
            self.uinfo[key],
        )

    def __repr__(self) -> str:
        """Return DataFrame with all columns."""
        pd.set_option("display.max_columns", None)
        s = super().__repr__()
        pd.reset_option("display.max_columns")
        return str(s)

    @classmethod
    def from_df(
        cls,
        df: pd.DataFrame,
        ureg: UnitRegistry | None = None,
        udict: dict[str, str] | None = None,
    ) -> DataSet:
        """Create DataSet from given pandas.DataFrame.

        The DataFrame can have various formats which should be handled.
        Standard formats are
        1. units annotations based on '*_unit' columns, which apply to the
           column and its '*_sd', '*_se', '*_min' and '*_max' columns
        2. units annotations based on 'unit' column which is applied on
           'mean', 'value', 'median' and 'gmean' (the geometric mean), their
           '*_sd', '*_se', '*_min' and '*_max' columns, and 'sd', 'se', 'min'
           and 'max' ('cv', the geometric SD 'gsd' and 'gcv' are relative); a
           column of these with a '*_unit' column of its own keeps it
        3. 'count', 'n' and 'gsd' without a '*_unit' column or a unit in
           `udict` are dimensionless

        The unit of a column is the unit of its first row with a value; the unit
        of a row without a number (no value, sd, se, min or max) is ignored, and a
        column without any unit has no unit, which is logged as an error if the
        column or its sd, se, min or max has a number and as a debug message
        otherwise, e.g. for the empty time of a table which does not report it
        (#310). Rows with another unit of the same
        dimension are converted to it, all their numbers, and their unit column is
        rewritten; the rows of a 'unit' column are converted in one pass, so mean,
        value, median and gmean get one unit and the numbers they share are
        converted once. A unit with a numeric factor, as PK-DB writes it
        (`ml/min/(1.73*m^2)`, `micromol/(0.5*hr)`), is read as a number of the
        values: the numbers of its rows are multiplied by the factor, and a column
        whose first unit has a factor gets the unit without it. The data frame of
        the caller is not changed. Every quantity is followed by the columns of
        its uncertainty and then by its unit, see `ordered_columns`.

        :param df: pandas.DataFrame
        :param ureg: the unit registry, the one of the package by default,
            `sbmlsim.units.ureg`; only a registry of your own is passed
        :param udict: optional units of columns

        :return: dataset

        :raises ValueError: naming the column and its units, if a unit cannot be
            read (no string, undefined, a factor which is no positive number or a
            factor of a unit with an offset), cannot be converted by a factor
            (another dimension or an offset such as degC), or if a column which is
            converted has values which are no numbers
        """
        if ureg is None:
            ureg = package_ureg
        if not isinstance(ureg, UnitRegistry):
            raise ValueError(
                f"ureg must be a UnitRegistry, but '{ureg}' is '{type(ureg)}'"
            )
        if df.empty:
            raise ValueError(f"DataFrame cannot be empty, check DataFrame: {df}")

        # the caller's data frame is not changed
        df = df.copy()

        # the caller's units are not changed
        udict = dict(udict) if udict else {}

        # all units from udict and DataFrame
        all_udict: dict[str, str] = {}

        for key in df.columns:
            # handle '*_unit columns'
            if key.endswith("_unit"):
                # parse the item and unit in dict; a row without a value has no
                # unit, which is not a unit of the column
                item_key = key[0:-5]
                if item_key not in df.columns:
                    logger.error(
                        "Missing * column '%s' for unit column: '%s'", item_key, key
                    )
                    continue
                error_keys = [f"{item_key}_{e}" for e in ("sd", "se", "min", "max")]
                unit = _unify_units(
                    df, [item_key], key, ureg, error_keys, name=item_key
                )
                if unit is None:
                    _missing_unit(
                        df,
                        [item_key, *error_keys],
                        "Column '%s' units are missing",
                        key,
                    )
                else:
                    all_udict[item_key] = unit

            elif key == "unit":
                # the unit of a row is the unit of all of its numbers: the mean,
                # the value, the median and the geometric mean, their sd and se,
                # and the range min and max of the row (cv, gsd and gcv are
                # relative). The rows are converted in one pass, so a number the
                # statistics of a row share is converted once, and the
                # statistics get one unit.
                stats = [
                    k
                    for k in UNIT_STATISTICS
                    if k in df.columns and f"{k}_unit" not in df.columns
                ]
                unit = None
                if stats:
                    unit = _unify_units(
                        df,
                        stats,
                        "unit",
                        ureg,
                        [
                            *(f"{k}_{e}" for k in stats for e in ("sd", "se")),
                            *(f"{k}_{e}" for k in stats for e in ("min", "max")),
                            "sd",
                            "se",
                            "min",
                            "max",
                        ],
                        name="unit",
                    )
                for key in stats:
                    # FIXME: probably not a good idea to add columns while iterating over them
                    df[f"{key}_unit"] = df.unit
                    if unit is None:
                        errors = ("sd", "se", "min", "max")
                        _missing_unit(
                            df,
                            [key, *(f"{key}_{e}" for e in errors), *errors],
                            "Column 'unit' has no unit for '%s'",
                            key,
                        )
                    else:
                        udict[key] = unit

                    # rename the sd and se columns to mean_sd and mean_se
                    if key == "mean":
                        for err_key in ["sd", "se"]:
                            mean_err_key = f"mean_{err_key}"
                            if mean_err_key in df.columns:
                                if err_key not in df.columns:
                                    df[err_key] = df[mean_err_key]
                                elif not _same_values(df[err_key], df[mean_err_key]):
                                    # two errors of the mean, one is dropped
                                    logger.warning(
                                        "The columns '%s' and '%s' are both the %s "
                                        "of 'mean' and differ, '%s' is used.",
                                        err_key,
                                        mean_err_key,
                                        err_key.upper(),
                                        err_key,
                                    )
                                del df[mean_err_key]

                            df = df.rename(columns={err_key: mean_err_key})

                # remove unit column
                del df["unit"]

            # a count and a geometric SD, a factor, are dimensionless unless the
            # table or the caller gives their unit
            elif (
                key in DIMENSIONLESS_COLUMNS
                and f"{key}_unit" not in df.columns
                and key not in udict
            ):
                udict[key] = "dimensionless"

        # add external definitions
        if udict:
            for key, unit in udict.items():
                if key in all_udict:
                    logger.error("Duplicate unit definition for: '%s'", key)
                else:
                    all_udict[key] = unit
                    # add the unit column of a column of the data frame
                    if key in df.columns:
                        df[f"{key}_unit"] = unit

        # every quantity is followed by its uncertainty and its unit
        dset = DataSet(df[ordered_columns(list(df.columns))])
        dset.uinfo = UnitsInformation(all_udict, ureg=ureg)
        dset.Q_ = dset.uinfo.ureg.Quantity
        return dset

    def unit_conversion(self, key, factor: Quantity) -> None:
        """Convert the units of the given key in the dataset via `key * factor`.

        Changes values in place in the DataSet.

        The quantity in the dataset is multiplied with the conversion factor.
        In addition to the key, also the respective error measures are
        converted with the same factor, i.e.
        - {key}
        - {key}_sd
        - {key}_se
        - {key}_min
        - {key}_max

        FIXME: in addition base keys should be updated in the table,
        i.e. if key in [mean, median, min, max, sd, se, cv] then the other
        keys should be updated;
        use default set of keys for automatic conversion

        :param key: column key in dataset (this column is unit converted)
        :param factor: multiplicative Quantity factor for conversion
        :return: None
        """
        if key in self.columns:
            if key not in self.uinfo:
                raise ValueError(
                    f"Unit conversion only possible on keys which have units! "
                    f"No unit defined for key '{key}'"
                )

            # unit conversion and simplification
            new_quantity = self.uinfo.Q_(self[key], self.uinfo[key]) * factor
            new_quantity = new_quantity.to_base_units().to_reduced_units()

            # updated values
            self[key] = new_quantity.magnitude

            # update error measures
            for err_key in [f"{key}_sd", f"{key}_se", f"{key}_min", f"{key}_max"]:
                if err_key in self.columns:
                    # error keys not stored in udict, only the base quantity
                    new_err_quantity = (
                        self.uinfo.Q_(self[err_key], self.uinfo[key]) * factor
                    )
                    new_err_quantity = (
                        new_err_quantity.to_base_units().to_reduced_units()
                    )
                    self[err_key] = new_err_quantity.magnitude

            # updated units
            new_units_str = _unit_string(new_quantity.units)
            self.uinfo[key] = new_units_str

            if f"{key}_unit" in self.columns:
                self[f"{key}_unit"] = new_units_str
        else:
            logger.error(
                "Key '%s' not in DataSet, unit conversion not applied: '%s'",
                key,
                factor,
            )


def load_pkdb_dataframe(
    sid,
    data_path: Path | Sequence[Path] | None,
    sep="\t",
    comment="#",
    **kwargs,
) -> pd.DataFrame:
    """Load TSV data from PKDB figure or table id.

    This is a simple helper functions to directly loading the TSV data.
    It is recommended to use `pkdb_analysis` methods instead.

    This function will be removed.

    E.g. for 'Amchin1999_Tab1' the file
        data_path / 'Amchin1999' / '.Amchin1999.tsv'
    is loaded.

    :param sid: figure or table id
    :param data_path: base path of data or iterable of data_paths
    :param sep: separator
    :param comment: comment characters
    :param kwargs: additional kwargs for csv parsing
    :return: pandas DataFrame
    :raises FileNotFoundError: if the dataset is in none of the data paths
    :raises ValueError: without a data path
    """
    if data_path is None:
        raise ValueError(
            f"Dataset '{sid}' needs a 'data_path' to be read from, e.g. the "
            f"'data_path' of the experiment or of its runner."
        )
    study = sid.split("_")[0]
    if isinstance(data_path, Path):
        data_path = [data_path]

    # use the first path which exists
    paths = [p / study / f".{sid}.tsv" for p in data_path]
    path = next((p for p in paths if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"Dataset '{sid}' not found, none of the files exists: "
            f"{', '.join(str(p) for p in paths)}"
        )

    try:
        df = pd.read_csv(path, sep=sep, comment=comment, **kwargs)
    except pd.errors.ParserError as err:
        logger.error("Could not read DataFrame for '%s' at '%s'.", sid, path)
        raise err

    # FIXME: handle unnecessary UnitStrippedWarning: The unit of the quantity is stripped when downcasting to ndarray.
    # At this point we only work with numpy arrays, units not important here
    return df.dropna(how="all")  # drop all NA rows
