"""The result of a scan builds its dataset on the first access, see `ScanResult.of_parts`."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from sbmlsim.result.scan import STATUS, TIME, ScanResult


def _parts() -> tuple[dict, dict, dict]:
    """The parts of a grid result of two points of three time points."""
    time = np.linspace(0.0, 2.0, 3)
    data_vars = {
        "y": (("d", "time"), np.array([[0.0, 1.0, 2.0], [0.0, 2.0, 4.0]])),
        "cmax": (("d",), np.array([2.0, 4.0])),
    }
    coords = {
        "time": (("time",), time),
        "d": (("d",), np.array([0, 1])),
        "d.k": (("d",), np.array([1.0, 2.0])),
    }
    attrs = {
        "dims": ["d"],
        "units": {TIME: "min", "y": "mmole", "cmax": "mmole", "d.k": "l"},
        "engine": "core",
    }
    return data_vars, coords, attrs


def _lazy() -> ScanResult:
    """A result which has not built its dataset."""
    return ScanResult.of_parts(*_parts())


def _eager() -> ScanResult:
    """The same result, built from its dataset."""
    data_vars, coords, attrs = _parts()
    return ScanResult(xr.Dataset(data_vars, coords=coords, attrs=attrs))


def test_the_dataset_is_built_on_the_first_access() -> None:
    """A result of parts holds no dataset until one is asked for."""
    result = _lazy()
    assert result.materialized is False
    assert isinstance(result.ds, xr.Dataset)
    assert result.materialized is True


def test_a_result_of_a_dataset_is_materialized() -> None:
    """A result wrapped around a dataset has it."""
    assert _eager().materialized is True


@pytest.mark.parametrize(
    "read",
    [
        lambda r: r.variables,
        lambda r: r.units,
        lambda r: r.dims,
        lambda r: r.ragged,
        lambda r: r.is_block,
        lambda r: "y" in r,
        lambda r: r.array("y"),
        lambda r: r.q["y"],
        lambda r: r.quantity("cmax"),
        lambda r: repr(r),
    ],
)
def test_the_readers_need_no_dataset(read) -> None:
    """The readers of the fast path leave the dataset unbuilt."""
    result = _lazy()
    read(result)
    assert result.materialized is False


def test_the_readers_give_what_the_dataset_gives() -> None:
    """Every reader of the fast path answers as the one of a dataset does."""
    lazy, eager = _lazy(), _eager()
    assert lazy.variables == eager.variables
    assert lazy.units == eager.units
    assert lazy.dims == eager.dims
    assert lazy.ragged == eager.ragged
    assert lazy.is_block == eager.is_block
    assert ("y" in lazy) == ("y" in eager)
    assert ("nope" in lazy) == ("nope" in eager)
    assert repr(lazy) == repr(eager)
    for key in (TIME, "y", "cmax", "d.k"):
        got, want = lazy.q[key], eager.q[key]
        assert got.units == want.units
        assert got.magnitude.tobytes() == want.magnitude.tobytes()


def test_the_dataset_is_the_eager_one() -> None:
    """The dataset built on access is the one built at construction."""
    lazy, eager = _lazy(), _eager()
    assert lazy.ds.attrs == eager.ds.attrs
    assert list(lazy.ds.data_vars) == list(eager.ds.data_vars)
    assert list(lazy.ds.coords) == list(eager.ds.coords)
    for name in lazy.ds.variables:
        assert lazy.ds[name].dims == eager.ds[name].dims
        assert lazy.ds[name].values.tobytes() == eager.ds[name].values.tobytes()


def test_the_dataset_is_built_once() -> None:
    """Two accesses give the same dataset object."""
    result = _lazy()
    assert result.ds is result.ds


def test_the_array_of_a_variable_is_the_array_of_the_engine() -> None:
    """`array` hands out the array of the parts, without a copy."""
    data_vars, coords, attrs = _parts()
    result = ScanResult.of_parts(data_vars, coords, attrs)
    assert result.array("y") is data_vars["y"][1]
    assert result.array("d.k") is coords["d.k"][1]
    with pytest.raises(KeyError):
        result.array("nope")


def test_a_missing_key_raises_the_same_error() -> None:
    """A key the result has not names the variables, built or not."""
    for result in (_lazy(), _eager()):
        with pytest.raises(KeyError, match="no variable or coordinate"):
            result["nope"]


def test_the_methods_of_a_dataset_still_work() -> None:
    """A method which needs the dataset builds it and answers as before."""
    lazy, eager = _lazy(), _eager()
    assert lazy.sel(d=1).q["y"].magnitude.tobytes() == (
        eager.sel(d=1).q["y"].magnitude.tobytes()
    )
    assert lazy.interpolate([0.0, 1.0]).q["y"].magnitude.tobytes() == (
        eager.interpolate([0.0, 1.0]).q["y"].magnitude.tobytes()
    )


def test_a_status_of_the_parts_is_read_without_the_dataset() -> None:
    """The status of the points is a variable of the parts like any other."""
    data_vars, coords, attrs = _parts()
    data_vars[STATUS] = (("d",), np.array([0, 1], dtype=np.int8))
    result = ScanResult.of_parts(data_vars, coords, attrs)
    assert result.array(STATUS).tolist() == [0, 1]
    assert result.materialized is False
    assert result.variables == ["y", "cmax"]


def _ragged_parts() -> tuple[dict, dict, dict]:
    """The parts of a ragged result of one point of two time points, padded to three."""
    data_vars = {
        TIME: (("_point",), np.array([0.0, 1.0, np.nan])),
        "y": (("_point",), np.array([0.0, 2.0, np.nan])),
    }
    coords: dict = {}
    attrs = {"dims": [], "units": {TIME: "min", "y": "mmole"}, "engine": "core"}
    return data_vars, coords, attrs


def test_a_point_of_a_ragged_result_drops_its_padding() -> None:
    """A quantity of a ragged point is its time points, built or not."""
    lazy = ScanResult.of_parts(*_ragged_parts())
    data_vars, coords, attrs = _ragged_parts()
    eager = ScanResult(xr.Dataset(data_vars, coords=coords, attrs=attrs))
    assert lazy.ragged is True
    for key in (TIME, "y"):
        got, want = lazy.q[key], eager.q[key]
        assert got.magnitude.tobytes() == want.magnitude.tobytes()
        assert len(got.magnitude) == 2
    assert lazy.materialized is False


def test_the_dataset_of_a_result_is_set_by_a_caller() -> None:
    """A caller replaces the dataset and every reader reads it (pkpdsim)."""
    result = _lazy()
    assert result.materialized is False
    labelled = result.ds.assign_coords(d=["slow", "fast"])
    result.ds = labelled
    assert result.materialized is True
    assert result.ds is labelled
    assert list(result.ds.coords["d"].values) == ["slow", "fast"]
    # the readers of the result read the dataset which was set
    assert result.dims == ("d",)
    assert "y" in result.variables
    np.testing.assert_array_equal(result.array("y"), labelled["y"].values)
