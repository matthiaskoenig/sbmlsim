"""The engine core runs a scan through the planner of sbmlsim-core.

Every oracle fixture of `scripts/scan_fixtures.py` (written by the python path
of the engine core before the planner replaced it) is run again through
`Simulator(engine="core").run`: the request `scan/1` the package builds is
the request of the fixture, and the result is the `ScanResult` of the fixture
under the rule of the planner's own tests, the native values by their bits,
the values interpolated onto a grid and the observables within 4 units in the
last place, `NaN` equal to `NaN`, with the same names, dimensions,
coordinates, units and attributes.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Scan
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.simulator import ScanError
from scripts import scan_fixtures

pytest.importorskip("sbmlsim_core")

FIXTURES = Path(__file__).parents[1] / "data" / "scan_fixtures"
CASES = {case.name: case for case in scan_fixtures.cases()}
#: the units in the last place a derived value (a grid, an observable) may differ by
ULPS = 4.0


def fixture(name: str) -> dict[str, Any]:
    """Get the fixture of a case, its mappings in the order of their text."""
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _run(name: str) -> tuple[Any, Any, list[Any], Any]:
    """Get the loaded model, the scan, the observables and the run of a case."""
    case = CASES[name]
    simulator = Simulator(engine="core", n_workers=1)
    model = simulator.load(AbstractModel(case.model, selections=case.selections))
    scan, observables = case.build()

    def run() -> Any:
        return simulator.run(
            model,
            scan,
            observables,
            time=case.time,
            keep=case.keep,
            on_error=case.on_error,
            progress=False,
            points=case.points,
        )

    return model, Scan.of(scan), observables, run


def _numbers(values: list[Any]) -> np.ndarray:
    """Get the numbers of a fixture: `null` is NaN, `"inf"` an infinity."""
    return np.array(
        [float("nan") if v is None else float(v) for v in values], dtype=np.float64
    )


def _ulps(a: Any, b: Any) -> float:
    """Get the largest distance of two arrays in units in the last place."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    assert a.shape == b.shape
    same = (a.view(np.uint64) == b.view(np.uint64)) | (np.isnan(a) & np.isnan(b))
    with np.errstate(invalid="ignore", over="ignore"):
        larger = np.maximum(np.abs(a), np.abs(b))
        d = np.abs(a - b) / np.spacing(larger)
    d[~(np.isfinite(a) & np.isfinite(b))] = np.inf
    d[same] = 0.0
    return float(d.max(initial=0.0))


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_request_is_the_one_of_the_fixture(name: str) -> None:
    from sbmlsim.simulator.scan_core import scan_request

    case = CASES[name]
    model, scan, observables, _ = _run(name)
    request = scan_request(
        model,
        scan,
        observables,
        time=case.time,
        keep=case.keep,
        on_error=case.on_error,
        points=case.points,
    )
    assert request == fixture(name)["request"]
    assert list(request) == list(fixture(name)["request"])


@pytest.mark.parametrize(
    "name", sorted(n for n, case in CASES.items() if not case.fails)
)
def test_the_result_is_the_one_of_the_fixture(name: str) -> None:
    expected = fixture(name)
    want = expected["result"]
    _, _, observables, run = _run(name)
    result = run()
    ds = result.ds
    assert [[str(d), int(n)] for d, n in ds.sizes.items()] == want["sizes"]
    assert list(result.dims) == want["dims"]
    assert [str(n) for n in ds.coords] == want["order"]["coords"]
    assert [str(n) for n in ds.data_vars] == want["order"]["variables"]
    assert scan_fixtures.jsonable(dict(ds.attrs)) == want["attrs"]
    assert list(ds.attrs["units"]) == list(want["attrs"]["units"])
    gridded = expected["request"]["time"] is not None
    ids = [o.id for o in observables]

    def derived(output: str) -> bool:
        return gridded or any(output == i or output.startswith(f"{i}.") for i in ids)

    for cname, coord in ds.coords.items():
        spec = want["coords"][str(cname)]
        assert [str(d) for d in coord.dims] == spec["dims"], cname
        values = coord.values.ravel()
        if values.dtype.kind in "fiu":
            assert _ulps(values, _numbers(spec["values"])) == 0.0, cname
            integers = all(type(v) is int for v in spec["values"])
            assert (values.dtype.kind in "iu") == integers, cname
        else:
            assert values.tolist() == spec["values"], cname
    for vname, variable in ds.data_vars.items():
        spec = want["variables"][str(vname)]
        assert [str(d) for d in variable.dims] == spec["dims"], vname
        assert list(variable.shape) == spec["shape"], vname
        got = np.asarray(variable.values, dtype=float)
        limit = ULPS if derived(str(vname)) else 0.0
        assert _ulps(got, _numbers(spec["values"])) <= limit, vname
    assert repr(result) == expected["repr"]
    if name == "tutorial_scan":
        assert (
            str(result["pk.cmax"].round(1).to_pandas())
            == (expected["pandas"]["pk.cmax"])
        )


def test_a_failing_point_raises_the_error_of_the_fixture() -> None:
    error = fixture("failing_point_raise")["error"]
    _, _, _, run = _run("failing_point_raise")
    with pytest.raises(ScanError) as info:
        run()
    assert type(info.value).__name__ == error["type"]
    assert str(info.value) == error["message"]
    assert info.value.__class__ is ScanError


def test_the_run_goes_through_the_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    from sbmlsim.simulator import plans

    planner = plans.planner()
    run = planner.run
    calls: list[dict[str, Any]] = []

    def recorded(request: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        calls.append(request)
        return run(request, *args, **kwargs)

    monkeypatch.setattr(planner, "run", recorded)
    _, _, _, case_run = _run("scan_2d_values")
    case_run()
    assert [c["contract"] for c in calls] == ["scan/1"]


def test_the_request_carries_the_changes_of_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The changes of the model of the run are the `changes` of the request.

    The planner applies them as the defaults of the pre-initialization of every
    simulation, so the run is the run of the scan whose simulation sets them
    itself, every value by its bits, and a target the scan sets keeps its
    value.
    """
    from sbmlsim.simulator import plans

    case = CASES["scan_2d_values"]
    scan, _ = case.build()
    scan = Scan.of(scan)
    changes = {"Vmax_bB": 2.0, "Vmax_bA": 7.0}
    simulator = Simulator(engine="core", n_workers=1)
    changed = simulator.load(
        AbstractModel(case.model, selections=case.selections, changes=changes)
    )
    planner = plans.planner()
    run = planner.run
    requests: list[dict[str, Any]] = []

    def recorded(request: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        requests.append(request)
        return run(request, *args, **kwargs)

    monkeypatch.setattr(planner, "run", recorded)
    result = simulator.run(changed, scan, progress=False)
    # the changes of a model are normalized to quantities in its units
    assert requests[0]["changes"] == {
        target: {"value": value, "unit": "mole / second"}
        for target, value in changes.items()
    }
    assert requests[0]["scan"] == scan_fixtures.jsonable(scan.to_dict())

    plain = simulator.load(AbstractModel(case.model, selections=case.selections))
    explicit = Scan(
        scan.simulation.with_preinit_defaults(changed.changes), scan.dimensions
    )
    reference = simulator.run(plain, explicit, progress=False)
    assert "changes" not in requests[1]
    assert list(result.ds.data_vars) == list(reference.ds.data_vars)
    for name in result.ds.data_vars:
        assert _ulps(result.ds[name].values, reference.ds[name].values) == 0.0, name
    # the dimension sets Vmax_bA, which wins over the change of the model
    assert result.ds["Vmax_bA"].isel(time=0).values[:, 0].tolist() == [1.0, 2.0, 5.0]
