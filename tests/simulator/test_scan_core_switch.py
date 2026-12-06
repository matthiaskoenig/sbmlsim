"""The engine core runs a scan through the planner of sbmlsim-core.

Every oracle fixture of `scripts/scan_fixtures.py` (written by the python path
of the engine core before the planner replaced it) is run again through
`Simulator().run`: the request `scan/1` the package builds is
the request of the fixture, and the result is the `ScanResult` of the fixture
under the rule of the planner's own tests, the native values by their bits,
the values interpolated onto a grid and the observables within 4 units in the
last place, `NaN` equal to `NaN`, with the same names, dimensions,
coordinates, units and attributes. With another C library than glibc a value
of an integration is within a relative tolerance (`tests/native.py`).

The stored native 0.70.0 references cover backend-sensitive numerical outputs.
The original requests, discrete outcomes and comparison rules remain in force.
"""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim.model import AbstractModel
from sbmlsim.simulation import Scan
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.simulator import ScanError
from scripts import native_hctz_controls, native_oracles, scan_fixtures
from tests.native import GLIBC, native_close, native_text, ulps
from tests.simulator import hctz_controls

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
    simulator = Simulator(n_workers=1)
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
    model, _, observables, run = _run(name)
    result = run()
    ds = result.ds
    if not GLIBC and name in native_hctz_controls.CASES:
        hctz_controls.adaptive(scan_fixtures.result_dict(result), expected)
        return
    if not GLIBC and name == "time_unit_hr_quantities":
        hctz_controls.prescribed(scan_fixtures.result_dict(result), expected)
        assert repr(result) == expected["repr"]
        return
    assert [[str(d), int(n)] for d, n in ds.sizes.items()] == want["sizes"]
    assert list(result.dims) == want["dims"]
    assert [str(n) for n in ds.coords] == want["order"]["coords"]
    assert [str(n) for n in ds.data_vars] == want["order"]["variables"]
    attrs = scan_fixtures.jsonable(dict(ds.attrs))
    if name == "failing_point":
        assert model.loaded.backend == "native-c"
        [expected_error] = native_oracles.read(name)
        [legacy_error] = want["attrs"]["errors"]
        # The singularity occurs at t=1/kb. Only the two CVODE time renderings
        # can move. The point, error type, status flag and cause stay exact.
        pattern = r"(?<=t = )[-+.0-9eE]+"
        assert re.sub(pattern, "TIME", expected_error) == re.sub(
            pattern, "TIME", legacy_error
        )
        times = re.findall(pattern, expected_error)
        assert len(times) == 2
        np.testing.assert_allclose(
            [float(t) for t in times], [0.5, 0.5], atol=2e-8, rtol=0
        )
        [observed_error] = attrs["errors"]
        assert native_text(observed_error, expected_error)
        attrs["errors"] = [legacy_error]
    assert attrs == want["attrs"]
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
            assert ulps(values, _numbers(spec["values"])) == 0.0, cname
            integers = all(type(v) is int for v in spec["values"])
            assert (values.dtype.kind in "iu") == integers, cname
        else:
            assert values.tolist() == spec["values"], cname
    if name in {"pk_oral", "multiple_dosing", "tutorial_scan"}:
        assert model.loaded.backend == "native-c"
        values = native_oracles.read(name)
        assert list(values) == list(want["variables"])
        for variable, reference in values.items():
            want["variables"][variable]["values"] = reference
    for vname, variable in ds.data_vars.items():
        spec = want["variables"][str(vname)]
        assert [str(d) for d in variable.dims] == spec["dims"], vname
        assert list(variable.shape) == spec["shape"], vname
        got = np.asarray(variable.values, dtype=float)
        limit = ULPS if derived(str(vname)) else 0.0
        assert native_close(got, _numbers(spec["values"]), limit), vname
    assert native_text(repr(result), expected["repr"])
    if name == "tutorial_scan":
        assert native_text(
            str(result["pk.cmax"].round(1).to_pandas()), expected["pandas"]["pk.cmax"]
        )


@pytest.mark.parametrize(
    ("name", "observable"),
    [
        ("multiple_dosing", "[Cve_hctz]"),
        ("multiple_dosing", "Aurine_hctz"),
        ("pk_oral", "cp"),
        ("tutorial_scan", "cp"),
    ],
)
def test_native_and_historical_trajectories_agree_at_shared_times(
    name: str, observable: str
) -> None:
    """Different adaptive steps must still describe the same physical time course."""
    legacy = fixture(name)["result"]["variables"]
    native = native_oracles.read(name)
    width = legacy["time"]["shape"][-1]
    series = [
        _numbers(values).reshape(-1, width)
        for values in (
            legacy["time"]["values"],
            native["time"],
            legacy[observable]["values"],
            native[observable],
        )
    ]
    for old_t, new_t, old_y, new_y in zip(*series, strict=True):
        old = np.isfinite(old_t)
        new = np.isfinite(new_t)
        assert np.array_equal(old, new)
        assert np.array_equal(old_t[old][[0, -1]], new_t[new][[0, -1]])
        grid = np.linspace(old_t[old][0], old_t[old][-1], 129)
        reference = np.interp(grid, old_t[old], old_y[old])
        observed = np.interp(grid, new_t[new], new_y[new])
        np.testing.assert_allclose(
            observed, reference, rtol=0, atol=1e-8 * np.max(np.abs(reference))
        )


def test_all_hctz_fixtures_have_physical_grid_controls() -> None:
    from sbmlsim.resources import HCTZ_SBML

    names = {case.name for case in CASES.values() if case.model == HCTZ_SBML}
    assert names == {*native_hctz_controls.CASES, "time_unit_hr_quantities"}
    _, _, _, run = _run("time_unit_hr_quantities")
    hctz_controls.prescribed(
        scan_fixtures.result_dict(run()), fixture("time_unit_hr_quantities")
    )


@pytest.mark.parametrize("name", native_hctz_controls.CASES)
def test_hctz_scans_at_shared_physical_times(name: str) -> None:
    expected = fixture(name)
    fixed, _ = scan_fixtures.run_case(native_hctz_controls.fixed(CASES[name]))
    simulation = fixed["request"]["scan"]["simulation"]
    assert simulation["steps"] == 288
    simulation["steps"] = None
    assert fixed["request"] == expected["request"]
    hctz_controls.fixed(fixed["result"], expected)
    _, _, _, run = _run(name)
    adaptive = scan_fixtures.result_dict(run())
    hctz_controls.adaptive(adaptive, expected)
    hctz_controls.interior(CASES[name], adaptive, expected)


def test_a_failing_point_raises_the_error_of_the_fixture() -> None:
    error = fixture("failing_point_raise")["error"]
    _, _, _, run = _run("failing_point_raise")
    with pytest.raises(ScanError) as info:
        run()
    assert type(info.value).__name__ == error["type"]
    [reference] = native_oracles.read("failing_point_raise")
    pattern = r"(?<=t = )[-+.0-9eE]+"
    assert re.sub(pattern, "TIME", reference) == re.sub(
        pattern, "TIME", error["message"]
    )
    assert native_text(str(info.value), reference)
    assert info.value.__class__ is ScanError


def _as_mapping(request: Any) -> dict[str, Any]:
    """The request a run handed the planner; a run hands it the text it keeps."""
    return json.loads(request) if isinstance(request, str) else request


def test_the_run_goes_through_the_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    from sbmlsim.simulator import plans

    planner = plans.planner()
    run = planner.run
    calls: list[dict[str, Any]] = []

    def recorded(request: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        calls.append(_as_mapping(request))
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
    simulator = Simulator(n_workers=1)
    changed = simulator.load(
        AbstractModel(case.model, selections=case.selections, changes=changes)
    )
    planner = plans.planner()
    run = planner.run
    requests: list[dict[str, Any]] = []

    def recorded(request: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        requests.append(_as_mapping(request))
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
        assert ulps(result.ds[name].values, reference.ds[name].values) == 0.0, name
    # the dimension sets Vmax_bA, which wins over the change of the model
    assert result.ds["Vmax_bA"].isel(time=0).values[:, 0].tolist() == [1.0, 2.0, 5.0]
