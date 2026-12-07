"""Portable checks of HCTZ time courses on adaptive and prescribed physical grids."""

import json

import numpy as np
import pkpdutils as pk

from sbmlsim import Q
from scripts import native_hctz_controls
from tests.native import NATIVE_RTOL


def array(variable):
    return np.asarray(variable["values"], dtype=float).reshape(variable["shape"])


def plasma_scale(fixture):
    """Convert the HCTZ model concentration to the declared mass concentration."""
    description = fixture["description"]
    mr = next(p["initial"] for p in description["parameters"] if p["id"] == "Mr_hctz")
    return (
        (
            Q(description["units"]["[Cve_hctz]"])
            * mr
            * Q(description["units"]["Mr_hctz"])
        )
        .to(fixture["result"]["variables"]["cp"]["unit"])
        .magnitude
    )


def state_atol(fixture, name):
    """Translate the configured native state weight to the selected physical coordinate."""
    params = {p["id"]: p for p in fixture["description"]["parameters"]}
    if name == "cp":
        return plasma_scale(fixture) * state_atol(fixture, "[Cve_hctz]")
    identifier = name.strip("[]")
    for idx, state in enumerate(fixture["description"]["states"]):
        if identifier == state["id"]:
            weight = fixture["request"]["settings"]["absolute_tolerance"]["per_state"][
                idx
            ]
            if name.startswith("["):
                species = state["kind"]["species"]
                if not species["stores_concentration"]:
                    volume = params[species["compartment"]]
                    assert not volume["settable"]
                    weight /= volume["initial"]
            return weight
    return 0.0


def adaptive(result, fixture):
    """Check all coordinates, outputs, doses and PK summaries at their observed times."""
    reference = fixture["result"]
    for key in ("dims", "attrs", "coords", "order"):
        assert result[key] == reference[key], key
    assert result["sizes"][:-1] == reference["sizes"][:-1]
    assert result["sizes"][-1][0] == reference["sizes"][-1][0] == "_point"
    actual = result["variables"]
    expected = reference["variables"]
    for name in actual:
        assert actual[name]["dims"] == expected[name]["dims"]
        assert actual[name]["unit"] == expected[name]["unit"]
        if "_point" in actual[name]["dims"]:
            assert actual[name]["shape"] == [
                dict(result["sizes"])[dim] for dim in actual[name]["dims"]
            ]
        else:
            assert actual[name]["shape"] == expected[name]["shape"]
    times, original = array(actual["time"]), array(expected["time"])
    for index in np.ndindex(times.shape[:-1]):
        t, ref = times[index], original[index]
        valid = np.isfinite(t)
        assert np.all(valid[: valid.sum()]) and not np.any(valid[valid.sum() :])
        t, ref = t[valid], ref[np.isfinite(ref)]
        assert np.all(np.diff(t) >= 0)
        np.testing.assert_array_equal(t[[0, -1]], ref[[0, -1]])
        for moment in set(reference["attrs"]["changes"]) | {t[0], t[-1]}:
            a, b = np.flatnonzero(t == moment), np.flatnonzero(ref == moment)
            assert len(a) == len(b) > 0
            for name in actual:
                if "_point" not in actual[name]["dims"] or name == "time":
                    continue
                values = array(actual[name])[index]
                assert np.all(np.isfinite(values[valid])) and np.all(
                    np.isnan(values[~valid])
                )
                np.testing.assert_allclose(
                    values[a],
                    array(expected[name])[index][b],
                    rtol=NATIVE_RTOL,
                    atol=state_atol(fixture, name),
                )
        if "cp" in actual:
            concentration = array(actual["cp"])[index][valid]
            for observable in fixture["request"]["observables"]:
                if observable["type"] != "PK":
                    continue
                identifier = observable["id"]
                if observable["selection"] == "cp":
                    values = concentration
                    unit = actual["cp"]["unit"]
                else:
                    assert observable["selection"] == "[Cve_hctz]"
                    values = concentration / plasma_scale(fixture)
                    unit = actual[f"{identifier}.cmax"]["unit"]
                dose = observable["dose"]
                if isinstance(dose, str):
                    coord = result["coords"][dose]
                    dose = {"value": coord["values"][index[0]], "unit": coord["unit"]}
                curve = pk.Timecourses.from_arrays(
                    t[None, :],
                    values[None, :],
                    dims=("_sim",),
                    time_unit=actual["time"]["unit"],
                    unit=unit,
                    route=observable["route"],
                    dose={
                        "time": np.array([[t[0]]]),
                        "amount": np.array([[dose["value"]]]),
                        "unit": dose["unit"],
                    },
                )
                nca = pk.nca(curve)
                for parameter in (
                    *(observable["parameters"] or nca.parameters),
                    "flags",
                ):
                    observed = array(actual[f"{identifier}.{parameter}"])[index]
                    independent = float(nca[parameter].values.item())
                    if parameter in ("flags", "lambda_z_n_points"):
                        assert observed == independent
                    else:
                        # The uncertainty is an absolute error in terminal slope.
                        atol = (
                            NATIVE_RTOL * abs(float(nca["lambda_z"].values.item()))
                            if parameter == "lambda_z_stderr"
                            else 0
                        )
                        np.testing.assert_allclose(
                            observed,
                            independent,
                            rtol=NATIVE_RTOL,
                            atol=atol,
                            equal_nan=True,
                        )


def interior(case, result, fixture):
    """Replay interior samples from each adaptive curve at exactly the same physical times."""
    from scripts import scan_fixtures

    variables = result["variables"]
    times = array(variables["time"])
    changes = result["attrs"]["changes"]
    samples = {}
    grid = set(changes)
    for index in np.ndindex(times.shape[:-1]):
        t = times[index]
        finite = t[np.isfinite(t)]
        grid.update([finite[0], finite[-1]])
        unique = np.setdiff1d(finite[1:-1], [finite[0], finite[-1], *changes])
        assert len(unique) >= 16
        # Conditions can share nearly identical accepted steps. Keep the
        # requested union well separated so the scan does not coalesce two
        # physical times into one coordinate. Every chosen time is an actual
        # adaptive sample and must be present bit-for-bit in the new output.
        selected = []
        targets = np.linspace(finite[0], finite[-1], 18)[1:-1]
        for target in targets:
            for point in unique[np.argsort(np.abs(unique - target), kind="stable")]:
                if point in selected:
                    continue
                if (
                    point in grid
                    or not np.isclose(point, list(grid), rtol=1e-5, atol=1e-8).any()
                ):
                    selected.append(point)
                    grid.add(point)
                    break
        assert len(selected) == 16
        samples[index] = selected

    wanted = np.array(sorted(grid))
    quantities = Q(wanted, variables["time"]["unit"])
    control, _ = scan_fixtures.run_case(
        native_hctz_controls.fixed(case, times=quantities)
    )
    simulation = control["request"]["scan"]["simulation"]
    requested = simulation.pop("times")
    assert len(requested) == len(wanted)
    simulation["times"] = None
    assert control["request"] == fixture["request"]
    replay = control["result"]["variables"]
    fixed_t = np.asarray(control["result"]["coords"]["time"]["values"])
    np.testing.assert_array_equal(np.unique(fixed_t), wanted)
    for index, selected in samples.items():
        adaptive_indices = np.array(
            [np.flatnonzero(times[index] == t).item() for t in selected]
        )
        fixed_indices = np.array(
            [np.flatnonzero(fixed_t == t).item() for t in selected]
        )
        for name, spec in variables.items():
            if name == "time" or "_point" not in spec["dims"]:
                continue
            np.testing.assert_allclose(
                array(spec)[index][adaptive_indices],
                array(replay[name])[index][fixed_indices],
                rtol=NATIVE_RTOL,
                atol=state_atol(fixture, name),
                err_msg=f"{case.name} {index} {name} interior samples",
            )


def fixed(result, fixture):
    record = json.loads(
        (native_hctz_controls.DIRECTORY / f"{fixture['case']}_fixed.json").read_text(
            encoding="utf-8"
        )
    )
    assert record["backend"] == "native-c" and record["core"] == "0.70.1"
    fixed_variables(result, fixture, record["variables"])


def fixed_variables(result, fixture, expected):
    """Check all variables at prescribed times under their actual state weights."""
    assert list(result["variables"]) == list(expected)
    for name, spec in result["variables"].items():
        other = expected[name]
        assert {k: v for k, v in spec.items() if k != "values"} == {
            k: v for k, v in other.items() if k != "values"
        }
        values, reference = array(spec), array(other)
        if name == "time" or name.endswith((".flags", ".lambda_z_n_points")):
            np.testing.assert_array_equal(values, reference)
        else:
            atol = state_atol(fixture, name)
            if name == "pk.lambda_z_stderr":
                atol = NATIVE_RTOL * np.abs(array(expected["pk.lambda_z"]))
            assert np.allclose(
                values, reference, rtol=NATIVE_RTOL, atol=atol, equal_nan=True
            ), name


def prescribed(result, fixture):
    """The time-unit case has prescribed times, including both sides of its change."""
    expected = fixture["result"]
    for key in ("dims", "sizes", "coords", "order", "attrs"):
        assert result[key] == expected[key], key
    fixed_variables(result, fixture, expected["variables"])
