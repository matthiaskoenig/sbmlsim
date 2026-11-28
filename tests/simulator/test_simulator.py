"""The simulator runs a scan and answers with a ScanResult, here serially."""

import contextlib
import ctypes
import gc
import sys
import weakref
from pathlib import Path
from typing import Any

import libsbml
import numpy as np
import pandas as pd
import pytest
import roadrunner

import sbmlsim.simulator.simulator as simulator_module
from sbmlsim import Q
from sbmlsim.model import AbstractModel, RoadrunnerSBMLModel
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.result import ScanResult, TimecourseResult
from sbmlsim.simulation import Change, Dimension, Scan, Simulation, SteadyState
from sbmlsim.simulator import ScanError, Simulator
from sbmlsim.simulator.plans import simulation_plan
from sbmlsim.simulator.simulator import _at
from sbmlsim.simulator.worker import MAX_ERRORS
from tests.simulator.models import (
    BLOWUP,
    DELAYED_EVENT_RULE,
    EVENTS_AT_T0,
    FRACTIONS_BEFORE,
    OTHER_BODY_WEIGHT,
    PIECEWISE_SWITCH,
    PROBE,
    SPECIES_KINDS,
    TOLERANCE_PROBE,
    VOLUME,
    VOLUME_OF_A_RULE,
    VOLUME_OF_THE_REST,
    roadrunner_model,
    roadrunner_simulator,
    sbml,
    sbml_minutes,
)

SEL = ["time", "[A]", "[B]", "X", "k1"]


@pytest.fixture
def model() -> RoadrunnerSBMLModel:
    model = RoadrunnerSBMLModel(source=sbml())
    model.set_selections(SEL)
    return model


@pytest.fixture
def simulator() -> Simulator:
    return Simulator(n_workers=1)


def _c_output(capfd: pytest.CaptureFixture[str]) -> str:
    """Take the output of C of the points which failed, see test_worker.

    The streams of C are flushed with POSIX ctypes; on Windows the output of
    C which is still buffered is not taken.
    """
    if sys.platform != "win32":
        ctypes.CDLL(None).fflush(None)
    captured = capfd.readouterr()
    return captured.out + captured.err


def _assert_units(res: ScanResult) -> None:
    """Check that every variable and coordinate has a unit."""
    missing = sorted(str(name) for name in res.ds.variables if name not in res.units)
    assert not missing


def test_the_selections_of_a_model() -> None:
    model = RoadrunnerSBMLModel(source=sbml())
    assert model.selections is not None
    every = list(model.selections)
    model.set_selections(["time", "X"])
    assert model.selections == ["time", "X"]
    assert list(model.r_loaded.timeCourseSelections) == ["time", "X"]
    model.set_selections(None)
    assert model.selections == every


@pytest.mark.parametrize(
    "selections", [["[A]", "time", "X"], ["[A]", "X", "time"], ["time", "[A]", "X"]]
)
def test_the_time_is_selected_once(
    model: RoadrunnerSBMLModel,
    selections: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The time is the first column of a run, wherever the model selects it.

    The selections of an experiment are sorted, which puts `time` last.
    """
    model.set_selections(selections)
    columns: list[tuple[str, ...]] = []
    run_chunk = simulator_module.run_chunk

    def recording(
        chunk: Any,
        loaded: RoadrunnerSBMLModel,
        out: Any = None,
    ) -> Any:
        result = run_chunk(chunk, loaded, out)
        columns.append(chunk.selections)
        # the rows of the chunk, `(column, point, row)`
        assert result.values.shape[2] == 3
        return result

    monkeypatch.setattr(simulator_module, "run_chunk", recording)
    res = roadrunner_simulator(n_workers=1).run(model, Simulation(end=1, steps=2))
    assert columns == [("time", "[A]", "X")]
    assert res.variables == ["[A]", "X"]


@pytest.mark.parametrize("steps", [2, None])
def test_a_model_which_selects_only_the_time(
    simulator: Simulator, model: RoadrunnerSBMLModel, steps: int | None
) -> None:
    model.set_selections(["time"])
    res = simulator.run(model, Simulation(end=1, steps=steps))
    assert "time" in res.ds.variables and "time" in res.units
    if steps is None:
        assert res.ragged and res["time"].values[0] == 0.0
    else:
        np.testing.assert_array_equal(res["time"].values, [0.0, 0.5, 1.0])


def test_simulate_is_one_timecourse(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    result = simulator.simulate(model, Simulation(end=1, steps=2))
    assert isinstance(result, TimecourseResult)
    assert result.columns == tuple(SEL)


def test_a_simulation_is_a_scan_without_dimensions(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    res = simulator.run(model, Simulation(end=1, steps=10))
    assert isinstance(res, ScanResult)
    assert res.dims == ()
    assert res["[B]"].dims == ("time",)
    np.testing.assert_allclose(res["time"].values, np.linspace(0, 1, 11))
    assert res.variables == ["[A]", "[B]", "X", "k1"]
    assert (
        res.ds.attrs["integrator_settings"]["absolute_tolerance"]
        == AbsoluteTolerance().to_dict()
    )
    assert res.ds.attrs["integrator_settings"]["relative_tolerance"] == 1e-10
    assert res.ds.attrs["dims"] == []
    assert res.ds.attrs["scan"]["simulation"]["end"] == 1


def test_the_steps_of_the_integrator_are_ragged(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    res = simulator.run(model, Simulation(end=1))
    assert res.ragged
    assert res["time"].dims == ("_point",)
    expected = simulator.simulate(model, Simulation(end=1))
    np.testing.assert_allclose(res["[A]"].values, expected["[A]"], rtol=1e-12)


def test_a_dimension_of_values(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    scan = Scan(
        Simulation(end=1, steps=10), [Dimension("d", values={"b0": [0.0, 2.0]})]
    )
    res = simulator.run(model, scan)
    assert res["[B]"].dims == ("d", "time")
    np.testing.assert_allclose(res["[B]"].values[:, 0], [0.0, 2.0])
    # a changed target is a coordinate
    assert res["b0"].dims == ("d",)
    assert res["b0"].values.tolist() == [0.0, 2.0]
    assert res.units["b0"] == ""
    assert res["d"].values.tolist() == [0, 1]
    # labels carry no unit
    assert res.units["d"] == ""
    _assert_units(res)
    for k, b0 in enumerate([0.0, 2.0]):
        expected = simulator.simulate(
            model, Simulation(end=1, steps=10, preinit_changes={"b0": b0})
        )
        np.testing.assert_allclose(res["[B]"].values[k], expected["[B]"], rtol=1e-12)


def test_a_quantity_is_a_coordinate_in_its_unit() -> None:
    minutes = RoadrunnerSBMLModel(source=sbml_minutes())
    minutes.set_selections(["time", "X"])
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("dose", values={"f": Q([1.0, 2.0], "g")})],
    )
    res = Simulator(n_workers=1).run(minutes, scan)
    assert res["f"].values.tolist() == [1.0, 2.0]
    assert res.units["f"] == "gram"
    assert res.units["time"] == "min"
    # X = 3 * pinit = 6 * f, f in mg in the model
    np.testing.assert_allclose(res["X"].values[:, 0], [6000.0, 12000.0])


def test_a_change_at_a_time(simulator: Simulator, model: RoadrunnerSBMLModel) -> None:
    scan = Scan(
        Simulation(end=2, steps=4), [Dimension("d", values={"k1": [0.1, 3.0]}, at=1.0)]
    )
    res = simulator.run(model, scan)
    for k, k1 in enumerate([0.1, 3.0]):
        expected = simulator.simulate(
            model, Simulation(end=2, steps=4, changes=[Change(1.0, {"k1": k1})])
        )
        np.testing.assert_allclose(res["[A]"].values[k], expected["[A]"], rtol=1e-12)


def test_a_change_at_a_time_wins_over_a_value(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    scan = Scan(
        Simulation(end=2, steps=4),
        [
            Dimension("a", values={"k2": [0.1, 0.2]}),
            Dimension("b", values={"k2": [3.0]}, at=1.0),
        ],
    )
    res = simulator.run(model, scan)
    for k, k2 in enumerate([0.1, 0.2]):
        expected = simulator.simulate(
            model,
            Simulation(
                end=2,
                steps=4,
                preinit_changes={"k2": k2},
                changes=[Change(1.0, {"k2": 3.0})],
            ),
        )
        np.testing.assert_allclose(res["[A]"].values[k, 0], expected["[A]"], rtol=1e-12)
    # the coordinate of a target is the one of the first dimension which changes it
    assert res["k2"].dims == ("a",)


def test_the_points_are_in_c_order(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    scan = Scan(
        Simulation(end=1, steps=2),
        [
            Dimension("a", values={"b0": [1.0, 2.0]}),
            Dimension("b", values={"k2": [0.1, 0.2, 0.3]}),
        ],
    )
    res = simulator.run(model, scan)
    assert res["[B]"].shape == (2, 3, 3)
    expected = simulator.simulate(
        model, Simulation(end=1, steps=2, preinit_changes={"b0": 2.0, "k2": 0.3})
    )
    np.testing.assert_allclose(res["[B]"].values[1, 2], expected["[B]"], rtol=1e-12)
    assert res["k2"].values.tolist() == [0.1, 0.2, 0.3]


def test_a_dimension_of_simulations(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    simulations = {
        "short": Simulation(end=1, steps=2),
        "long": Simulation(end=2, steps=4),
    }
    scan = Scan(Simulation(end=1), [Dimension("sim", simulations=simulations)])
    res = simulator.run(model, scan)
    assert res.ragged
    short = res["time"].sel(sim="short").values
    assert short[:3].tolist() == [0.0, 0.5, 1.0]
    assert np.isnan(short[3:]).all()
    assert res["time"].sel(sim="long").values.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert res.units["sim"] == ""
    _assert_units(res)


def test_simulations_with_one_output_share_a_grid(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    simulations = {
        "a": Simulation(end=1, steps=2),
        "b": Simulation(end=1, steps=2, preinit_changes={"b0": 2.0}),
    }
    res = simulator.run(
        model, Scan(Simulation(end=1), [Dimension("sim", simulations=simulations)])
    )
    assert not res.ragged
    assert res["[B]"].sel(sim="b").values[0] == pytest.approx(2.0)


def test_a_dimension_of_models(
    simulator: Simulator, model: RoadrunnerSBMLModel, tmp_path: Path
) -> None:
    slow = tmp_path / "slow.xml"
    slow.write_text(sbml(PROBE.replace("k1 = 0.8", "k1 = 0.1")), encoding="utf-8")
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("model", models={"fast": model, "slow": slow})],
    )
    res = simulator.run(None, scan)
    assert res["[A]"].dims == ("model", "time")
    assert res["k1"].sel(model="slow").values[0] == pytest.approx(0.1)
    assert res["k1"].sel(model="fast").values[0] == pytest.approx(0.8)
    assert res.units["model"] == ""
    _assert_units(res)
    with pytest.raises(ValueError, match="replaces the model"):
        simulator.run(model, scan)
    with pytest.raises(ValueError, match="needs a model"):
        simulator.run(None, Simulation(end=1))


@pytest.mark.parametrize("engine", ["core", "roadrunner"])
def test_the_changes_of_the_models_of_a_dimension_with_a_presimulation(
    engine: str,
) -> None:
    """The changes of a model of a dimension apply before its presimulation.

    They are the defaults of the pre-initialization of the simulation of the
    model, so a point of the model `slow` is the point of the model without
    changes whose simulation sets them itself, before the steady state.
    """
    simulator = Simulator(engine=engine, n_workers=1)
    presimulated = Simulation(end=1, steps=2, presimulation=SteadyState())
    slow = AbstractModel(sbml(), selections=SEL, changes={"k1": 0.1, "a0": 3.0})
    plain = AbstractModel(sbml(), selections=SEL)
    scan = Scan(
        presimulated, [Dimension("model", models={"fast": plain, "slow": slow})]
    )
    res = simulator.run(None, scan)
    alone = simulator.run(
        plain,
        Simulation(
            end=1,
            steps=2,
            presimulation=SteadyState(),
            preinit_changes={"k1": 0.1, "a0": 3.0},
        ),
    )
    for name in ("[A]", "[B]", "k1"):
        np.testing.assert_array_equal(
            res[name].sel(model="slow").values, alone[name].values, err_msg=name
        )
    assert res["k1"].sel(model="fast").values[0] == pytest.approx(0.8)


def test_every_model_of_a_dimension_has_its_own_tolerances(
    model: RoadrunnerSBMLModel,
) -> None:
    big = RoadrunnerSBMLModel(source=sbml(PROBE.replace("C = 2", "C = 4")))
    big.set_selections(SEL)
    tolerance = AbsoluteTolerance(amount=1e-9, concentration=1e-8, other=1e-7)
    simulator = roadrunner_simulator(n_workers=1, absolute_tolerance=tolerance)
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("model", models={"probe": model, "big": big})],
    )
    simulator.run(None, scan)
    # A and B are concentration species in C, X an amount species
    for loaded, volume in ((model, 2.0), (big, 4.0)):
        expected = {"A": 1e-8 * volume, "B": 1e-8 * volume, "X": 1e-9}
        assert _vector(loaded) == pytest.approx(expected, rel=1e-12, abs=0)


def test_a_model_without_a_selection_is_an_error(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("model", models={"probe": model, "blowup": blowup})],
    )
    selections = list(blowup.r_loaded.timeCourseSelections)
    with pytest.raises(ValueError, match=r"'blowup' has not every selection.*\['"):
        simulator.run(None, scan)
    # the check reads the model, it does not change its selections
    assert list(blowup.r_loaded.timeCourseSelections) == selections


def test_models_with_other_units_are_an_error(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    minutes = RoadrunnerSBMLModel(source=sbml_minutes())
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("model", models={"seconds": model, "minutes": minutes})],
    )
    with pytest.raises(ValueError, match="units of 'time'"):
        simulator.run(None, scan)


def test_a_target_which_is_no_symbol_is_an_error(
    simulator: Simulator, model: RoadrunnerSBMLModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_chunk(*args: object, **kwargs: object) -> object:
        raise AssertionError("a point ran")

    monkeypatch.setattr(simulator_module, "run_chunk", no_chunk)
    scan = Scan(
        Simulation(end=1, steps=2), [Dimension("d", values={"nope": [1.0, 2.0]})]
    )
    # the engine core refuses it in its planner, roadrunner before a chunk runs
    for engine in (simulator, roadrunner_simulator(n_workers=1)):
        with pytest.raises(ValueError, match=r"'d' does not fit the model: .*'nope'"):
            engine.run(model, scan)
    # every model of a dimension of models has the targets
    other = RoadrunnerSBMLModel(source=sbml(PROBE.replace("k2", "k3")))
    other.set_selections(SEL)
    scan = Scan(
        Simulation(end=1, steps=2),
        [
            Dimension("model", models={"probe": model, "other": other}),
            Dimension("d", values={"k2": [1.0, 2.0]}),
        ],
    )
    for engine in (simulator, roadrunner_simulator(n_workers=1)):
        with pytest.raises(ValueError, match="'d' does not fit the model 'other'"):
            engine.run(None, scan)


def test_a_grid_of_times(simulator: Simulator, model: RoadrunnerSBMLModel) -> None:
    simulation = Simulation(end=2, changes=[Change(1.0, {"[A]": 5.0})])
    res = simulator.run(model, simulation, time=[0.0, 0.5, 1.0, 3.0])
    assert res["[A]"].dims == ("time",)
    assert res["time"].values.tolist() == [0.0, 0.5, 1.0, 3.0]
    # the value after the change, none after the end
    assert res["[A]"].sel(time=1.0).item() == pytest.approx(5.0)
    assert np.isnan(res["[A]"].sel(time=3.0).item())


def test_a_grid_time_before_the_start_is_nan(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    res = simulator.run(model, Simulation(start=0.5, end=2), time=[0.0, 0.5, 1.0])
    values = res["[A]"].values
    assert np.isnan(values[0])
    assert np.isfinite(values[1:]).all()


def test_a_grid_of_times_with_a_unit() -> None:
    minutes = RoadrunnerSBMLModel(source=sbml_minutes())
    res = Simulator(n_workers=1).run(minutes, Simulation(end=2), time=Q([0, 60], "s"))
    assert res["time"].values.tolist() == [0.0, 1.0]


def test_a_grid_of_times_with_a_unit_needs_a_time_unit(simulator: Simulator) -> None:
    """A model whose time is dimensionless takes the grid as numbers."""
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml())
    doc.getModel().setTimeUnits("dimensionless")
    model = RoadrunnerSBMLModel(source=libsbml.writeSBMLToString(doc))
    assert model.uinfo.get("time") == "dimensionless"
    with pytest.raises(ValueError, match=r"has no unit of time.*numbers"):
        simulator.run(model, Simulation(end=1), time=Q([0, 1], "s"))
    minutes = RoadrunnerSBMLModel(source=sbml_minutes())
    with pytest.raises(ValueError, match=r"'milligram'.*'min'"):
        simulator.run(minutes, Simulation(end=1), time=Q([0, 1], "mg"))
    res = simulator.run(model, Simulation(end=1, steps=2))
    with pytest.raises(ValueError, match=r"has no unit of time.*numbers"):
        res.interpolate(Q([0, 1], "s"))
    assert res.interpolate([0.0, 1.0])["time"].values.tolist() == [0.0, 1.0]


def test_a_scan_whose_points_all_failed_is_interpolated_and_summarized(
    simulator: Simulator, capfd: pytest.CaptureFixture[str]
) -> None:
    """A ragged scan without a time point gives NaN on a grid."""
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(Simulation(end=1), [Dimension("rate", values={"k": [2.0, 3.0]})])
    try:
        res = simulator.run(blowup, scan, on_error="flag")
    finally:
        _c_output(capfd)
    assert res.ragged
    assert res["status"].values.tolist() == [1, 1]
    grid = res.interpolate([0.0, 0.5, 1.0])
    assert grid["S"].shape == (2, 3)
    assert np.isnan(grid["S"].values).all()
    _assert_units(grid)
    summary = res.summary(times=[0.0, 1.0])
    assert np.isnan(summary["S"].values).all()
    _assert_units(summary)


def test_a_summary_has_the_unit_of_every_variable_and_coordinate(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    scan = Scan(Simulation(end=1, steps=2), [Dimension("d", values={"k1": [0.1, 0.2]})])
    res = simulator.run(model, scan)
    _assert_units(res)
    _assert_units(res.summary(quantiles=[0.5]))
    _assert_units(
        simulator.run(model, Scan(Simulation(end=1), scan.dimensions)).summary()
    )


def test_an_empty_grid_of_times_is_an_error(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    with pytest.raises(ValueError, match="empty"):
        simulator.run(model, Simulation(end=1), time=[])


def test_a_failed_point_raises_with_its_labels_and_values(
    simulator: Simulator, capfd: pytest.CaptureFixture[str]
) -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(
        Simulation(end=1, steps=4), [Dimension("rate", values={"k": [0.1, 2.0]})]
    )
    try:
        with pytest.raises(
            ScanError, match=r"The point rate=1, k=2\.0 of the scan failed"
        ):
            simulator.run(blowup, scan)
    finally:
        _c_output(capfd)


def test_a_failed_simulation_raises(
    simulator: Simulator, capfd: pytest.CaptureFixture[str]
) -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    try:
        with pytest.raises(ScanError, match="The simulation failed: RuntimeError"):
            simulator.run(
                blowup, Simulation(end=1, steps=4, preinit_changes={"k": 2.0})
            )
    finally:
        _c_output(capfd)


def _failing_scan() -> Scan:
    """Get a scan whose first failing point in scan order is in its second plan.

    `S' = k S^2` with `S0 = 1` goes to infinity at the time `1 / k`: the
    simulation to 0.3 fails for `k = 5` and the one to 1 for `k = 2` and
    `k = 5`. The points in C order are (rate, sim), the plan of `a` has the
    points 0, 2, 4 and the plan of `b` the points 1, 3, 5, which fail at 4
    and at 3 and 5.
    """
    simulations = {"a": Simulation(end=0.3, steps=3), "b": Simulation(end=1, steps=4)}
    return Scan(
        Simulation(end=1),
        [
            Dimension("rate", values={"k": [0.1, 2.0, 5.0]}),
            Dimension("sim", simulations=simulations),
        ],
    )


def test_the_first_failed_point_in_scan_order_raises(
    simulator: Simulator, capfd: pytest.CaptureFixture[str]
) -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    try:
        with pytest.raises(ScanError, match=r"The point rate=1, k=2\.0, sim=b of"):
            simulator.run(blowup, _failing_scan())
    finally:
        _c_output(capfd)


def test_a_failed_point_is_flagged(
    simulator: Simulator,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(
        Simulation(end=1, steps=4), [Dimension("rate", values={"k": [0.1, 2.0, 0.2]})]
    )
    try:
        res = simulator.run(blowup, scan, on_error="flag")
    finally:
        output = _c_output(capfd)
    assert res["status"].values.tolist() == [0, 1, 0]
    assert res["status"].dims == ("rate",)
    assert res.units["status"] == ""
    _assert_units(res)
    assert np.isnan(res["S"].values[1]).all()
    assert np.isfinite(res["S"].values[[0, 2]]).all()
    assert res.ds.attrs["errors"][0].startswith("rate=1, k=2.0: RuntimeError")
    assert "1 of 3 points of the scan failed" in caplog.text
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1
    # roadrunner does not repeat the error of every point which failed; on
    # windows the output of C is not flushed, so it proves nothing there
    if sys.platform != "win32":
        assert "CVODE Error" not in output


def test_the_errors_are_in_scan_order(
    simulator: Simulator, capfd: pytest.CaptureFixture[str]
) -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    try:
        res = simulator.run(blowup, _failing_scan(), on_error="flag")
    finally:
        _c_output(capfd)
    assert res["status"].values.tolist() == [[0, 0], [0, 1], [1, 1]]
    assert [e.split(":")[0] for e in res.ds.attrs["errors"]] == [
        "rate=1, k=2.0, sim=b",
        "rate=2, k=5.0, sim=a",
        "rate=2, k=5.0, sim=b",
    ]


def test_a_scan_keeps_the_log_level_of_roadrunner(
    simulator: Simulator, capfd: pytest.CaptureFixture[str]
) -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(Simulation(end=1, steps=4), [Dimension("rate", values={"k": [2.0]})])
    level = roadrunner.Logger.getLevel()
    roadrunner.Logger.setLevel(roadrunner.Logger.LOG_WARNING)
    try:
        simulator.run(blowup, scan, on_error="flag")
        assert roadrunner.Logger.getLevel() == roadrunner.Logger.LOG_WARNING
        # also when the point raises
        with pytest.raises(ScanError):
            simulator.run(blowup, scan)
        assert roadrunner.Logger.getLevel() == roadrunner.Logger.LOG_WARNING
    finally:
        roadrunner.Logger.setLevel(level)
        _c_output(capfd)


def test_the_errors_are_capped(
    simulator: Simulator,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    k = [0.1] + [2.0] * (MAX_ERRORS + 2)
    scan = Scan(Simulation(end=1, steps=4), [Dimension("rate", values={"k": k})])
    try:
        res = simulator.run(blowup, scan, on_error="flag")
    finally:
        _c_output(capfd)
    assert int(res["status"].sum()) == MAX_ERRORS + 2
    assert [e.split(",")[0] for e in res.ds.attrs["errors"]] == [
        f"rate={i}" for i in range(1, MAX_ERRORS + 1)
    ]
    assert f"{MAX_ERRORS + 2} of {MAX_ERRORS + 3} points" in caplog.text


def test_a_selection_which_the_result_reserves_is_an_error(
    simulator: Simulator,
) -> None:
    model = RoadrunnerSBMLModel(
        source=sbml(PROBE.replace("f = 2", "f = 2; status = 1"))
    )
    with pytest.raises(ValueError, match=r"\['status'\]"):
        simulator.run(model, Simulation(end=1, steps=2), on_error="flag")
    model.set_selections(["time", "[A]", "status"])
    with pytest.raises(ValueError, match=r"\['status'\]"):
        simulator.run(model, Simulation(end=1, steps=2))


def test_a_failing_point_prints_no_messages_of_sundials(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The messages of SUNDIALS follow the log level of roadrunner (2.11)."""
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(Simulation(end=1, steps=4), [Dimension("rate", values={"k": [2.0]})])
    _c_output(capfd)
    res = Simulator(n_workers=1).run(blowup, scan, on_error="flag")
    assert res["status"].values.tolist() == [1]
    output = _c_output(capfd)
    # on windows the output of C is not flushed, see `_c_output`
    if sys.platform != "win32":
        assert "cvodes" not in output


def test_no_compile_per_point(
    model: RoadrunnerSBMLModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    compile_scan = simulator_module.compile_scan

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return compile_scan(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(simulator_module, "compile_scan", counting)
    values = Scan(
        Simulation(end=1, steps=2),
        [
            Dimension("a", values={"b0": [1.0, 2.0]}),
            Dimension("b", values={"k2": [0.1, 0.2, 0.3]}, at=0.5),
        ],
    )
    roadrunner_simulator(n_workers=1).run(model, values)
    assert len(calls) == 1
    simulations = {"a": Simulation(end=1, steps=2), "b": Simulation(end=2, steps=2)}
    calls.clear()
    roadrunner_simulator(n_workers=1).run(
        model,
        Scan(
            Simulation(end=1),
            [
                Dimension("sim", simulations=simulations),
                Dimension("b", values={"k2": [0.1, 0.2]}),
            ],
        ),
    )
    # the plans of every simulation are compiled together
    assert len(calls) == 1


def test_the_objects_of_the_user_are_not_changed(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    simulation = Simulation(
        end=1, steps=2, preinit_changes={"a0": 2.0}, changes=[Change(0.5, {"k1": 0.1})]
    )
    dimension = Dimension("d", values={"k1": [0.3, 0.4]}, at=0.5)
    assert model.selections is not None
    before = (simulation.to_dict(), dimension.to_dict(), list(model.selections))
    simulator.run(
        model, Scan(simulation, [dimension, Dimension("e", values={"a0": [1.0, 5.0]})])
    )
    assert (simulation.to_dict(), dimension.to_dict(), list(model.selections)) == before


def test_a_dimension_named_as_a_selection_is_an_error(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    with pytest.raises(ValueError, match=r"\['X'\]"):
        simulator.run(
            model, Scan(Simulation(end=1), [Dimension("X", values={"b0": [1.0]})])
        )


def test_a_scanned_selection_is_a_variable_and_no_coordinate(
    simulator: Simulator,
) -> None:
    model = RoadrunnerSBMLModel(source=sbml())  # every entity is selected
    scan = Scan(Simulation(end=1, steps=2), [Dimension("d", values={"k1": [0.5, 1.0]})])
    res = simulator.run(model, scan)
    assert res["k1"].dims == ("d", "time")
    np.testing.assert_allclose(res["k1"].values[:, 0], [0.5, 1.0])
    assert "k1" not in res.ds.coords


def test_ragged_chunks_are_padded_to_the_longest(
    simulator: Simulator, model: RoadrunnerSBMLModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ragged result is padded to its longest point.

    The chunks of one point are the ones of roadrunner, which chunks in
    python; the planner of the engine core pads its points itself.
    """
    monkeypatch.setattr(simulator_module, "MAX_CHUNK", 1)
    # the first chunk is the short one
    scan = Scan(Simulation(end=2), [Dimension("d", values={"k1": [0.1, 30.0]})])
    for engine in (simulator, roadrunner_simulator(n_workers=1)):
        res = engine.run(model, scan)
        lengths = []
        for k, k1 in enumerate([0.1, 30.0]):
            expected = engine.simulate(
                model, Simulation(end=2, preinit_changes={"k1": k1})
            )
            n = len(expected)
            lengths.append(n)
            np.testing.assert_allclose(
                res["[A]"].values[k, :n], expected["[A]"], rtol=1e-12
            )
            assert np.isnan(res["time"].values[k, n:]).all()
        assert lengths[0] < lengths[1] == res.ds.sizes["_point"]


def test_the_chunks_share_a_plan_and_are_bounded(
    model: RoadrunnerSBMLModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the chunks of `run_chunk` are the ones of a run of roadrunner; a scan
    # of sbmlsim-core is planned by sbmlsim-core
    simulator = roadrunner_simulator(n_workers=1)
    sizes: list[tuple[int, int]] = []
    run_chunk = simulator_module.run_chunk

    def recording(
        chunk: object,
        model: RoadrunnerSBMLModel,
        out: object = None,
    ) -> object:
        sizes.append((id(chunk.plan), len(chunk.indices)))  # ty: ignore[missing-attribute]
        return run_chunk(chunk, model, out)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(simulator_module, "run_chunk", recording)
    simulations = {"a": Simulation(end=1, steps=2), "b": Simulation(end=2, steps=2)}
    scan = Scan(
        Simulation(end=1),
        [
            Dimension("d", values={"k2": np.linspace(0.1, 1, 9)}),
            Dimension("sim", simulations=simulations),
        ],
    )
    simulator.run(model, scan)
    # ceil(18 / 4) = 5 points at most, 9 points per plan
    assert sorted(n for _, n in sizes) == [4, 4, 5, 5]
    assert len({plan for plan, _ in sizes}) == 2


def test_the_changes_of_a_model_are_defaults(
    simulator: Simulator, tmp_path: Path
) -> None:
    path = tmp_path / "probe.xml"
    path.write_text(sbml(), encoding="utf-8")
    abstract = AbstractModel(source=path, changes={"b0": 3.0})
    res = simulator.run(abstract, Simulation(end=1, steps=2))
    assert res["[B]"].values[0] == pytest.approx(3.0)
    scan = Scan(Simulation(end=1, steps=2), [Dimension("d", values={"b0": [1.0, 4.0]})])
    res = simulator.run(abstract, scan)
    np.testing.assert_allclose(res["[B]"].values[:, 0], [1.0, 4.0])


def test_a_result_is_written_and_read(
    simulator: Simulator, model: RoadrunnerSBMLModel, tmp_path: Path
) -> None:
    scan = Scan(
        Simulation(end=1, steps=2), [Dimension("dose", values={"b0": [1.0, 2.0]})]
    )
    res = simulator.run(model, scan, on_error="flag")
    res.to_netcdf(tmp_path / "res.nc")
    again = ScanResult.from_netcdf(tmp_path / "res.nc")
    np.testing.assert_array_equal(again["[B]"].values, res["[B]"].values)
    assert again.ds.attrs == res.ds.attrs


def test_the_integrator_settings_reach_the_model(model: RoadrunnerSBMLModel) -> None:
    tolerance = AbsoluteTolerance(ids={"A": 1e-14})
    simulator = roadrunner_simulator(
        n_workers=1, absolute_tolerance=tolerance, relative_tolerance=1e-8
    )
    assert simulator.load(model) is model
    assert model.absolute_tolerance == tolerance
    assert model.r_loaded.getIntegrator().getValue("relative_tolerance") == 1e-8


def test_an_unknown_setting_is_an_error(model: RoadrunnerSBMLModel) -> None:
    with pytest.raises(ValueError, match="no settings"):
        Simulator(n_workers=1, nope=1.0).run(model, Simulation(end=1))


def test_the_arguments_are_checked(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    with pytest.raises(ValueError, match="at least 1, not 0"):
        Simulator(n_workers=0)
    with pytest.raises(ValueError, match="'raise' or 'flag'"):
        simulator.run(model, Simulation(end=1), on_error="ignore")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="Unsupported model type"):
        simulator.load(1.0)  # ty: ignore[invalid-argument-type]


# the tolerance integration tests of 0.8.5, on Simulator.load and simulate


def test_the_roadrunner_instance_follows_a_derived_model(
    simulator: Simulator, model: RoadrunnerSBMLModel
) -> None:
    """A model which is derived for a pre-initialization change is the one run."""
    tolerances = _vector(model)
    result = simulator.simulate(
        model, Simulation(end=1, preinit_changes={"pinit": 7.0}, times=[0])
    )
    assert result["X"][0] == pytest.approx(21.0)
    # the change is no change of the model: X = 3 * pinit = 3 * 2 * f
    result = simulator.simulate(model, Simulation(end=1, times=[0]))
    assert result["X"][0] == pytest.approx(12.0)
    assert _vector(model) == tolerances


def _vector(model: RoadrunnerSBMLModel) -> dict[str, float]:
    """Get the absolute tolerances which CVODE uses by the id of its state."""
    integrator = model.r_loaded.getIntegrator()
    return dict(
        zip(
            model.state_ids(),
            (float(v) for v in integrator.getAbsoluteToleranceVector()),
            strict=True,
        )
    )


def test_integrator_settings_are_passed_on_and_kept(tmp_path: Path) -> None:
    """Every setting of the integrator reaches roadrunner, also for a later model."""
    path = tmp_path / "probe.xml"
    path.write_text(sbml(), encoding="utf-8")
    simulator = roadrunner_simulator(n_workers=1, initial_time_step=1e-9)
    simulator.set_integrator_settings(maximum_num_steps=1234)
    # a new model, as for every task of an experiment; the model keeps the
    # instance of roadrunner which owns the integrator
    model = roadrunner_model(simulator.load(path))
    integrator = model.r_loaded.getIntegrator()
    assert integrator.getValue("initial_time_step") == pytest.approx(1e-9)
    assert integrator.getValue("maximum_num_steps") == 1234
    assert integrator.getValue("relative_tolerance") == 1e-10


def test_the_tolerance_of_every_state_reaches_cvode(tmp_path: Path) -> None:
    """The tolerances per state are the vector of CVODE, after a new model too."""
    path = tmp_path / "tolerances.xml"
    path.write_text(sbml(TOLERANCE_PROBE), encoding="utf-8")
    tolerance = AbsoluteTolerance(amount=1e-9, concentration=1e-8, other=1e-7)
    simulator = roadrunner_simulator(n_workers=1, absolute_tolerance=tolerance)
    # A and S are concentration species in C = 2 and U = 1e-12 (raised to
    # 2e-6), X an amount species, D a parameter with a rate rule, which
    # roadrunner integrates before the species
    expected = {"A": 1e-8 * 2, "S": 1e-8 * 2e-6, "X": 1e-9, "D": 1e-7}
    model = roadrunner_model(simulator.load(path))
    assert _vector(model) == pytest.approx(expected, rel=1e-12, abs=0)
    model = roadrunner_model(simulator.load(path))
    assert _vector(model) == pytest.approx(expected, rel=1e-12, abs=0)
    table = model.tolerances()
    assert list(table["sid"]) == model.state_ids()
    assert dict(zip(table["sid"], table["absolute_tolerance"], strict=True)) == (
        pytest.approx(expected, rel=1e-12, abs=0)
    )
    assert set(table["kind"]) == {"amount", "concentration", "other"}


def test_the_tolerances_name_the_compartment_of_every_species(tmp_path: Path) -> None:
    """An amount species has its compartment, only a concentration a volume."""
    path = tmp_path / "tolerances.xml"
    path.write_text(sbml(TOLERANCE_PROBE), encoding="utf-8")
    model = roadrunner_model(roadrunner_simulator(n_workers=1).load(path))
    table = model.tolerances().set_index("sid")

    assert table.loc["X", "kind"] == "amount"
    assert table.loc["X", "compartment"] == "C"
    assert pd.isna(table.loc["X", "volume"])
    assert table.loc["A", "compartment"] == "C"
    assert table.loc["A", "volume"] == 2.0
    assert table.loc["S", "compartment"] == "U"
    # a state which is no species has no compartment
    assert table.loc["D", "kind"] == "other"
    assert pd.isna(table.loc["D", "compartment"])
    assert pd.isna(table.loc["D", "volume"])


def test_a_float_tolerance_is_the_same_for_every_kind(tmp_path: Path) -> None:
    """The scaling of roadrunner by the initial values is not used."""
    path = tmp_path / "tolerances.xml"
    path.write_text(sbml(TOLERANCE_PROBE), encoding="utf-8")
    model = roadrunner_model(
        roadrunner_simulator(n_workers=1, absolute_tolerance=1e-10).load(path)
    )
    expected = {"A": 1e-10 * 2, "S": 1e-10 * 2e-6, "X": 1e-10, "D": 1e-10}
    assert _vector(model) == pytest.approx(expected, rel=1e-12, abs=0)


#: a species which decays and a constant with a rate rule, which roadrunner
#: integrates before the species
DECAY = """
model decay
  compartment C = 1;
  species A in C;
  A = 1; P = 1
  P' = 0
  J: A -> ; A
end
"""


def test_the_tolerance_of_a_state_controls_that_state(tmp_path: Path) -> None:
    """A loose tolerance of one state does not loosen the error of another."""
    path = tmp_path / "decay.xml"
    path.write_text(sbml(DECAY), encoding="utf-8")
    tolerance = AbsoluteTolerance(
        amount=1e-12, concentration=1e-12, other=1e-12, ids={"P": 1e-2}
    )
    simulator = Simulator(
        n_workers=1, absolute_tolerance=tolerance, relative_tolerance=1e-6
    )
    res = simulator.run(path, Simulation(end=30, steps=30))
    time = np.asarray(res["time"].values, dtype=float)
    error = np.abs(np.asarray(res["[A]"].values, dtype=float) - np.exp(-time))
    assert np.max(error) < 1e-5


def test_a_degenerate_compartment_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A compartment whose volume is raised to the floor is logged once per model."""
    path = tmp_path / "tolerances.xml"
    path.write_text(sbml(TOLERANCE_PROBE), encoding="utf-8")
    with caplog.at_level("WARNING"):
        simulator = roadrunner_simulator(n_workers=1)
        model = simulator.load(path)
        simulator.set_integrator_settings(absolute_tolerance=1e-9)
        simulator.load(model)
    messages = [r.getMessage() for r in caplog.records if "'U'" in r.getMessage()]
    assert len(messages) == 1


@pytest.mark.parametrize("volume", ["C = 2*f", "C := 2*f"])
def test_the_tolerances_are_the_ones_of_the_model_as_loaded(volume: str) -> None:
    """The volumes of the simulation before do not set the tolerances (#292).

    roadrunner answers the initial volume of a compartment with an initial
    assignment or an assignment rule from the current parameters, i.e. from
    the pre-initialization of the simulation before.
    """
    model = RoadrunnerSBMLModel(source=sbml(VOLUME.replace("C = 2*f", volume)))
    simulator = roadrunner_simulator(n_workers=1, absolute_tolerance=1e-6)
    simulator.load(model)
    loaded = _vector(model)
    assert loaded == pytest.approx({"A": 1e-6 * 2}, rel=1e-12, abs=0)
    simulator.run(model, Simulation(end=1, steps=2, preinit_changes={"f": 100.0}))
    assert list(model.r_loaded.model.getCompartmentInitVolumes()) == [200.0]
    simulator.load(model)
    assert _vector(model) == loaded
    assert list(model.tolerances()["volume"]) == [2.0]
    # another tolerance is computed from the volumes as loaded as well
    simulator.set_integrator_settings(absolute_tolerance=1e-7)
    simulator.load(model)
    assert _vector(model) == pytest.approx({"A": 1e-7 * 2}, rel=1e-12, abs=0)


def test_a_simulation_does_not_depend_on_the_one_before_it() -> None:
    """The same simulation after one of another volume is the same, bitwise (#292)."""
    simulation = Simulation(end=10, steps=20, preinit_changes={"f": 3.0})
    other = Simulation(end=10, steps=20, preinit_changes={"f": 100.0})

    def last(*simulations: Simulation) -> np.ndarray:
        model = RoadrunnerSBMLModel(source=sbml(VOLUME))
        model.set_selections(["time", "[A]"])
        simulator = Simulator(
            n_workers=1, absolute_tolerance=1e-6, relative_tolerance=1e-6
        )
        results = [simulator.run(model, s) for s in simulations]
        return np.asarray(results[-1]["[A]"].values, dtype=float)

    alone = last(simulation)
    np.testing.assert_array_equal(last(other, simulation), alone)
    np.testing.assert_array_equal(last(simulation, simulation), alone)


def test_a_simulation_does_not_depend_on_the_body_weight_before_it() -> None:
    """A simulation after one of another body weight is the same, bitwise (#303).

    roadrunner's resetAll evaluates the initial assignment of the volume of
    `S` with the body weight of the simulation before, and the amount of `S`
    differs from the amount as loaded in the last bits; a reset restores the
    values of the model as loaded.
    """
    simulation = Simulation(end=10, steps=20)
    other = Simulation(end=10, steps=20, preinit_changes={"BW": OTHER_BODY_WEIGHT})

    def last(*simulations: Simulation) -> np.ndarray:
        model = RoadrunnerSBMLModel(source=sbml(VOLUME_OF_A_RULE))
        model.set_selections(["time", "S", "[S]"])
        simulator = Simulator(n_workers=1)
        results = [simulator.run(model, s) for s in simulations]
        return np.column_stack(
            [np.asarray(results[-1][k].values, dtype=float) for k in ("S", "[S]")]
        )

    alone = last(simulation)
    np.testing.assert_array_equal(last(other, simulation), alone)
    np.testing.assert_array_equal(last(simulation, other, simulation), alone)


def test_a_point_of_a_scan_is_the_point_alone() -> None:
    """A point of a scan after a point of another body weight is the point alone (#303).

    The serial run of a scan and every worker of a pool run the points of a
    chunk on one model, so a point which depends on the one before it
    depends on the chunking.
    """
    simulation = Simulation(end=10, steps=20)

    def run(values: list[float]) -> np.ndarray:
        model = RoadrunnerSBMLModel(source=sbml(VOLUME_OF_A_RULE))
        model.set_selections(["time", "S"])
        scan = Scan(simulation, [Dimension("bw", values={"BW": values})])
        return np.asarray(Simulator(n_workers=1).run(model, scan)["S"].values)

    np.testing.assert_array_equal(run([OTHER_BODY_WEIGHT, 75.0])[1], run([75.0])[0])


@pytest.mark.parametrize("before", FRACTIONS_BEFORE)
def test_a_point_does_not_depend_on_the_volume_of_a_rule_before_it(
    before: float,
) -> None:
    """A point after a point of other volume fractions is the point alone (#318).

    roadrunner's resetAll computes the amount of the concentration species
    `S` from the fractions of the point before, and roadrunner reads and
    writes the amount through the current volume of its compartment, so the
    amount as loaded which the restore of #303 sees under the volume as loaded
    differs in the last bits under the volume of the next point. The
    parameters and the compartments as loaded are set back before the reset.
    """
    simulation = Simulation(end=10, steps=20)

    def run(values: list[float]) -> np.ndarray:
        model = RoadrunnerSBMLModel(source=sbml(VOLUME_OF_THE_REST))
        model.set_selections(["time", "S", "[S]"])
        scan = Scan(simulation, [Dimension("d", values={"FVpa": values})])
        result = Simulator(n_workers=1).run(model, scan)
        return np.stack([np.asarray(result[k].values) for k in ("S", "[S]")])

    np.testing.assert_array_equal(run([before, 0.005])[:, 1], run([0.005])[:, 0])


def _piecewise_switch(alive: bool, source: str | Path) -> np.ndarray:
    """Get the simulation of `PIECEWISE_SWITCH`, with another instance alive or alone."""
    gc.collect()
    other = RoadrunnerSBMLModel(source=source) if alive else None
    model = RoadrunnerSBMLModel(source=source)
    model.set_selections(["time", "A"])
    result = Simulator(n_workers=1).run(model, Simulation(end=10, steps=20))
    del other
    return np.asarray(result["A"].values)


@pytest.mark.parametrize("from_file", [False, True])
def test_a_simulation_does_not_depend_on_another_instance_of_its_model(
    from_file: bool, tmp_path: Path
) -> None:
    """A model loaded while another instance of it is alive simulates the same (#313).

    roadrunner 2.10 takes the compiled model of a new instance from its cache
    in the process when another instance of the same SBML is alive, and gives
    such an instance no piecewise triggers, so CVODE does not stop at the
    switch of `k`. Every model is compiled, the SBML itself and a file
    without initial assignments, which roadrunner loads from its path (the
    flat models of pkdb_models).
    """
    source: str | Path = sbml(PIECEWISE_SWITCH)
    if from_file:
        source = tmp_path / "piecewise_switch.xml"
        source.write_text(sbml(PIECEWISE_SWITCH), encoding="utf-8")
    np.testing.assert_array_equal(
        _piecewise_switch(True, source), _piecewise_switch(False, source)
    )


def test_a_serial_run_is_a_pool_run_with_another_instance_alive() -> None:
    """A pool, whose workers compile their models, equals a serial run (#313).

    The model of the serial run is loaded while another instance is alive,
    as the model of every experiment after the first one of a run.
    """
    other = RoadrunnerSBMLModel(source=sbml(PIECEWISE_SWITCH))
    model = RoadrunnerSBMLModel(source=sbml(PIECEWISE_SWITCH))
    del other
    model.set_selections(["time", "A"])
    scan = Scan(
        Simulation(end=10, steps=20),
        [Dimension("d", values={"[A]": np.linspace(5.0, 15.0, 4)})],
    )
    serial = Simulator(n_workers=1).run(model, scan)
    pool = Simulator(n_workers=2).run(model, scan)
    np.testing.assert_array_equal(
        np.asarray(serial["A"].values), np.asarray(pool["A"].values)
    )


def test_a_failed_point_leaves_nothing_to_the_points_after_it() -> None:
    """A point which fails in its initialization does not change the later points (#300).

    The first point sets the compartment `V` with the concentrations it keeps
    and the body weight, then the formula of its pre-initialization divides
    by zero. The points after it on the same loaded model are the points
    alone, bitwise.
    """
    simulation = Simulation(end=10, steps=20, preinit_changes={"k": "1.5 / (BW - 100)"})
    selections = ["V", "BW", "F", "[F]", "[R]", "N", "k"]

    def run(points: list[tuple[float, float]]) -> ScanResult:
        model = RoadrunnerSBMLModel(source=sbml(SPECIES_KINDS))
        model.set_selections(["time", *selections])
        values = {"V": [v for v, _ in points], "BW": [bw for _, bw in points]}
        scan = Scan(simulation, [Dimension("p", values=values)])
        return Simulator(n_workers=1).run(model, scan, on_error="flag")

    points = [(20.0, 100.0), (30.0, 150.0), (10.0, 60.0)]
    res = run(points)
    assert res["status"].values.tolist() == [1, 0, 0]
    for k in (1, 2):
        alone = run([points[k]])
        for selection in selections:
            np.testing.assert_array_equal(
                res[selection].values[k], alone[selection].values[0]
            )


def _events_at_t0() -> RoadrunnerSBMLModel:
    model = RoadrunnerSBMLModel(source=sbml(EVENTS_AT_T0))
    model.set_selections(["time", "P1"])
    return model


@pytest.mark.parametrize(
    "end", [10.0, 1.0], ids=["after the events", "before the delayed events"]
)
def test_a_simulation_after_another_fires_the_events_at_t0(end: float) -> None:
    """Every simulation of a loaded model fires the events at t0 at 0, once (#305).

    roadrunner's reset queues the events at t0 at the start of the last
    integration of the simulation before, the end of a simulation with events,
    and keeps the events of the simulation before which are still pending
    when it ends before them.
    """
    simulator = Simulator(n_workers=1)
    simulation = Simulation(end=10, steps=10)
    alone = np.asarray(simulator.simulate(_events_at_t0(), simulation)["P1"])
    assert alone[-1] == 25.0
    model = _events_at_t0()
    simulator.simulate(model, Simulation(end=end, steps=10))
    for _ in range(2):
        repeated = np.asarray(simulator.simulate(model, simulation)["P1"])
        np.testing.assert_array_equal(repeated, alone)


def test_an_initialization_between_two_simulations_leaves_no_pending_event() -> None:
    """The pending events are discarded also after an initialization without simulation.

    After a simulation which ends before the delayed events at t0 fired, the
    references of a design, a direct initialization or one which fails
    initialize the model without simulating it (#305).
    """
    from sbmlsim.simulation.sampling import references

    simulator = Simulator(n_workers=1)
    simulation = Simulation(end=10, steps=10)
    alone = np.asarray(simulator.simulate(_events_at_t0(), simulation)["P1"])
    failing = Simulation(end=10, steps=10, preinit_changes={"P1": "1 / (P1 - 1.5)"})
    between = {
        "references": lambda model: references(model, ["P1"]),
        "initialize": lambda model: model.initialize([]),
        "a failed initialization": lambda model: simulator.simulate(model, failing),
    }
    for name, initialization in between.items():
        model = _events_at_t0()
        simulator.simulate(model, Simulation(end=1.0, steps=10))
        with contextlib.suppress(Exception):
            initialization(model)
        repeated = np.asarray(simulator.simulate(model, simulation)["P1"])
        np.testing.assert_array_equal(repeated, alone, err_msg=name)


def _delayed_event_rule() -> RoadrunnerSBMLModel:
    model = RoadrunnerSBMLModel(source=sbml(DELAYED_EVENT_RULE))
    model.set_selections(["time", "A", "[R]"])
    return model


def test_a_longer_simulation_of_a_model_with_a_delayed_event_and_a_rule_species() -> (
    None
):
    """A simulation beyond the one before runs on a model with a species of a rule.

    A model with an event with a delay is generated again before such a
    simulation, and roadrunner restores a vector of absolute tolerances with
    `setIndividualTolerance`, which raised for a species of an assignment
    rule up to libroadrunner 2.10 (#305).
    """
    simulator = roadrunner_simulator(n_workers=1)
    simulation = Simulation(end=10, steps=10)
    alone = np.asarray(simulator.simulate(_delayed_event_rule(), simulation)["A"])
    model = _delayed_event_rule()
    simulator.simulate(model, Simulation(end=1.0, steps=10))
    longer = np.asarray(simulator.simulate(model, simulation)["A"])
    np.testing.assert_array_equal(longer, alone)
    steady = Simulation(end=10, steps=10, presimulation=SteadyState())
    first = np.asarray(simulator.simulate(model, steady)["A"])
    np.testing.assert_array_equal(
        np.asarray(simulator.simulate(model, steady)["A"]), first
    )


def test_a_failed_regeneration_keeps_the_tolerances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A regeneration which raises leaves the absolute tolerances of sbmlsim (#305).

    When it raises, the vector is set again, and the next simulation
    regenerates the model.
    """
    simulator = roadrunner_simulator(n_workers=1)
    simulation = Simulation(end=10, steps=10)
    alone = np.asarray(simulator.simulate(_delayed_event_rule(), simulation)["A"])
    model = _delayed_event_rule()
    simulator.simulate(model, Simulation(end=1.0, steps=10))
    integrator = model.r_loaded.getIntegrator()
    vector = list(integrator.getAbsoluteToleranceVector())

    def fail(self: roadrunner.RoadRunner, *args: Any) -> None:
        raise RuntimeError("regeneration failed")

    with monkeypatch.context() as patch:
        patch.setattr(roadrunner.RoadRunner, "regenerateModel", fail)
        with pytest.raises(Exception, match="regeneration failed"):
            simulator.simulate(model, simulation)
    assert list(integrator.getAbsoluteToleranceVector()) == vector
    longer = np.asarray(simulator.simulate(model, simulation)["A"])
    np.testing.assert_array_equal(longer, alone)


def test_every_point_of_a_scan_fires_the_events_at_t0() -> None:
    """Every point of a scan of a model with events at t0 is the point alone (#305)."""
    simulator = Simulator(n_workers=1)
    simulation = Simulation(end=10, steps=10)

    def run(values: list[float]) -> np.ndarray:
        scan = Scan(simulation, [Dimension("p", values={"P1": values})])
        return np.asarray(simulator.run(_events_at_t0(), scan)["P1"].values)

    values = [1.5, 2.0, 3.0]
    points = run(values)
    assert points[:, -1].tolist() == [25.0, 25.0, 25.0]
    for k, value in enumerate(values):
        np.testing.assert_array_equal(points[k], run([value])[0])


def test_a_scan_resizes_the_compartment_of_a_species_of_an_assignment_rule() -> None:
    """A scan of the size of a compartment with a species of an assignment rule runs.

    The compartment `V = 0.2 BW` follows the scanned body weight, `R = 3 [F]`
    is the species of an assignment rule in it, which roadrunner refuses to
    set (#300). The points and a simulation after them run on one loaded
    model, `[F]` decays as `2 exp(-k t / V)`.
    """
    model = RoadrunnerSBMLModel(source=sbml(SPECIES_KINDS))
    model.set_selections(["time", "V", "[F]", "[R]"])
    simulator = Simulator(
        n_workers=1, absolute_tolerance=1e-10, relative_tolerance=1e-10
    )
    simulation = Simulation(end=10, steps=10)
    body_weights = np.array([50.0, 150.0])
    scan = Scan(simulation, [Dimension("bw", values={"BW": body_weights})])
    res = simulator.run(model, scan)
    volumes = 0.2 * body_weights
    np.testing.assert_allclose(res["V"].isel(time=-1).values, volumes)
    concentrations = 2.0 * np.exp(-0.1 * 10 / volumes)
    np.testing.assert_allclose(
        res["[F]"].isel(time=-1).values, concentrations, rtol=1e-6
    )
    np.testing.assert_allclose(
        res["[R]"].isel(time=-1).values, 3 * concentrations, rtol=1e-6
    )
    plain = simulator.run(model, simulation)
    np.testing.assert_allclose(
        plain["[R]"].isel(time=-1).values, 3 * 2.0 * np.exp(-0.1 * 10 / 15), rtol=1e-6
    )


def test_a_compartment_without_a_volume_does_not_set_the_tolerances_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An undefined initial volume, `NaN`, is the same volume at every run."""
    calls: list[AbsoluteTolerance] = []
    set_absolute_tolerance = RoadrunnerSBMLModel._set_absolute_tolerance

    def spy(self: RoadrunnerSBMLModel, tolerance: AbsoluteTolerance) -> None:
        calls.append(tolerance)
        set_absolute_tolerance(self, tolerance)

    monkeypatch.setattr(RoadrunnerSBMLModel, "_set_absolute_tolerance", spy)
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(
        sbml(VOLUME.replace("compartment C", "compartment C, U"))
    )
    # a membrane of sbmlutils has the size NaN
    doc.getModel().getCompartment("U").setSize(float("nan"))
    model = RoadrunnerSBMLModel(source=libsbml.writeSBMLToString(doc))
    volumes = model.r_loaded.model.getCompartmentInitVolumes()
    assert np.isnan(volumes[list(model.r_loaded.model.getCompartmentIds()).index("U")])
    simulator = Simulator(n_workers=1)
    simulation = Simulation(end=1, steps=2)
    simulator.run(model, simulation)
    calls.clear()
    simulator.run(model, simulation)
    simulator.run(model, simulation)
    assert calls == []


def test_the_tolerances_are_set_once_per_roadrunner_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A simulation does not set the tolerances again, a change of them does."""
    calls: list[AbsoluteTolerance] = []
    set_absolute_tolerance = RoadrunnerSBMLModel._set_absolute_tolerance

    def spy(self: RoadrunnerSBMLModel, tolerance: AbsoluteTolerance) -> None:
        calls.append(tolerance)
        set_absolute_tolerance(self, tolerance)

    monkeypatch.setattr(RoadrunnerSBMLModel, "_set_absolute_tolerance", spy)
    model = RoadrunnerSBMLModel(source=sbml())
    tolerance = AbsoluteTolerance(amount=1e-9, concentration=1e-8, other=1e-7)
    simulator = roadrunner_simulator(n_workers=1, absolute_tolerance=tolerance)
    simulation = Simulation(end=1, steps=2)
    calls.clear()
    simulator.simulate(model, simulation)
    expected = _vector(model)
    simulator.simulate(model, simulation)
    simulator.load(model)
    assert calls == [tolerance]
    # a change of the setting
    simulator.set_integrator_settings(absolute_tolerance=1e-6)
    simulator.simulate(model, simulation)
    assert calls == [tolerance, AbsoluteTolerance.of(1e-6)]
    assert set(_vector(model).values()) == {1e-6 * 2, 1e-6}
    # the tolerances of the integrator changed elsewhere
    simulator.set_integrator_settings(absolute_tolerance=tolerance)
    simulator.simulate(model, simulation)
    integrator = model.r_loaded.getIntegrator()
    integrator.setValue("absolute_tolerance", 1e-3)
    integrator.setValue("relative_tolerance", 1e-3)
    calls.clear()
    simulator.simulate(model, simulation)
    assert calls == [tolerance]
    assert _vector(model) == expected
    assert integrator.getValue("relative_tolerance") == 1e-10
    # a new instance of roadrunner, the model does not keep the old one alive
    old = weakref.ref(model.r_loaded)
    model.r = roadrunner.RoadRunner(model.r_loaded.getSBML())
    gc.collect()
    assert old() is None
    calls.clear()
    simulator.simulate(model, simulation)
    assert calls == [tolerance]
    assert _vector(model) == expected
    # another simulator with the same settings
    calls.clear()
    Simulator(n_workers=1, absolute_tolerance=tolerance).simulate(model, simulation)
    assert calls == []


def test_near_identical_output_times_simulate_once() -> None:
    """Times which collapse in the local time of a segment are merged (#261)."""
    minutes = RoadrunnerSBMLModel(source=sbml_minutes())
    minutes.set_selections(["time", "X"])
    sim = Simulation(
        start=-1000.0,
        end=10,
        changes=[Change(-995.0, {"k1": 2.0})],
        times=[-1000.0, 3.99999999999999, 4.0, 10],
    )
    res = Simulator(n_workers=1).simulate(minutes, sim)
    assert res["time"].tolist() == [-1000.0, 3.99999999999999, 10.0]


#: `X` grows with the rate 1
LINEAR = "model linear\n  var X = 0\n  X' = 1\nend"


def test_a_grid_before_a_change_sees_the_state_before_it() -> None:
    """A time of a grid before a reset of `X` at 2 is interpolated toward X = 2.

    The output had the time of the reset once, with the state after it, so
    the time 1 between the last step before the reset and the reset was
    interpolated toward 0 (0.676 instead of 1); the time of the reset sees
    the state after it, not the first step of the integrator after it.
    """
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml(LINEAR))
    simulation = Simulation(end=4, changes=[Change(2, {"X": 0.0})])
    grid = np.array([0.5, 1.0, 1.5, 2.0 - 1e-10, 2.0, 3.0])
    res = simulator.run(model, simulation, time=grid)
    np.testing.assert_allclose(
        res["X"].values, [0.5, 1.0, 1.5, 2.0 - 1e-10, 0.0, 1.0], rtol=1e-9
    )
    assert res["X"].values[4] == 0.0
    native = simulator.run(model, simulation)
    assert native.ds.attrs["changes"] == [2.0]
    np.testing.assert_array_equal(native.interpolate(grid)["X"].values, res["X"].values)


def test_a_grid_inside_a_chain_of_a_change_and_an_event() -> None:
    """A change at `2 - 1e-14` and a dose event at 2 are one jump at 2.

    The grid time 2 sees the state after the dose, also in a pool.
    """
    model = sbml(
        "model dose\n  var A = 0\n  var B = 1\n  k = 0.1\n  A' = -k * A\n"
        "  B' = -B\n  E: at (time >= 2.0): A = A + 10\nend"
    )
    simulation = Simulation(end=4, changes=[Change(2.0 - 1e-14, {"k": 0.2})])
    grid = np.array([1.0, 2.0, 3.0])
    expected = [0.0, 10.0, 10.0 * np.exp(-0.2)]
    for n_workers in (1, 2):
        simulator = Simulator(n_workers=n_workers)
        loaded = simulator.load(model)
        scan = Scan(simulation, [Dimension("b", values={"B": np.array([1.0, 2.0])})])
        res = simulator.run(loaded, scan, time=grid)
        np.testing.assert_allclose(res["A"].values, [expected] * 2, rtol=1e-5)


def test_the_time_of_a_change_twice_on_a_common_grid() -> None:
    """Output times at a change keep the layout of a grid, the time twice.

    A dimension with `at` changes every point at its time; simulations whose
    changes are at other times of the grid have the time of each twice.
    """
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml(LINEAR))
    res = simulator.run(
        model,
        Scan(
            Simulation(end=4, steps=4),
            [Dimension("reset", values={"X": np.array([0.0, 1.0])}, at=2.0)],
        ),
    )
    assert not res.ragged
    assert res["time"].values.tolist() == [0.0, 1.0, 2.0, 2.0, 3.0, 4.0]
    np.testing.assert_allclose(
        res["X"].values, [[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 3]], atol=1e-9
    )
    res = simulator.run(
        model,
        Scan(
            Simulation(end=4, steps=4),
            [
                Dimension(
                    "reset",
                    simulations={
                        "one": Simulation(
                            end=4, steps=4, changes=[Change(1, {"X": 0.0})]
                        ),
                        "three": Simulation(
                            end=4, steps=4, changes=[Change(3, {"X": 0.0})]
                        ),
                    },
                )
            ],
        ),
    )
    assert not res.ragged
    assert res["time"].values.tolist() == [0.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0]
    np.testing.assert_allclose(
        res["X"].values, [[0, 1, 0, 1, 2, 2, 3], [0, 1, 1, 2, 3, 0, 1]], atol=1e-9
    )


def test_the_common_grid_of_many_output_times_is_built_once_per_output() -> None:
    """Simulations whose output times differ only in their changes share a grid.

    The grid counts the times of every output once; counting every time in
    every output took seconds for a scan of regimens with 30000 steps.
    """
    model = RoadrunnerSBMLModel(source=sbml(LINEAR))
    steps, end = 30000, 30.0
    plans = {
        (s, 0): simulation_plan(
            model,
            Simulation(end=end, steps=steps, changes=[Change(dose, {"X": 0.0})]),
            model_changes=False,
        )
        for s, dose in enumerate((10.0, 15.0, 20.0))
    }
    grid, interpolate = simulator_module._grid(
        plans, {key: [] for key in plans}, None, model
    )
    assert interpolate
    assert grid is not None
    times = np.linspace(0.0, end, steps + 1)
    expected = np.sort(np.concatenate([times, [10.0, 15.0, 20.0]]))
    np.testing.assert_array_equal(grid, expected)


def test_the_points_of_a_chunk_are_written_through_a_slice() -> None:
    """`_at` gives a slice for consecutive points and the array otherwise.

    The points of a chunk are consecutive, so the run copies it into the cube
    as a contiguous block; an index array would scatter every write. A
    permutation spans the same range and must not be taken for it.
    """
    consecutive = _at(np.array([10, 11, 12]), 10)
    assert consecutive == slice(0, 3)
    assert _at(np.array([7]), 7) == slice(0, 1)
    for indices in (np.array([10, 12, 11]), np.array([10, 12, 14])):
        at = _at(indices, 10)
        assert not isinstance(at, slice)
        np.testing.assert_array_equal(at, indices - 10)
    empty = _at(np.array([], dtype=int), 0)
    assert not isinstance(empty, slice)
    # the slice and the array select the same points of an array
    target = np.arange(20.0)
    np.testing.assert_array_equal(target[consecutive], target[np.array([0, 1, 2])])


def test_a_chunk_writes_into_the_cube_of_a_run_in_this_process(
    model: RoadrunnerSBMLModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run in the calling process hands its chunks the cube to write into.

    The values of a point are then copied once, from its solution into the
    result, instead of into the chunk and from there into the cube.
    """
    taken: list[bool] = []
    run_chunk = simulator_module.run_chunk

    def recording(chunk: Any, loaded: Any, out: Any = None) -> Any:
        result = run_chunk(chunk, loaded, out)
        taken.append(out is not None and result.values is out)
        return result

    monkeypatch.setattr(simulator_module, "run_chunk", recording)
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("d", values={"k1": [0.1, 0.2, 0.3]})],
    )
    res = roadrunner_simulator(n_workers=1).run(model, scan)
    assert taken and all(taken)
    assert np.isfinite(res.ds["[A]"].values).all()


def test_a_chunk_of_a_pool_run_keeps_its_own_values(
    model: RoadrunnerSBMLModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker has no cube of the run, so it answers with its values.

    The destination is a view of the cube of the parent, which a worker
    process cannot write into.
    """
    offered: list[Any] = []
    assembly_destination = simulator_module._Assembly.destination

    def destination(self: Any, indices: np.ndarray) -> Any:
        out = assembly_destination(self, indices)
        offered.append(out)
        return out

    monkeypatch.setattr(simulator_module._Assembly, "destination", destination)
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("d", values={"k1": [0.1, 0.2, 0.3, 0.4]})],
    )
    pooled = roadrunner_simulator(n_workers=2)
    res = pooled.run(pooled.load(model), scan)
    # a pool run never asks for one
    assert offered == []
    assert np.isfinite(res.ds["[A]"].values).all()


def _compiled_for_destination() -> Any:
    """Get a compiled scan of a grid, for the destination of an assembly."""
    model = RoadrunnerSBMLModel(source=sbml())
    model.set_selections(SEL)
    simulator = roadrunner_simulator(n_workers=1)
    loaded = simulator.load(model)
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("d", values={"k1": [0.1 * k for k in range(1, 7)]})],
    )
    return simulator._compile(loaded, scan, np.linspace(0.0, 1.0, 3))


def test_a_destination_is_only_offered_where_it_is_a_view() -> None:
    """`_Assembly.destination` gives a view of the cube or nothing.

    Indexing the cube with an array of positions gives a copy, which a chunk
    would write into and the run would throw away, so a chunk whose points
    are not a slice of the cube is given nothing and keeps its own values.
    """
    compiled = _compiled_for_destination()
    assembly = simulator_module._Assembly(compiled, range(6))
    consecutive = assembly.destination(np.array([2, 3, 4]))
    assert consecutive is not None
    assert consecutive.base is not None
    # it writes through to the cube
    consecutive[...] = 7.0
    assert (assembly._allocated()[:, 2:5, :] == 7.0).all()
    # a scattered chunk would not, so it is not offered one
    assert assembly.destination(np.array([0, 2, 4])) is None
    assert assembly.destination(np.array([4, 3, 2])) is None


def test_a_chunk_whose_points_all_failed_writes_the_rows_of_the_run(
    simulator: Simulator, capfd: pytest.CaptureFixture[str]
) -> None:
    """A chunk which packs nothing still fills its points of the cube.

    Its own rows are 0, since no point of it ran, while the cube has the rows
    of the run: the destination carries them, so the chunk writes `NaN` over
    the points it owns instead of a block of the wrong shape.
    """
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(
        Simulation(end=1, steps=4), [Dimension("rate", values={"k": [2.0, 2.0]})]
    )
    try:
        res = simulator.run(blowup, scan, on_error="flag", time=np.linspace(0, 1, 5))
    finally:
        _c_output(capfd)
    assert int(res["status"].sum()) == 2
    values = res.ds["[S]"].values
    assert values.shape[-1] == 5
    assert np.isnan(values).all()
