"""A scan gives the same result serially and in the pool."""

import ctypes
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ALL_COMPLETED, wait
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import sbmlsim.simulator.simulator as simulator_module
from sbmlsim import cgroup, parallel
from sbmlsim.model import RoadrunnerSBMLModel
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.simulation import Change, Dimension, Scan, Simulation
from sbmlsim.simulator import IntegratorSettings, ScanError, shared
from sbmlsim.simulator.shared import SharedArray
from sbmlsim.simulator.worker import ModelSpec, run_chunk_in_worker
from tests.simulator.models import (
    BLOWUP,
    OTHER_BODY_WEIGHT,
    PROBE,
    VOLUME,
    VOLUME_OF_A_RULE,
    roadrunner_model,
    roadrunner_simulator,
    sbml,
)

SEL = ["time", "[A]", "[B]", "X", "k1"]


def _model() -> RoadrunnerSBMLModel:
    model = RoadrunnerSBMLModel(source=sbml())
    model.set_selections(SEL)
    return model


def _scan() -> Scan:
    """Twelve points with the steps of the integrator, a change and a value at a time."""
    return Scan(
        Simulation(end=2, changes=[Change(1.0, {"[A]": 2.0})]),
        [
            Dimension("a", values={"b0": [0.5, 1.0, 2.0]}),
            Dimension("b", values={"k2": [0.1, 0.2, 0.4, 0.8]}, at=0.5),
        ],
    )


def _c_output(capfd: pytest.CaptureFixture[str]) -> str:
    """Take the output of C of the calling process, see test_simulator."""
    if sys.platform != "win32":
        ctypes.CDLL(None).fflush(None)
    captured = capfd.readouterr()
    return captured.out + captured.err


def _pools() -> list[int]:
    """Get the sizes of the kept pools."""
    return sorted(parallel._POOLS)


def _chunk_sizes(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """Record the number of points of every chunk of every run."""
    sizes: list[list[int]] = []
    chunks = simulator_module._Compiled.chunks

    def recording(
        self: Any,
        workers: int,
        on_error: Any,
        block: Any = None,
        most: int = simulator_module.MAX_CHUNK,
    ) -> Any:
        result = chunks(self, workers, on_error, block, most)
        sizes.append([len(chunk.indices) for chunk in result])
        return result

    monkeypatch.setattr(simulator_module._Compiled, "chunks", recording)
    return sizes


def test_the_size_of_a_chunk() -> None:
    """Four chunks per worker, of at most `MAX_CHUNK` points and of at least one."""
    assert simulator_module._chunk_size(12, 1) == 3
    assert simulator_module._chunk_size(12, 2) == 2
    assert simulator_module._chunk_size(12, 4) == 1
    assert simulator_module._chunk_size(1, 8) == 1
    assert simulator_module._chunk_size(0, 1) == 1
    assert simulator_module._chunk_size(10**6, 1) == simulator_module.MAX_CHUNK
    assert simulator_module._chunk_size(10**6, 1, 250) == 250


@pytest.mark.parametrize("n_workers", [1, 2, 4])
@pytest.mark.parametrize("points", [1, 12])
def test_the_result_does_not_depend_on_the_workers(
    n_workers: int, points: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunks of one point and one chunk of every point give the serial result."""
    serial = roadrunner_simulator(n_workers=1).run(_model(), _scan())
    monkeypatch.setattr(
        simulator_module, "_chunk_size", lambda n, workers, most: points
    )
    sizes = _chunk_sizes(monkeypatch)
    pooled = roadrunner_simulator(n_workers=n_workers).run(_model(), _scan())
    assert sizes == [[points] * (12 // points)]
    assert _pools() == ([n_workers] if n_workers > 1 else [])
    xr.testing.assert_identical(pooled.ds, serial.ds)


def test_serial_runs_on_one_model_give_the_result_of_the_pool() -> None:
    """A run after a run of other volumes is the result of the pool, bitwise (#292)."""
    model = RoadrunnerSBMLModel(source=sbml(VOLUME))
    model.set_selections(["time", "[A]"])
    scan = Scan(
        Simulation(end=10, steps=20),
        [Dimension("scale", values={"f": [3.0, 100.0]})],
    )
    settings: dict[str, Any] = {"absolute_tolerance": 1e-6, "relative_tolerance": 1e-6}
    serial = roadrunner_simulator(n_workers=1, **settings)
    first = serial.run(model, scan)
    second = serial.run(model, scan)
    pooled = roadrunner_simulator(n_workers=2, **settings).run(model, scan)
    assert _pools() == [2]
    xr.testing.assert_identical(second.ds, first.ds)
    xr.testing.assert_identical(pooled.ds, first.ds)


def test_chunks_of_several_points_give_every_point_alone() -> None:
    """A pool whose chunks hold several points gives every point alone, bitwise (#303).

    Sixteen points on two workers are chunks of two, each the point after a
    point of another body weight on the model of the worker.
    """
    simulation = Simulation(end=10, steps=20)
    values = [OTHER_BODY_WEIGHT, 75.0] * 8

    def run(body_weights: list[float], workers: int) -> np.ndarray:
        model = RoadrunnerSBMLModel(source=sbml(VOLUME_OF_A_RULE))
        model.set_selections(["time", "S"])
        scan = Scan(simulation, [Dimension("bw", values={"BW": body_weights})])
        return np.asarray(
            roadrunner_simulator(n_workers=workers).run(model, scan)["S"].values
        )

    pooled = run(values, workers=2)
    assert _pools() == [2]
    alone = {value: run([value], workers=1)[0] for value in set(values)}
    for k, value in enumerate(values):
        np.testing.assert_array_equal(pooled[k], alone[value])


def test_a_scan_over_models_in_the_pool(tmp_path: Path) -> None:
    slow = tmp_path / "slow.xml"
    slow.write_text(sbml(PROBE.replace("k1 = 0.8", "k1 = 0.1")), encoding="utf-8")
    scan = Scan(
        Simulation(end=1, steps=4),
        [
            Dimension("model", models={"fast": _model(), "slow": slow}),
            Dimension("d", values={"b0": [1.0, 2.0]}),
        ],
    )
    serial = roadrunner_simulator(n_workers=1).run(None, scan)
    pooled = roadrunner_simulator(n_workers=2).run(None, scan)
    assert _pools() == [2]
    xr.testing.assert_identical(pooled.ds, serial.ds)
    # the models differ, the pool did not run one model for both
    a = pooled["[A]"].values
    assert not np.allclose(a[0], a[1])


def test_a_failed_point_is_flagged_in_the_pool(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(simulator_module, "MAX_CHUNK", 1)
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(
        Simulation(end=1, steps=4),
        [Dimension("rate", values={"k": [0.1, 2.0, 0.2, 0.3]})],
    )
    try:
        serial = roadrunner_simulator(n_workers=1).run(blowup, scan, on_error="flag")
    finally:
        _c_output(capfd)
    caplog.clear()
    pooled = roadrunner_simulator(n_workers=2).run(blowup, scan, on_error="flag")
    assert _pools() == [2]
    assert pooled["status"].values.tolist() == [0, 1, 0, 0]
    assert np.isnan(pooled["S"].values[1]).all()
    assert np.isfinite(pooled["S"].values[[0, 2, 3]]).all()
    xr.testing.assert_identical(pooled.ds, serial.ds)
    assert pooled.ds.attrs["errors"][0].startswith("rate=1, k=2.0: RuntimeError")
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "1 of 4 points of the scan failed" in warnings[0].getMessage()
    # the parent integrated nothing; the workers write to the streams of the
    # forkserver, which `capfd` does not capture, see test_ctrl_c_in_a_terminal
    assert "cvodes" not in _c_output(capfd)


def test_a_failed_point_raises_in_the_pool() -> None:
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    scan = Scan(
        Simulation(end=1, steps=4), [Dimension("rate", values={"k": [0.1, 2.0]})]
    )
    with pytest.raises(ScanError, match=r"The point rate=1, k=2\.0 of the scan"):
        roadrunner_simulator(n_workers=2).run(blowup, scan)
    # the pool is fine after a point failed and runs the next scan
    assert 2 in parallel._POOLS
    res = roadrunner_simulator(n_workers=2).run(blowup, scan, on_error="flag")
    assert res["status"].values.tolist() == [0, 1]


def test_the_first_failed_point_raises_in_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunks of one point finish in any order, the error is the first in the scan."""
    monkeypatch.setattr(simulator_module, "MAX_CHUNK", 1)
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    rates = [0.1, 0.2, 3.0, 0.3, 2.0, 4.0, 0.4, 5.0]
    scan = Scan(Simulation(end=1, steps=4), [Dimension("rate", values={"k": rates})])
    for _ in range(3):
        with pytest.raises(ScanError, match=r"The point rate=2, k=3\.0 of the scan"):
            roadrunner_simulator(n_workers=4).run(blowup, scan)
        assert _pools() == [4]


def test_the_errors_are_in_the_order_of_the_scan_in_the_pool(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(simulator_module, "MAX_CHUNK", 1)
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    rates = [0.1, 0.2, 3.0, 0.3, 2.0, 4.0, 0.4, 5.0]
    scan = Scan(Simulation(end=1, steps=4), [Dimension("rate", values={"k": rates})])
    try:
        serial = roadrunner_simulator(n_workers=1).run(blowup, scan, on_error="flag")
    finally:
        _c_output(capfd)
    pooled = roadrunner_simulator(n_workers=4).run(blowup, scan, on_error="flag")
    assert _pools() == [4]
    assert pooled["status"].values.tolist() == [0, 0, 1, 0, 1, 1, 0, 1]
    labels = [error.split(",")[0] for error in pooled.ds.attrs["errors"]]
    assert labels == ["rate=2", "rate=4", "rate=5", "rate=7"]
    xr.testing.assert_identical(pooled.ds, serial.ds)


def _worker_tolerances(spec: ModelSpec) -> list[float]:
    """Get the absolute tolerances of the model a worker keeps."""
    model = roadrunner_model(parallel.worker_cache(("model", spec.key), spec.load))
    vector = model.r_loaded.getIntegrator().getAbsoluteToleranceVector()
    return [float(v) for v in vector]


def test_the_tolerances_reach_the_workers() -> None:
    tolerance = AbsoluteTolerance(
        amount=1e-12, concentration=1e-9, other=1e-8, ids={"A": 1e-14}
    )
    simulator = roadrunner_simulator(n_workers=2, absolute_tolerance=tolerance)
    model = roadrunner_model(simulator.load(_model()))
    expected = [
        float(v) for v in model.r_loaded.getIntegrator().getAbsoluteToleranceVector()
    ]
    # the override by id is part of the vector which the worker gets; A is a
    # species of concentration in C = 2, whose tolerance is the concentration
    # tolerance times the volume (2e-9), but an override is an amount
    tolerances = dict(zip(model.state_ids(), expected, strict=True))
    assert tolerances == pytest.approx({"A": 1e-14, "B": 2e-9, "X": 1e-12}, abs=0)
    spec = ModelSpec.of(model)
    assert parallel.pool(2).submit(_worker_tolerances, spec).result() == expected


def test_every_model_of_a_dimension_gets_the_tolerances(tmp_path: Path) -> None:
    """Each model of a dimension of models has its own vector, the same in a worker."""
    slow = tmp_path / "slow.xml"
    slow.write_text(sbml(PROBE.replace("k1 = 0.8", "k1 = 0.1")), encoding="utf-8")
    tolerance = AbsoluteTolerance(amount=1e-12, concentration=1e-9, ids={"A": 1e-14})
    simulator = roadrunner_simulator(n_workers=2, absolute_tolerance=tolerance)
    scan = Scan(
        Simulation(end=1, steps=2),
        [Dimension("model", models={"fast": _model(), "slow": slow})],
    )
    models, _ = simulator._models(None, scan)
    for model in map(roadrunner_model, models):
        assert model.absolute_tolerance == tolerance
        ids = model.state_ids()
        vector = [
            float(v)
            for v in model.r_loaded.getIntegrator().getAbsoluteToleranceVector()
        ]
        spec = ModelSpec.of(model)
        assert parallel.pool(2).submit(_worker_tolerances, spec).result() == vector
        assert len(ids) == len(vector)


def test_a_kept_pool_runs_other_settings_with_them() -> None:
    """The workers keep their models per settings, a second run does not reuse them."""
    results = []
    cases: tuple[IntegratorSettings, ...] = (
        {},
        {"absolute_tolerance": 1e-4, "relative_tolerance": 1e-4},
    )
    for settings in cases:
        serial = roadrunner_simulator(n_workers=1, **settings).run(_model(), _scan())
        pooled = roadrunner_simulator(n_workers=2, **settings).run(_model(), _scan())
        assert _pools() == [2]
        xr.testing.assert_identical(pooled.ds, serial.ds)
        results.append(pooled)
    assert not results[0]["[A]"].equals(results[1]["[A]"])


def _model_with_steps(how: str) -> RoadrunnerSBMLModel:
    """Get the probe model whose integrator takes at most three steps."""
    if how == "constructor":
        model = RoadrunnerSBMLModel(source=sbml(), settings={"maximum_num_steps": 3})
        model.set_selections(SEL)
    else:
        model = _model()
        model.set_integrator_settings(maximum_num_steps=3)
    return model


@pytest.mark.parametrize("how", ["constructor", "setter"])
def test_the_settings_of_the_model_reach_the_workers(
    how: str, capfd: pytest.CaptureFixture[str]
) -> None:
    """A setting of the model, not of the simulator, holds in the pool as well.

    Three points need more than three steps of the integrator and fail
    serially; in the pool they fail only if the workers have the setting.
    """
    scan = Scan(
        Simulation(end=10, steps=4),
        [Dimension("d", values={"k2": [0.1, 0.2, 0.4, 0.8]})],
    )
    try:
        serial = roadrunner_simulator(n_workers=1).run(
            _model_with_steps(how), scan, on_error="flag"
        )
    finally:
        _c_output(capfd)
    pooled = roadrunner_simulator(n_workers=2).run(
        _model_with_steps(how), scan, on_error="flag"
    )
    assert _pools() == [2]
    assert serial["status"].values.tolist() == [1, 1, 1, 0]
    xr.testing.assert_identical(pooled.ds, serial.ds)


def test_an_unknown_setting_raises_before_a_pool_starts() -> None:
    with pytest.raises(ValueError, match="no settings"):
        roadrunner_simulator(n_workers=2, nope=1.0).run(_model(), _scan())
    assert parallel._POOLS == {}


def test_a_late_change_agrees_in_the_pool_and_does_not_warn(
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The serial run prints no "t + h = t", the run in the pool agrees on values.

    The workers write to the streams of the forkserver, which `capfd` does not
    capture; that they are silent is tested in test_ctrl_c_in_a_terminal.
    """
    scan = Scan(
        Simulation(end=2e5, changes=[Change(1.5e5, {"[A]": 2.0})], steps=20),
        [Dimension("d", values={"k2": [0.1, 0.2, 0.4, 0.8]})],
    )
    _c_output(capfd)
    serial = roadrunner_simulator(n_workers=1).run(_model(), scan)
    assert "t + h = t" not in _c_output(capfd)
    pooled = roadrunner_simulator(n_workers=4).run(_model(), scan)
    assert _pools() == [4]
    xr.testing.assert_identical(pooled.ds, serial.ds)


def test_an_interrupted_run_stops_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[Any] = []

    def interrupt(*args: Any, **kwargs: Any) -> Any:
        # Ctrl-C while the run waits for its chunks
        executor = parallel._POOLS[2]
        started.append((executor, list(executor._processes.values())))
        raise KeyboardInterrupt

    monkeypatch.setattr(simulator_module, "wait", interrupt)
    with pytest.raises(KeyboardInterrupt):
        roadrunner_simulator(n_workers=2).run(_model(), _scan())
    # the run had a pool, Ctrl-C stopped its workers and dropped it
    executor, processes = started[0]
    assert processes
    assert not any(process.is_alive() for process in processes)
    assert parallel._POOLS == {}
    monkeypatch.undo()
    serial = roadrunner_simulator(n_workers=1).run(_model(), _scan())
    xr.testing.assert_identical(
        roadrunner_simulator(n_workers=2).run(_model(), _scan()).ds, serial.ds
    )
    # the next run started a new pool
    assert parallel._POOLS[2] is not executor


def test_none_runs_a_small_scan_serially(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_pool(n_workers: int) -> Any:
        raise AssertionError("a scan of 12 points started a pool")

    monkeypatch.setattr(parallel, "pool", no_pool)
    res = roadrunner_simulator().run(_model(), _scan())
    assert res["[A]"].shape[:2] == (3, 4)
    assert np.isfinite(res["[A]"].values[..., 0]).all()


def test_none_runs_a_scan_from_the_threshold_in_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serial = roadrunner_simulator(n_workers=1).run(_model(), _scan())
    monkeypatch.setattr(parallel, "POOL_THRESHOLD", 12)
    monkeypatch.setattr(cgroup, "available_cpus", lambda: 2)
    pooled = roadrunner_simulator().run(_model(), _scan())
    assert _pools() == [2]
    xr.testing.assert_identical(pooled.ds, serial.ds)


#: a script which runs scans in a kept pool of two workers and waits for
#: Ctrl-C, during a scan (`busy`) or between two scans (`idle`)
CTRL_C_SCRIPT = """
import sys
import time
from pathlib import Path

import numpy as np

from sbmlsim import events, parallel
from sbmlsim.model import RoadrunnerSBMLModel
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulator import Simulator


def scan(n, end):
    values = {"n": np.linspace(1.5, 4.0, n)}
    return Scan(Simulation(end=end, steps=10), [Dimension("dim_n", values=values)])


def main():
    mode, blowup_path, events_path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    model = RoadrunnerSBMLModel(source=REPRESSILATOR_SBML)
    model.set_selections(["time", "PX"])
    # the pool of workers is roadrunner's, sbmlsim-core runs on threads
    simulator = Simulator(engine="roadrunner", n_workers=2)
    expected = Simulator(engine="roadrunner", n_workers=1).run(model, scan(8, 10))
    simulator.run(model, scan(64, 10), progress=False)
    # a point which fails in a worker
    blowup = RoadrunnerSBMLModel(source=blowup_path)
    rates = Scan(Simulation(end=1, steps=4), [Dimension("rate", values={"k": [0.1, 2.0]})])
    flagged = simulator.run(blowup, rates, on_error="flag", progress=False)
    assert flagged["status"].values.tolist() == [0, 1]
    executor = parallel._POOLS[2]
    print("READY", flush=True)
    try:
        if mode == "busy":
            # every finished chunk is an event, which says the pool runs
            with events.recording(events_path):
                simulator.run(model, scan(20_000, 1000), progress=False)
        else:
            time.sleep(120)
    except KeyboardInterrupt:
        print("INTERRUPTED", flush=True)
    if mode == "busy":
        assert 2 not in parallel._POOLS
    else:
        assert parallel._POOLS[2] is executor and not parallel._dead(executor)
    result = simulator.run(model, scan(8, 10), progress=False)
    np.testing.assert_array_equal(result["PX"].values, expected["PX"].values)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
"""


def _wait_for_a_line(path: Path, timeout: float) -> None:
    """Wait until a file has a line.

    Raises:
        TimeoutError: if it has none within the timeout.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return
        time.sleep(0.05)
    raise TimeoutError(f"no line in {path} within {timeout} s")


def _group_ended(pgid: int, timeout: float) -> bool:
    """Wait until no process of a process group is left.

    macOS answers a signal to a group whose members are all zombies, i.e.
    processes which ended and were not reaped yet, with `EPERM` instead of
    `ESRCH`: no process of the group runs any more.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            if sys.platform == "darwin":
                return True
            raise
        time.sleep(0.1)
    return False


@pytest.mark.skipif(sys.platform == "win32", reason="a terminal of POSIX")
@pytest.mark.parametrize("mode", ["busy", "idle"])
def test_ctrl_c_in_a_terminal(mode: str, tmp_path: Path) -> None:
    """Ctrl-C reaches every process of the job: the parent handles it, the workers not.

    The script runs in its own session, as a job of a terminal, and SIGINT is
    sent to its process group, as a terminal does. A scan which runs stops its
    pool, an idle pool stays; the workers print nothing, neither a traceback
    nor the messages of SUNDIALS of the point which fails, and no process is
    left.
    """
    script = tmp_path / "ctrl_c.py"
    script.write_text(CTRL_C_SCRIPT, encoding="utf-8")
    blowup = tmp_path / "blowup.xml"
    blowup.write_text(sbml(BLOWUP), encoding="utf-8")
    events = tmp_path / "events.jsonl"
    process = subprocess.Popen(
        [sys.executable, str(script), mode, str(blowup), str(events)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "READY"
        if mode == "busy":
            # the scan of a busy pool runs for half a minute: Ctrl-C once its
            # pool runs, after its first chunk, and not while it is compiled,
            # whatever the load of the machine
            _wait_for_a_line(events, timeout=60.0)
        else:
            time.sleep(1.0)
        os.killpg(process.pid, signal.SIGINT)
        stdout, stderr = process.communicate(timeout=120)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
    # the warning of the parent is the only output, of the point which failed
    lines = stderr.splitlines()
    assert len(lines) == 1, stderr
    assert lines[0].startswith("1 of 2 points of the scan failed")
    assert stdout.split() == ["INTERRUPTED", "DONE"]
    assert process.returncode == 0
    assert _group_ended(process.pid, timeout=10.0)


#: a grid on which every point of the test models is above the threshold
LARGE_GRID = np.linspace(0, 1, 60_000)

needs_dev_shm = pytest.mark.skipif(
    sys.platform != "linux", reason="the segments are files of /dev/shm on linux"
)


def _segments(prefix: str) -> list[str]:
    """Get the segments of shared memory of a run of this prefix."""
    return sorted(path.name for path in Path("/dev/shm").glob(f"{prefix}*"))


def _prefixed(monkeypatch: pytest.MonkeyPatch) -> str:
    """Give the runs of a test a prefix of their segments of its own."""
    prefix = f"sbt{os.getpid()}x{time.monotonic_ns() % 10**6}_"
    monkeypatch.setattr(shared, "run_prefix", lambda: prefix)
    return prefix


def _received(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the names of the segments the parent receives."""
    names: list[str] = []
    receive = shared.receive

    def recording(array: SharedArray) -> np.ndarray:
        names.append(array.name)
        return receive(array)

    monkeypatch.setattr(shared, "receive", recording)
    return names


@pytest.mark.parametrize("output", ["grid", "steps"])
def test_a_large_result_arrives_in_shared_memory(
    output: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pool which hands its results over in shared memory gives the serial result."""
    if output == "grid":
        scan, grid = _scan(), LARGE_GRID * 2
    else:
        # ragged: the parent keeps the chunks until the last one arrived
        scan, grid = Scan(Simulation(end=2, steps=40_000), _scan().dimensions), None
    serial = roadrunner_simulator(n_workers=1).run(_model(), scan, time=grid)
    prefix = _prefixed(monkeypatch)
    names = _received(monkeypatch)
    pooled = roadrunner_simulator(n_workers=2).run(_model(), scan, time=grid)
    xr.testing.assert_identical(pooled.ds, serial.ds)
    if shared.supported():
        assert names
        assert all(name.startswith(prefix) for name in names)
    if sys.platform == "linux":
        assert _segments(prefix) == []


def test_a_small_result_is_pickled(monkeypatch: pytest.MonkeyPatch) -> None:
    names = _received(monkeypatch)
    serial = roadrunner_simulator(n_workers=1).run(_model(), _scan())
    pooled = roadrunner_simulator(n_workers=2).run(_model(), _scan())
    xr.testing.assert_identical(pooled.ds, serial.ds)
    assert names == []


def test_a_serial_run_uses_no_shared_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_segment(*args: Any) -> Any:
        raise AssertionError("a serial run shared an array")

    monkeypatch.setattr(shared, "share", no_segment)
    monkeypatch.setattr(shared, "run_prefix", no_segment)
    res = roadrunner_simulator(n_workers=1).run(_model(), _scan(), time=LARGE_GRID * 2)
    assert np.isfinite(res["[A]"].values).all()


def _share_and_die(spec: ModelSpec, chunk: Any, segment: str | None = None) -> Any:
    """Run a chunk into shared memory, then end the worker before it answers."""
    result = run_chunk_in_worker(spec, chunk, segment)
    if not isinstance(result.values, SharedArray):
        raise AssertionError("the result is not in shared memory")
    os._exit(1)


@needs_dev_shm
def test_no_segment_outlives_a_failed_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(simulator_module, "MAX_CHUNK", 1)
    prefix = _prefixed(monkeypatch)
    names = _received(monkeypatch)
    blowup = RoadrunnerSBMLModel(source=sbml(BLOWUP))
    rates = [0.1, 0.2, 3.0, 0.3, 2.0, 4.0, 0.4, 5.0]
    scan = Scan(Simulation(end=1), [Dimension("rate", values={"k": rates})])
    with pytest.raises(ScanError, match=r"The point rate=2, k=3\.0 of the scan"):
        roadrunner_simulator(n_workers=2).run(blowup, scan, time=LARGE_GRID)
    assert names
    assert _segments(prefix) == []


@needs_dev_shm
def test_no_segment_outlives_a_dead_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = _prefixed(monkeypatch)
    monkeypatch.setattr(simulator_module, "run_chunk_in_worker", _share_and_die)
    with pytest.raises(RuntimeError, match="A worker of the pool died"):
        roadrunner_simulator(n_workers=2).run(_model(), _scan(), time=LARGE_GRID * 2)
    assert _segments(prefix) == []


@needs_dev_shm
def test_no_segment_outlives_an_interrupted_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = _prefixed(monkeypatch)
    left: list[list[str]] = []

    def interrupt(futures: Any, return_when: Any = None) -> Any:
        # Ctrl-C after the pending chunks wrote their results
        wait(futures, return_when=ALL_COMPLETED)
        left.append(_segments(prefix))
        raise KeyboardInterrupt

    monkeypatch.setattr(simulator_module, "wait", interrupt)
    with pytest.raises(KeyboardInterrupt):
        roadrunner_simulator(n_workers=2).run(_model(), _scan(), time=LARGE_GRID * 2)
    assert left[0]
    assert _segments(prefix) == []
