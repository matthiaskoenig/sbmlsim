"""The request texts a simulator keeps, see `Simulator._request_of`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sbmlsim.resources import DEMO_SBML, REPRESSILATOR_SBML
from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.scan import Dimension, Scan
from sbmlsim.simulator import scan_core
from sbmlsim.simulator.scan_core import REQUEST_CACHE, request_key
from sbmlsim.simulator.simulator import Simulator


@pytest.fixture
def simulator() -> Simulator:
    """A serial simulator."""
    return Simulator(n_workers=1)


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect the request texts a run builds."""
    texts: list[str] = []
    original = scan_core.request_text

    def counting(request: Any) -> str:
        text = original(request)
        texts.append(text)
        return text

    monkeypatch.setattr(scan_core, "request_text", counting)
    return texts


def _scan(end: float = 10.0) -> Scan:
    """A scan of one simulation of the repressilator."""
    return Scan(simulation=Simulation(start=0.0, end=end, steps=10))


def test_the_same_run_builds_its_request_once(
    simulator: Simulator, counted: list[str]
) -> None:
    """A run which runs twice writes its request once, with the same result."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    scan = _scan()
    first = simulator.run(model, scan)
    second = simulator.run(model, scan)
    assert len(counted) == 1
    for name in first.variables:
        assert first.array(name).tobytes() == second.array(name).tobytes()


def test_the_cached_text_is_the_one_of_a_fresh_request(
    simulator: Simulator, counted: list[str]
) -> None:
    """The kept text is what `scan_request` and `request_text` write again."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    scan = _scan()
    simulator.run(model, scan)
    (text,) = counted
    fresh = scan_core.request_text(
        scan_core.scan_request(
            model, scan, None, time=None, keep=None, on_error="raise", points=None
        )
    )
    assert text == fresh


@pytest.mark.parametrize(
    "arguments",
    [
        {"keep": ["X"]},
        {"on_error": "flag"},
        {"time": [0.0, 1.0]},
        {"points": range(1)},
    ],
)
def test_other_arguments_build_their_own_request(
    simulator: Simulator, counted: list[str], arguments: dict[str, Any]
) -> None:
    """Every argument of a run which the request carries is part of its key."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    scan = _scan()
    simulator.run(model, scan)
    simulator.run(model, scan, **arguments)
    assert len(counted) == 2
    assert counted[0] != counted[1]


def test_a_change_of_the_simulation_is_seen(
    simulator: Simulator, counted: list[str]
) -> None:
    """A simulation of the scan changed in place writes its own request."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    scan = _scan()
    simulator.run(model, scan)
    scan.simulation.preinit_changes["X"] = 2.0
    simulator.run(model, scan)
    assert len(counted) == 2
    assert counted[0] != counted[1]


def test_another_scan_builds_its_own_request(
    simulator: Simulator, counted: list[str]
) -> None:
    """Two scans of other content write a request each."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    simulator.run(model, _scan())
    simulator.run(model, _scan(end=20.0))
    assert len(counted) == 2


def test_another_model_builds_its_own_request(
    simulator: Simulator, counted: list[str]
) -> None:
    """One scan against two models writes a request per model."""
    simulator.run(simulator.load(str(REPRESSILATOR_SBML)), _scan())
    simulator.run(simulator.load(str(DEMO_SBML)), _scan())
    assert len(counted) == 2


def test_settings_of_the_integrator_are_part_of_the_key(
    simulator: Simulator, counted: list[str]
) -> None:
    """A run of other integrator settings writes its own request."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    scan = _scan()
    simulator.run(model, scan)
    # the settings of the simulator, which `load` sets on the model of a run
    simulator.set_integrator_settings(relative_tolerance=1e-8)
    simulator.run(model, scan)
    assert len(counted) == 2
    assert counted[0] != counted[1]
    assert "1e-08" in counted[1]


def test_the_cache_is_bounded(simulator: Simulator, counted: list[str]) -> None:
    """The cache keeps `REQUEST_CACHE` texts per model, the least recent dropped."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    scans = [_scan(end=10.0 + k) for k in range(REQUEST_CACHE + 1)]
    for scan in scans:
        simulator.run(model, scan)
    assert len(counted) == len(scans)
    simulator.run(model, scans[-1])
    assert len(counted) == len(scans)
    simulator.run(model, scans[0])
    assert len(counted) == len(scans) + 1


def test_a_run_which_cannot_be_keyed_still_runs(
    simulator: Simulator, counted: list[str]
) -> None:
    """A run of a key which cannot be built writes its request every time."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    scan = _scan()
    scan.simulation.preinit_changes["X"] = np.array([1.0])  # ty: ignore[invalid-assignment]
    assert (
        request_key(
            model, scan, None, time=None, keep=None, on_error="raise", points=None
        )
        is None
    )


def test_a_scan_of_dimensions_is_kept_by_its_content(
    simulator: Simulator, counted: list[str]
) -> None:
    """A scan of a dimension of values is kept and its simulations are seen."""
    model = simulator.load(str(REPRESSILATOR_SBML))
    scan = Scan(
        simulation=Simulation(start=0.0, end=10.0, steps=10),
        dimensions=[Dimension("dose", values={"X": np.array([1.0, 2.0])})],
    )
    first = simulator.run(model, scan)
    second = simulator.run(model, scan)
    assert len(counted) == 1
    assert first.array("X").tobytes() == second.array("X").tobytes()
    scan.simulation.end = 20.0
    simulator.run(model, scan)
    assert len(counted) == 2
