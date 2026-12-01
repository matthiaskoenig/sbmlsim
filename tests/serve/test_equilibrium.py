"""A panel which starts from a steady state and shifts its time, and a curve of points.

The demo `examples.panels.equilibrium` is a drug which inhibits the production
of a marker in steady state: its panel equilibrates every point in the
condition of its knobs (`PanelSimulation.steady_state`) and shifts the time of
the result (`PanelSimulation.time_shift`), and the curve of the amount
excreted at the end over a scan of the renal function is a curve of one point
per simulation (`LiveBinding.points`). The service answers the run of the
equilibrated `Simulation` the experiment declares, to the bit.
"""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

import sbmlsim.live
from examples.panels.equilibrium import (
    END,
    EQUILIBRIUM_PANEL,
    K_EL,
    K_SYN,
    PROJECT,
    RENAL,
    SHIFTED,
    STEADY_STATE,
    TIME_SHIFT,
    dose,
)
from sbmlsim.panel import (
    ExperimentFigure,
    LiveBinding,
    LiveFigure,
    Panel,
    PanelChange,
    PanelSimulation,
)
from sbmlsim.result import ScanResult
from sbmlsim.serve.app import create_app
from sbmlsim.serve.runner import ModelEntry, ModelRegistry, PanelRunner
from sbmlsim.simulation import Dimension, Formula, Scan, Simulation

#: the routes of the demo
BASE = "/api/models/equilibrium"
PANEL = f"{BASE}/panels/equilibrium"
FIGURE = f"{BASE}/figures/renal_figure"
#: the curves of the panel
CURVES = ("[C]", "[X]")


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Get a client of the service of the demo."""
    registry = ModelRegistry.of({"equilibrium": "examples.panels.equilibrium:PROJECT"})
    with TestClient(create_app(registry)) as client:
        yield client


def _direct(f_renal: float, **run: Any) -> ScanResult:
    """Run the equilibrated simulation of `shifted` at a renal function directly."""
    simulator = PROJECT.simulator.simulator(n_workers=1)
    model = simulator.load(PROJECT.variant_path("toy"))
    simulation = Simulation(
        start=0.0,
        end=END,
        preinit_changes={"f_renal": f_renal},
        changes=[dose()],
        presimulation=STEADY_STATE,
        time_shift=TIME_SHIFT,
    )
    return simulator.run(
        model, Scan(simulation), keep=list(CURVES), progress=False, **run
    )


def _served_equals_direct(served: dict[str, Any], f_renal: float) -> None:
    """Check that the curves of an answer are the direct run, by their bits."""
    result = _direct(f_renal)
    assert np.array_equal(
        np.asarray(served["x"], dtype=float),
        np.asarray(result.ds["time"].values, dtype=float),
    )
    for curve in CURVES:
        assert np.array_equal(
            np.asarray(served["curves"][curve][0], dtype=float),
            np.asarray(result.ds[curve].values, dtype=float),
        )


def test_a_panel_with_a_steady_state_starts_from_it(client: TestClient) -> None:
    """The marker starts from `k_syn / k_el` and the curves are the run of the experiment."""
    served = client.post(f"{PANEL}/simulate", json={"values": {}}).json()
    assert served["status"]["failed"] == []
    first = served["curves"]["[X]"][0][0]
    assert first == pytest.approx(K_SYN / K_EL, rel=1e-10)
    _served_equals_direct(served, 1.0)


def test_a_knob_of_the_condition_equilibrates_again(client: TestClient) -> None:
    """Half the renal function doubles the steady state the marker starts from."""
    served = client.post(f"{PANEL}/simulate", json={"values": {"f_renal": 0.5}}).json()
    first = served["curves"]["[X]"][0][0]
    assert first == pytest.approx(2 * K_SYN / K_EL, rel=1e-10)
    _served_equals_direct(served, 0.5)


def test_a_condition_without_a_steady_state_is_a_failed_point(
    client: TestClient,
) -> None:
    """Without a renal function the marker has no steady state: a failed point."""
    response = client.post(f"{PANEL}/simulate", json={"values": {"f_renal": 0.0}})
    assert response.status_code == 200
    served = response.json()
    assert served["status"]["failed"] == [0]
    for curve in CURVES:
        assert all(value is None for value in served["curves"][curve][0])


def test_the_shift_moves_the_x_and_not_the_changes(client: TestClient) -> None:
    """The x starts at the shift and the dose at 120 min is at 0, as two rows."""
    served = client.post(f"{PANEL}/simulate", json={"values": {}}).json()
    x = served["x"]
    assert x[0] == TIME_SHIFT
    assert x[-1] == END + TIME_SHIFT
    assert [time for time in x if time == 0.0] == [0.0, 0.0]
    assert 120.0 + TIME_SHIFT == 0.0


def _registry() -> ModelRegistry:
    """Get a registry of the demo, which checks nothing when it is built."""
    return ModelRegistry(
        {
            "equilibrium": ModelEntry(
                id="equilibrium", project=PROJECT, title=PROJECT.title
            )
        }
    )


def test_a_steady_state_is_part_of_the_key_of_a_run() -> None:
    """Two panels which differ only by their steady state share no run."""
    runner = PanelRunner(_registry())
    without = EQUILIBRIUM_PANEL.model_copy(
        update={"simulation": SHIFTED.model_copy(update={"steady_state": None})}
    )
    equilibrated = runner.run("equilibrium", EQUILIBRIUM_PANEL, {}, {})
    initial = runner.run("equilibrium", without, {}, {})
    assert runner._runs is not None
    assert len(runner._runs) == 2
    assert equilibrated.curves["[X]"][0][0] == pytest.approx(K_SYN / K_EL, rel=1e-10)
    assert initial.curves["[X]"][0][0] == 0.0


def test_x_max_is_checked_against_the_shifted_end() -> None:
    """The axis of a shifted simulation in hours ends at `(720 - 120) min`, 10 h."""
    runner = PanelRunner(_registry())
    entry = runner.registry.entry("equilibrium")
    hours = SHIFTED.model_copy(update={"x_unit": "hr"})

    def panel(x_max: float) -> Panel:
        return Panel.model_validate(
            {
                **EQUILIBRIUM_PANEL.model_dump(),
                "simulation": hours.model_dump(),
                "x_max": x_max,
            }
        )

    units = runner.units(entry, panel(10.0))
    assert units.x.text == "h"
    with pytest.raises(
        ValueError, match="beyond the end of its simulation, which is 10"
    ):
        runner.units(entry, panel(11.0))


#: the keys of the simulations of the points of the scan of the renal function
POINTS: tuple[str, ...] = tuple(f"task_renal[{k}]" for k in range(len(RENAL)))

#: the live figure of the scan of the renal function, declared by hand: the
#: amount excreted at the end over the renal function, one point per
#: simulation, each equilibrated in its own condition
RENAL_FIGURE: LiveFigure = LiveFigure(
    id="renal_figure",
    title="Excretion over the renal function",
    spec={
        "contract": "figure/1",
        "plots": [{"elements": [{"id": "excreted", "kind": "curve"}]}],
    },
    bindings=(
        LiveBinding(
            element="excreted", points=POINTS, at=END, x="f_renal", y="U", unit="mmol"
        ),
    ),
    simulations={
        key: PanelSimulation(
            end=END,
            output="steps",
            preinit={"f_renal": f_renal},
            changes=(PanelChange(time=120.0, target="A_gut", formula="A_gut + 10"),),
            steady_state=SHIFTED.steady_state,
        )
        for key, f_renal in zip(POINTS, RENAL, strict=True)
    },
)


@pytest.fixture
def figure_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Get a client of the demo which serves the live figure declared by hand."""
    monkeypatch.setattr(
        sbmlsim.live,
        "derive_live_figures",
        lambda *_: {RENAL_FIGURE.id: RENAL_FIGURE},
    )
    project = PROJECT.replace(
        live_figures={
            RENAL_FIGURE.id: ExperimentFigure(
                id=RENAL_FIGURE.id,
                title=RENAL_FIGURE.title,
                experiment="Equilibrium",
                figure="renal",
            )
        }
    )
    with TestClient(
        create_app(ModelRegistry.of_projects({"equilibrium": project}))
    ) as client:
        yield client


def test_a_curve_of_points_reads_the_row_of_its_time(
    figure_client: TestClient,
) -> None:
    """The amount excreted at the end is the observable `U_end` of the scan, to the bit."""
    response = figure_client.post(f"{FIGURE}/simulate", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["status"]["ok"]
    element = body["elements"]["excreted"]
    assert element["simulation"] is None
    assert element["points"] == list(POINTS)
    assert element["x"] == list(RENAL)
    assert element["unit"] == "mmol"
    simulator = PROJECT.simulator.simulator(n_workers=1)
    model = simulator.load(PROJECT.variant_path("toy"))
    scan = Scan(
        Simulation(start=0.0, end=END, changes=[dose()], presimulation=STEADY_STATE),
        [Dimension("dim_renal", values={"f_renal": list(RENAL)})],
    )
    result = simulator.run(
        model,
        scan,
        observables=[Formula("U_end", f"at(U, {END:g})", unit="mmol")],
        progress=False,
    )
    expected = np.asarray(result.ds["U_end"].values, dtype=float)
    assert len(element["y"]) == len(RENAL)
    assert np.array_equal(np.asarray(element["y"], dtype=float), expected)


def test_a_point_without_the_row_of_its_time_is_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A point whose run has no row of the time of the binding is `null`."""
    binding = RENAL_FIGURE.bindings[0].model_copy(update={"at": 719.5})
    figure = RENAL_FIGURE.model_copy(update={"bindings": (binding,)})
    monkeypatch.setattr(
        sbmlsim.live, "derive_live_figures", lambda *_: {figure.id: figure}
    )
    project = PROJECT.replace(
        live_figures={
            figure.id: ExperimentFigure(
                id=figure.id,
                title=figure.title,
                experiment="Equilibrium",
                figure="renal",
            )
        }
    )
    with TestClient(
        create_app(ModelRegistry.of_projects({"equilibrium": project}))
    ) as client:
        element = client.post(f"{FIGURE}/simulate", json={}).json()["elements"][
            "excreted"
        ]
    assert element["x"] == [None] * len(RENAL)
    assert element["y"] == [None] * len(RENAL)


def test_a_grid_of_the_condition_equilibrates_every_point() -> None:
    """A grid over the renal function is the requests of its points, a failed one `NaN`."""
    runner = PanelRunner(_registry(), max_run_bytes=0)
    simulation = SHIFTED.model_copy(update={"output": "grid", "points": 72})
    panel = EQUILIBRIUM_PANEL.model_copy(update={"simulation": simulation})
    grid = runner.run("equilibrium", panel, {}, {"f_renal": [0.0, 0.5, 1.0]})
    assert grid.failed == (0,)
    # the dose at 120 min is at 0, its two rows
    assert grid.x[0] == TIME_SHIFT
    assert [time for time in grid.x if time == 0.0] == [0.0, 0.0]
    for curve in CURVES:
        assert all(np.isnan(value) for value in grid.curves[curve][0])
    for k, f_renal in ((1, 0.5), (2, 1.0)):
        alone = runner.run("equilibrium", panel, {"f_renal": f_renal}, {})
        assert alone.x == grid.x
        for curve in CURVES:
            assert alone.curves[curve][0] == grid.curves[curve][k]


def test_a_shifted_grid_is_the_grid_of_the_shifted_time() -> None:
    """The output `grid` of a shifted simulation is its grid shifted, to the bit."""
    runner = PanelRunner(_registry())
    simulation = PanelSimulation(
        end=END,
        points=72,
        steady_state=SHIFTED.steady_state,
        time_shift=TIME_SHIFT,
    )
    panel = EQUILIBRIUM_PANEL.model_copy(update={"simulation": simulation})
    served = runner.run("equilibrium", panel, {}, {})
    grid = np.linspace(0.0, END, 73) + TIME_SHIFT
    assert np.array_equal(np.asarray(served.x), grid)
    simulator = PROJECT.simulator.simulator(n_workers=1)
    model = simulator.load(PROJECT.variant_path("toy"))
    result = simulator.run(
        model,
        Scan(
            Simulation(
                start=0.0,
                end=END,
                preinit_changes={"f_renal": 1.0},
                presimulation=STEADY_STATE,
                times=np.linspace(0.0, END, 73).tolist(),
                time_shift=TIME_SHIFT,
            )
        ),
        time=grid,
        keep=list(CURVES),
        progress=False,
    )
    for curve in CURVES:
        assert np.array_equal(
            np.asarray(served.curves[curve][0]),
            np.asarray(result.ds[curve].values, dtype=float),
        )
    assert served.curves["[X]"][0][0] == pytest.approx(K_SYN / K_EL, rel=1e-10)
