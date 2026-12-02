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
from pathlib import Path
from typing import Any, override

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

import sbmlsim.live
from examples.panels.equilibrium import (
    DOSE_TIME,
    END,
    EQUILIBRIUM_PANEL,
    F_RENAL,
    FIGURES,
    K_EL,
    K_SYN,
    MODEL_PATH,
    PROJECT,
    RENAL,
    SHIFTED,
    STEADY_STATE,
    TIME_SHIFT,
    Equilibrium,
    dose,
)
from sbmlsim.data import Data
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.live import live_figures
from sbmlsim.model import AbstractModel
from sbmlsim.panel import (
    ContractError,
    ExperimentFigure,
    LiveFigure,
    Panel,
    PanelSimulation,
    PanelSteadyState,
    live_from_payload,
)
from sbmlsim.plot import Axis, Figure
from sbmlsim.result import ScanResult
from sbmlsim.serve.app import create_app
from sbmlsim.serve.runner import ModelEntry, ModelRegistry, PanelRunner
from sbmlsim.simulation import (
    PK,
    Dimension,
    Formula,
    Observable,
    Scan,
    Simulation,
    SteadyState,
)

#: the routes of the demo
BASE = "/api/models/equilibrium"
PANEL = f"{BASE}/panels/equilibrium"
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
    # the steps of a failed point are no rows: an empty x and an empty curve
    assert served["x"] == []
    for curve in CURVES:
        assert served["curves"][curve] == [[]]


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


@pytest.fixture(scope="module")
def experiment() -> SimulationExperiment:
    """Get the experiment of the demo, run with its results kept."""
    return _run(Equilibrium)


def _run(experiment_class: type[SimulationExperiment]) -> SimulationExperiment:
    """Run an experiment of the demo serially with the settings of its project."""
    simulator = PROJECT.simulator.simulator(n_workers=1)
    runner = PROJECT.experiment_runner(
        [experiment_class], simulator=simulator, on_error="raise"
    )
    experiment = runner.experiments[experiment_class.__name__]
    experiment.run(
        simulator,
        output_path=None,
        keep_results=True,
        figure_settings=PROJECT.figure_settings,
    )
    return experiment


def _derive(
    experiment_class: type[SimulationExperiment], figure: str, **kwargs: Any
) -> LiveFigure:
    """Derive a live figure of an experiment of the demo, on the variants of its project."""
    variants = {name: PROJECT.variant_path(name) for name in PROJECT.variants}
    return live_figures(
        _run(experiment_class),
        figures=[figure],
        variants=variants,
        figure_settings=PROJECT.figure_settings,
        **kwargs,
    )[figure]


def _static(
    experiment: SimulationExperiment, figure: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Get the x and the y of every curve of a static figure in the units of its axes."""
    from sbmlsim.data import to_quantity
    from sbmlsim.plot.plotting import Curve
    from sbmlsim.plot.resolve import figure_elements

    _, origins = figure_elements(
        experiment, experiment._figures[figure], settings=PROJECT.figure_settings
    )
    drawn: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for origin in origins:
        curve = origin.source
        if not isinstance(curve, Curve):
            continue
        axes = []
        for data, unit in ((curve.x, origin.x_unit), (curve.y, origin.y_unit)):
            array = data.get_data(experiment=experiment)
            # the line of the element, a point of every `over` dimension
            line = array.isel(
                {
                    dim: k
                    for dim, k in zip(curve.over, origin.index, strict=True)
                    if dim in array.dims
                }
            )
            quantity = to_quantity(line, experiment.ureg)
            if unit is not None:
                quantity = quantity.to(unit)
            values = np.asarray(quantity.magnitude, dtype=float).ravel()
            axes.append(values)
        drawn[origin.id] = (axes[0], axes[1])
    return drawn


@pytest.mark.parametrize("figure", list(FIGURES))
def test_a_live_figure_at_its_defaults_is_the_static_figure(
    client: TestClient, experiment: SimulationExperiment, figure: str
) -> None:
    """The service at the defaults draws the curves of the static figure, to the bit."""
    response = client.post(f"{BASE}/figures/{figure}/simulate", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["status"]["ok"]
    static = _static(experiment, figure)
    assert sorted(body["elements"]) == sorted(static)
    for element, (x, y) in static.items():
        served = body["elements"][element]
        assert np.array_equal(np.asarray(served["x"], dtype=float), x)
        assert np.array_equal(np.asarray(served["y"], dtype=float), y)


def test_a_curve_of_points_is_bound_to_the_simulation_of_every_point(
    client: TestClient,
) -> None:
    """The curves of the renal function read the end of the run of every point."""
    figure = live_from_payload(client.get(f"{BASE}/figures/renal").json())
    excreted, marker = figure.bindings
    for binding in figure.bindings:
        assert binding.simulation is None
        assert binding.points == POINTS
        assert binding.at == END
        assert binding.reads == ()
    assert (excreted.x, excreted.y, excreted.unit) == ("f_renal", "U", "millimole")
    assert (marker.x, marker.y) == ("f_renal", "[X]")
    for key, f_renal in zip(POINTS, RENAL, strict=True):
        simulation = figure.simulations[key]
        assert simulation.x_unit is None
        assert simulation.preinit["f_renal"] == f_renal
        assert simulation.steady_state == SHIFTED.steady_state
        assert simulation.time_shift == 0.0
    elements = client.post(f"{BASE}/figures/renal/simulate", json={}).json()["elements"]
    element = elements[excreted.element]
    assert element["simulation"] is None
    assert element["points"] == list(POINTS)
    assert element["x"] == list(RENAL)
    assert element["unit"] == "mmol"
    # the marker at the end falls with the renal function, in the order of
    # the points
    values = elements[marker.element]["y"]
    assert values == sorted(values, reverse=True)
    assert values[0] > 4 * values[-1]


def test_a_knob_of_the_condition_of_a_figure_equilibrates_again(
    client: TestClient,
) -> None:
    """The knob of the renal function of a figure starts the marker elsewhere."""
    figure = f"{BASE}/figures/timecourse/simulate"
    half = client.post(figure, json={"values": {"f_renal": 0.5}}).json()
    marker = next(
        element for element in half["elements"].values() if element["y"][0] > 1.0
    )
    assert marker["y"][0] == pytest.approx(2 * K_SYN / K_EL, rel=1e-10)


def test_a_steady_state_is_derived_with_its_criterion() -> None:
    """The simulation of `sim_shifted` starts from the steady state the experiment declares."""
    figure = _derive(Equilibrium, "timecourse")
    simulation = figure.simulations["task_shifted"]
    assert simulation.steady_state == PanelSteadyState(
        absolute_tolerance=1e-12, relative_tolerance=1e-10, max_time=1e8
    )
    assert simulation.time_shift == -120


class _OwnPreinit(Equilibrium):
    """`Equilibrium` whose steady state has a pre-initialization of its own."""

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        steady = SteadyState(preinit_changes={"f_renal": 2.0})
        return {
            **super().simulations(),
            "sim_shifted": Simulation(
                end=END, changes=[dose()], presimulation=steady, time_shift=TIME_SHIFT
            ),
        }


def test_a_steady_state_with_a_preinit_of_its_own_is_refused() -> None:
    with pytest.raises(ContractError, match=r"pre-initialization of its own.*f_renal"):
        _derive(_OwnPreinit, "timecourse")


class _AfterTheEnd(Equilibrium):
    """`Equilibrium` whose shifted simulation outputs the steady state after its end."""

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        return {
            **super().simulations(),
            "sim_shifted": Simulation(
                end=END, changes=[dose()], times=[0.0, 60.0, END, float("inf")]
            ),
        }


def test_a_steady_state_after_the_end_is_refused() -> None:
    with pytest.raises(ContractError, match=r"steady state after its end"):
        _derive(_AfterTheEnd, "timecourse")


class _NoRow(Equilibrium):
    """`Equilibrium` whose observable reads a time which is no row of a point."""

    @override
    def observables(self) -> dict[str, Observable]:
        return {
            **super().observables(),
            "U_end": Formula("U_end", "at(U, 700)", unit="mmol"),
        }


def test_a_reduction_which_is_no_row_is_refused() -> None:
    with pytest.raises(ContractError, match=r"at 700.*no row"):
        _derive(_NoRow, "renal")


class _Maximum(Equilibrium):
    """`Equilibrium` whose observable is the largest amount and no value at a time."""

    @override
    def observables(self) -> dict[str, Observable]:
        return {
            **super().observables(),
            "U_end": Formula("U_end", "max(U)", unit="mmol"),
        }


def test_a_reduction_other_than_at_is_refused() -> None:
    with pytest.raises(ContractError, match=r"'max'"):
        _derive(_Maximum, "renal")


class _OtherFile(Equilibrium):
    """`Equilibrium` of a copy of the model in another file, which names the variant `toy`."""

    #: the file of the copy, set by the test
    path: Path

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        return {"toy": AbstractModel(source=self.path)}

    @override
    def variant_of(self, simulation: str) -> str | None:
        return "toy"


def test_a_variant_named_by_the_experiment_is_the_file_of_its_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "other.xml"
    path.write_text(MODEL_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(_OtherFile, "path", path, raising=False)
    with pytest.raises(ContractError, match=r"other\.xml.*variant 'toy'") as raised:
        _derive(_OtherFile, "timecourse")
    # the file is in no variant, so the message says to declare it as one
    assert "which is no variant of the project: declare it" in str(raised.value)


def test_a_knob_of_a_scanned_target_is_refused() -> None:
    """The points of the scan set the renal function to different values."""
    with pytest.raises(ContractError, match=r"knob 'f_renal'.*different values"):
        _derive(Equilibrium, "renal", knobs=(F_RENAL,))


def _moved(figure: LiveFigure, at: float) -> LiveFigure:
    """Get a live figure whose curves of points are read at another time."""
    bindings = tuple(one.model_copy(update={"at": at}) for one in figure.bindings)
    return figure.model_copy(update={"bindings": bindings})


def test_a_point_without_the_row_of_its_time_is_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A point whose run has no row of the time of the binding is `null`."""
    derive = sbmlsim.live.derive_live_figures

    def moved(*args: Any, **kwargs: Any) -> dict[str, LiveFigure]:
        derived = derive(*args, **kwargs)
        return {
            key: _moved(one, 719.5) if key == "renal" else one
            for key, one in derived.items()
        }

    monkeypatch.setattr(sbmlsim.live, "derive_live_figures", moved)
    with TestClient(
        create_app(ModelRegistry.of_projects({"equilibrium": PROJECT}))
    ) as client:
        elements = client.post(f"{BASE}/figures/renal/simulate", json={}).json()[
            "elements"
        ]
    assert len(elements) == 2
    for element in elements.values():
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


class _TwoTimes(Equilibrium):
    """`Equilibrium` whose observable reads the amount at two times."""

    @override
    def observables(self) -> dict[str, Observable]:
        return {
            **super().observables(),
            "U_end": Formula("U_end", "at(U, 720) - at(U, 120)", unit="mmol"),
        }


def test_a_curve_of_points_at_two_times_is_refused() -> None:
    with pytest.raises(ContractError, match=r"at the times \[120\.0, 720\.0\]"):
        _derive(_TwoTimes, "renal")


#: the absorptions of the second dimension of the scans of two dimensions
KA: tuple[float, ...] = (0.02, 0.05)


class _TwoDimensions(Equilibrium):
    """`Equilibrium` whose renal scan is also one over the absorption.

    `RENAL_FIRST` orders the dimension of the renal function first, else last,
    and the figures `over` and `sel` draw the curves of points over the renal
    function per absorption and at the second absorption.
    """

    #: whether the dimension of the renal function is the first
    RENAL_FIRST: bool = True

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        renal = Dimension("dim_renal", values={"f_renal": list(RENAL)})
        ka = Dimension("dim_ka", values={"ka": list(KA)})
        dimensions = [renal, ka] if self.RENAL_FIRST else [ka, renal]
        simulation = Simulation(end=END, changes=[dose()], presimulation=STEADY_STATE)
        return {
            **super().simulations(),
            "sim_renal": Scan(simulation, dimensions),
        }

    @override
    def figures(self) -> dict[str, Figure]:
        f_renal = Data("dim_renal.f_renal", task="task_renal")
        over = Figure(experiment=self, sid="over")
        plot = over.create_plots(
            xaxis=Axis("renal function"), yaxis=Axis("marker", unit="mM")
        )[0]
        plot.curve(
            x=f_renal,
            y=Data("X_end", task="task_renal"),
            over=["dim_ka"],
            label="marker",
        )
        selected = Figure(experiment=self, sid="sel")
        plot = selected.create_plots(
            xaxis=Axis("renal function"), yaxis=Axis("excreted", unit="mmol")
        )[0]
        plot.curve(
            x=f_renal,
            y=Data("U_end", task="task_renal", sel={"dim_ka": 1}),
            label="excreted",
        )
        return {"over": over, "sel": selected}


class _RenalLast(_TwoDimensions):
    """`_TwoDimensions` with the dimension of the renal function last."""

    RENAL_FIRST = False


def _served(
    experiment_class: type[SimulationExperiment], figures: list[str]
) -> dict[str, dict[str, Any]]:
    """Get the answers of the service at the defaults of live figures of an experiment."""
    declared = {
        key: ExperimentFigure(
            id=key, title=key, experiment=experiment_class.__name__, figure=key
        )
        for key in figures
    }
    project = PROJECT.replace(
        experiments=[experiment_class], live_figures=declared, app=None
    )
    with TestClient(
        create_app(ModelRegistry.of_projects({"equilibrium": project}))
    ) as client:
        return {
            key: client.post(f"{BASE}/figures/{key}/simulate", json={}).json()
            for key in figures
        }


def _equals_static(
    experiment_class: type[SimulationExperiment], figures: list[str]
) -> dict[str, dict[str, Any]]:
    """Check that the service draws the static figures of an experiment, to the bit."""
    served = _served(experiment_class, figures)
    experiment = _run(experiment_class)
    for key in figures:
        assert served[key]["status"]["ok"]
        static = _static(experiment, key)
        assert sorted(served[key]["elements"]) == sorted(static)
        for element, (x, y) in static.items():
            drawn = served[key]["elements"][element]
            assert np.array_equal(np.asarray(drawn["x"], dtype=float), x)
            assert np.array_equal(np.asarray(drawn["y"], dtype=float), y)
    return served


@pytest.mark.parametrize("experiment_class", [_TwoDimensions, _RenalLast])
def test_a_curve_of_points_of_a_scan_of_two_dimensions_is_the_static_figure(
    experiment_class: type[_TwoDimensions],
) -> None:
    """A line per absorption (`over`) and a selected absorption (`sel`)."""
    _equals_static(experiment_class, ["over", "sel"])
    selected = _derive(experiment_class, "sel")
    (binding,) = selected.bindings
    shape = (len(RENAL), len(KA)) if experiment_class.RENAL_FIRST else None
    for k, key in enumerate(binding.points):
        position = (k, 1) if shape is not None else (1, k)
        dims = shape if shape is not None else (len(KA), len(RENAL))
        assert key == f"task_renal[{np.ravel_multi_index(position, dims)}]"
        simulation = selected.simulations[key]
        assert simulation.preinit["f_renal"] == RENAL[k]
        assert simulation.preinit["ka"] == KA[1]
    over = _derive(experiment_class, "over")
    assert [
        sorted({over.simulations[key].preinit["ka"] for key in binding.points})
        for binding in over.bindings
    ] == [[ka] for ka in KA]


class _AtTheDose(Equilibrium):
    """`Equilibrium` whose renal curves read the dose in the gut at its time.

    `SHIFT` shifts the time of the renal scan, so the dose is read at
    `DOSE_TIME + SHIFT`.
    """

    #: the shift of the time of the renal scan
    SHIFT: float = 0.0

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        simulation = Simulation(
            end=END,
            changes=[dose()],
            presimulation=STEADY_STATE,
            time_shift=self.SHIFT,
        )
        renal = Dimension("dim_renal", values={"f_renal": list(RENAL)})
        return {**super().simulations(), "sim_renal": Scan(simulation, [renal])}

    @override
    def observables(self) -> dict[str, Observable]:
        at = DOSE_TIME + self.SHIFT
        return {
            "U_end": Formula("U_end", f"at(A_gut, {at:g})", unit="mmol"),
            "X_end": Formula("X_end", f"at([X], {at:g})", unit="mM"),
        }


class _AtTheShiftedDose(_AtTheDose):
    """`_AtTheDose` with the time of the renal scan shifted to the dose at 0."""

    SHIFT = TIME_SHIFT


@pytest.mark.parametrize("experiment_class", [_AtTheDose, _AtTheShiftedDose])
def test_a_curve_of_points_at_a_change_reads_the_state_after_it(
    experiment_class: type[_AtTheDose],
) -> None:
    """Of the two rows of the dose the last: the dose of 10 mmol in the gut, not 0."""
    served = _equals_static(experiment_class, ["renal"])
    figure = _derive(experiment_class, "renal")
    assert {binding.at for binding in figure.bindings} == {
        DOSE_TIME + experiment_class.SHIFT
    }
    excreted = served["renal"]["elements"][figure.bindings[0].element]
    assert excreted["y"] == [10.0] * len(RENAL)


class _Refused(Equilibrium):
    """`Equilibrium` with a figure `probe` which cannot be derived, set by a test."""

    #: the figure `probe`, a function of the experiment
    probe: Any = None
    #: the observables over those of `Equilibrium`
    extra: dict[str, Observable] = {}  # noqa: RUF012

    @override
    def observables(self) -> dict[str, Observable]:
        return {**super().observables(), **self.extra}

    @override
    def figures(self) -> dict[str, Figure]:
        return {**super().figures(), "probe": type(self).probe(self)}


def _figure(
    experiment: SimulationExperiment,
    x: str,
    y: str,
    unit: str | None = None,
    **curve: Any,
) -> Figure:
    """Get a figure of one curve of the task of the renal scan."""
    figure = Figure(experiment=experiment, sid="probe")
    plot = figure.create_plots(xaxis=Axis("x"), yaxis=Axis("y", unit=unit))[0]
    plot.curve(x=Data(x, task="task_renal"), y=Data(y, task="task_renal"), **curve)
    return figure


#: the refusals of a curve of points: the observables, the figure and the
#: message
REFUSALS: dict[str, tuple[dict[str, Observable], Any, str]] = {
    "an at of a time which is no number": (
        {"U_t": Formula("U_t", "at(U, 720 + 0 * at(U, 720))", unit="mmol")},
        lambda e: _figure(e, "dim_renal.f_renal", "U_t", "mmol"),
        r"at\(U, 720 \+ 0 \* at\(U, 720\)\).*a time which is a number",
    ),
    "an at inside an at": (
        {"U_t": Formula("U_t", "at(U + at(U, 720), 720)", unit="mmol")},
        lambda e: _figure(e, "dim_renal.f_renal", "U_t", "mmol"),
        r"at\(U \+ at\(U, 720\), 720\)",
    ),
    "an observable of observables": (
        {"U_twice": Formula("U_twice", "2 * U_end", unit="mmol")},
        lambda e: _figure(e, "dim_renal.f_renal", "U_twice", "mmol"),
        r"reads the observables \['U_end'\]",
    ),
    "a coordinate which is no target": (
        {},
        lambda e: _figure(e, "dim_renal", "X_end", "mM"),
        r"coordinate 'dim_renal', which is no target the dimension 'dim_renal'",
    ),
    "a parameter of a PK observable": (
        {"pk": PK("pk", "[C]")},
        lambda e: _figure(e, "dim_renal.f_renal", "pk.cmax"),
        r"'pk\.cmax', a parameter of a PK observable",
    ),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_curve_of_points_which_cannot_be_derived_is_refused(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra, probe, message = REFUSALS[case]
    monkeypatch.setattr(_Refused, "extra", extra)
    monkeypatch.setattr(_Refused, "probe", probe)
    with pytest.raises(ContractError, match=message):
        _derive(_Refused, "probe")


class _InlineFile(Equilibrium):
    """`Equilibrium` of the model as inline SBML, which names the variant `toy`."""

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        return {"toy": AbstractModel(source=MODEL_PATH.read_text(encoding="utf-8"))}

    @override
    def variant_of(self, simulation: str) -> str | None:
        return "toy"


def test_a_variant_named_for_an_sbml_of_no_file_is_refused() -> None:
    with pytest.raises(ContractError, match=r"an SBML of no file.*variant 'toy'"):
        _derive(_InlineFile, "timecourse")


def test_a_figure_past_the_bounds_of_a_live_figure_names_its_experiment_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bound of `LiveFigure` is a `ContractError` of the figure, not of pydantic."""
    import sbmlsim.panel
    from sbmlsim.live import derive_live_figures
    from sbmlsim.panel import ContractError

    monkeypatch.setattr(sbmlsim.panel, "MAX_LIVE_SIMULATIONS", 1)
    with pytest.raises(ContractError) as raised:
        derive_live_figures(PROJECT, [FIGURES["renal"]])
    message = str(raised.value)
    assert f"of the model '{PROJECT.name}'" in message
    assert "of the experiment" in message
    assert "more than 1" in message
