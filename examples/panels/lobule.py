"""The map panel, the knob drawing and the live figure of a toy lobule.

The demo of the panels which a page shows besides the panels of curves,
served by `python -m sbmlsim.serve` and run by the tests of the service and
the end to end tests of sbmlsim-web:

    python -m sbmlsim.serve --model lobule=examples.panels.lobule:PROJECT

The model is the toy lobule of `examples.panels.lobule_model`, oxygen and ATP
along 20 zones from periportal to pericentral. The app has three pages:

- `map`: the map panel `lobule` (`MapPanel`), the 20 zones as the bands of a
  hexagon coloured by the oxygen and by the ATP of each zone, side by side and
  over one time slider, whose click on a zone shows the time courses of that
  zone, next to the panel `zones` of the oxygen in three zones; both share the
  knobs of the flow and of the oxygen of the inflow.
- `setup`: the drawing of the perfusion (`AppFigure`), whose pump opens the
  knob of the flow and whose oxygenator opens the knob of the inflow oxygen
  and prints its value beside it (`AppFigure.knobs`, `AppFigure.values`), a
  control panel over the map.
- `figures`: the live figure `flow_figure` (`ExperimentFigure`), the figure
  `flow` of the experiment `LobuleFlow`, the oxygen of the first and the last
  zone over a scan of the flow, whose uptake of oxygen doubles after an hour
  (a change of the simulation), with study data under it, which a page
  simulates at the oxygen of the inflow a reader sets.

The map panel and the live figure are declared in python and bound to the
project (`Project.maps`, `Project.live_figures`); a model package writes them
into the annotation of its SBML instead (`sbmlsim.panel_sbml.write_panels`).
"""

import math
from pathlib import Path
from typing import Final, override

import numpy as np
import pandas as pd

from examples.panels.lobule_model import MODEL_PATH, ZONES
from sbmlsim import Q
from sbmlsim.data import Data, DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.model import AbstractModel
from sbmlsim.panel import (
    App,
    AppFigure,
    AppPage,
    ColorScaleSpec,
    ExperimentFigure,
    Knob,
    MapGeometry,
    MapMark,
    MapPanel,
    MapReadout,
    PageScan,
    Panel,
    PanelCurve,
    PanelSimulation,
)
from sbmlsim.plot import Axis, Figure
from sbmlsim.project import Project
from sbmlsim.simulation import Change, Dimension, Scan, Simulation
from sbmlsim.task import Task

#: the radius of the hexagon of the lobule and of its central vein
RADIUS: Final = 1.0
CENTRAL_VEIN: Final = 0.12

#: the knob of the perfusate flow
FLOW: Final = Knob(
    id="flow",
    label="perfusate flow",
    icon="pump",
    target="Q",
    unit="ml/min",
    min=0.25,
    max=2.0,
    steps=8,
    default=1.0,
)
#: the knob of the oxygen of the inflow
O2_IN: Final = Knob(
    id="o2_in",
    label="inflow oxygen",
    icon="oxygen",
    target="O2_in",
    unit="mmol/l",
    min=0.05,
    max=0.4,
    steps=8,
    default=0.2,
)


#: the corners of the unit hexagon, at the angles k * 60 degrees: exact
#: halves and the correctly rounded root, since the cosine and sine of the C
#: library differ in the last bit between platforms, which would give the
#: payloads of the map panel other numbers on windows than on linux
_CORNERS: Final = (
    (1.0, 0.0),
    (0.5, math.sqrt(3.0) / 2),
    (-0.5, math.sqrt(3.0) / 2),
    (-1.0, 0.0),
    (-0.5, -math.sqrt(3.0) / 2),
    (0.5, -math.sqrt(3.0) / 2),
)


def _hexagon(radius: float) -> tuple[tuple[float, float], ...]:
    """Get the corners of a hexagon of a radius around the origin."""
    return tuple((radius * x, radius * y) for x, y in _CORNERS)


def lobule_geometry(zones: int = ZONES) -> MapGeometry:
    """Get the bands of a hexagon of a lobule, zone 1 outermost and the last innermost.

    Each zone is the band between two hexagons, its outer hexagon and its
    inner hexagon as a hole of the even-odd rule, of equal widths from the
    outline of the lobule to its central vein; the portal triads are marks at
    the corners and the central vein a mark at the centre.

    Args:
        zones: the number of zones.

    Returns:
        The geometry, the ids of the zones `z1` to `z<zones>`.
    """
    radii = np.linspace(RADIUS, CENTRAL_VEIN, zones + 1)
    return MapGeometry(
        rings=tuple(
            (_hexagon(float(radii[k])), _hexagon(float(radii[k + 1])))
            for k in range(zones)
        ),
        ids=tuple(f"z{k}" for k in range(1, zones + 1)),
        outline=(_hexagon(RADIUS), _hexagon(CENTRAL_VEIN)),
        marks=(
            *(MapMark(x=x, y=y, label="portal triad") for x, y in _hexagon(RADIUS)),
            MapMark(x=0.0, y=0.0, label="central vein"),
        ),
    )


#: the map panel of the oxygen and the ATP of the zones
LOBULE_MAP: Final = MapPanel(
    id="lobule",
    title="Oxygen and ATP along the lobule",
    subtitle="Where does the oxygen run out?",
    geometry=lobule_geometry(),
    readouts=(
        MapReadout(
            id="o2",
            label="oxygen",
            unit="mmol/l",
            targets=tuple(f"[O2_z{k}]" for k in range(1, ZONES + 1)),
        ),
        MapReadout(
            id="atp",
            label="ATP",
            unit="mmol/l",
            targets=tuple(f"[ATP_z{k}]" for k in range(1, ZONES + 1)),
            scale=ColorScaleSpec(name="magma", low=0.0, high=2.0),
        ),
    ),
    knobs=(FLOW, O2_IN),
    simulation=PanelSimulation(end=120.0, points=120),
    curves_of_zone=(
        PanelCurve(id="{target}", label="{readout}, {zone}", unit="mmol/l"),
    ),
)

#: the panel of the oxygen of three zones
ZONES_PANEL: Final = Panel(
    id="zones",
    title="Oxygen of three zones",
    subtitle="How fast does each zone settle?",
    y_label="oxygen",
    knobs=(FLOW, O2_IN),
    curves=tuple(
        PanelCurve(id=f"[O2_z{k}]", label=f"zone {k}", unit="mmol/l")
        for k in (1, 10, 20)
    ),
    simulation=PanelSimulation(end=120.0, points=120),
)


class LobuleFlow(SimulationExperiment):
    """The oxygen of the first and the last zone over a scan of the flow."""

    @override
    def datasets(self) -> dict[str, DataSet]:
        frame = pd.DataFrame(
            {
                "time": [20.0, 60.0, 120.0],
                "time_unit": "min",
                "O2": [0.03, 0.02, 0.02],
                "O2_sd": [0.005, 0.004, 0.004],
                "O2_unit": "mmol/l",
            }
        )
        return {"pericentral": DataSet.from_df(frame)}

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        return {"lobule": AbstractModel(source=MODEL_PATH)}

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        # the uptake of oxygen doubles after an hour, a change at its time
        warm = Change(times=Q(60, "min"), values={"vmax": Q(2.4e-5, "mmol/min")})
        return {
            "flows": Scan(
                Simulation(end=Q(2, "hr"), changes=[warm]),
                [Dimension("flow", values={"Q": Q([0.5, 1.0, 2.0], "ml/min")})],
            )
        }

    @override
    def tasks(self) -> dict[str, Task]:
        return {"task_flows": Task(model="lobule", simulation="flows")}

    @override
    def figures(self) -> dict[str, Figure]:
        figure = Figure(experiment=self, sid="flow", num_cols=2)
        first, last = figure.create_plots(
            xaxis=Axis("time", unit="min"), yaxis=Axis("oxygen", unit="µmol/l")
        )
        first.set_title("zone 1")
        last.set_title(f"zone {ZONES}")
        time = Data("time", task="task_flows")
        first.curve(x=time, y=Data("[O2_z1]", task="task_flows"), over="flow")
        last.curve(x=time, y=Data(f"[O2_z{ZONES}]", task="task_flows"), over="flow")
        last.curve(
            x=Data("time", dataset="pericentral"),
            y=Data("O2", dataset="pericentral"),
            yerr=Data("O2_sd", dataset="pericentral"),
            label="study",
            color="black",
        )
        return {"flow": figure}


#: the live figure of the scan of the flow
FLOW_FIGURE: Final = ExperimentFigure(
    id="flow_figure",
    title="Flow and oxygen",
    subtitle="How does the flow move the oxygen of the last zone?",
    experiment="LobuleFlow",
    figure="flow",
    knobs=(O2_IN,),
)

#: the drawing of the perfusion, its pump and oxygenator regions of knobs and
#: its liver a part which picks the map; its lines and texts are `currentColor`, the
#: colour of the text of the app, so it reads in a light and a dark scheme
SETUP_SVG: Final = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 120">'
    '<g data-k="pump"><circle cx="40" cy="60" r="22" fill="none" stroke="currentColor"/>'
    '<text x="40" y="100" text-anchor="middle" font-size="11" fill="currentColor">pump</text></g>'
    '<g data-k="oxygenator"><rect x="110" y="38" width="50" height="44" '
    'fill="none" stroke="currentColor"/>'
    '<text x="135" y="100" text-anchor="middle" font-size="11" fill="currentColor">oxygenator</text></g>'
    '<g data-k="liver"><path d="M220 40 h60 l10 20 l-10 20 h-60 l-10 -20 z" '
    'fill="none" stroke="currentColor"/>'
    '<text x="250" y="100" text-anchor="middle" font-size="11" fill="currentColor">liver</text></g>'
    '<path d="M62 60 H110 M160 60 H210" stroke="currentColor"/>'
    "</svg>"
)

#: the project of the toy lobule
PROJECT: Final = Project(
    name="lobule",
    title="Toy lobule",
    root=Path(__file__).parent,
    variants={"lobule": MODEL_PATH},
    experiments=[LobuleFlow],
    maps={LOBULE_MAP.id: LOBULE_MAP},
    live_figures={FLOW_FIGURE.id: FLOW_FIGURE},
    panels={ZONES_PANEL.id: ZONES_PANEL},
    app=App(
        title="Toy lobule",
        subtitle="oxygen and ATP along 20 zones of a perfused lobule",
        pages=(
            AppPage(
                id="map",
                title="Lobule",
                panels=("lobule", "zones"),
                # the flow over the three flows of the experiment, a legend
                # of three values, and the oxygen of the inflow over twelve
                # points of its range, a colour bar from eleven values
                scan=(
                    PageScan(knob="flow", values=(0.5, 1.0, 2.0)),
                    PageScan(knob="o2_in", points=12),
                ),
            ),
            AppPage(
                id="setup", title="Perfusion", panels=("lobule", "zones"), figure=True
            ),
            AppPage(id="figures", title="Figures", panels=("flow_figure",)),
        ),
        figure=AppFigure(
            svg=SETUP_SVG,
            title="Perfusion circuit",
            panels={"liver": ("lobule",)},
            knobs={"pump": ("flow",), "oxygenator": ("o2_in",)},
            values={"pump": "flow", "oxygenator": "o2_in"},
        ),
    ),
)
