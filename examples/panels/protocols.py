"""A protocol of medium changes and a converted readout on the toy lobule.

The demo of the changes of a formula, of a protocol of changes a reader picks
and of a readout of a map in a converted unit, served by
`python -m sbmlsim.serve` and run by the tests of the service:

    python -m sbmlsim.serve --model protocols=examples.panels.protocols:PROJECT

The model is the toy lobule of `examples.panels.lobule_model`. A medium change
replaces a fraction of the perfusate of every zone with fresh perfusate, the
oxygen of a zone `(1 - fraction)*[O2_z<k>] + fraction*O2_in`, a formula over
the state just before the change and the knob `fraction`
(`PanelChange.formula`), as the medium change of a reservoir of a machine
perfusion is. The choice knob `medium` is the protocol: no change, one change
at 60 min or two changes at 40 and 80 min, each change of the protocol of its
choice (`PanelChange.at`), so a reader picks a protocol as any value of a knob,
a scenario sets it and the page scans it. The map shows the oxygen of the zones
and the loss of ATP in percent of the ATP the zones start with, `100 * (1 -
[ATP] / 2 mM)`, a linear conversion of the readout (`MapReadout.conversion`),
in whose unit its colour bar and the curves of a clicked zone are.

The page `figure` is the live figure of the experiment `MediumChanges`, the
oxygen of the last zone under the three protocols with the medium changes as
formulas of its simulations, which a page simulates as the experiment does,
and two functions of its task data, the oxygen deficit of the last zone to the
first in percent, `1 - last / first`, and the gradient along the lobule,
`log10(last / first)`, which a live figure evaluates as the formulas of its
bindings (`LiveBinding`).
"""

from pathlib import Path
from typing import Final, override

from examples.panels.lobule import FLOW, lobule_geometry
from examples.panels.lobule_model import MODEL_PATH, ZONES
from sbmlsim import Q
from sbmlsim.data import Data
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.model import AbstractModel
from sbmlsim.panel import (
    App,
    AppPage,
    Choice,
    ColorScaleSpec,
    ExperimentFigure,
    Knob,
    LinearConversion,
    MapPanel,
    MapReadout,
    PageScan,
    Panel,
    PanelChange,
    PanelCurve,
    PanelSimulation,
    Scenario,
)
from sbmlsim.plot import Axis, Figure
from sbmlsim.project import Project
from sbmlsim.simulation import Change, Dimension, Scan, Simulation
from sbmlsim.task import Task

#: the times of the medium changes of every protocol, in min, by the value of
#: the choice of the knob `medium`
PROTOCOLS: Final[dict[float, tuple[float, ...]]] = {
    0.0: (),
    1.0: (60.0,),
    2.0: (40.0, 80.0),
}

#: the knob of the protocol of the medium changes
MEDIUM: Final = Knob(
    id="medium",
    label="medium change",
    kind="choice",
    choices=(
        Choice(label="none", value=0.0),
        Choice(label="at 60 min", value=1.0),
        Choice(label="at 40 and 80 min", value=2.0),
    ),
    default=0.0,
)

#: the knob of the fraction of the perfusate a medium change replaces
FRACTION: Final = Knob(
    id="fraction",
    label="replaced fraction",
    min=0.25,
    max=1.0,
    steps=4,
    default=0.5,
)

#: the fraction of the experiment, the default of the knob
FRACTION_OF_EXPERIMENT: Final = 0.5


def medium_change(fraction: str) -> dict[str, str]:
    """Get the values of a medium change of every zone, by the oxygen of the zone.

    Args:
        fraction: the fraction the change replaces, a number or the id of a
            knob, as the text of the formula reads it.

    Returns:
        The formula `(1 - f)*[O2_z<k>] + f*O2_in` of every zone.
    """
    return {
        f"[O2_z{k}]": f"(1 - {fraction})*[O2_z{k}] + {fraction}*O2_in"
        for k in range(1, ZONES + 1)
    }


#: the changes of the protocols, every change of the choice of its protocol
CHANGES: Final = tuple(
    PanelChange(time=time, target=target, formula=formula, at={"medium": choice})
    for choice, times in PROTOCOLS.items()
    for time in times
    for target, formula in medium_change("fraction").items()
)

#: the simulation of the panels: two hours, the medium changes of the protocol
SIMULATION: Final = PanelSimulation(end=120.0, points=120, changes=CHANGES)

#: the knobs of the panels
KNOBS: Final = (FLOW, MEDIUM, FRACTION)

#: the map panel of the oxygen and of the loss of ATP of the zones
PROTOCOL_MAP: Final = MapPanel(
    id="medium_map",
    title="Medium changes along the lobule",
    subtitle="How long does a medium change reach the last zone?",
    geometry=lobule_geometry(),
    readouts=(
        MapReadout(
            id="o2",
            label="oxygen",
            unit="mmol/l",
            targets=tuple(f"[O2_z{k}]" for k in range(1, ZONES + 1)),
        ),
        MapReadout(
            id="atp_loss",
            label="ATP loss",
            unit="%",
            targets=tuple(f"[ATP_z{k}]" for k in range(1, ZONES + 1)),
            # 100 * (1 - [ATP] / 2 mM), the percent of the ATP at the start
            conversion=LinearConversion(factor=-50.0, offset=100.0, unit="mmol/l"),
            scale=ColorScaleSpec(name="magma", low=0.0, high=30.0),
        ),
    ),
    knobs=KNOBS,
    simulation=SIMULATION,
    curves_of_zone=(PanelCurve(id="{target}", label="{readout}, {zone}"),),
)

#: the panel of the oxygen of three zones under the protocol
ZONES_PANEL: Final = Panel(
    id="medium_zones",
    title="Oxygen of three zones",
    subtitle="How does a medium change move the oxygen?",
    y_label="oxygen",
    knobs=KNOBS,
    curves=tuple(
        PanelCurve(id=f"[O2_z{k}]", label=f"zone {k}", unit="mmol/l")
        for k in (1, 10, 20)
    ),
    simulation=SIMULATION,
)


class MediumChanges(SimulationExperiment):
    """The oxygen of the last zone under the three protocols of medium changes."""

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        return {"lobule": AbstractModel(source=MODEL_PATH)}

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        values = medium_change(repr(FRACTION_OF_EXPERIMENT))
        protocols = {
            label: Simulation(
                end=Q(2, "hr"),
                changes=[Change(times=Q(time, "min"), values=values) for time in times],
            )
            for label, times in (
                ("none", PROTOCOLS[0.0]),
                ("one", PROTOCOLS[1.0]),
                ("two", PROTOCOLS[2.0]),
            )
        }
        return {
            "protocols": Scan(
                next(iter(protocols.values())),
                [Dimension("protocol", simulations=protocols)],
            )
        }

    @override
    def tasks(self) -> dict[str, Task]:
        return {"task_protocols": Task(model="lobule", simulation="protocols")}

    @override
    def figures(self) -> dict[str, Figure]:
        figure = Figure(experiment=self, sid="medium", num_cols=3)
        oxygen, deficit, gradient = figure.create_plots(
            xaxis=Axis("time", unit="min"), legend=True
        )
        oxygen.set_title(f"zone {ZONES}")
        oxygen.set_yaxis("oxygen", unit="µmol/l")
        deficit.set_title(f"oxygen deficit of zone {ZONES} to zone 1")
        deficit.set_yaxis("deficit", unit="%")
        gradient.set_title("gradient along the lobule")
        gradient.set_yaxis("log10 of the ratio of the last to the first zone")
        time = Data("time", task="task_protocols")
        last = Data(f"[O2_z{ZONES}]", task="task_protocols")
        first = Data("[O2_z1]", task="task_protocols")
        oxygen.curve(x=time, y=last, over="protocol")
        # functions of task data, which a live figure evaluates as formulas
        deficit.curve(
            x=time,
            y=Data(
                index="o2_deficit",
                function="1 - last / first",
                variables={"last": last, "first": first},
            ),
            over="protocol",
        )
        gradient.curve(
            x=time,
            y=Data(
                index="o2_gradient",
                function="log10(last / first)",
                variables={"last": last, "first": first},
            ),
            over="protocol",
        )
        return {"medium": figure}


#: the live figure of the protocols of the experiment
MEDIUM_FIGURE: Final = ExperimentFigure(
    id="medium_figure",
    title="Medium changes",
    subtitle="How does the oxygen of the last zone follow a medium change?",
    experiment="MediumChanges",
    figure="medium",
    knobs=(FLOW,),
)

#: the project of the protocols of the toy lobule
PROJECT: Final = Project(
    name="protocols",
    title="Medium changes of a toy lobule",
    root=Path(__file__).parent,
    variants={"lobule": MODEL_PATH},
    experiments=[MediumChanges],
    maps={PROTOCOL_MAP.id: PROTOCOL_MAP},
    live_figures={MEDIUM_FIGURE.id: MEDIUM_FIGURE},
    panels={ZONES_PANEL.id: ZONES_PANEL},
    app=App(
        title="Medium changes of a toy lobule",
        subtitle="a protocol of medium changes along 20 zones of a perfused lobule",
        pages=(
            AppPage(
                id="medium",
                title="Medium changes",
                panels=("medium_map", "medium_zones"),
                scenarios=(
                    Scenario(id="none", label="no change", values={"medium": 0.0}),
                    Scenario(id="one", label="one change", values={"medium": 1.0}),
                    Scenario(
                        id="two",
                        label="two changes, all of the perfusate",
                        values={"medium": 2.0, "fraction": 1.0},
                    ),
                ),
                # the three protocols side by side, a curve per protocol
                scan=(PageScan(knob="medium"),),
            ),
            AppPage(id="figure", title="Figure", panels=("medium_figure",)),
        ),
    ),
)
