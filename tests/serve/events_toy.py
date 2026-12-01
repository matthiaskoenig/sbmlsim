"""A protocol of formula changes on a model with events, for the bitwise tests.

The model `tests/data/panels/events_toy.xml`: `A` decays into `B` with the rate
constant `k1`, which an event of the time doubles at `tev` (29.9), and an event
at 60 adds 1 to `B`. The protocols of the knob `protocol` change `[A]` by the
formula `(1 - 0.5)*[A] + 0.5*A_fresh` right after the first event (30), at the
time of an event (29.9, 60) or twice, so a formula change meets an event of
the model at its time and right before it.
"""

from pathlib import Path
from typing import Final

from sbmlsim.panel import (
    Choice,
    Knob,
    Panel,
    PanelChange,
    PanelCurve,
    PanelSimulation,
)
from sbmlsim.project import Project

#: the SBML of the model
MODEL_PATH: Final = Path(__file__).parents[1] / "data" / "panels" / "events_toy.xml"

#: the times of the formula changes of every protocol by the choice
PROTOCOLS: Final[dict[float, tuple[float, ...]]] = {
    0.0: (),
    1.0: (30.0,),
    2.0: (29.9,),
    3.0: (60.0,),
    4.0: (30.0, 60.0),
    5.0: (29.9, 60.0),
}

PROTOCOL: Final = Knob(
    id="protocol",
    label="protocol",
    kind="choice",
    choices=(
        Choice(label="none", value=0.0),
        Choice(label="after the first event", value=1.0),
        Choice(label="at the first event", value=2.0),
        Choice(label="at the second event", value=3.0),
        Choice(label="after the first and at the second event", value=4.0),
        Choice(label="at both events", value=5.0),
    ),
    default=0.0,
)

PANEL: Final = Panel(
    id="events",
    title="Formula changes at events",
    knobs=(PROTOCOL,),
    curves=(PanelCurve(id="[A]", label="A"), PanelCurve(id="[B]", label="B")),
    simulation=PanelSimulation(
        end=100.0,
        points=100,
        changes=tuple(
            PanelChange(
                time=time,
                target="[A]",
                formula="(1 - 0.5)*[A] + 0.5*A_fresh",
                at={"protocol": choice},
            )
            for choice, times in PROTOCOLS.items()
            for time in times
        ),
    ),
)

#: the project of the model
PROJECT: Final = Project(
    name="events_toy",
    title="Formula changes at events",
    root=MODEL_PATH.parent,
    variants={"events_toy": MODEL_PATH},
    panels={PANEL.id: PANEL},
)
