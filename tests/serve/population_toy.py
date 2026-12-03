"""The population toy with a second population whose simulation has changes.

The project of the demo `examples.panels.population` with a second population
panel `redose` on the same model, which no page shows: a second bolus of the
dye at 5 min (the formula change `C + 5` of the concentration), which belongs
to the state of the choice knob `redose` 1 only, and a slower uptake from
10 min on (the number 0.15 of `kup`) in every state. Both times are output
times after the start, so a run outputs them twice, the state before the
change and after it, and a run of `redose` 0 has the row of 5 min twice, the
change which does not happen. Its scalars read the state after the bolus
(`at(C, 5)`), the state before it from the knob of the bolus, a loglinear
line over both changes and the peak.

`PROJECT` is the project of the fixture `population-bundle` of the panel
endpoint of sbmlsim-core (`scripts/panel_fixture.py`), whose parity covers
the rows of the changes of a population.
"""

from typing import Final

from examples.panels.population import PROJECT as TOY
from examples.panels.population import RISK, TIMES
from sbmlsim.panel import (
    Choice,
    Knob,
    PanelChange,
    PanelPopulation,
    PanelScalar,
    PanelScanAxis,
    PanelSimulation,
    PopulationPanel,
    ScalarBoxPlot,
)
from sbmlsim.population import LogNormal

REDOSE: Final = PopulationPanel(
    id="redose",
    title="A second bolus of the dye",
    knobs=(
        Knob(
            id="bw",
            label="body weight",
            target="BW",
            unit="kg",
            min=30.0,
            max=140.0,
            default=75.0,
        ),
        Knob(
            id="redose",
            label="second bolus",
            kind="choice",
            choices=(Choice(label="none", value=0.0), Choice(label="5 min", value=1.0)),
            default=1.0,
        ),
        Knob(
            id="resection",
            label="resection",
            target="resection_rate",
            min=0.1,
            max=0.9,
            default=0.5,
        ),
    ),
    simulation=PanelSimulation(
        end=15.0,
        output="times",
        times=TIMES,
        changes=(
            PanelChange(time=5.0, target="C", formula="C + 5", at={"redose": 1.0}),
            PanelChange(time=10.0, target="kup", value=0.15),
        ),
    ),
    population=PanelPopulation(
        n=8,
        seed=7,
        draws=(LogNormal(name="FUPTAKE", s=0.25, scale=1.0),),
        targets={"f_uptake": "FUPTAKE"},
    ),
    scan=PanelScanAxis(knob="resection", values=(0.2, 0.8)),
    scalars=(
        PanelScalar(id="c5", formula="at(C, 5)", label="after the bolus"),
        PanelScalar(id="before", formula="c5 - 5*redose", label="before the bolus"),
        PanelScalar(id="c10", formula="at(C, 10) / c5", label="ratio"),
        PanelScalar(id="k", formula="-loglinear_slope(C, 4, 12)", label="slope"),
        PanelScalar(id="cmax", formula="max(C)", unit="ng/ml", label="peak"),
    ),
    plots=(ScalarBoxPlot(scalar="c5"),),
)

#: the project of the fixture: the demo with both population panels
PROJECT: Final = TOY.replace(populations={RISK.id: RISK, REDOSE.id: REDOSE})
