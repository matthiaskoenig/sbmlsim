"""A population panel of a toy model of the clearance of a dye by the liver.

The demo of a population panel: virtual patients whose liver volume and
blood flow are drawn from tables by the age of the patient, the volume known
from a measurement when a reader gives it, and whose plasma volume per kg
body weight is drawn as well, each given the fixed dose of the model and
simulated over a scan of the resected fraction of the liver, and summarized
by the retention of the dye after 15 minutes (`R15`), its disappearance rate
(`pdr`), a probability of an outcome which reads the retention (`p`) and the
peak (`cmax`), which varies with the body weight and the drawn plasma volume.

- `RISK`: the declaration of the population panel (`PopulationPanel`), on the
  toy model of `examples.panels.population_model`, whose ids are `BW`,
  `FVli`, `f_bloodflow`, `f_uptake`, `COBW`, `FQh`, `DOSE`, `resection_rate`,
  the compartment `plasma` and the concentration `C`.
- `PROJECT`: the project of the toy, of the one variant `population`, with
  the population panel `risk` on the page `population` of its app.
"""

from pathlib import Path
from typing import Final

import numpy as np

from examples.panels.population_model import MODEL_PATH
from sbmlsim.panel import (
    App,
    AppPage,
    DrawHistogram,
    Knob,
    PanelPopulation,
    PanelScalar,
    PanelScanAxis,
    PanelSimulation,
    PopulationPanel,
    ScalarBoxPlot,
)
from sbmlsim.population import LogNormal, Lookup, Measured, MultivariateNormal, MvnTable
from sbmlsim.project import Project

#: the output times of the simulation of every patient, in minutes: densely
#: over the distribution of the dye and then up to the retention at 15 min
TIMES: Final = tuple(
    float(t) for t in (*np.linspace(0, 2, 21), *np.linspace(2, 15, 14)[1:])
)

#: the liver volume (ml/kg) and the hepatic blood flow (ml/min/kg) of a
#: patient of at most 50 years and of an older one, each per kg body weight
LIVER_TABLES: Final = (
    MvnTable(mean=(20.0, 20.0), covariance=((16.0, 6.0), (6.0, 25.0))),
    MvnTable(mean=(18.0, 17.0), covariance=((14.0, 5.0), (5.0, 20.0))),
)

RISK: Final = PopulationPanel(
    id="risk",
    title="Retention of the dye after a resection",
    subtitle="How does the resected fraction of the liver change the retention?",
    knobs=(
        Knob(
            id="bw",
            label="body weight",
            icon="body-weight",
            target="BW",
            unit="kg",
            min=30.0,
            max=140.0,
            default=75.0,
        ),
        Knob(
            id="age",
            label="age",
            icon="age",
            unit="yr",
            min=18.0,
            max=84.0,
            default=50.0,
        ),
        Knob(
            id="liver_volume",
            label="liver volume",
            icon="liver",
            unit="ml",
            min=500.0,
            max=3000.0,
            default=1500.0,
            optional=True,
        ),
        Knob(
            id="resection",
            label="resection",
            icon="scalpel",
            target="resection_rate",
            min=0.1,
            max=0.9,
            default=0.5,
        ),
    ),
    simulation=PanelSimulation(end=15.0, output="times", times=TIMES),
    population=PanelPopulation(
        n=16,
        seed=36,
        draws=(
            LogNormal(name="FUPTAKE", s=0.25, scale=1.0),
            LogNormal(name="PVKG", s=0.1, scale=40.0),
            MultivariateNormal(
                names=("LIVVOLKG", "LIVBFKG"),
                by=Lookup(knob="age", edges=(50.0,), tables=LIVER_TABLES),
            ),
        ),
        measured=(Measured(name="LIVVOLKG", value="liver_volume / bw", cv=0.05),),
        targets={
            "f_uptake": "FUPTAKE",
            "FVli": "LIVVOLKG/1000",
            "f_bloodflow": "LIVBFKG/(COBW*60*FQh)",
            "plasma": "PVKG*bw/1000",
        },
    ),
    scan=PanelScanAxis(knob="resection", values=(0.1, 0.5, 0.9)),
    scalars=(
        PanelScalar(
            id="R15",
            formula="at(C, 15) / loglinear_intercept(C, 2, 15)",
            label="R15",
        ),
        PanelScalar(id="pdr", formula="-loglinear_slope(C, 2, 15)", label="PDR"),
        PanelScalar(id="p", formula="1/(1 + exp(-4*(R15 - 0.3)))", label="risk"),
        PanelScalar(id="cmax", formula="max(C)", unit="ng/ml", label="peak"),
    ),
    plots=(
        ScalarBoxPlot(scalar="R15", y_label="retention after 15 min"),
        ScalarBoxPlot(scalar="p", y_label="risk of an outcome", y_min=0.0, y_max=1.0),
        DrawHistogram(draw="FUPTAKE", x_label="uptake factor"),
        DrawHistogram(draw="LIVVOLKG", x_label="liver volume [ml/kg]"),
        DrawHistogram(draw="LIVBFKG", x_label="hepatic blood flow [ml/min/kg]"),
    ),
)

#: the population panels of the toy by their id, which a project may name by
#: reference (`Project.populations`)
POPULATIONS: Final = {RISK.id: RISK}

PROJECT: Final = Project(
    name="population",
    title="Toy clearance of a dye",
    root=Path(__file__).parent,
    variants={"population": MODEL_PATH},
    populations=POPULATIONS,
    app=App(
        title="Toy clearance of a dye",
        subtitle="the retention of a dye by virtual patients after a resection",
        pages=(AppPage(id="population", title="Population", panels=(RISK.id,)),),
    ),
)
