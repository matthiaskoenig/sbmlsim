"""The draws toy: a decay whose rate is drawn by distrib, on every part of a page.

The model `SBML`, written into a temporary directory of the process
(`MODEL_PATH`): `x` decays at the rate `k`, which its initial assignment draws,
`k = normal(mu, 0.1)`, and `mu` carries the distrib uncertainty of a fit, a
lognormal around 1, which the band of a panel draws from. Every part of the
project declares the seed its draws come from:

- `decay`: a panel of the seed 7 with a knob of `x0` and a band of four draws;
- `decay_big`: the same panel of the largest seed, 2^64 - 1, which a double
  does not hold;
- `patients`: a population of 8 patients of the seed 13, whose `x0` is drawn,
  over a scan of `mu`;
- the observations of `x` have the log noise of an error model of the fit
  (`NOISE`, `NoisyProject`), so the band of `decay` carries the prediction band
  of its observations;
- `timecourse` and `scan`: the live figures of the experiment `Decay`, a
  simulation of the seed 7 and a scan of the seed 11 over `x0`, one line per
  point.

`PROJECT` is the project of the fixture `draws-bundle` of the panel endpoint
of sbmlsim-core (`scripts/panel_fixture.py`), whose parity covers the child
seeds of the points of a grid, of the draws of a band, of the patients of a
population and of the points of a scan of a live figure, and the prediction
band of the noise of a fitted error model by its bits.
"""

import atexit
import math
import shutil
import tempfile
from pathlib import Path
from typing import Final, override

import antimony
import libsbml

from sbmlsim.data import Data
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.error_model import FittedNoise, ObservationNoise
from sbmlsim.model import AbstractModel
from sbmlsim.panel import (
    MAX_SEED,
    ExperimentFigure,
    Knob,
    Panel,
    PanelCurve,
    PanelPopulation,
    PanelScalar,
    PanelScanAxis,
    PanelSimulation,
    PanelUncertainty,
    PopulationPanel,
    ScalarBoxPlot,
)
from sbmlsim.plot import Axis, Figure
from sbmlsim.population import LogNormal
from sbmlsim.project import Project
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.task import Task

#: the model: a decay at a rate drawn around `mu`
ANTIMONY: Final = """
model draws
  mu = 1
  k = normal(mu, 0.1)
  x0 = 1
  x = x0
  x' = -k * x
end
"""

#: the name of the uncertainty of `mu`, the fit it comes from
FIT: Final = "fit draws"


def _sbml() -> str:
    """Get the SBML of the model, with the distrib uncertainty of `mu`."""
    antimony.clearPreviousLoads()
    if antimony.loadAntimonyString(ANTIMONY) < 0:
        raise ValueError(antimony.getLastError())
    document: libsbml.SBMLDocument = libsbml.readSBMLFromString(
        antimony.getSBMLString(antimony.getMainModuleName())
    )
    document.enablePackage(libsbml.DistribExtension.getXmlnsL3V1V1(), "distrib", True)
    document.setPackageRequired("distrib", True)
    parameter: libsbml.Parameter = document.getModel().getParameter("mu")
    uncertainty = parameter.getPlugin("distrib").createUncertainty()
    uncertainty.setName(FIT)
    child = uncertainty.createUncertParameter()
    child.setType(libsbml.DISTRIB_UNCERTTYPE_DISTRIBUTION)
    child.setMath(libsbml.parseL3Formula(f"lognormal({math.log(1.0)}, 0.2)"))
    return libsbml.writeSBMLToString(document)


_DIRECTORY = Path(tempfile.mkdtemp(prefix="sbmlsim-draws-"))
atexit.register(shutil.rmtree, _DIRECTORY, ignore_errors=True)

#: the file of the model, in a temporary directory of the process
MODEL_PATH: Final = _DIRECTORY / "draws.xml"
MODEL_PATH.write_text(_sbml(), encoding="utf-8")

#: the end of every simulation
END: Final = 5.0
#: the seed of the panel `decay` and of the simulation of the experiment
SEED: Final = 7
#: the seed of the scan of the experiment
SCAN_SEED: Final = 11
#: the seed of the simulation of the population
POPULATION_SEED: Final = 13
#: the start values of the scan of the experiment
X0S: Final = (0.5, 1.0, 2.0)
#: the seed of the scan of two dimensions of the experiment
GRID_SEED: Final = 17
#: the start values and the means of the rate of the scan of two dimensions
GRID_X0S: Final = (0.5, 2.0)
GRID_MUS: Final = (0.8, 1.2, 1.6)


class Decay(SimulationExperiment):
    """The decay at a drawn rate, alone and over its start value."""

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        return {"draws": AbstractModel(source=MODEL_PATH)}

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        return {
            "sim_decay": Simulation(end=END, seed=SEED),
            "sim_scan": Scan(
                Simulation(end=END, seed=SCAN_SEED),
                [Dimension("dim_x0", values={"x0": list(X0S)})],
            ),
            # the point (i, j) of two dimensions is the flat index `i * 3 + j`
            "sim_grid": Scan(
                Simulation(end=END, seed=GRID_SEED),
                [
                    Dimension("dim_start", values={"x0": list(GRID_X0S)}),
                    Dimension("dim_mu", values={"mu": list(GRID_MUS)}),
                ],
            ),
        }

    @override
    def tasks(self) -> dict[str, Task]:
        return {
            f"task_{key}": Task(model="draws", simulation=f"sim_{key}")
            for key in ("decay", "scan", "grid")
        }

    @override
    def figures(self) -> dict[str, Figure]:
        figures = {}
        overs: dict[str, tuple[str, str | tuple[str, ...] | None]] = {
            "timecourse": ("task_decay", None),
            # one line per point of the scan
            "scan": ("task_scan", "dim_x0"),
            "grid": ("task_grid", ("dim_start", "dim_mu")),
        }
        for key, (task, over) in overs.items():
            figure = Figure(experiment=self, sid=key)
            plot = figure.create_plots(xaxis=Axis("time"), yaxis=Axis("x"))[0]
            plot.curve(
                x=Data("time", task=task),
                y=Data("x", task=task),
                label="x",
                over=over,
            )
            figures[key] = figure
        return figures


#: the knob of the start value
X0: Final = Knob(
    id="x0", label="x0", target="x0", min=0.5, max=2.0, steps=3, default=1.0
)

#: the panel of the decay, its seed and a band of the uncertainty of `mu`
DECAY: Final = Panel(
    id="decay",
    title="Decay at a drawn rate",
    knobs=(X0,),
    curves=(PanelCurve(id="x", label="x"),),
    simulation=PanelSimulation(
        end=END,
        points=20,
        seed=SEED,
        uncertainty=PanelUncertainty(draws=2, max_draws=4, level=0.8, seed=0),
    ),
)

#: the panel of the decay of the largest seed
DECAY_BIG: Final = Panel(
    id="decay_big",
    title="Decay at a drawn rate, the largest seed",
    knobs=(X0,),
    curves=(PanelCurve(id="x", label="x"),),
    simulation=PanelSimulation(end=END, points=20, seed=MAX_SEED),
)

#: the population of the decay, whose start value is drawn
PATIENTS: Final = PopulationPanel(
    id="patients",
    title="Patients of a drawn rate",
    knobs=(
        Knob(id="mean", label="mean rate", target="mu", min=0.5, max=1.5, default=1.0),
    ),
    simulation=PanelSimulation(
        end=END, output="times", times=(0.0, 1.0, 2.0, 5.0), seed=POPULATION_SEED
    ),
    population=PanelPopulation(
        n=8,
        seed=3,
        draws=(LogNormal(name="X0", s=0.2, scale=1.0),),
        targets={"x0": "X0"},
    ),
    scan=PanelScanAxis(knob="mean", values=(0.5, 1.5)),
    scalars=(
        PanelScalar(id="x1", formula="at(x, 1)", label="x at 1"),
        PanelScalar(id="xend", formula="at(x, 5)", label="x at the end"),
    ),
    plots=(ScalarBoxPlot(scalar="x1"),),
)

#: the live figures of the experiment
FIGURES: Final = {
    key: ExperimentFigure(id=key, title=title, experiment="Decay", figure=key)
    for key, title in (
        ("timecourse", "Decay of the seed 7"),
        ("scan", "Decay of the scan of the seed 11"),
        ("grid", "Decay of the scan of two dimensions of the seed 17"),
    )
}

#: the fitted noise of the observations of `x`, the log noise of the error
#: group of a fit, as the records of an adopted fit give it
NOISE: Final = FittedNoise(
    entries=(("Decay", "x", ObservationNoise(kind="log", s=0.3, group="x", fit=FIT)),)
)


class NoisyProject(Project):
    """A project whose adopted fit estimated the noise of the observations of `x`."""

    @override
    def fitted_noise(self) -> FittedNoise:
        return NOISE


#: the project of the toy
PROJECT: Final = NoisyProject(
    name="draws",
    title="A decay at a drawn rate",
    root=MODEL_PATH.parent,
    variants={"draws": MODEL_PATH},
    experiments=[Decay],
    panels={DECAY.id: DECAY, DECAY_BIG.id: DECAY_BIG},
    populations={PATIENTS.id: PATIENTS},
    live_figures=FIGURES,
)
