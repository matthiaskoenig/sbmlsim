"""A drug on a marker in steady state: the toy of an equilibrated experiment.

The demo of a simulation which starts from a steady state and shifts its time,
and of a curve of one point per simulation of a scan, served by
`python -m sbmlsim.serve` and run by the tests of the service:

    python -m sbmlsim.serve --model equilibrium=examples.panels.equilibrium:PROJECT

The model `SBML`, written into a temporary directory of the process
(`MODEL_PATH`), time in minutes: a marker `X` (mM) is produced at
`k_syn * (1 - E)` and eliminated at `k_el * f_renal * X`; a dose `A_gut`
(mmol) is absorbed at `ka * A_gut` into `C` (mM), which is eliminated at
`k_el * f_renal * C` into the sink `U` (mmol); the drug inhibits the
production of the marker, `E = Emax * C / (EC50 + C)`. Drug free, the steady
state of the marker is `X = k_syn / (k_el * f_renal)`, and without a renal
function (`f_renal = 0`) the marker has none.

The experiment `Equilibrium` equilibrates every simulation in its condition
(`SteadyState`) and doses 10 mmol at 120 min: `sim_shifted` shifts its time
by -120 min, so the dose is at 0, and `sim_renal` is the scan of that simulation
without its shift over the renal function, whose observables `U_end` and
`X_end` are the amount excreted and the marker at the end. The panel `equilibrium` runs the simulation of
`sim_shifted` (`PanelSimulation.steady_state`, `PanelSimulation.time_shift`), so
the knob of the renal function equilibrates the marker again. Its figures are
live figures (`FIGURES`), which the service derives from a run of the
experiment, the figure `renal` a curve of one point per simulation of the scan
(`sbmlsim.panel.LiveBinding.points`).
"""

import atexit
import shutil
import tempfile
from pathlib import Path
from typing import Final, override

from sbmlsim.data import Data
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.model import AbstractModel
from sbmlsim.panel import (
    App,
    AppPage,
    ExperimentFigure,
    Knob,
    Panel,
    PanelChange,
    PanelCurve,
    PanelSimulation,
    PanelSteadyState,
)
from sbmlsim.plot import Axis, Figure
from sbmlsim.project import Project
from sbmlsim.simulation import (
    Change,
    Dimension,
    Formula,
    Observable,
    Scan,
    Simulation,
    SteadyState,
)
from sbmlsim.task import Task

#: the SBML of the model
SBML: Final = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="equilibrium" name="a drug on a marker in steady state" substanceUnits="mmole" timeUnits="min" volumeUnits="litre" extentUnits="mmole">
    <listOfUnitDefinitions>
      <unitDefinition id="mmole"><listOfUnits><unit kind="mole" exponent="1" scale="-3" multiplier="1"/></listOfUnits></unitDefinition>
      <unitDefinition id="min"><listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="60"/></listOfUnits></unitDefinition>
      <unitDefinition id="per_min"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="60"/></listOfUnits></unitDefinition>
      <unitDefinition id="mM"><listOfUnits><unit kind="mole" exponent="1" scale="-3" multiplier="1"/><unit kind="litre" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>
      <unitDefinition id="mM_per_min"><listOfUnits><unit kind="mole" exponent="1" scale="-3" multiplier="1"/><unit kind="litre" exponent="-1" scale="0" multiplier="1"/><unit kind="second" exponent="-1" scale="0" multiplier="60"/></listOfUnits></unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments>
      <compartment id="V" name="plasma" spatialDimensions="3" size="1" units="litre" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X" name="marker" compartment="V" initialConcentration="0" substanceUnits="mmole" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="A_gut" name="dose in the gut" compartment="V" initialAmount="0" substanceUnits="mmole" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="C" name="drug" compartment="V" initialConcentration="0" substanceUnits="mmole" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="U" name="drug in the urine" compartment="V" initialAmount="0" substanceUnits="mmole" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k_syn" name="production of the marker" value="0.5" units="mM_per_min" constant="true"/>
      <parameter id="k_el" name="elimination" value="0.25" units="per_min" constant="true"/>
      <parameter id="f_renal" name="renal function" value="1" units="dimensionless" constant="true"/>
      <parameter id="ka" name="absorption" value="0.02" units="per_min" constant="true"/>
      <parameter id="Emax" name="largest inhibition" value="0.8" units="dimensionless" constant="true"/>
      <parameter id="EC50" name="half inhibition" value="1" units="mM" constant="true"/>
      <parameter id="E" name="inhibition" value="0" units="dimensionless" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <assignmentRule variable="E"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><divide/><apply><times/><ci>Emax</ci><ci>C</ci></apply><apply><plus/><ci>EC50</ci><ci>C</ci></apply></apply></math></assignmentRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="production" reversible="false">
        <listOfProducts><speciesReference species="X" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>V</ci><ci>k_syn</ci><apply><minus/><cn type="integer">1</cn><ci>E</ci></apply></apply></math></kineticLaw>
      </reaction>
      <reaction id="elimination" reversible="false">
        <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>V</ci><ci>k_el</ci><ci>f_renal</ci><ci>X</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="absorption" reversible="false">
        <listOfReactants><speciesReference species="A_gut" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="C" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>ka</ci><ci>A_gut</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="excretion" reversible="false">
        <listOfReactants><speciesReference species="C" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="U" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>V</ci><ci>k_el</ci><ci>f_renal</ci><ci>C</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""

_DIRECTORY = Path(tempfile.mkdtemp(prefix="sbmlsim-equilibrium-"))
atexit.register(shutil.rmtree, _DIRECTORY, ignore_errors=True)
#: the file of the model, in a temporary directory of the process
MODEL_PATH: Final = _DIRECTORY / "equilibrium.xml"
MODEL_PATH.write_text(SBML, encoding="utf-8")

#: the production and the elimination of the marker, in mM/min and 1/min
K_SYN: Final = 0.5
K_EL: Final = 0.25

#: the criterion of the steady state every simulation starts from
STEADY_STATE: Final = SteadyState(
    absolute_tolerance=1e-12, relative_tolerance=1e-10, max_time=1e8
)
#: the time of the dose, in min, and the shift which puts it at 0
DOSE_TIME: Final = 120.0
TIME_SHIFT: Final = -120.0
#: the end of every simulation, in min
END: Final = 720.0
#: the renal functions of the scan
RENAL: Final = (0.25, 0.5, 1.0, 2.0)


def dose() -> Change:
    """Get the dose of 10 mmol into the gut at its time."""
    return Change(DOSE_TIME, {"A_gut": "A_gut + 10"})


class Equilibrium(SimulationExperiment):
    """A dose on the steady state of the marker, over time and over the renal function."""

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        return {"toy": AbstractModel(source=MODEL_PATH)}

    @override
    def simulations(self) -> dict[str, Simulation | Scan]:
        shifted = Simulation(
            start=0.0,
            end=END,
            changes=[dose()],
            presimulation=STEADY_STATE,
            time_shift=TIME_SHIFT,
        )
        renal = Simulation(
            start=0.0, end=END, changes=[dose()], presimulation=STEADY_STATE
        )
        return {
            "sim_shifted": shifted,
            "sim_renal": Scan(
                renal, [Dimension("dim_renal", values={"f_renal": list(RENAL)})]
            ),
        }

    @override
    def observables(self) -> dict[str, Observable]:
        return {
            "U_end": Formula("U_end", f"at(U, {END:g})", unit="mmol"),
            "X_end": Formula("X_end", f"at([X], {END:g})", unit="mM"),
        }

    @override
    def tasks(self) -> dict[str, Task]:
        return {
            f"task_{key}": Task(model="toy", simulation=f"sim_{key}")
            for key in ("shifted", "renal")
        }

    @override
    def figures(self) -> dict[str, Figure]:
        figures = {
            key: self._timecourse(key, unit)
            for key, unit in (("timecourse", "min"), ("timecourse_hours", "hr"))
        }
        parametric = Figure(experiment=self, sid="parametric")
        plot = parametric.create_plots(
            xaxis=Axis("drug", unit="mM"), yaxis=Axis("marker", unit="mM")
        )[0]
        plot.curve(
            x=Data("[C]", task="task_shifted"),
            y=Data("[X]", task="task_shifted"),
            label="marker over drug",
        )
        renal = Figure(experiment=self, sid="renal", num_cols=2)
        excreted, marker = renal.create_plots(xaxis=Axis("renal function"))
        f_renal = Data("dim_renal.f_renal", task="task_renal")
        excreted.set_yaxis("excreted", unit="mmol")
        excreted.curve(
            x=f_renal, y=Data("U_end", task="task_renal"), label="excreted at the end"
        )
        marker.set_yaxis("marker", unit="mM")
        marker.curve(
            x=f_renal, y=Data("X_end", task="task_renal"), label="marker at the end"
        )
        return {**figures, "parametric": parametric, "renal": renal}

    def _timecourse(self, key: str, unit: str) -> Figure:
        """Get the figure of the drug, the marker and the urine over a time in a unit."""
        figure = Figure(experiment=self, sid=key, num_cols=3)
        drug, marker, urine = figure.create_plots(xaxis=Axis("time", unit=unit))
        time = Data("time", task="task_shifted")
        drug.set_yaxis("drug", unit="mM")
        drug.curve(x=time, y=Data("[C]", task="task_shifted"), label="drug")
        marker.set_yaxis("marker", unit="mM")
        marker.curve(x=time, y=Data("[X]", task="task_shifted"), label="marker")
        urine.set_yaxis("urine", unit="mmol")
        urine.curve(x=time, y=Data("U", task="task_shifted"), label="urine")
        return figure


#: the knob of the renal function
F_RENAL: Final = Knob(
    id="f_renal",
    label="renal function",
    target="f_renal",
    min=0.0,
    max=4.0,
    steps=16,
    default=1.0,
)

#: the simulation of `sim_shifted`, equilibrated and shifted, the dose at 0
SHIFTED: Final = PanelSimulation(
    end=END,
    output="steps",
    changes=(PanelChange(time=DOSE_TIME, target="A_gut", formula="A_gut + 10"),),
    steady_state=PanelSteadyState(
        absolute_tolerance=STEADY_STATE.absolute_tolerance,
        relative_tolerance=STEADY_STATE.relative_tolerance,
        max_time=STEADY_STATE.max_time,
    ),
    time_shift=TIME_SHIFT,
)

#: the panel of the drug and the marker
EQUILIBRIUM_PANEL: Final = Panel(
    id="equilibrium",
    title="Drug and marker",
    subtitle="Where does the marker start, and how far does the drug push it?",
    y_label="concentration",
    knobs=(F_RENAL,),
    curves=(
        PanelCurve(id="[C]", label="drug", unit="mM"),
        PanelCurve(id="[X]", label="marker", unit="mM"),
    ),
    simulation=SHIFTED,
)

#: the live figures of the experiment by their id, its figures: the timecourses
#: and the parametric curve with the knob of the renal function, which
#: equilibrates the marker again, and the curves of the amount excreted and of
#: the marker at the end over the scan of the renal function, one point per
#: simulation, which have no knob of the renal function, since their points
#: set it
FIGURES: Final = {
    key: ExperimentFigure(
        id=key,
        title=title,
        experiment="Equilibrium",
        figure=key,
        knobs=() if key == "renal" else (F_RENAL,),
    )
    for key, title in (
        ("timecourse", "Drug, marker and urine"),
        ("timecourse_hours", "Drug, marker and urine in hours"),
        ("parametric", "Marker over drug"),
        ("renal", "Excretion and marker over the renal function"),
    )
}

#: the project of the toy
PROJECT: Final = Project(
    name="equilibrium",
    title="Drug and marker in steady state",
    root=MODEL_PATH.parent,
    variants={"toy": MODEL_PATH},
    experiments=[Equilibrium],
    panels={EQUILIBRIUM_PANEL.id: EQUILIBRIUM_PANEL},
    live_figures=FIGURES,
    app=App(
        title="Drug and marker in steady state",
        pages=(
            AppPage(id="equilibrium", title="Equilibrium", panels=("equilibrium",)),
            AppPage(id="figures", title="Figures", panels=tuple(FIGURES)),
        ),
    ),
)
