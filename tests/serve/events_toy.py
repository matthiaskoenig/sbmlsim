"""A protocol of formula changes on a model with events, for the bitwise tests.

The model `SBML`, written into a temporary directory of the process
(`MODEL_PATH`), so the record of the units of the models of the tests
(`scripts/scan_fixtures.py`) does not take it up: `A` decays into `B` with the rate
constant `k1`, which an event of the time doubles at `tev` (29.9), and an event
at 60 adds 1 to `B`. The protocols of the knob `protocol` change `[A]` by the
formula `(1 - 0.5)*[A] + 0.5*A_fresh` right after the first event (30), at the
time of an event (29.9, 60) or twice, so a formula change meets an event of
the model at its time and right before it.
"""

import atexit
import shutil
import tempfile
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
SBML: Final = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="events_toy" name="formula changes at events" substanceUnits="mole" timeUnits="second" volumeUnits="litre" extentUnits="mole">
    <listOfCompartments>
      <compartment id="V" spatialDimensions="3" size="1" units="litre" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="V" initialConcentration="10" substanceUnits="mole" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="V" initialConcentration="0" substanceUnits="mole" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k1" value="0.1" units="per_second" constant="false"/>
      <parameter id="k2" value="0.05" units="per_second" constant="true"/>
      <parameter id="A_fresh" value="10" units="mole_per_litre" constant="true"/>
      <parameter id="tev" value="29.9" units="second" constant="true"/>
    </listOfParameters>
    <listOfUnitDefinitions>
      <unitDefinition id="per_second"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>
      <unitDefinition id="mole_per_litre"><listOfUnits><unit kind="mole" exponent="1" scale="0" multiplier="1"/><unit kind="litre" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>
    </listOfUnitDefinitions>
    <listOfReactions>
      <reaction id="conversion" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k1</ci><ci>A</ci><ci>V</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="degradation" reversible="false">
        <listOfReactants><speciesReference species="B" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k2</ci><ci>B</ci><ci>V</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
    <listOfEvents>
      <event id="faster" useValuesFromTriggerTime="true">
        <trigger initialValue="false" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> time </csymbol><ci>tev</ci></apply></math></trigger>
        <listOfEventAssignments>
          <eventAssignment variable="k1"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>2</cn><ci>k1</ci></apply></math></eventAssignment>
        </listOfEventAssignments>
      </event>
      <event id="bolus" useValuesFromTriggerTime="true">
        <trigger initialValue="false" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> time </csymbol><cn>60</cn></apply></math></trigger>
        <listOfEventAssignments>
          <eventAssignment variable="B"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><plus/><ci>B</ci><cn>1</cn></apply></math></eventAssignment>
        </listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>
"""

_DIRECTORY = Path(tempfile.mkdtemp(prefix="sbmlsim-events-toy-"))
atexit.register(shutil.rmtree, _DIRECTORY, ignore_errors=True)
#: the file of the model, in a temporary directory of the process
MODEL_PATH: Final = _DIRECTORY / "events_toy.xml"
MODEL_PATH.write_text(SBML, encoding="utf-8")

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
