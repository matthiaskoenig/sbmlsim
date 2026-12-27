"""The model of the tests of the clamp.

A substance with a first-order elimination from a central compartment `Vc`
(clearance `CL`) and a distribution compartment `Vp` (distribution clearance
`Q`), in mmole, litre and min. With the central concentration held at `c`
from time 0 and an empty distribution compartment:

    [P](t) = c * (1 - exp(-Q * t / Vp))
    infusion(t) = CL * c + Q * c * exp(-Q * t / Vp)

so the infusion of the steady state is `CL * c`.
"""

#: the SBML of the model
CLAMP_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="clamp_distribution" name="First-order elimination with a distribution compartment" substanceUnits="mmole" timeUnits="min" volumeUnits="litre" extentUnits="mmole">
    <listOfUnitDefinitions>
      <unitDefinition id="mmole">
        <listOfUnits>
          <unit kind="mole" exponent="1" scale="-3" multiplier="1"/>
        </listOfUnits>
      </unitDefinition>
      <unitDefinition id="min">
        <listOfUnits>
          <unit kind="second" exponent="1" scale="0" multiplier="60"/>
        </listOfUnits>
      </unitDefinition>
      <unitDefinition id="l_per_min">
        <listOfUnits>
          <unit kind="litre" exponent="1" scale="0" multiplier="1"/>
          <unit kind="second" exponent="-1" scale="0" multiplier="60"/>
        </listOfUnits>
      </unitDefinition>
      <unitDefinition id="mmole_per_min">
        <listOfUnits>
          <unit kind="mole" exponent="1" scale="-3" multiplier="1"/>
          <unit kind="second" exponent="-1" scale="0" multiplier="60"/>
        </listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments>
      <compartment id="Vc" name="central compartment" spatialDimensions="3" size="5" units="litre" constant="true"/>
      <compartment id="Vp" name="distribution compartment" spatialDimensions="3" size="10" units="litre" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="C" name="substance (central)" compartment="Vc" initialConcentration="0" substanceUnits="mmole" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="P" name="substance (distribution)" compartment="Vp" initialConcentration="0" substanceUnits="mmole" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="CL" name="clearance" value="0.5" units="l_per_min" constant="true"/>
      <parameter id="Q" name="distribution clearance" value="1" units="l_per_min" constant="true"/>
      <parameter id="Ri" name="infusion rate" value="0" units="mmole_per_min" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="INFUSION" name="infusion" reversible="false">
        <listOfProducts>
          <speciesReference species="C" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <ci> Ri </ci>
          </math>
        </kineticLaw>
      </reaction>
      <reaction id="ELIMINATION" name="elimination" reversible="false">
        <listOfReactants>
          <speciesReference species="C" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply>
              <times/>
              <ci> CL </ci>
              <ci> C </ci>
            </apply>
          </math>
        </kineticLaw>
      </reaction>
      <reaction id="DISTRIBUTION" name="distribution" reversible="true">
        <listOfReactants>
          <speciesReference species="C" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="P" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply>
              <times/>
              <ci> Q </ci>
              <apply>
                <minus/>
                <ci> C </ci>
                <ci> P </ci>
              </apply>
            </apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""

#: the volume of the central compartment [l]
VC = 5.0
#: the volume of the distribution compartment [l]
VP = 10.0
#: the clearance [l/min]
CL = 0.5
#: the distribution clearance [l/min]
Q_D = 1.0
