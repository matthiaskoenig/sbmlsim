"""Hierarchical SBML models of the tests of loading models."""

#: a hierarchical model, the initial assignment is in its submodel
HIERARCHICAL_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core"
      xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1"
      level="3" version="1" comp:required="true">
  <model id="top">
    <comp:listOfSubmodels>
      <comp:submodel comp:id="sub" comp:modelRef="inner"/>
    </comp:listOfSubmodels>
  </model>
  <comp:listOfModelDefinitions>
    <comp:modelDefinition id="inner">
      <listOfCompartments>
        <compartment id="c" spatialDimensions="3" size="2" constant="true"/>
      </listOfCompartments>
      <listOfSpecies>
        <species id="A1" compartment="c" initialAmount="1"
                 hasOnlySubstanceUnits="true" boundaryCondition="false"
                 constant="false"/>
      </listOfSpecies>
      <listOfParameters>
        <parameter id="k" value="3" constant="true"/>
      </listOfParameters>
      <listOfInitialAssignments>
        <initialAssignment symbol="A1">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci> k </ci><cn> 2 </cn></apply>
          </math>
        </initialAssignment>
      </listOfInitialAssignments>
    </comp:modelDefinition>
  </comp:listOfModelDefinitions>
</sbml>
"""


#: a hierarchical model whose submodel is defined in another file
EXTERNAL_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core"
      xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1"
      level="3" version="1" comp:required="true">
  <model id="top">
    <comp:listOfSubmodels>
      <comp:submodel comp:id="sub" comp:modelRef="inner"/>
    </comp:listOfSubmodels>
  </model>
  <comp:listOfExternalModelDefinitions>
    <comp:externalModelDefinition comp:id="inner" comp:source="inner.xml"
                                  comp:modelRef="inner"/>
  </comp:listOfExternalModelDefinitions>
</sbml>
"""
