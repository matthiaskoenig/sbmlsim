"""The SBML of a model prepared and compiled with sbmlsim-core."""

import json

import libsbml
import pytest

from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.webapp.compile import (
    WebAppError,
    compile_sbml,
    prepare_sbml,
    write_compiled,
)

pytest.importorskip("sbmlsim_core")

DISTRIB = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"
  xmlns:distrib="http://www.sbml.org/sbml/level3/version1/distrib/version1"
  distrib:required="true">
  <model id="decay">
    <listOfCompartments>
      <compartment id="c" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="c" initialAmount="10"
        hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.5" constant="true">
        <distrib:listOfUncertainties>
          <distrib:uncertainty>
            <distrib:listOfUncertParameters>
              <distrib:uncertParameter distrib:type="standardDeviation" distrib:value="0.1"/>
            </distrib:listOfUncertParameters>
          </distrib:uncertainty>
        </distrib:listOfUncertainties>
      </parameter>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="S">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><apply><minus/><ci>k</ci></apply><ci>S</ci></apply>
        </math>
      </rateRule>
    </listOfRules>
  </model>
</sbml>
"""

#: a math which draws from a distribution of distrib
DRAWN = DISTRIB.replace(
    "<apply><times/><apply><minus/><ci>k</ci></apply><ci>S</ci></apply>",
    '<apply><csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/distrib/normal">normal'
    "</csymbol><cn>0</cn><cn>1</cn></apply>",
)

#: a draw of distrib in an initial assignment, which sbmlsim-core draws from a seed
DRAWN_INITIAL = DISTRIB.replace(
    "</listOfParameters>",
    "</listOfParameters>"
    '<listOfInitialAssignments><initialAssignment symbol="k">'
    '<math xmlns="http://www.w3.org/1998/Math/MathML"><apply><csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/distrib/normal">normal'
    "</csymbol><cn>0.5</cn><cn>0.05</cn></apply></math>"
    "</initialAssignment></listOfInitialAssignments>",
)

#: a math with the `delay` csymbol, which the engine simulates since 0.11.0
DELAYED = DISTRIB.replace(
    "<apply><times/><apply><minus/><ci>k</ci></apply><ci>S</ci></apply>",
    '<apply><csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/delay">delay'
    "</csymbol><ci>S</ci><cn>1</cn></apply>",
)

#: an algebraic rule, which the engine simulates with IDA since sbmlsim-core 0.10.0
ALGEBRAIC = DISTRIB.replace('<rateRule variable="S">', "<algebraicRule>").replace(
    "</rateRule>", "</algebraicRule>"
)

COMP = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"
  xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1"
  comp:required="true">
  <model id="top">
    <comp:listOfSubmodels>
      <comp:submodel comp:id="sub" comp:modelRef="inner"/>
    </comp:listOfSubmodels>
  </model>
  <comp:listOfModelDefinitions>
    <comp:modelDefinition id="inner">
      <listOfParameters>
        <parameter id="p" value="2" constant="true"/>
      </listOfParameters>
    </comp:modelDefinition>
  </comp:listOfModelDefinitions>
</sbml>
"""


def _document(sbml: str) -> libsbml.SBMLDocument:
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml)
    assert doc.getModel() is not None
    return doc


def test_the_uncertainties_of_distrib_are_stripped() -> None:
    prepared = prepare_sbml(DISTRIB)
    assert "distrib" not in prepared
    doc = _document(prepared)
    assert doc.getModel().getParameter("k").getValue() == 0.5


def test_distrib_removal_preserves_numeric_text_and_other_namespaces() -> None:
    source = DISTRIB.replace(
        'value="0.5"',
        """value='0.30000000000000004' name="a > b"
        xmlns:d='http://www.sbml.org/sbml/level3/version1/distrib/version1'
        xmlns:other='urn:other'""",
    ).replace("distrib:listOfUncertainties", "d:listOfUncertainties")
    prepared = prepare_sbml(source)
    assert "distrib" not in prepared
    assert "xmlns:d=" not in prepared
    assert "xmlns:other='urn:other'" in prepared
    assert "value='0.30000000000000004'" in prepared
    assert 'name="a > b"' in prepared
    assert (
        _document(prepared).getModel().getParameter("k").getValue()
        == 0.30000000000000004
    )


def test_a_hierarchical_model_is_flattened() -> None:
    doc = _document(prepare_sbml(COMP))
    assert not doc.isPackageEnabled("comp")
    assert doc.getModel().getNumParameters() == 1


def test_a_model_below_level_3_is_compiled_as_it_is() -> None:
    """sbmlsim-core reads every level, as a load of sbmlsim does."""
    doc = _document(prepare_sbml(DISTRIB))
    assert doc.setLevelAndVersion(2, 4, False)
    prepared = _document(prepare_sbml(libsbml.writeSBMLToString(doc)))
    assert (prepared.getLevel(), prepared.getVersion()) == (2, 4)


def test_a_distribution_function_in_a_math_is_refused_naming_the_element() -> None:
    with pytest.raises(WebAppError, match=r"rateRule of 'S' \(normal\)"):
        prepare_sbml(DRAWN)


def test_a_draw_in_an_initial_assignment_is_compiled() -> None:
    """The draw stays in the model, whose description lists it."""
    compiled = compile_sbml(DRAWN_INITIAL)
    assert json.loads(compiled.description)["draws"] == ["k__0"]


def test_a_model_compiles_to_wasm_and_its_description(tmp_path) -> None:
    compiled = compile_sbml(REPRESSILATOR_SBML.read_text(encoding="utf-8"))
    assert compiled.wasm[:4] == b"\0asm"
    description = json.loads(compiled.description)
    assert description["contract"] == "model/2"
    assert compiled == compile_sbml(REPRESSILATOR_SBML.read_text(encoding="utf-8"))
    write_compiled(compiled, tmp_path / "model")
    assert (tmp_path / "model" / "model.wasm").read_bytes() == compiled.wasm
    assert (tmp_path / "model" / "model.json").read_text(
        encoding="utf-8"
    ) == compiled.description


def test_the_uncertainties_change_nothing_of_the_compiled_model() -> None:
    plain = DISTRIB.split("<distrib:listOfUncertainties>")[0] + (
        "</parameter>"
        + DISTRIB.split("</distrib:listOfUncertainties>")[1].split("</parameter>", 1)[1]
    )
    assert "uncertParameter" not in plain
    assert compile_sbml(DISTRIB).wasm == compile_sbml(plain).wasm


def test_a_model_the_compiler_refuses_raises_with_its_message() -> None:
    cyclic = DISTRIB.replace(
        '<rateRule variable="S">', '<assignmentRule variable="S">'
    ).replace("</rateRule>", "</assignmentRule>")
    with pytest.raises(WebAppError, match="sbmlsim-core cannot compile"):
        compile_sbml(cyclic)


def test_a_model_with_an_algebraic_rule_compiles() -> None:
    """sbmlsim-core simulates an algebraic rule with IDA since 0.10.0.

    An algebraic rule and the `delay` csymbol were the two classes of model
    the compiler refused that a simulator is expected to handle; the engine
    learned the first in 0.10.0 and the second in 0.11.0, so what stands in
    for "a model the compiler refuses" above is a cycle of assignment rules.
    """
    compiled = compile_sbml(ALGEBRAIC)
    assert compiled.wasm[:4] == b"\0asm"
    # the matched unknown is the algebraic suffix of the state vector
    assert json.loads(compiled.description)["n_algebraic"] == 1


def test_a_model_with_a_delay_compiles() -> None:
    """sbmlsim-core simulates the `delay` csymbol since 0.11.0."""
    assert compile_sbml(DELAYED).wasm[:4] == b"\0asm"
