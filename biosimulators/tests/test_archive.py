"""Exercise the CLI as a COMBINE archive consumer."""

import subprocess
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import yaml

SBML = "http://www.sbml.org/sbml/level3/version2/core"
SEDML = "http://sed-ml.org/sed-ml/level1/version3"
MODEL = f"""<sbml xmlns="{SBML}" level="3" version="2">
  <model id="decay" timeUnits="second" substanceUnits="mole" extentUnits="mole" volumeUnits="litre">
    <listOfCompartments>
      <compartment id="cell" size="2" spatialDimensions="3" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S" initialAmount="8" hasOnlySubstanceUnits="false" compartment="cell" boundaryCondition="false" constant="false"/>
      <species id="A" initialAmount="3" hasOnlySubstanceUnits="true" compartment="cell" boundaryCondition="true" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k" value="0.1" constant="true"/></listOfParameters>
    <listOfRules>
      <rateRule variable="S"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><minus/><apply><times/><ci>k</ci><ci>S</ci></apply></apply>
      </math></rateRule>
    </listOfRules>
  </model>
</sbml>"""


def archive(path):
    """Create a nested archive with an analytic solution."""
    targets = {
        "t": None,
        "s": "sbml:listOfSpecies/sbml:species[@id='S']",
        "a": "sbml:listOfSpecies/sbml:species[@id='A']",
        "k": "sbml:listOfParameters/sbml:parameter[@id='k']",
        "cell": "sbml:listOfCompartments/sbml:compartment[@id='cell']",
    }
    prefix = "/sbml:sbml/sbml:model/"
    generators = []
    datasets = []
    for key, target in targets.items():
        attr = (
            f'target="{prefix}{target}"' if target else 'symbol="urn:sedml:symbol:time"'
        )
        generators.append(f"""<dataGenerator id="dg_{key}">
          <listOfVariables><variable id="v_{key}" taskReference="task" {attr}/></listOfVariables>
          <math xmlns="http://www.w3.org/1998/Math/MathML"><ci>v_{key}</ci></math>
        </dataGenerator>""")
        datasets.append(
            f'<dataSet id="ds_{key}" label="{key}" dataReference="dg_{key}"/>'
        )
    sed = f"""<sedML xmlns="{SEDML}" xmlns:sbml="{SBML}" level="1" version="3">
      <listOfModels><model id="m" language="urn:sedml:language:sbml" source="model.xml">
        <listOfChanges><changeAttribute target="{prefix}{targets["k"]}/@value" newValue="0.5"/></listOfChanges>
      </model></listOfModels>
      <listOfSimulations>
        <uniformTimeCourse id="tc" initialTime="1" outputStartTime="2" outputEndTime="4" numberOfPoints="4">
          <algorithm kisaoID="KISAO:0000019">
            <listOfAlgorithmParameters>
              <algorithmParameter kisaoID="KISAO:0000209" value="1e-10"/>
              <algorithmParameter kisaoID="KISAO:0000211" value="1e-13"/>
            </listOfAlgorithmParameters>
          </algorithm>
        </uniformTimeCourse>
      </listOfSimulations>
      <listOfTasks><task id="task" modelReference="m" simulationReference="tc"/></listOfTasks>
      <listOfDataGenerators>{"".join(generators)}</listOfDataGenerators>
      <listOfOutputs><report id="report"><listOfDataSets>{"".join(datasets)}</listOfDataSets></report></listOfOutputs>
    </sedML>"""
    formats = "http://identifiers.org/combine.specifications/"
    manifest = f"""<omexManifest xmlns="http://identifiers.org/combine.specifications/omex-manifest">
      <content location="." format="{formats}omex"/>
      <content location="sub/model.xml" format="{formats}sbml"/>
      <content location="sub/run.sedml" format="{formats}sed-ml" master="true"/>
    </omexManifest>"""
    with zipfile.ZipFile(path, "w") as out:
        for name, xml in [
            ("manifest.xml", manifest),
            ("sub/model.xml", MODEL),
            ("sub/run.sedml", sed),
        ]:
            out.writestr(name, '<?xml version="1.0" encoding="UTF-8"?>\n' + xml)


def test_archive(tmp_path):
    """Check XPath selections, changes, tolerances and the output time grid."""
    source = tmp_path / "input.omex"
    archive(source)
    out = tmp_path / "results"
    cli = Path(__file__).parents[1] / "cli.py"
    subprocess.run(
        [sys.executable, cli, "-i", source, "-o", out], check=True, timeout=90
    )
    times = np.linspace(2, 4, 5)
    with h5py.File(out / "reports.h5") as h5:
        data = h5["sub/run.sedml/report"]
        np.testing.assert_allclose(data[0], times)
        np.testing.assert_allclose(data[1], 4 * np.exp(-0.5 * (times - 1)))
        np.testing.assert_allclose(data[2], 3)
        np.testing.assert_allclose(data[3], 0.5)
        np.testing.assert_allclose(data[4], 2)
    log = yaml.safe_load((out / "log.yml").read_text())
    assert log["status"] == "SUCCEEDED"
    task = log["sedDocuments"][0]["tasks"][0]
    assert task["algorithm"] == "KISAO_0000019"
    assert {v["key"]: v["value"] for v in task["simulatorDetails"]} == {
        "relative_tolerance": 1e-10,
        "absolute_tolerance": 1e-13,
    }
