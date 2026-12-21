"""The units of a model are a pure function of its SBML.

libsbml derives the unit of a formula which calls a function definition from
a temporary copy of the body of the function, which it deletes, while it
keeps the units of the nodes it has seen by their address for the rest of the
formula (`UnitFormulaFormatter::unitDefinitionMap`, libsbml 5.21.2). A later
node allocated at the address of a deleted one gets its unit, so the derived
unit of a kinetic law with several calls depended on the state of the heap:
the SBML Test Suite case 00856, BIOMD0000000064 and BIOMD0000000450 had
another unit in about one process of twelve, or after other models were
loaded. The tests reproduce it deterministically by changing the heap between
reads of the model.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from lxml import etree
from sbmlutils.native import open_document

from sbmlsim.units import Quantity, UnitsInformation
from tests.unit_models import document, group, mathml, xml

#: the kinetic laws of the patterns of 00856 (`nested`), BIOMD0000000064
#: (`siblings`) and BIOMD0000000450 (`inner`, a function which calls a function
#: twice), and the units of their math with the functions expanded
KINETIC_LAWS: dict[str, tuple[str, str]] = {
    "nested": ("multiply(multiply(k2, S3), multiply(C, time))", "mol * s"),
    "siblings": ("multiply(S1, C) * multiply(S2, time) * k1", "mol^2 * s/l"),
    "inner": ("outer(S1, S2, C, time)", "mol^2 * s/l"),
}

#: the function definitions of the kinetic laws
FUNCTIONS: dict[str, str] = {
    "multiply": "lambda(x, y, x * y)",
    "outer": "lambda(a, b, c, t, multiply(a, c) * multiply(b, t))",
}


def function_calls_sbml(level: int = 2, version: int = 4) -> str:
    """Get the SBML of a model whose kinetic laws call function definitions."""
    doc = document(level, version)
    model = etree.SubElement(doc, "model")
    model.set("id", "function_calls")
    for fid, formula in FUNCTIONS.items():
        fd = etree.SubElement(
            group(model, "listOfFunctionDefinitions"), "functionDefinition"
        )
        fd.set("id", fid)
        fd.append(mathml(formula))
    for uid, kind, exponent in (
        ("substance", "mole", 1),
        ("volume", "litre", 1),
        ("time", "second", 1),
    ):
        udef = etree.SubElement(group(model, "listOfUnitDefinitions"), "unitDefinition")
        udef.set("id", uid)
        unit = etree.SubElement(group(udef, "listOfUnits"), "unit")
        unit.set("kind", kind)
        unit.set("exponent", str(exponent))
        unit.set("scale", str(0))
        unit.set("multiplier", str(1.0))
    if level > 2:
        model.set("substanceUnits", "substance")
        model.set("timeUnits", "time")
        model.set("volumeUnits", "volume")
        model.set("extentUnits", "substance")
    c = etree.SubElement(group(model, "listOfCompartments"), "compartment")
    c.set("id", "C")
    c.set("size", str(1.0))
    c.set("units", "volume")
    c.set("constant", "true")
    for sid in ("S1", "S2", "S3"):
        s = etree.SubElement(group(model, "listOfSpecies"), "species")
        s.set("id", sid)
        s.set("compartment", "C")
        s.set("initialAmount", str(1.0))
        s.set("substanceUnits", "substance")
        s.set("hasOnlySubstanceUnits", "false")
        s.set("boundaryCondition", "false")
        s.set("constant", "false")
    for pid in ("k1", "k2"):
        p = etree.SubElement(group(model, "listOfParameters"), "parameter")
        p.set("id", pid)
        p.set("value", str(1.0))
        p.set("constant", "true")
    for rid, (formula, _) in KINETIC_LAWS.items():
        r = etree.SubElement(group(model, "listOfReactions"), "reaction")
        r.set("id", rid)
        r.set("reversible", "false")
        if level > 2:
            r.set("fast", "false")
        sr = etree.SubElement(group(r, "listOfReactants"), "speciesReference")
        sr.set("species", "S3")
        if level > 2:
            sr.set("constant", "true")
        kl = etree.SubElement(r, "kineticLaw")
        kl.append(mathml(formula))
    return xml(doc)


def _units(sbml: str) -> dict[str, str]:
    """Get the derived units of the kinetic laws of a model."""
    uinfo = UnitsInformation.from_sbml(sbml)
    return {rid: uinfo[rid] for rid in KINETIC_LAWS}


def test_the_derived_units_of_function_calls_are_the_units_of_their_bodies() -> None:
    """A kinetic law which calls functions has the unit of the expanded math."""
    assert _units(function_calls_sbml()) == {
        rid: unit for rid, (_, unit) in KINETIC_LAWS.items()
    }


def test_the_derived_units_do_not_depend_on_the_heap() -> None:
    """The units of a model are the same whatever libsbml allocated before."""
    sbml = function_calls_sbml()
    expected = {rid: unit for rid, (_, unit) in KINETIC_LAWS.items()}
    rng = random.Random(0)
    kept: list[etree._Element] = []
    for _ in range(300):
        # nodes of several sizes allocated and some freed, which changes the
        # addresses libsbml gets for its temporary nodes
        nodes = [
            mathml("a * b + c" * rng.randint(1, 5)) for _ in range(rng.randint(0, 50))
        ]
        kept.extend(nodes[: rng.randint(0, len(nodes))])
        del nodes
        assert _units(sbml) == expected


def test_the_derived_units_do_not_change_the_document() -> None:
    """The document the units are read from keeps its function calls."""
    doc = open_document(function_calls_sbml())
    before = doc.xml
    UnitsInformation.from_sbml_doc(doc)
    assert doc.xml == before


#: the script of a fresh process: it loads other models first, then the model
#: with the function calls and the factor units, and prints their units
SCRIPT = """
import json, sys
from sbmlsim.model import SBMLModel
for path in sys.argv[4:]:
    SBMLModel(source=path).uinfo
model = SBMLModel(source=sys.argv[1])
factor = SBMLModel(source=sys.argv[2])
print(json.dumps({
    "kinetic_laws": {rid: model.uinfo[rid] for rid in json.loads(sys.argv[3])},
    "factor": factor.uinfo.unit_ids["u_factor"],
}))
"""


def _fresh(
    model: Path, factor: Path, before: list[Path], seed: int
) -> dict[str, object]:
    """Get the units of the models in a fresh process."""
    env = {**os.environ, "PYTHONHASHSEED": str(seed)}
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(model), str(factor)]
        + [json.dumps(list(KINETIC_LAWS))]
        + [str(p) for p in before],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def _factor_sbml(multiplier: float) -> str:
    """Get the SBML of a model with a unit of a factor which is no prefix."""
    doc = document(3, 2)
    model = etree.SubElement(doc, "model")
    model.set("id", f"factor_{multiplier:g}".replace(".", "_"))
    udef = etree.SubElement(group(model, "listOfUnitDefinitions"), "unitDefinition")
    udef.set("id", "u_factor")
    unit = etree.SubElement(group(udef, "listOfUnits"), "unit")
    unit.set("kind", "gram")
    unit.set("exponent", str(1))
    unit.set("scale", str(0))
    unit.set("multiplier", str(multiplier))
    p = etree.SubElement(group(model, "listOfParameters"), "parameter")
    p.set("id", "p")
    p.set("value", str(1.0))
    p.set("constant", "true")
    p.set("units", "u_factor")
    return xml(doc)


@pytest.mark.parametrize("level, version", [(2, 4), (3, 2)])
def test_the_units_are_the_same_in_fresh_processes(
    tmp_path: Path, level: int, version: int
) -> None:
    """The units do not depend on the hash seed or the models loaded before."""
    from sbmlsim.resources import DEMO_SBML, REPRESSILATOR_SBML

    model = tmp_path / "function_calls.xml"
    model.write_text(function_calls_sbml(level, version), encoding="utf-8")
    factor_a = tmp_path / "factor_a.xml"
    factor_a.write_text(_factor_sbml(7.0), encoding="utf-8")
    factor_b = tmp_path / "factor_b.xml"
    factor_b.write_text(_factor_sbml(3.0), encoding="utf-8")

    runs = [
        _fresh(model, factor_b, [], seed=1),
        _fresh(model, factor_b, [factor_a, Path(REPRESSILATOR_SBML)], seed=2),
        _fresh(model, factor_b, [Path(DEMO_SBML), factor_b, factor_a], seed=3),
    ]
    assert all(run == runs[0] for run in runs), runs
    if level == 2:
        assert runs[0]["kinetic_laws"] == {
            rid: unit for rid, (_, unit) in KINETIC_LAWS.items()
        }


@pytest.mark.parametrize(
    "formula", ["S^n", "S^n / K^n", "(S^n / K^n) / (1 + S^n / K^n)"]
)
def test_a_derived_unit_libsbml_cannot_determine_is_read(formula: str) -> None:
    """A power to a local parameter of level 2 is read without an error.

    libsbml gives it the exponent `-2^31` and in a quotient the multiplier 0,
    whose factor divided by zero (7 models of BioModels of level 2).
    """
    doc = document(2, 4)
    model = etree.SubElement(doc, "model")
    model.set("id", "undetermined")
    udef = etree.SubElement(group(model, "listOfUnitDefinitions"), "unitDefinition")
    udef.set("id", "mM")
    for kind, scale, exponent in (
        ("mole", -3, 1),
        ("litre", 0, -1),
    ):
        unit = etree.SubElement(group(udef, "listOfUnits"), "unit")
        unit.set("kind", kind)
        unit.set("scale", str(scale))
        unit.set("exponent", str(exponent))
        unit.set("multiplier", str(1.0))
    c = etree.SubElement(group(model, "listOfCompartments"), "compartment")
    c.set("id", "C")
    c.set("size", str(1.0))
    s = etree.SubElement(group(model, "listOfSpecies"), "species")
    s.set("id", "S")
    s.set("compartment", "C")
    s.set("initialConcentration", str(1.0))
    r = etree.SubElement(group(model, "listOfReactions"), "reaction")
    r.set("id", "r")
    r.set("reversible", "false")
    etree.SubElement(group(r, "listOfReactants"), "speciesReference", species="S")
    kl = etree.SubElement(r, "kineticLaw")
    kl.append(mathml(formula))
    for pid, value, unit_id in (("n", 1.9, "dimensionless"), ("K", 4.0, "mM")):
        p = etree.SubElement(group(kl, "listOfParameters"), "parameter")
        p.set("id", pid)
        p.set("value", str(value))
        p.set("units", unit_id)

    UnitsInformation.from_sbml(xml(doc))


def _odd_model(seconds: float) -> str:
    """Get the SBML of a model of a unit `odd` of a factor which is no prefix."""
    from tests.simulator.models import sbml

    return sbml(
        f"""
model odd_{str(seconds).replace(".", "_")}
  unit odd = {seconds} second
  k = 2 odd; k has odd
  x = 0
  x' = 1e-3
end
"""
    )


def test_a_unit_id_of_two_models_converts_per_model_in_results() -> None:
    """The results and references of each model read its own unit of an id.

    sbmlsim-core names the unit `odd` of both models `odd`; the names of
    sbmlsim tell them apart, so a result of the second model is not read with
    the unit of the first one.
    """
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulation.sampling import references
    from sbmlsim.simulator import Simulator

    simulator = Simulator(n_workers=1)
    for seconds in (7.3, 3.0, 7.3):
        model = simulator.load(_odd_model(seconds))
        simulation = Simulation(end=1.0, steps=2)
        result = simulator.run(model, simulation)
        unit = result.ds.attrs["units"]["k"]
        assert unit == model.uinfo["k"]
        assert simulator.output_units(model, simulation)["k"] == unit
        assert result.q["k"].to("s").magnitude[0] == pytest.approx(2.0 * seconds)
        reference = references(model, ["k"])["k"]
        assert isinstance(reference, Quantity)
        assert reference.to("s").magnitude == pytest.approx(2.0 * seconds)
