"""One SBML per variant in a bundle, whatever its panels derive.

The panels, map panels and live figures of a variant run on one SBML of the
bundle (`sbmlsim.serve.export._variant_sbml`): the SBML of the variant with
the derived targets of every set of its panels, which a selector chooses, and
the value of the model where the selector is 0. The recipe of a run of every
set and of a run without one reproduces the service by its bits, also for
numbers of 17 digits, which libsbml would write with 15, and for a derived
target which the model assigns itself.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import libsbml
import numpy as np
import pytest

from sbmlsim.panel import (
    App,
    AppPage,
    AppVariant,
    Knob,
    Panel,
    PanelCurve,
    PanelSimulation,
)
from sbmlsim.project import Project
from sbmlsim.serve.export import (
    BUNDLE_FILE,
    MODELS_DIR,
    SBML_FILE,
    SELECTOR,
    _derived_set,
    _DerivedSet,
    _Reads,
    _variant_sbml,
    _VariantModel,
    build_bundle,
    export_bundles,
)
from sbmlsim.serve.runner import ModelRegistry
from sbmlsim.simulator.formula import formula_mathml
from tests.serve.test_export import _recipe_curves

#: a number of 17 significant digits, which libsbml writes as 0.3
EXACT = 0.30000000000000004

#: a decay of `S` at the rate `f * g`, where the model assigns `f = 2 * k`
SBML = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="decay" timeUnits="second">
    <listOfCompartments>
      <compartment id="c" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="{EXACT!r}" constant="true"/>
      <parameter id="f" constant="true"/>
      <parameter id="g" value="{EXACT!r}" constant="true"/>
    </listOfParameters>
    <listOfInitialAssignments>
      <initialAssignment symbol="f">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn type="integer"> 2 </cn><ci> k </ci></apply></math>
      </initialAssignment>
    </listOfInitialAssignments>
    <listOfReactions>
      <reaction id="decay" reversible="false">
        <listOfReactants><speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci> f </ci><ci> g </ci><ci> S </ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""


def _panel(panel_id: str, knob: Knob, derived: dict[str, str]) -> Panel:
    return Panel(
        id=panel_id,
        title=panel_id,
        knobs=(knob,),
        curves=(PanelCurve(id="S", label="S"),),
        simulation=PanelSimulation(end=5.0, points=20, derived=derived),
    )


#: a knob without a target which the derived targets read
X = Knob(id="x", label="x", min=0.5, max=2.0, default=1.0, steps=3)
#: a knob of the rate the model assigns `f` from
K = Knob(id="k", label="k", target="k", min=0.1, max=1.0, default=EXACT, steps=3)

PANELS = (
    # two sets of derived targets, one of which derives `f`, which the model
    # assigns itself, and a panel without one, whose knob sets what `f` reads
    _panel("both", X, {"f": f"x * {EXACT!r}", "g": "x / 3"}),
    _panel("rate", X, {"g": f"{EXACT!r} * x"}),
    _panel("plain", K, {}),
)


def _project(directory: Path, *variants: str) -> Project:
    paths = {}
    for name in variants:
        path = directory / f"{name}.xml"
        path.write_text(SBML, encoding="utf-8")
        paths[name] = path
    return Project(
        name="decay",
        root=directory,
        variants=paths,
        panels={panel.id: panel for panel in PANELS},
    )


def _client(registry: ModelRegistry) -> Any:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    return TestClient(create_app(registry))


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> ModelRegistry:
    return ModelRegistry.of_projects(
        {"decay": _project(tmp_path_factory.mktemp("decay"), "default")}
    )


@pytest.fixture(scope="module")
def exported(
    registry: ModelRegistry, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, Any]]:
    out = tmp_path_factory.mktemp("bundles")
    export_bundles(registry, out)
    directory = out / "decay"
    return directory, json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))


def test_the_runs_of_a_variant_share_one_sbml(
    exported: tuple[Path, dict[str, Any]],
) -> None:
    directory, content = exported
    panels = content["answers"][content["variant"]]["panels"]
    keys = {panels[one]["run"]["model"] for one in ("both", "rate", "plain")}
    # a model key per set of derived targets and its selections, one SBML
    assert len(keys) == 3
    assert {content["models"][key]["compiled"] for key in keys} == {
        f"{MODELS_DIR}/default"
    }
    assert [path.name for path in (directory / MODELS_DIR).iterdir()] == ["default"]
    selected = {
        one: dict(panels[one]["run"]["preinit"]).get(SELECTOR)
        for one in ("both", "rate", "plain")
    }
    assert selected == {"both": 1.0, "rate": 2.0, "plain": None}


def test_the_sbml_of_a_variant_keeps_its_numbers(
    exported: tuple[Path, dict[str, Any]],
) -> None:
    """Every number of the model and of a formula is the double of its text."""
    directory, _ = exported
    text = (directory / MODELS_DIR / "default" / SBML_FILE).read_text(encoding="utf-8")
    assert text.count(repr(EXACT)) == 5
    model = libsbml.readSBMLFromString(text).getModel()
    assert model.getParameter("k").getValue() == EXACT
    # the formulas of the sets and else the initial assignment of the model
    f = libsbml.formulaToL3String(model.getInitialAssignmentBySymbol("f").getMath())
    assert f == f"piecewise(panel_knob__x * 0.3, {SELECTOR} == 1, 2 * k)"
    g = libsbml.formulaToL3String(model.getInitialAssignmentBySymbol("g").getMath())
    assert g == (
        f"piecewise(panel_knob__x / 3, {SELECTOR} == 1, 0.3 * panel_knob__x, "
        f"{SELECTOR} == 2, 0.3)"
    )


@pytest.mark.parametrize(
    ("panel_id", "values", "grid"),
    [
        ("both", {"x": 1.7}, {}),
        ("both", {}, {"x": 3}),
        ("rate", {"x": 0.6}, {}),
        # `f` of the model follows the knob of `k` through its own assignment
        ("plain", {"k": 0.9}, {}),
        ("plain", {}, {"k": 3}),
    ],
)
def test_the_recipe_of_every_run_of_a_variant_reproduces_the_service(
    registry: ModelRegistry,
    exported: tuple[Path, dict[str, Any]],
    panel_id: str,
    values: dict[str, float],
    grid: dict[str, int],
) -> None:
    directory, content = exported
    with _client(registry) as client:
        response = client.post(
            f"/api/models/decay/panels/{panel_id}/simulate",
            json={"values": values, "grid": grid},
        )
    assert response.status_code == 200, response.text
    served = response.json()
    assert served["status"]["failed"] == []
    curves = _recipe_curves(directory, content, "", panel_id, values, grid)
    for curve_id, rows in curves.items():
        np.testing.assert_array_equal(
            rows, np.asarray(served["curves"][curve_id], dtype=float), curve_id
        )


def test_variants_of_one_sbml_share_its_directory(tmp_path: Path) -> None:
    project = _project(tmp_path, "male", "female").replace(
        app=App(
            title="decay",
            pages=(AppPage(id="decay", title="decay", panels=("plain",)),),
            variants=(
                AppVariant(id="male", label="male"),
                AppVariant(id="female", label="female"),
            ),
        )
    )
    bundle = build_bundle(ModelRegistry.of_projects({"decay": project}), "decay")
    assert list(bundle.sbml) == ["male"]
    variants = {model["variant"] for model in bundle.content["models"].values()}
    assert variants == {"male", "female"}
    assert {model["compiled"] for model in bundle.content["models"].values()} == {
        f"{MODELS_DIR}/male"
    }


def test_a_derived_target_without_a_value_in_the_model_is_refused() -> None:
    """The runs which do not derive it would have no value of it.

    The engine core refuses a parameter without a value, so the service never
    gets that far; the bundle refuses it on its own, naming the panel.
    """
    sbml = SBML.replace(
        f'<parameter id="g" value="{EXACT!r}" constant="true"/>',
        '<parameter id="g" constant="true"/>',
    )
    assert sbml != SBML
    model = SimpleNamespace(sbml=sbml)
    with pytest.raises(ValueError, match="'g' of the panel 'both' has no value"):
        _derived_set(_VariantModel(sbml=sbml), model, PANELS[0], "default", _Reads())  # ty: ignore[invalid-argument-type]


def _held(sbml: str) -> _VariantModel:
    """The model of a variant of one set which derives `f` of a model."""
    return _VariantModel(
        sbml=sbml,
        parameters={"x": "panel_knob__x"},
        defaults={"panel_knob__x": 1.0},
        selector=SELECTOR,
        sets={
            "default-0": _DerivedSet(
                number=1,
                formulas={"f": formula_mathml("x * 2", {"x": "panel_knob__x"})},
            )
        },
    )


def test_the_annotated_initial_assignment_of_a_model_is_its_content() -> None:
    math = '<apply><times/><cn type="integer"> 2 </cn><ci> k </ci></apply>'
    annotated = SBML.replace(
        math,
        f"<semantics>{math}<annotation encoding='text'>twice k</annotation></semantics>",
    )
    assert annotated != SBML
    text = _variant_sbml(_held(annotated))
    model = libsbml.readSBMLFromString(text).getModel()
    f = libsbml.formulaToL3String(model.getInitialAssignmentBySymbol("f").getMath())
    assert f == f"piecewise(panel_knob__x * 2, {SELECTOR} == 1, 2 * k)"


def test_prefixed_math_survives_the_replacement_of_its_wrapper() -> None:
    """The fallback expression inherits its prefix from a discarded wrapper."""
    body = '<apply><times/><cn type="integer"> 2 </cn><ci> k </ci></apply>'
    annotated = SBML.replace(
        body,
        '<semantics xmlns:m="http://www.w3.org/1998/Math/MathML">'
        '<m:apply><m:times/><m:cn type="integer">2</m:cn><m:ci>k</m:ci></m:apply>'
        "</semantics>",
    )
    text = _variant_sbml(_held(annotated))
    assert "<m:apply" in text
    doc = libsbml.readSBMLFromString(text)
    assert doc.getNumErrors() == 0
    assignment = doc.getModel().getInitialAssignmentBySymbol("f")
    assert libsbml.formulaToL3String(assignment.getMath()) == (
        f"piecewise(panel_knob__x * 2, {SELECTOR} == 1, 2 * k)"
    )


def test_an_initial_assignment_without_math_is_named() -> None:
    math = '<math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn type="integer"> 2 </cn><ci> k </ci></apply></math>'
    empty = SBML.replace(math, '<math xmlns="http://www.w3.org/1998/Math/MathML"/>')
    assert empty != SBML
    with pytest.raises(
        ValueError, match="initial assignment of 'f' of the model has no math"
    ):
        _variant_sbml(_held(empty))
