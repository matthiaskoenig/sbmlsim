"""A derived target which a rate rule changes, in the service and in the bundle.

The toy model of `_model` injects a bolus `IVDOSE` by a rate rule into the
amount `A`, which a rate rule eliminates; the concentration `C` is an
assignment rule of `A` and, in its algebraic variant, `Z` an entity an
algebraic rule determines. The panel derives the bolus from the body weight,
`0.5 * bw`: the initial value of the variable of a rate rule is the start of
its integration, which the service sets before the initialization and the
bundle as an initial assignment, so both answer the same curves, to the bit.
The variable of an assignment rule and an entity an algebraic rule determines
are no derived targets: the service refuses them when it starts and the
export when it builds the bundle.
"""

import json
import re
from pathlib import Path

import libsbml
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from sbmlsim.panel import Knob, Panel, PanelCurve, PanelSimulation
from sbmlsim.panel_sbml import ALGEBRAIC_RULE, ASSIGNMENT_RULE, rule_variables
from sbmlsim.project import Project
from sbmlsim.serve.app import create_app
from sbmlsim.serve.export import BUNDLE_FILE, build_bundle, export_bundles
from sbmlsim.serve.runner import ModelEntry, ModelRegistry
from tests.serve.recipes import bundle_model, engine_curves

#: the route of the simulation of the panel
ROUTE = "/api/models/rate/panels/bolus/simulate"


def _model(algebraic: bool = False) -> str:
    """Get the SBML of the toy model, with the algebraic rule of `Z` or without."""
    doc = libsbml.SBMLDocument(3, 2)
    model: libsbml.Model = doc.createModel()
    model.setId("rate_toy")
    model.setTimeUnits("second")
    compartment: libsbml.Compartment = model.createCompartment()
    compartment.setId("V")
    compartment.setSize(2.0)
    compartment.setConstant(True)
    compartment.setSpatialDimensions(3)
    values = {
        "bw": (70.0, True),
        "ki": (1.5, True),
        "ke": (0.2, True),
        "IVDOSE": (0.0, False),
        "A": (0.0, False),
        "C": (0.0, False),
    }
    if algebraic:
        values["Z"] = (0.0, False)
    for sid, (value, constant) in values.items():
        parameter: libsbml.Parameter = model.createParameter()
        parameter.setId(sid)
        parameter.setValue(value)
        parameter.setConstant(constant)
    for variable, formula in (
        ("IVDOSE", "-ki * IVDOSE"),
        ("A", "ki * IVDOSE - ke * A"),
    ):
        rate: libsbml.RateRule = model.createRateRule()
        rate.setVariable(variable)
        rate.setMath(libsbml.parseL3Formula(formula))
    assignment: libsbml.AssignmentRule = model.createAssignmentRule()
    assignment.setVariable("C")
    assignment.setMath(libsbml.parseL3Formula("A / V"))
    if algebraic:
        rule: libsbml.AlgebraicRule = model.createAlgebraicRule()
        rule.setMath(libsbml.parseL3Formula("Z - 2 * A"))
    return libsbml.writeSBMLToString(doc)


def _panel(target: str = "IVDOSE") -> Panel:
    """Get the panel of the bolus, which derives `target` from the body weight."""
    return Panel(
        id="bolus",
        title="Bolus of the body weight",
        knobs=(Knob(id="bw", label="body weight", min=40.0, max=120.0, default=70.0),),
        curves=(
            PanelCurve(id="IVDOSE", label="bolus"),
            PanelCurve(id="A", label="amount"),
            PanelCurve(id="C", label="concentration"),
        ),
        simulation=PanelSimulation(end=30.0, points=60, derived={target: "0.5 * bw"}),
    )


def _project(directory: Path, panel: Panel, algebraic: bool = False) -> Project:
    """Get the project of the toy model with the panel, its SBML in `directory`."""
    path = directory / "rate_toy.xml"
    path.write_text(_model(algebraic), encoding="utf-8")
    return Project(
        name="rate_toy",
        title="A bolus of a rate rule",
        root=directory,
        variants={"rate_toy": path},
        panels={panel.id: panel},
    )


def _unchecked(project: Project) -> ModelRegistry:
    """Get the registry of a project without the checks of the startup."""
    return ModelRegistry({"rate": ModelEntry(id="rate", project=project, title="t")})


def test_the_rules_of_a_model_are_read() -> None:
    model = libsbml.readSBMLFromString(_model(algebraic=True)).getModel()
    assert rule_variables(model) == {"C": ASSIGNMENT_RULE, "Z": ALGEBRAIC_RULE}
    model = libsbml.readSBMLFromString(_model()).getModel()
    assert rule_variables(model) == {"C": ASSIGNMENT_RULE}


@pytest.mark.parametrize(
    ("values", "grid"),
    [({}, {}), ({"bw": 95.0}, {}), ({}, {"bw": 3}), ({}, {"bw": [50.0, 110.0]})],
)
def test_a_derived_target_of_a_rate_rule_runs_as_the_service(
    values: dict[str, float], grid: dict[str, object], tmp_path: Path
) -> None:
    """The service and the recipe of the bundle start the bolus at its derived value."""
    registry = ModelRegistry.of_projects({"rate": _project(tmp_path, _panel())})
    with TestClient(create_app(registry)) as client:
        response = client.post(ROUTE, json={"values": values, "grid": grid})
    assert response.status_code == 200
    served = response.json()
    assert served["status"]["failed"] == []
    export_bundles(registry, tmp_path / "bundles")
    directory = tmp_path / "bundles" / "rate"
    content = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
    run = content["answers"][content["variant"]]["panels"]["bolus"]["run"]
    assert run["model"].startswith("rate_toy-")
    assert run["x"] == served["x"]
    model = bundle_model(directory, content, run)
    if not grid:
        points = [values.get("bw", 70.0)]
    elif isinstance(grid["bw"], list):
        points = grid["bw"]
    else:
        points = [40.0, 80.0, 120.0]
    for k, bw in enumerate(points):
        curves = engine_curves(model, run, {"bw": bw})
        # the bolus starts at its derived value and empties into the amount
        assert curves["IVDOSE"][0] == 0.5 * bw
        assert curves["A"][0] == 0.0
        for curve, rows in curves.items():
            assert np.array_equal(rows, np.asarray(served["curves"][curve][k]))


@pytest.mark.parametrize(
    ("target", "kind", "algebraic"),
    [("C", ASSIGNMENT_RULE, False), ("Z", ALGEBRAIC_RULE, True)],
)
def test_a_derived_target_of_an_assignment_or_algebraic_rule_is_refused(
    target: str, kind: str, algebraic: bool, tmp_path: Path
) -> None:
    """The service refuses it when it starts and the export when it builds."""
    project = _project(tmp_path, _panel(target), algebraic)
    message = f"The derived target '{target}' of the panel 'bolus'"
    with pytest.raises(ValueError, match=re.escape(message)) as served:
        ModelRegistry.of_projects({"rate": project})
    assert f"is set by an {kind} of the model" in str(served.value)
    with pytest.raises(ValueError, match=re.escape(message)) as exported:
        build_bundle(_unchecked(project), "rate")
    assert f"is set by an {kind} of the model" in str(exported.value)
