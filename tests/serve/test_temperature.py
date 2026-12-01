"""Knobs of a temperature: a unit with an offset converts as its target holds it.

SBML has no unit with an offset, so a model holds a temperature either as an
absolute temperature (a kelvin) or as the number of its degrees on a scale in
a step of that scale (a kelvin for °C), which its unit id names: `delta_degC`
as pint names the step, or `degC` itself. A knob in °C sets 310.15 for 37 °C
in the first and 37 in the second, in the service and in the recipe of the
static bundle alike (#792).
"""

import json
import math
from pathlib import Path
from typing import Any

import libsbml
import numpy as np
import pytest

from sbmlsim.model.model_sbml import load_model
from sbmlsim.panel import Knob, Panel, PanelCurve, PanelDosing, PanelSimulation
from sbmlsim.project import Project
from sbmlsim.serve.export import BUNDLE_FILE, build_bundle, export_bundles
from sbmlsim.serve.runner import ModelEntry, ModelRegistry, knob_conversion
from sbmlsim.units import UnitsInformation
from tests.serve.test_export import _recipe_curves


def thermo_sbml(path: Path, uid: str = "delta_degC", multiplier: float = 1.0) -> Path:
    """Write a model whose temperature `T` is declared in the unit `uid`.

    The unit is a kelvin times `multiplier`; `T_abs` is the absolute
    temperature the model computes from `T` as a reading on the Celsius scale,
    `T + 273.15`, and the decay of `S` reads it.
    """
    doc = libsbml.SBMLDocument(3, 1)
    model = doc.createModel()
    model.setId("thermo")
    model.setTimeUnits("min")

    def unit(uid: str, kind: int, exponent: int = 1, multiplier: float = 1.0) -> None:
        definition = model.createUnitDefinition()
        definition.setId(uid)
        one = definition.createUnit()
        one.setKind(kind)
        one.setExponent(exponent)
        one.setScale(0)
        one.setMultiplier(multiplier)

    unit("min", libsbml.UNIT_KIND_SECOND, multiplier=60.0)
    unit("per_min", libsbml.UNIT_KIND_SECOND, exponent=-1, multiplier=60.0)
    unit("mmole", libsbml.UNIT_KIND_MOLE, multiplier=1e-3)
    if uid != "kelvin":
        unit(uid, libsbml.UNIT_KIND_KELVIN, multiplier=multiplier)
    compartment = model.createCompartment()
    compartment.setId("c")
    compartment.setSize(1.0)
    compartment.setConstant(True)
    compartment.setUnits("dimensionless")
    species = model.createSpecies()
    species.setId("S")
    species.setCompartment("c")
    species.setInitialAmount(1.0)
    species.setHasOnlySubstanceUnits(True)
    species.setBoundaryCondition(False)
    species.setConstant(False)
    species.setSubstanceUnits("mmole")
    temperature = 310.15 if uid == "kelvin" else 37.0
    for pid, value, units, constant in (
        ("T", temperature, uid, True),
        ("dose", 0.0, "mmole", True),
        ("T_abs", 0.0, "kelvin", False),
        ("k", 0.0, "per_min", False),
    ):
        parameter = model.createParameter()
        parameter.setId(pid)
        parameter.setValue(value)
        parameter.setUnits(units)
        parameter.setConstant(constant)
    absolute = "T" if uid == "kelvin" else f"T + 273.15 {uid}"
    for variable, formula in (
        ("T_abs", absolute),
        ("k", "0.001 per_min * T_abs / (1 kelvin)"),
    ):
        rule = model.createAssignmentRule()
        rule.setVariable(variable)
        rule.setMath(libsbml.parseL3Formula(formula))
    reaction = model.createReaction()
    reaction.setId("decay")
    reaction.setReversible(False)
    reaction.setFast(False)
    reactant = reaction.createReactant()
    reactant.setSpecies("S")
    reactant.setStoichiometry(1.0)
    reactant.setConstant(True)
    law = reaction.createKineticLaw()
    law.setMath(libsbml.parseL3Formula("k * S"))
    path.write_text(libsbml.writeSBMLToString(doc), encoding="utf-8")
    return path


def knob(unit: str | None, **changes: Any) -> Knob:
    """A knob of the temperature `T` in a unit."""
    fields: dict[str, Any] = {
        "id": "temperature",
        "label": "temperature",
        "target": "T",
        "unit": unit,
        "kind": "range",
        "min": 4.0,
        "max": 40.0,
        "steps": 4,
        "default": 37.0,
    }
    return Knob(**{**fields, **changes})


def panel(*knobs: Knob, dosing: tuple[PanelDosing, ...] = ()) -> Panel:
    """A panel of the temperatures and the decay of the model."""
    return Panel(
        id="thermo",
        title="thermo",
        knobs=knobs,
        curves=(
            PanelCurve(id="T", label="temperature"),
            PanelCurve(id="T_abs", label="absolute temperature"),
            PanelCurve(id="S", label="S"),
        ),
        simulation=PanelSimulation(end=10.0, points=10, dosing=dosing),
    )


def project(sbml: Path, *panels: Panel) -> Project:
    """A project of a model and its panels."""
    return Project(
        name="thermo",
        root=sbml.parent,
        variants={"default": sbml},
        panels={one.id: one for one in panels},
        simulator={"engine": "roadrunner"},
    )


def conversion(sbml: Path, one: Knob) -> tuple[float, float]:
    """The conversion of a knob into its target in a model."""
    return knob_conversion(load_model(sbml, "roadrunner"), one)


def test_the_units_name_the_unit_id_of_a_parameter(tmp_path: Path) -> None:
    units = UnitsInformation.from_sbml(thermo_sbml(tmp_path / "m.xml"))
    assert units["T"] == "kelvin"
    assert units.declared["T"] == "delta_degC"
    assert units.copy().declared == units.declared


@pytest.mark.parametrize(
    ("uid", "unit", "expected"),
    [
        # a reading on the Celsius scale, as pint names the step or the scale
        ("delta_degC", "°C", (1.0, 0.0)),
        ("delta_degC", "degF", (5 / 9, -160 / 9)),
        ("degC", "°C", (1.0, 0.0)),
        ("celsius", "°C", (1.0, 0.0)),
        # a step of a reading converts by its factor
        ("delta_degC", "Δ°C", (1.0, 0.0)),
        # an absolute temperature
        ("kelvin", "°C", (1.0, 273.15)),
        ("kelvin", "degF", (5 / 9, 459.67 * 5 / 9)),
        ("kelvin", "K", (1.0, 0.0)),
        ("temperature_unit", "°C", (1.0, 273.15)),
    ],
)
def test_a_knob_of_a_temperature_converts_as_its_target_holds_it(
    tmp_path: Path, uid: str, unit: str, expected: tuple[float, float]
) -> None:
    factor, offset = conversion(thermo_sbml(tmp_path / "m.xml", uid), knob(unit))
    assert math.isclose(factor, expected[0], rel_tol=1e-15)
    assert math.isclose(offset, expected[1], rel_tol=1e-14, abs_tol=1e-12)
    # 37 °C is the 37 of a reading and the 310.15 of an absolute temperature
    if unit == "°C":
        value = 37.0 * factor + offset
        assert value == (37.0 if uid in ("delta_degC", "degC", "celsius") else 310.15)


@pytest.mark.parametrize("units", ["temperature", "celsius"])
@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("°C", (1.0, 0.0)),
        ("K", (1.0, -273.15)),
        ("degF", (5 / 9, -160 / 9)),
    ],
)
def test_a_knob_of_a_temperature_in_the_unit_kind_celsius_is_absolute(
    tmp_path: Path, units: str, unit: str, expected: tuple[float, float]
) -> None:
    """The unit kind celsius of level 2 version 1 holds the temperature in °C.

    The model defines the offset itself, so the number of the model is the
    absolute temperature on the Celsius scale, which every unit of a
    temperature converts into: 37 °C and 310.15 K are 37, no reading in a step.
    """
    from tests.test_units import celsius_model

    sbml = tmp_path / "celsius.xml"
    sbml.write_text(celsius_model(units), encoding="utf-8")
    factor, offset = conversion(sbml, knob(unit))
    assert math.isclose(factor, expected[0], rel_tol=1e-15)
    assert math.isclose(offset, expected[1], rel_tol=1e-14, abs_tol=1e-12)
    value = {"°C": 37.0, "K": 310.15, "degF": 98.6}[unit]
    assert value * factor + offset == pytest.approx(37.0, rel=1e-14)
    # a step of the scale is no temperature on it
    with pytest.raises(ValueError, match="does not convert"):
        conversion(sbml, knob("Δ°C"))


@pytest.mark.parametrize(
    ("uid", "multiplier", "unit", "message"),
    [
        # a kelvin of pint is a temperature and a step alike
        ("delta_degC", 1.0, "K", "declare the knob in '°C' for a reading or in 'Δ°C'"),
        # an id of a scale whose definition is no step of it
        ("degF", 1.0, "°C", "which is no step of that scale"),
        ("delta_degC", 1.8, "°C", "which is no step of that scale"),
    ],
)
def test_an_ambiguous_temperature_is_refused(
    tmp_path: Path, uid: str, multiplier: float, unit: str, message: str
) -> None:
    sbml = thermo_sbml(tmp_path / "m.xml", uid, multiplier)
    with pytest.raises(ValueError, match=message):
        conversion(sbml, knob(unit))
    # when the service starts, naming the panel, the model and the variant
    with pytest.raises(ValueError, match="The panel 'thermo' of the model 'thermo'"):
        ModelRegistry.of_projects({"thermo": project(sbml, panel(knob(unit)))})


def test_a_temperature_knob_of_a_target_which_is_none_is_refused(
    tmp_path: Path,
) -> None:
    sbml = thermo_sbml(tmp_path / "m.xml")
    with pytest.raises(ValueError, match="does not convert"):
        conversion(sbml, knob("°C", target="dose"))


def test_a_dose_in_a_unit_with_an_offset_is_refused(tmp_path: Path) -> None:
    sbml = thermo_sbml(tmp_path / "m.xml")
    interval = Knob(
        id="every",
        label="every",
        unit="min",
        kind="range",
        min=0.0,
        max=5.0,
        steps=2,
        default=5.0,
    )
    dosed = panel(
        knob("°C"),
        interval,
        dosing=(PanelDosing(target="T", dose="temperature", interval="every"),),
    )
    # a dose is added to its target by its factor, which a reading has none of
    with pytest.raises(ValueError, match="a dose is added to its target"):
        ModelRegistry.of_projects({"thermo": project(sbml, dosed)})
    unchecked = ModelRegistry(
        {"thermo": ModelEntry(id="thermo", project=project(sbml, dosed), title="t")}
    )
    with pytest.raises(ValueError, match="is no bundle"):
        build_bundle(unchecked, "thermo")


def _client(registry: ModelRegistry) -> Any:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    return TestClient(create_app(registry))


@pytest.mark.parametrize(
    ("uid", "temperature", "absolute"),
    [
        # the model of a machine perfusion: the degrees Celsius as a kelvin step
        ("delta_degC", 37.0, 310.15),
        ("degC", 37.0, 310.15),
        # a model in kelvin
        ("kelvin", 310.15, 310.15),
    ],
)
def test_the_service_sets_the_temperature_the_model_means(
    tmp_path: Path, uid: str, temperature: float, absolute: float
) -> None:
    sbml = thermo_sbml(tmp_path / "m.xml", uid)
    registry = ModelRegistry.of_projects({"thermo": project(sbml, panel(knob("°C")))})
    with _client(registry) as client:
        response = client.post(
            "/api/models/thermo/panels/thermo/simulate",
            json={"values": {"temperature": 37.0}},
        )
        grid = client.post(
            "/api/models/thermo/panels/thermo/simulate",
            json={"grid": {"temperature": 4}},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["curves"]["T"][0] == [temperature] * 11
    np.testing.assert_allclose(body["curves"]["T_abs"][0], absolute, rtol=1e-15)
    assert body["units"]["T"] == "K"
    # the axis of a grid is in the unit of the knob
    assert grid.status_code == 200
    (dim,) = grid.json()["dims"]
    assert dim["unit"] == "°C"
    assert dim["values"] == [4.0, 16.0, 28.0, 40.0]
    offset = 0.0 if uid != "kelvin" else 273.15
    assert [row[0] for row in grid.json()["curves"]["T"]] == [
        value + offset for value in (4.0, 16.0, 28.0, 40.0)
    ]


@pytest.mark.parametrize(
    ("uid", "unit", "values", "grid"),
    [
        ("delta_degC", "°C", {"temperature": 30.0}, {}),
        ("delta_degC", "degF", {}, {"temperature": 3}),
        ("kelvin", "°C", {}, {"temperature": 4}),
    ],
)
def test_the_recipe_reproduces_the_temperature_of_the_service(
    tmp_path: Path,
    uid: str,
    unit: str,
    values: dict[str, float],
    grid: dict[str, int],
) -> None:
    sbml = thermo_sbml(tmp_path / "m.xml", uid)
    changes = {"min": 40.0, "max": 104.0, "default": 98.6} if unit == "degF" else {}
    registry = ModelRegistry.of_projects(
        {"thermo": project(sbml, panel(knob(unit, **changes)))}
    )
    export_bundles(registry, tmp_path / "export")
    exported = tmp_path / "export" / "thermo"
    content = json.loads((exported / BUNDLE_FILE).read_text(encoding="utf-8"))
    run = content["answers"][""]["panels"]["thermo"]["run"]
    recipe = run["knobs"]["temperature"]
    factor, offset = conversion(sbml, knob(unit))
    assert (recipe["factor"], recipe["offset"]) == (factor, offset)
    assert recipe["unit"] == unit
    with _client(registry) as client:
        response = client.post(
            "/api/models/thermo/panels/thermo/simulate",
            json={"values": values, "grid": grid},
        )
    assert response.status_code == 200
    served = response.json()
    assert served["status"]["failed"] == []
    curves = _recipe_curves(exported, content, "", "thermo", values, grid)
    for curve_id, rows in curves.items():
        # a value of a knob is the number the service sets, to the bit
        np.testing.assert_array_equal(
            rows, np.asarray(served["curves"][curve_id], dtype=float), curve_id
        )


def test_a_knob_without_an_offset_keeps_no_offset(tmp_path: Path) -> None:
    sbml = thermo_sbml(tmp_path / "m.xml")
    registry = ModelRegistry.of_projects(
        {
            "thermo": project(
                sbml,
                panel(
                    knob("Δ°C"),
                    knob(
                        None, id="plain", target="dose", min=0.0, max=1.0, default=0.0
                    ),
                ),
            )
        }
    )
    run = build_bundle(registry, "thermo").content["answers"][""]["panels"]["thermo"][
        "run"
    ]
    assert run["knobs"]["temperature"]["offset"] == 0.0
    assert run["knobs"]["plain"]["offset"] == 0.0
