"""The text a reader sees for a unit (`sbmlsim.units.short_unit`).

A unit definition whose factor is no prefix is a unit of the registry of the
name `<id>_<hash>`, which is computed with and never shown: a reader sees the
name the SBML gives the unit definition, else its expression with the factor
as a number. A unit of pint and a unit id with a prefix are their short form.
"""

from collections.abc import Iterator
from pathlib import Path

import libsbml
import pytest

import sbmlsim.units
from sbmlsim.data import Data
from sbmlsim.experiment import ExperimentRunner, SimulationExperiment
from sbmlsim.fit.report import FitReport
from sbmlsim.model import AbstractModel
from sbmlsim.model.model_sbml import load_model
from sbmlsim.plot import Axis, Figure
from sbmlsim.plot.resolve import figure_chart
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.task import Task
from sbmlsim.units import (
    UNIT_HASH_LENGTH,
    UnitsInformation,
    short_unit,
    unit_definition_names,
    unit_label,
)

#: the name the SBML gives the unit of a clearance per body surface area
NAME = "ml/min/1.73 m2"

#: the expression of that unit without a name
EXPRESSION = "0.000578035 l/m²/min"


def clearance_sbml(path: Path, name: str | None = NAME) -> Path:
    """Write a model of a clearance `crcl` per body surface area.

    The unit `ml_per_min_1p73m2` is a millilitre per minute and 1.73 m²,
    `0.000578035 litre / (60 second * metre^2)`, a factor which is no prefix,
    named `name`; `crcl_bare` has the same unit without a name, `k` the unit
    `ml_per_min` of a prefix and `crcl_kg` the clearance per kilogram.
    """
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId("clearance")
    model.setTimeUnits("min")

    def unit(uid: str, parts: list[tuple[int, int, int, float]], label: str | None):
        definition = model.createUnitDefinition()
        definition.setId(uid)
        if label:
            definition.setName(label)
        for kind, exponent, scale, multiplier in parts:
            one = definition.createUnit()
            one.setKind(kind)
            one.setExponent(exponent)
            one.setScale(scale)
            one.setMultiplier(multiplier)

    litre, second = libsbml.UNIT_KIND_LITRE, libsbml.UNIT_KIND_SECOND
    metre, kilogram = libsbml.UNIT_KIND_METRE, libsbml.UNIT_KIND_KILOGRAM
    clearance = [(litre, 1, 0, 0.000578035), (second, -1, 0, 60.0), (metre, -2, 0, 1.0)]
    unit("min", [(second, 1, 0, 60.0)], "min")
    unit("ml_per_min_1p73m2", clearance, name)
    unit("ml_per_min_1p73m2_bare", clearance, None)
    unit("ml_per_min", [(litre, 1, -3, 1.0), (second, -1, 0, 60.0)], "ml/min")
    unit("ml_per_min_1p73m2_kg", [*clearance, (kilogram, -1, 0, 1.0)], None)
    for pid, units in (
        ("crcl", "ml_per_min_1p73m2"),
        ("crcl_bare", "ml_per_min_1p73m2_bare"),
        ("k", "ml_per_min"),
        ("crcl_kg", "ml_per_min_1p73m2_kg"),
    ):
        parameter = model.createParameter()
        parameter.setId(pid)
        parameter.setValue(90.0)
        parameter.setUnits(units)
        parameter.setConstant(pid == "k")
    for variable in ("crcl", "crcl_bare", "crcl_kg"):
        rule = model.createRateRule()
        rule.setVariable(variable)
        rule.setMath(libsbml.parseL3Formula(f"-0.01 * {variable} / (1 min)"))
    path.write_text(libsbml.writeSBMLToString(doc), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _recorded_units() -> Iterator[None]:
    """Keep the units of the models recorded by the process as they were."""
    units = dict(sbmlsim.units._MODEL_UNITS)
    names = dict(sbmlsim.units._MODEL_UNIT_NAMES)
    yield
    sbmlsim.units._MODEL_UNITS.clear()
    sbmlsim.units._MODEL_UNITS.update(units)
    sbmlsim.units._MODEL_UNIT_NAMES.clear()
    sbmlsim.units._MODEL_UNIT_NAMES.update(names)


@pytest.fixture
def sbml(tmp_path: Path) -> Path:
    return clearance_sbml(tmp_path / "clearance.xml")


def test_the_names_of_the_unit_definitions_are_read_from_the_sbml() -> None:
    sbml = (
        "<sbml><model><listOfUnitDefinitions>"
        '<unitDefinition id="a" name="ml/min/1.73 m&#178;"/>'
        "<unitDefinition name='mg &amp; kg' id='b' metaid=\"m\">"
        '<listOfUnits><unit kind="gram"/></listOfUnits></unitDefinition>'
        '<unitDefinition id="c"/><unitDefinition id="d" name="  "/>'
        '<unitDefinition id="e" x:name="other"/>'
        "</listOfUnitDefinitions>"
        '<listOfParameters><parameter id="p" name="no unit"/></listOfParameters>'
        "</model></sbml>"
    )
    assert unit_definition_names(sbml) == {"a": "ml/min/1.73 m²", "b": "mg & kg"}


def test_a_unit_whose_factor_is_no_prefix_is_named_by_its_sbml_name(
    sbml: Path,
) -> None:
    units = UnitsInformation.from_sbml(sbml)
    # the registry computes with a name of its own
    name = units["crcl"]
    assert name.startswith("ml_per_min_1p73m2_")
    assert len(name) == len("ml_per_min_1p73m2_") + UNIT_HASH_LENGTH
    assert short_unit(name) == NAME
    assert short_unit(units.ureg.Unit(name)) == NAME
    assert unit_label("crcl", name) == f"crcl [{NAME}]"


def test_a_unit_without_a_name_is_its_expression(sbml: Path) -> None:
    units = UnitsInformation.from_sbml(sbml)
    assert short_unit(units["crcl_bare"]) == EXPRESSION
    assert short_unit(units["crcl_kg"]) == "0.000578035 l/kg/m²/min"
    # in a product with other units the unit is its expression, also with a name
    assert short_unit(f"{units['crcl']} / kilogram") == "0.000578035 l/kg/m²/min"
    assert short_unit(units.ureg.Unit(units["crcl"]) ** 2) == "3.34124e-07 l²/m⁴/min²"


def test_a_unit_of_a_prefix_and_a_unit_of_pint_are_their_short_form(
    sbml: Path,
) -> None:
    units = UnitsInformation.from_sbml(sbml)
    assert units["k"] == "ml/min"
    assert short_unit(units["k"]) == "ml/min"
    assert short_unit("nanogram / milliliter") == "ng/ml"
    assert short_unit("hr") == "h"
    assert short_unit("dimensionless") == ""
    assert short_unit("") == ""
    assert short_unit(None) == ""
    assert short_unit("no_unit_at_all") == "no_unit_at_all"


def test_two_names_of_one_unit_name_none(tmp_path: Path) -> None:
    """Models which name one unit differently show its expression, whatever their order."""
    UnitsInformation.from_sbml(clearance_sbml(tmp_path / "a.xml", "ml/min/1.73m2 A"))
    units = UnitsInformation.from_sbml(
        clearance_sbml(tmp_path / "b.xml", "ml/min/1.73m2 B")
    )
    assert short_unit(units["crcl"]) == EXPRESSION


class ClearanceFigure(SimulationExperiment):
    """A figure of the clearance in its unit id."""

    sbml: Path

    def models(self) -> dict:
        return {"m": AbstractModel(source=self.sbml)}

    def simulations(self) -> dict:
        return {"sim": Simulation(end=10.0, steps=10)}

    def tasks(self) -> dict:
        return {"task": Task(model="m", simulation="sim")}

    def data(self) -> dict:
        self.add_selections_data(["time", "crcl", "crcl_bare"])
        return {}


@pytest.mark.parametrize(
    ("selection", "unit", "shown"),
    [
        ("crcl", "ml_per_min_1p73m2", NAME),
        ("crcl_bare", "ml_per_min_1p73m2_bare", EXPRESSION),
        ("crcl", None, None),
    ],
)
def test_the_axis_of_a_figure_shows_the_text_of_its_unit(
    sbml: Path, selection: str, unit: str | None, shown: str | None
) -> None:
    ClearanceFigure.sbml = sbml
    runner = ExperimentRunner(
        experiment_classes=[ClearanceFigure],
        simulator=Simulator(),
        base_path=sbml.parent,
        data_path=sbml.parent,
        on_error="raise",
    )
    experiment = runner.experiments["ClearanceFigure"]
    experiment.run(runner.simulator)
    figure = Figure(experiment=experiment, sid="clearance", num_rows=1, num_cols=1)
    plot = figure.create_plots(
        xaxis=Axis("time", unit="min"), yaxis=Axis("clearance", unit=unit)
    )[0]
    plot.curve(x=Data("time", task="task"), y=Data(selection, task="task"))
    spec = figure_chart(experiment, figure).spec()
    (panel,) = spec["plots"]
    assert panel["y"].get("unit") == shown
    (curve,) = panel["elements"]
    # the values are the ones of the model, the unit only names them
    assert curve["y"][0] == pytest.approx(90.0)
    assert "_" not in spec["plots"][0]["y"].get("unit", "")


def test_the_label_of_a_fit_report_shows_the_text_of_its_unit(sbml: Path) -> None:
    units = load_model(sbml).uinfo
    assert FitReport._with_unit("crcl", units["crcl"]) == f"crcl [{NAME}]"
    assert FitReport._with_unit("crcl", units["crcl_bare"]) == f"crcl [{EXPRESSION}]"
    assert FitReport._with_unit("k", "ml/min") == "k [ml/min]"
