"""The panel declaration in the annotation of the SBML model."""

import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim.panel import (
    Choice,
    Knob,
    Panel,
    PanelBand,
    PanelCurve,
    PanelData,
    PanelSimulation,
    PanelSteadyState,
    PanelUncertainty,
)
from sbmlsim.panel_sbml import (
    AT_ELEMENT,
    OLD_PANEL_NS,
    PANEL_NS,
    PanelProblem,
    panels_from_sbml,
    panels_to_annotation,
    read_panels,
    write_panels,
)
from sbmlsim.project import Project
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

#: the model the panels are written into, a model of the package
SBML_IN = REPRESSILATOR_SBML

MODELS = Path(__file__).parent / "data" / "models"
#: two panels, the second one with a range knob without its bounds
BROKEN_SBML = MODELS / "panels_broken.xml"
#: an RDF annotation and a `panels` element of another namespace
FOREIGN_SBML = MODELS / "panels_foreign.xml"
#: two panels of the id `renal`
DUPLICATE_SBML = MODELS / "panels_duplicate.xml"

#: the panel of `BROKEN_SBML` which can be read, the documented XML shape
DOCUMENTED = Panel(
    id="ok",
    title="Renal impairment",
    subtitle="hctz, single oral dose",
    x_label="time after the dose",
    y_label="plasma concentration",
    y_max=2.0,
    x_max=24.0,
    knobs=(
        Knob(
            id="dose",
            target="PODOSE_hctz",
            label="dose",
            unit="mg",
            kind="range",
            min=12.5,
            max=100.0,
            steps=9,
            default=25.0,
        ),
        Knob(
            id="crcl",
            label="creatinine clearance",
            unit="ml/min",
            kind="range",
            min=10.0,
            max=150.0,
            steps=8,
            choices=(
                Choice(label="normal", value=110.0),
                Choice(label="severe impairment", value=20.0),
            ),
            default=110.0,
        ),
    ),
    curves=(
        PanelCurve(id="[Cve_hctz]", label="hctz, plasma", unit="uM", scale="linear"),
    ),
    data=(
        PanelData(
            id="vormfelde2006",
            label="Vormfelde 2006",
            curve="[Cve_hctz]",
            dataset="Vormfelde2006_Fig2",
            x="time",
            y="mean",
            yerr="mean_sd",
            sel={"label": "hctz25"},
            at={"crcl": 110.0},
            conversion="1/(297.7 g/mole)",
        ),
    ),
    simulation=PanelSimulation(
        variant="hctz_body",
        end=1440.0,
        points=200,
        x_unit="hr",
        preinit={"BW": 75.0},
        derived={"f_renal_function": "min(crcl / 110, 1)"},
    ),
)


@pytest.fixture
def panel() -> Panel:
    """A panel of the repressilator with every field set."""
    return Panel(
        id="oscillation",
        title="The repressilator",
        subtitle="the protein over the decay of its mRNA",
        x_label="time after the dose",
        knobs=(
            Knob(
                id="beta",
                label="decay of the protein",
                target="beta",
                unit="dimensionless",
                kind="range",
                min=0.1,
                max=1.0,
                steps=5,
                default=0.2,
            ),
            Knob(
                id="n",
                label="hill coefficient",
                target="n",
                kind="choice",
                choices=(
                    Choice(label="two", value=2.0),
                    Choice(label="three", value=3.0),
                ),
                default=2.0,
            ),
        ),
        curves=(
            PanelCurve(id="[PX]", label="protein X", unit="dimensionless", scale="log"),
        ),
        bands=(
            PanelBand(low=1.5, high=2.0, label="low"),
            PanelBand(low=1.0, high=20.0, label="Therapeutic range"),
        ),
        data=(
            PanelData(
                id="elowitz2000",
                label="Elowitz 2000",
                curve="[PX]",
                dataset="Elowitz2000_Fig1",
                x="time",
                y="mean",
                yerr="mean_sd",
                sel={"label": "px", "individual": "S1"},
                unit="dimensionless",
            ),
        ),
        simulation=PanelSimulation(
            variant="default",
            end=100.0,
            points=200,
            x_unit="min",
            preinit={"beta": 0.2},
            uncertainty=PanelUncertainty(draws=8, max_draws=32, level=0.8, seed=3),
        ),
    )


@pytest.fixture
def minimal() -> Panel:
    """A panel of the required fields only, so the defaults round trip too."""
    return Panel(
        id="decay",
        title="decay",
        curves=(PanelCurve(id="[PX]", label="protein X"),),
        simulation=PanelSimulation(end=10.0),
    )


def test_a_panel_round_trips_through_the_annotation(
    tmp_path: Path, panel: Panel
) -> None:
    write_panels(SBML_IN, tmp_path / "m.xml", [panel])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels == {panel.id: panel}


def test_the_bands_of_a_panel_are_children_of_its_element(tmp_path: Path) -> None:
    """A band is `<band low="5" high="15" label="Therapeutic range"/>`, read back as itself."""
    band = PanelBand(low=5.0, high=15.0, label="Therapeutic range")
    panel = Panel(
        id="decay",
        title="decay",
        curves=(PanelCurve(id="[PX]", label="protein X"),),
        simulation=PanelSimulation(end=10.0),
        bands=(band,),
    )
    annotation = panels_to_annotation([panel])
    assert '<band low="5.0" high="15.0" label="Therapeutic range"/>' in annotation
    write_panels(SBML_IN, tmp_path / "m.xml", [panel])
    assert panels_from_sbml(tmp_path / "m.xml") == ({panel.id: panel}, ())
    # the numbers of the attributes are read as the doubles of their texts
    text = (tmp_path / "m.xml").read_text(encoding="utf-8")
    text = text.replace('low="5.0" high="15.0"', 'low="5" high="15"')
    (tmp_path / "n.xml").write_text(text, encoding="utf-8")
    assert panels_from_sbml(tmp_path / "n.xml") == ({panel.id: panel}, ())
    # an attribute a band does not have is a problem of its panel
    (tmp_path / "o.xml").write_text(
        text.replace('label="Therapeutic range"', 'label="x" color="red"'),
        encoding="utf-8",
    )
    panels, problems = panels_from_sbml(tmp_path / "o.xml")
    assert panels == {}
    assert [problem.panel_id for problem in problems] == ["decay"]


def test_the_icon_of_a_knob_is_an_attribute_of_its_element(
    tmp_path: Path, panel: Panel
) -> None:
    """A knob writes `icon="liver"` and reads it back; one without writes none."""
    beta, n = panel.knobs
    iconed = panel.model_copy(
        update={"knobs": (beta.model_copy(update={"icon": "liver"}), n)}
    )
    annotation = panels_to_annotation([iconed])
    assert 'default="0.2" icon="liver"/>' in annotation
    assert annotation.count("icon=") == 1
    assert "icon=" not in panels_to_annotation([panel])
    write_panels(SBML_IN, tmp_path / "m.xml", [iconed])
    assert panels_from_sbml(tmp_path / "m.xml") == ({iconed.id: iconed}, ())
    # an icon which is no name of `KNOB_ICONS` is a problem of its panel, which
    # names the icon and the names, and never a knob without an icon
    text = (tmp_path / "m.xml").read_text(encoding="utf-8")
    (tmp_path / "o.xml").write_text(
        text.replace('icon="liver"', 'icon="lung"'), encoding="utf-8"
    )
    panels, problems = panels_from_sbml(tmp_path / "o.xml")
    assert panels == {}
    assert [problem.panel_id for problem in problems] == [panel.id]
    assert "names the icon 'lung'" in problems[0].reason
    assert "KNOB_ICONS" in problems[0].reason


def test_the_uncertainty_of_a_simulation_is_a_child_of_its_element(
    tmp_path: Path, panel: Panel, minimal: Panel
) -> None:
    """The band a panel declares travels with the model, as its dosing does."""
    xml = panels_to_annotation([panel])
    assert '<uncertainty draws="8" maxDraws="32" level="0.8" seed="3"/>' in xml
    write_panels(SBML_IN, tmp_path / "m.xml", [panel, minimal])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels[panel.id].simulation.uncertainty == panel.simulation.uncertainty
    # a panel which declares none draws no band
    assert panels[minimal.id].simulation.uncertainty is None
    assert "<uncertainty" not in panels_to_annotation([minimal])


def test_the_table_of_the_parameters_is_a_flag_of_the_panel(
    tmp_path: Path, panel: Panel, minimal: Panel
) -> None:
    """A panel which states its pharmacokinetic parameters says so in the model.

    The flag travels with the model as the rest of a declaration does, and a
    panel which states none writes no attribute, so the annotation of every
    panel written before it is unchanged.
    """
    stating = panel.model_copy(update={"pk": True})
    assert ' pk="True"' in panels_to_annotation([stating])
    assert " pk=" not in panels_to_annotation([minimal])
    write_panels(SBML_IN, tmp_path / "m.xml", [stating, minimal])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels[stating.id].pk is True
    assert panels[minimal.id].pk is False


def test_a_panel_of_the_defaults_round_trips_as_well(
    tmp_path: Path, panel: Panel, minimal: Panel
) -> None:
    write_panels(SBML_IN, tmp_path / "m.xml", [panel, minimal])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels == {panel.id: panel, minimal.id: minimal}
    assert list(panels) == [panel.id, minimal.id]


def test_a_range_knob_with_named_stops_round_trips_through_the_annotation(
    tmp_path: Path, panel: Panel
) -> None:
    """The stops of a range knob are its `option` children, as the choices are."""
    beta = panel.knobs[0].model_copy(
        update={
            "choices": (
                Choice(label="slow", value=0.1),
                Choice(label="fast", value=1.0),
            )
        }
    )
    stopped = panel.model_copy(update={"knobs": (beta, panel.knobs[1])})
    assert '<option label="slow" value="0.1"/>' in panels_to_annotation([stopped])
    write_panels(SBML_IN, tmp_path / "m.xml", [stopped])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels == {stopped.id: stopped}
    assert panels[stopped.id].knobs[0].kind == "range"


#: a hierarchical model, whose entities are in a submodel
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
      <listOfParameters>
        <parameter id="k" value="3" constant="true"/>
      </listOfParameters>
    </comp:modelDefinition>
  </comp:listOfModelDefinitions>
</sbml>
"""


def test_the_entities_of_a_model_are_read_with_its_panels(
    tmp_path: Path, panel: Panel
) -> None:
    """The ids a pre-initialization can set, with the concentration of a species."""
    write_panels(SBML_IN, tmp_path / "m.xml", [panel])
    read = read_panels(tmp_path / "m.xml")
    assert read.panels == {panel.id: panel}
    assert read.problems == ()
    entities = read.entities
    assert entities is not None
    # parameters, species, a concentration of a species and a compartment
    assert {"beta", "n", "PX", "[PX]", "cell"} <= entities
    # a reaction and an id of nothing are no entity
    assert "Reaction1" not in entities
    assert "[beta]" not in entities
    assert panels_from_sbml(tmp_path / "m.xml") == (read.panels, read.problems)


def test_a_hierarchical_model_has_no_entities_read_without_flattening() -> None:
    read = read_panels(HIERARCHICAL_SBML)
    assert read.panels == {}
    assert read.entities is None


def test_the_sbml_itself_is_read_as_well(tmp_path: Path, panel: Panel) -> None:
    """A service reads the panels of the SBML of a model it has loaded."""
    write_panels(SBML_IN, tmp_path / "m.xml", [panel])
    assert panels_from_sbml((tmp_path / "m.xml").read_text(encoding="utf-8")) == (
        {panel.id: panel},
        (),
    )


def test_a_model_without_the_annotation_has_no_panels_and_no_problem() -> None:
    assert panels_from_sbml(REPRESSILATOR_SBML) == ({}, ())


def test_an_annotation_of_another_namespace_is_ignored() -> None:
    assert panels_from_sbml(FOREIGN_SBML) == ({}, ())


def test_a_malformed_panel_is_reported_by_id_and_the_others_are_read() -> None:
    panels, problems = panels_from_sbml(BROKEN_SBML)
    assert set(panels) == {"ok"}
    assert [problem.panel_id for problem in problems] == ["broken"]
    assert "bounds" in problems[0].reason


def test_the_documented_xml_shape_reads_into_the_panel_it_declares() -> None:
    """The XML of the documentation is the contract with the model factories."""
    panels, _ = panels_from_sbml(BROKEN_SBML)
    assert panels["ok"] == DOCUMENTED


def test_the_documented_panel_round_trips_through_the_writer(tmp_path: Path) -> None:
    """The curve, the selection, the state and the conversion are written too."""
    annotation = panels_to_annotation([DOCUMENTED])
    assert '<select column="label" value="hctz25"/>' in annotation
    assert '<at knob="crcl" value="110.0"/>' in annotation
    assert (
        '<derived target="f_renal_function" formula="min(crcl / 110, 1)"/>'
        in annotation
    )
    assert 'curve="[Cve_hctz]"' in annotation
    assert 'conversion="1/(297.7 g/mole)"' in annotation
    write_panels(SBML_IN, tmp_path / "m.xml", [DOCUMENTED])
    assert panels_from_sbml(tmp_path / "m.xml") == ({DOCUMENTED.id: DOCUMENTED}, ())


def test_the_state_of_a_series_round_trips_through_the_annotation(
    tmp_path: Path,
) -> None:
    """A series names the state of two knobs it was measured under."""
    knobs = (
        Knob(
            id="dose",
            label="dose",
            target="PODOSE_hctz",
            unit="mg",
            kind="choice",
            choices=(
                Choice(label="25 mg", value=25.0),
                Choice(label="50 mg", value=50.0),
            ),
            default=25.0,
        ),
        Knob(
            id="impairment",
            label="renal function",
            target="f_renal_function",
            kind="choice",
            choices=(
                Choice(label="normal", value=1.0),
                Choice(label="severe", value=0.08),
            ),
            default=1.0,
        ),
    )
    measured = Panel(
        id="renal",
        title="Renal impairment",
        knobs=knobs,
        curves=(PanelCurve(id="[PX]", label="protein X"),),
        data=(
            PanelData(
                id="study2000",
                label="Study 2000",
                curve="[PX]",
                dataset="Study2000_Fig1",
                x="time",
                y="mean",
                at={"impairment": 0.08, "dose": 50.0},
            ),
        ),
        simulation=PanelSimulation(end=10.0),
    )
    annotation = panels_to_annotation([measured])
    assert '<at knob="impairment" value="0.08"/>' in annotation
    assert '<at knob="dose" value="50.0"/>' in annotation
    write_panels(SBML_IN, tmp_path / "m.xml", [measured])
    assert panels_from_sbml(tmp_path / "m.xml") == ({measured.id: measured}, ())


def test_a_selection_of_a_missing_value_round_trips_through_the_annotation(
    tmp_path: Path,
) -> None:
    """A missing value is the attribute `missing`, no text of a `value`."""
    gaps = Panel(
        id="renal",
        title="Renal impairment",
        curves=(PanelCurve(id="[PX]", label="protein X"),),
        data=(
            PanelData(
                id="study2000",
                label="Study 2000",
                curve="[PX]",
                dataset="Study2000_Fig1",
                x="time",
                y="mean",
                sel={"label": "po", "individual": None, "arm": ""},
            ),
        ),
        simulation=PanelSimulation(end=10.0),
    )
    annotation = panels_to_annotation([gaps])
    assert '<select column="individual" missing="true"/>' in annotation
    assert '<select column="arm" value=""/>' in annotation
    write_panels(SBML_IN, tmp_path / "m.xml", [gaps])
    assert panels_from_sbml(tmp_path / "m.xml") == ({gaps.id: gaps}, ())


@pytest.mark.parametrize(
    "select",
    [
        '<select column="individual" missing="true" value="S1"/>',
        '<select column="individual" missing="yes"/>',
    ],
)
def test_a_select_of_a_missing_value_and_a_value_is_a_problem(
    tmp_path: Path, select: str
) -> None:
    """A row is selected by a value or by its missing value, never both."""
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [DOCUMENTED])
    written = out.read_text(encoding="utf-8")
    broken = written.replace('<select column="label" value="hctz25"/>', select)
    panels, problems = panels_from_sbml(broken)
    assert panels == {}
    assert [problem.panel_id for problem in problems] == [DOCUMENTED.id]
    assert "missing" in problems[0].reason
    assert "individual" in problems[0].reason


def test_a_series_without_a_state_reads_back_as_none(
    tmp_path: Path, panel: Panel
) -> None:
    """A series which was measured at no state writes no child, as `sel` does."""
    without = panel.data[0].model_copy(update={"sel": None})
    assert without.at is None
    written = panel.model_copy(update={"data": (without,)})
    write_panels(SBML_IN, tmp_path / "m.xml", [written])
    assert f"<{AT_ELEMENT} " not in (tmp_path / "m.xml").read_text(encoding="utf-8")
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels[written.id].data[0].at is None
    assert panels[written.id].data[0].sel is None


def test_an_at_without_a_knob_is_reported_as_a_problem(tmp_path: Path) -> None:
    """A malformed child is a problem of its panel, as a malformed `select` is."""
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [DOCUMENTED])
    written = out.read_text(encoding="utf-8")
    assert '<at knob="crcl" value="110.0"/>' in written
    broken = written.replace('<at knob="crcl" value="110.0"/>', "<at/>")
    panels, problems = panels_from_sbml(broken)
    assert panels == {}
    assert [problem.panel_id for problem in problems] == [DOCUMENTED.id]
    assert "knob" in problems[0].reason
    assert "vormfelde2006" in problems[0].reason


@pytest.mark.parametrize(
    ("element", "match"),
    [
        ('<derived formula="min(crcl / 110, 1)"/>', "'' is no SId"),
        ('<derived target="f_renal_function"/>', "needs its formula"),
    ],
)
def test_a_derived_target_without_its_target_or_formula_is_a_problem(
    tmp_path: Path, element: str, match: str
) -> None:
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [DOCUMENTED])
    written = out.read_text(encoding="utf-8")
    derived = '<derived target="f_renal_function" formula="min(crcl / 110, 1)"/>'
    assert derived in written
    panels, problems = panels_from_sbml(written.replace(derived, element))
    assert panels == {}
    assert [problem.panel_id for problem in problems] == [DOCUMENTED.id]
    assert re.search(match, problems[0].reason)


def test_derived_targets_stops_a_targetless_knob_and_limits_round_trip(
    tmp_path: Path, panel: Panel
) -> None:
    """Every field of the extension of the contract is written and read back."""
    rate = Knob(
        id="rate",
        label="rate of decay",
        unit="1/min",
        kind="range",
        min=0.5,
        max=4.0,
        steps=4,
        choices=(Choice(label="slow", value=0.5), Choice(label="fast", value=4.0)),
        default=1.0,
    )
    extended = panel.model_copy(
        update={
            "knobs": (*panel.knobs, rate),
            "y_min": 1.0,
            "y_max": 5000.0,
            "x_max": 60.0,
            "simulation": panel.simulation.model_copy(
                update={"derived": {"alpha": "rate * 100", "alpha0": "rate / 1000"}}
            ),
        }
    )
    annotation = panels_to_annotation([extended])
    assert '<derived target="alpha" formula="rate * 100"/>' in annotation
    assert '<knob id="rate" label="rate of decay" unit="1/min"' in annotation
    write_panels(SBML_IN, tmp_path / "m.xml", [extended])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels == {extended.id: extended}
    read = panels[extended.id]
    assert read.knobs[-1].target is None
    assert read.simulation.derived == {"alpha": "rate * 100", "alpha0": "rate / 1000"}


def test_the_label_of_the_value_axis_round_trips_and_is_empty_without_one(
    tmp_path: Path, panel: Panel, minimal: Panel
) -> None:
    """`yLabel` is the attribute of `y_label`, as `xLabel` is of `x_label`."""
    assert minimal.y_label == ""
    labelled = panel.model_copy(update={"y_label": "protein X"})
    annotation = panels_to_annotation([labelled])
    assert 'yLabel="protein X"' in annotation
    assert "y_label" not in annotation
    write_panels(SBML_IN, tmp_path / "m.xml", [labelled, minimal])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels == {labelled.id: labelled, minimal.id: minimal}
    assert panels[minimal.id].y_label == ""


def test_a_select_without_a_column_is_reported_as_a_problem(tmp_path: Path) -> None:
    """A malformed child is a problem of its panel, as a malformed knob is."""
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [DOCUMENTED])
    written = out.read_text(encoding="utf-8")
    assert '<select column="label" value="hctz25"/>' in written
    broken = written.replace('<select column="label" value="hctz25"/>', "<select/>")
    panels, problems = panels_from_sbml(broken)
    assert panels == {}
    assert [problem.panel_id for problem in problems] == [DOCUMENTED.id]
    assert "column" in problems[0].reason
    assert "vormfelde2006" in problems[0].reason


def test_a_duplicate_panel_id_is_reported_and_neither_is_dropped_silently() -> None:
    panels, problems = panels_from_sbml(DUPLICATE_SBML)
    assert panels["renal"].title == "the first panel"
    assert [problem.panel_id for problem in problems] == ["renal"]
    assert "twice" in problems[0].reason


def test_writing_the_annotation_twice_replaces_it_instead_of_appending(
    tmp_path: Path, panel: Panel, minimal: Panel
) -> None:
    once, twice = tmp_path / "once.xml", tmp_path / "twice.xml"
    write_panels(SBML_IN, once, [panel])
    write_panels(once, twice, [minimal])
    panels, problems = panels_from_sbml(twice)
    assert problems == ()
    assert panels == {minimal.id: minimal}
    assert twice.read_text(encoding="utf-8").count(f'"{PANEL_NS}"') == 1


def test_writing_no_panel_removes_the_annotation(tmp_path: Path, panel: Panel) -> None:
    once, twice = tmp_path / "once.xml", tmp_path / "twice.xml"
    write_panels(SBML_IN, once, [panel])
    write_panels(once, twice, [])
    assert panels_from_sbml(twice) == ({}, ())
    assert PANEL_NS not in twice.read_text(encoding="utf-8")


def test_panel_edits_preserve_unrelated_source_bytes(
    tmp_path: Path, panel: Panel
) -> None:
    xml = (
        "<s:sbml xmlns:s='http://www.sbml.org/sbml/level3/version2/core' level='3' version='2'>\r\n"
        "<s:model id='m'><s:annotation><!-- µM -->"
        "<panels xmlns='urn:other'/></s:annotation>\r\n"
        "<s:listOfParameters><s:parameter id='a' value='1.2300e+05' constant='true'/>"
        "</s:listOfParameters></s:model></s:sbml>"
    ).encode()
    source, out = tmp_path / "source.xml", tmp_path / "out.xml"
    source.write_bytes(xml)
    write_panels(source, out, [panel])
    assert panels_from_sbml(out) == ({panel.id: panel}, ())
    write_panels(out, out, [])
    assert out.read_bytes() == xml


def test_writing_the_annotation_keeps_the_rdf_of_the_model(
    tmp_path: Path, panel: Panel
) -> None:
    """The panels are a child of the annotation, the metadata stays."""
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [panel])
    written = out.read_text(encoding="utf-8")
    assert "http://www.w3.org/1999/02/22-rdf-syntax-ns#" in written
    assert "lenov@ebi.ac.uk" in written


def test_the_limits_of_the_axes_round_trip_through_the_annotation(
    tmp_path: Path, panel: Panel
) -> None:
    limited = panel.model_copy(update={"y_min": 0.01, "y_max": 50.0, "x_max": 80.0})
    annotation = panels_to_annotation([limited])
    assert 'yMin="0.01" yMax="50.0" xMax="80.0"' in annotation
    assert "y_min" not in annotation
    write_panels(SBML_IN, tmp_path / "m.xml", [limited])
    assert panels_from_sbml(tmp_path / "m.xml") == ({limited.id: limited}, ())
    # an axis without a limit is no attribute and reads back as none
    assert "yMin" not in panels_to_annotation([panel])


def test_the_annotation_names_the_attributes_of_the_contract(panel: Panel) -> None:
    """`xLabel` and `xUnit` are the attributes which are not their field names."""
    annotation = panels_to_annotation([panel])
    assert annotation.startswith("<annotation>")
    assert f'<panels xmlns="{PANEL_NS}">' in annotation
    assert 'xLabel="time after the dose"' in annotation
    assert 'xUnit="min"' in annotation
    assert "x_label" not in annotation
    assert "x_unit" not in annotation


def test_the_annotated_model_still_simulates_as_before(
    tmp_path: Path, panel: Panel
) -> None:
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [panel])
    simulator = Simulator(n_workers=1)
    simulation = Simulation(end=10, steps=10)
    before = simulator.simulate(simulator.load(SBML_IN), simulation)
    after = simulator.simulate(simulator.load(out), simulation)
    assert after.columns == before.columns
    assert np.array_equal(after.values, before.values)


def test_a_path_which_is_no_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        panels_from_sbml(tmp_path / "does_not_exist.xml")


def test_a_file_which_is_no_model_is_an_error(tmp_path: Path) -> None:
    sbml = tmp_path / "m.xml"
    sbml.write_text("<not-an-sbml/>", encoding="utf-8")
    with pytest.raises(ValueError, match="SBML"):
        panels_from_sbml(sbml)


def _project(root: Path, panels: dict[str, Panel]) -> Project:
    """A project of one variant, the model of `root`."""
    return Project(
        name="panels",
        root=root,
        variants={"default": Path("m.xml")},
        panels=panels,
    )


def test_project_panels_override_the_annotation(
    tmp_path: Path, panel: Panel, minimal: Panel
) -> None:
    write_panels(SBML_IN, tmp_path / "m.xml", [panel, minimal])
    override = panel.model_copy(update={"title": "the panel of the project"})
    project = _project(tmp_path, {panel.id: override})
    assert project.panels_of() == {panel.id: override, minimal.id: minimal}
    assert project.panels_of("default")[panel.id].title == "the panel of the project"


def test_the_panels_of_a_variant_are_laid_over_the_ones_of_every_variant(
    tmp_path: Path, panel: Panel, minimal: Panel
) -> None:
    """The declaration of a panel in a variant is the one of its SBML and overrides.

    The SBML of `default` carries the annotation and the one of `other` none;
    `panels` is the override of every variant and `variant_panels` the one of
    a variant, which wins.
    """
    write_panels(SBML_IN, tmp_path / "m.xml", [panel, minimal])
    (tmp_path / "other.xml").write_bytes(SBML_IN.read_bytes())
    every = minimal.model_copy(update={"title": "of every variant"})
    other = panel.model_copy(update={"title": "of the variant other"})
    only = minimal.model_copy(update={"id": "only"})
    project = Project(
        name="panels",
        root=tmp_path,
        variants={"default": Path("m.xml"), "other": Path("other.xml")},
        panels={minimal.id: every},
        variant_panels={"other": {panel.id: other, only.id: only}},
    )
    assert project.panels_of() == {panel.id: panel, minimal.id: every}
    assert project.panels_of("default") == project.panels_of()
    assert project.panels_of("other") == {
        minimal.id: every,
        panel.id: other,
        "only": only,
    }
    assert list(project.panels_of("other")) == [minimal.id, panel.id, "only"]
    # the default variant by its name takes its own overrides as well
    named = project.replace(variant_panels={"default": {only.id: only}})
    assert set(named.panels_of()) == {panel.id, minimal.id, "only"}
    assert set(named.panels_of("other")) == {minimal.id}


def test_the_panels_of_a_variant_the_project_has_not_are_refused(
    tmp_path: Path, panel: Panel
) -> None:
    with pytest.raises(ValueError, match=r"variants \['female'\], which it does not"):
        Project(
            name="panels",
            root=tmp_path,
            variants={"default": Path("m.xml")},
            variant_panels={"female": {panel.id: panel}},
        )


def test_project_panels_of_a_model_without_the_annotation_are_the_declared_ones(
    tmp_path: Path, panel: Panel
) -> None:
    (tmp_path / "m.xml").write_bytes(SBML_IN.read_bytes())
    project = _project(tmp_path, {panel.id: panel})
    assert project.panels_of() == {panel.id: panel}


def test_the_annotated_panels_of_a_project_are_cached_outside_of_its_value(
    tmp_path: Path, panel: Panel
) -> None:
    write_panels(SBML_IN, tmp_path / "m.xml", [panel])
    project = _project(tmp_path, {})
    assert project.panels_of() == {panel.id: panel}
    (tmp_path / "m.xml").unlink()
    assert project.panels_of() == {panel.id: panel}
    assert project == _project(tmp_path, {})
    assert pickle.loads(pickle.dumps(project)) == project


def test_a_problem_of_the_annotation_of_a_project_is_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "m.xml").write_bytes(BROKEN_SBML.read_bytes())
    project = _project(tmp_path, {})
    assert set(project.panels_of()) == {"ok"}
    assert "broken" in caplog.text


def test_a_problem_is_a_value() -> None:
    assert PanelProblem("renal", "no bounds") == PanelProblem("renal", "no bounds")
    assert (
        len({PanelProblem("renal", "no bounds")} | {PanelProblem("renal", "no bounds")})
        == 1
    )


@pytest.mark.parametrize(
    "update", [{"title": ""}, {"x_label": ""}], ids=["empty-title", "empty-x-label"]
)
def test_a_panel_which_does_not_read_back_is_not_written(
    tmp_path: Path, panel: Panel, update: dict[str, Any]
) -> None:
    """A panel built without its validation is refused before anything is written.

    An empty text is no attribute of the annotation and reads back as the
    default of its field, a title as no panel at all.
    """
    broken = panel.model_copy(update=update)
    out = tmp_path / "out.xml"
    with pytest.raises(ValueError, match=f"'{panel.id}'"):
        write_panels(SBML_IN, out, [broken])
    assert not out.exists()


def test_a_panel_keyed_by_another_id_than_its_own_is_refused(
    tmp_path: Path, panel: Panel, minimal: Panel
) -> None:
    """A panel is served under its key and answers its id, so the two are one."""
    with pytest.raises(ValueError, match=r"panels: 'other' is the panel 'oscillation'"):
        _project(tmp_path, {"other": panel})
    with pytest.raises(
        ValueError, match=r"variant_panels\['default'\]: 'b' is the panel 'decay'"
    ):
        Project(
            name="panels",
            root=tmp_path,
            variants={"default": Path("m.xml")},
            variant_panels={"default": {"b": minimal}},
        )


def test_two_panels_of_one_id_are_refused_and_nothing_is_written(
    tmp_path: Path, panel: Panel
) -> None:
    """A reader keeps the first panel of an id, so the writer refuses a second."""
    with pytest.raises(ValueError, match=r"repeat the ids \['oscillation'\]"):
        panels_to_annotation([panel, panel])
    with pytest.raises(ValueError, match=r"repeat the ids \['oscillation'\]"):
        write_panels(SBML_IN, tmp_path / "m.xml", [panel, panel])
    assert not (tmp_path / "m.xml").exists()


def test_the_annotation_holds_map_panels_and_live_figures(
    tmp_path: Path, panel: Panel
) -> None:
    from examples.panels.lobule import FLOW_FIGURE, LOBULE_MAP
    from examples.panels.lobule_model import MODEL_PATH

    out = tmp_path / "lobule.xml"
    write_panels(MODEL_PATH, out, [panel, LOBULE_MAP, FLOW_FIGURE])
    read = read_panels(out)
    assert read.problems == ()
    assert read.panels == {panel.id: panel}
    assert read.maps == {LOBULE_MAP.id: LOBULE_MAP}
    assert read.figures == {FLOW_FIGURE.id: FLOW_FIGURE}
    text = out.read_text(encoding="utf-8")
    # the rings of the geometry are exact: every point as the repr of its double
    corner = LOBULE_MAP.geometry.rings[0][0][1]
    assert f" {corner[0]!r},{corner[1]!r} " in text
    # the project reads the map and the figure of every variant from the SBML
    project = Project(name="lobule", root=tmp_path, variants={"lobule": out})
    assert project.maps_of() == {LOBULE_MAP.id: LOBULE_MAP}
    assert project.live_figures_of() == {FLOW_FIGURE.id: FLOW_FIGURE}


def test_a_map_panel_with_changes_and_a_start_round_trips(tmp_path: Path) -> None:
    from examples.panels.lobule import LOBULE_MAP
    from sbmlsim.panel import PanelChange

    changed = LOBULE_MAP.model_copy(
        update={
            "simulation": PanelSimulation(
                start=-30.0,
                end=120.0,
                changes=(PanelChange(time=60.0, target="O2_in", value=0.1),),
                output="times",
                times=(-30.0, 0.1, 60.0, 120.0),
            )
        }
    )
    out = tmp_path / "changed.xml"
    write_panels(SBML_IN, out, [changed])
    assert read_panels(out).maps == {changed.id: changed}
    text = out.read_text(encoding="utf-8")
    assert '<change time="60.0" target="O2_in" value="0.1"/>' in text
    assert 'start="-30.0"' in text
    assert 'output="times"' in text
    assert 'times="-30.0 0.1 60.0 120.0"' in text


def test_a_simulation_from_0_writes_no_start(tmp_path: Path, panel: Panel) -> None:
    out = tmp_path / "panel.xml"
    write_panels(SBML_IN, out, [panel])
    assert "start=" not in out.read_text(encoding="utf-8")


def test_a_map_and_a_panel_of_one_id_are_reported(tmp_path: Path, panel: Panel) -> None:
    from examples.panels.lobule import LOBULE_MAP

    twin = LOBULE_MAP.model_copy(update={"id": panel.id})
    out = tmp_path / "twins.xml"
    annotated = SBML_IN.read_text(encoding="utf-8").replace(
        "</model>", f"{panels_to_annotation([panel])}</model>", 1
    )
    # the annotation of a map of the id of the panel, which no writer writes
    first = annotated.index("</panel>") + len("</panel>")
    map_xml = panels_to_annotation([twin])
    map_element = map_xml[map_xml.index("<map ") : map_xml.index("</map>") + 6]
    out.write_text(
        annotated[:first] + map_element + annotated[first:], encoding="utf-8"
    )
    read = read_panels(out)
    assert read.panels == {panel.id: panel}
    assert read.maps == {}
    assert [problem.panel_id for problem in read.problems] == [panel.id]


def test_the_annotation_holds_formulas_states_and_conversions(tmp_path: Path) -> None:
    """A change of a formula and of a state and a converted readout read back as written."""
    from examples.panels.lobule_model import MODEL_PATH
    from examples.panels.protocols import PROTOCOL_MAP, ZONES_PANEL

    out = tmp_path / "lobule.xml"
    write_panels(MODEL_PATH, out, [ZONES_PANEL, PROTOCOL_MAP])
    read = read_panels(out)
    assert read.problems == ()
    assert read.panels == {ZONES_PANEL.id: ZONES_PANEL}
    assert read.maps == {PROTOCOL_MAP.id: PROTOCOL_MAP}
    text = out.read_text(encoding="utf-8")
    assert 'formula="(1 - fraction)*[O2_z1] + fraction*O2_in"' in text
    assert '<at knob="medium" value="1.0"/>' in text
    assert '<conversion factor="-50.0" offset="100.0" unit="mmol/l"/>' in text


def test_a_steady_state_and_a_shift_round_trip_through_the_annotation(
    tmp_path: Path, minimal: Panel
) -> None:
    simulation = minimal.simulation.model_copy(
        update={
            "steady_state": PanelSteadyState(
                absolute_tolerance=1e-9, relative_tolerance=1e-5, max_time=1e6
            ),
            "time_shift": 24.0,
        }
    )
    shifted = minimal.model_copy(update={"simulation": simulation})
    xml = panels_to_annotation([shifted])
    assert "<steadyState " in xml
    assert 'timeShift="24.0"' in xml
    write_panels(SBML_IN, tmp_path / "m.xml", [shifted])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels == {shifted.id: shifted}
    assert "timeShift" not in panels_to_annotation([minimal])
    assert "steadyState" not in panels_to_annotation([minimal])


def test_a_steady_state_of_defaults_writes_no_attributes(
    tmp_path: Path, minimal: Panel
) -> None:
    simulation = minimal.simulation.model_copy(
        update={"steady_state": PanelSteadyState()}
    )
    declared = minimal.model_copy(update={"simulation": simulation})
    assert "<steadyState/>" in panels_to_annotation([declared])
    write_panels(SBML_IN, tmp_path / "m.xml", [declared])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels[declared.id].simulation.steady_state == PanelSteadyState()


def test_a_steady_state_which_is_no_number_is_a_problem(
    tmp_path: Path, minimal: Panel
) -> None:
    simulation = minimal.simulation.model_copy(
        update={"steady_state": PanelSteadyState(max_time=5.0)}
    )
    declared = minimal.model_copy(update={"simulation": simulation})
    write_panels(SBML_IN, tmp_path / "m.xml", [declared])
    text = (tmp_path / "m.xml").read_text(encoding="utf-8")
    assert 'maxTime="5.0"' in text
    (tmp_path / "bad.xml").write_text(
        text.replace('maxTime="5.0"', 'maxTime="x"'), encoding="utf-8"
    )
    panels, problems = panels_from_sbml(tmp_path / "bad.xml")
    assert panels == {}
    assert [problem.panel_id for problem in problems] == [declared.id]


@pytest.mark.parametrize(
    ("change", "named"),
    [
        # a typo of `timeShift` is no shift of 0
        (("<simulation ", '<simulation timeshift="-1440" '), "'timeshift'"),
        (('<knob id="crcl" ', '<knob id="crcl" colour="red" '), "'colour'"),
        (("</simulation>", '<steadystate maxTime="1"/></simulation>'), "'steadystate'"),
        (("</panel>", "<legend/></panel>"), "'legend'"),
    ],
)
def test_an_element_or_attribute_the_annotation_has_not_is_a_problem(
    tmp_path: Path, change: tuple[str, str], named: str
) -> None:
    """The reader is strict: a field it does not know is never left at its default."""
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [DOCUMENTED])
    written = out.read_text(encoding="utf-8")
    assert change[0] in written
    panels, problems = panels_from_sbml(written.replace(change[0], change[1], 1))
    assert panels == {}
    assert [problem.panel_id for problem in problems] == [DOCUMENTED.id]
    assert named in problems[0].reason
    assert PANEL_NS in problems[0].reason


def test_an_element_of_the_panels_which_is_no_part_is_a_problem(tmp_path: Path) -> None:
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [DOCUMENTED])
    written = out.read_text(encoding="utf-8")
    panels, problems = panels_from_sbml(
        written.replace("</panels>", '<chart id="x"/></panels>')
    )
    assert set(panels) == {DOCUMENTED.id}
    assert [problem.panel_id for problem in problems] == ["x"]
    assert "'chart'" in problems[0].reason


def test_an_element_of_another_namespace_inside_a_panel_is_left_alone(
    tmp_path: Path,
) -> None:
    out = tmp_path / "m.xml"
    write_panels(SBML_IN, out, [DOCUMENTED])
    written = out.read_text(encoding="utf-8")
    panels, problems = panels_from_sbml(
        written.replace("</panel>", '<note xmlns="https://example.org/x"/></panel>', 1)
    )
    assert problems == ()
    assert panels == {DOCUMENTED.id: DOCUMENTED}


def test_an_annotation_of_panel_1_is_refused_and_says_to_run_the_factory(
    tmp_path: Path,
) -> None:
    """`panel/1` had no steady state and no shift: it is never read as `panel/2`."""
    old = BROKEN_SBML.read_text(encoding="utf-8").replace(PANEL_NS, OLD_PANEL_NS[0])
    panels, problems = panels_from_sbml(old)
    assert panels == {}
    assert [problem.panel_id for problem in problems] == ["ok", "broken"]
    assert all("run the factory of the model again" in p.reason for p in problems)
    assert all(OLD_PANEL_NS[0] in p.reason for p in problems)
    # writing the annotation again replaces the one of the earlier sbmlsim
    source = tmp_path / "old.xml"
    source.write_text(old, encoding="utf-8")
    out = tmp_path / "m.xml"
    write_panels(source, out, [DOCUMENTED])
    text = out.read_text(encoding="utf-8")
    assert OLD_PANEL_NS[0] not in text
    assert panels_from_sbml(out) == ({DOCUMENTED.id: DOCUMENTED}, ())


def _lobule_with(tmp_path: Path, *parts: Any) -> Path:
    from examples.panels.lobule_model import MODEL_PATH

    out = tmp_path / "population.xml"
    write_panels(MODEL_PATH, out, list(parts))
    return out


def test_a_population_panel_reads_back_as_itself(tmp_path: Path) -> None:
    from examples.panels.population import RISK
    from tests.test_panel_population import icg_panel

    icg = icg_panel()
    out = _lobule_with(tmp_path, RISK, icg.model_copy(update={"id": "icg"}))
    read = read_panels(out)
    assert read.problems == ()
    assert read.populations["risk"] == RISK
    assert read.populations["icg"] == icg.model_copy(update={"id": "icg"})
    text = out.read_text(encoding="utf-8")
    # every double is exact: the 17 digits of the ICG draw and the tables
    assert "0.5677538925680843" in text
    assert 'optional="true"' in text
    assert 'optional="True"' not in text
    # a knob which is not optional writes no attribute
    assert text.count("optional=") == 1 + 2
    # the project reads them from the SBML of the variant
    project = Project(name="lobule", root=tmp_path, variants={"p": out})
    assert project.populations_of() == read.populations
    assert project.populations_of("p") == read.populations


def test_an_unknown_distribution_is_a_problem(tmp_path: Path) -> None:
    from examples.panels.population import RISK

    out = _lobule_with(tmp_path, RISK)
    text = out.read_text(encoding="utf-8")
    broken = text.replace("<lognormal ", '<uniform low="0" high="1"/><lognormal ', 1)
    assert broken != text
    out.write_text(broken, encoding="utf-8")
    read = read_panels(out)
    assert read.populations == {}
    (problem,) = read.problems
    assert problem.panel_id == "risk"
    assert "closed-form" in problem.reason
    assert "normal, lognormal, multivariateNormal" in problem.reason


def test_one_namespace_of_ids(tmp_path: Path, panel: Panel) -> None:
    from examples.panels.population import RISK

    out = _lobule_with(tmp_path, RISK)
    text = out.read_text(encoding="utf-8")
    same = panel.model_copy(update={"id": "risk"})
    other = tmp_path / "other.xml"
    write_panels(out, other, [same])
    # a panel of the id of a population declared after it
    xml = other.read_text(encoding="utf-8")
    start = xml.index("<panel ")
    end = xml.index("</panel>") + len("</panel>")
    merged = text.replace("</panels>", xml[start:end] + "</panels>")
    out.write_text(merged, encoding="utf-8")
    read = read_panels(out)
    assert list(read.populations) == ["risk"]
    assert read.panels == {}
    (problem,) = read.problems
    assert "twice" in problem.reason


def test_populations_of_lays_the_override_over_the_annotation(tmp_path: Path) -> None:
    from examples.panels.population import RISK

    out = _lobule_with(tmp_path, RISK)
    changed = RISK.model_copy(update={"title": "Other"})
    project = Project(
        name="lobule", root=tmp_path, variants={"p": out}, populations={"risk": changed}
    )
    assert project.populations_of() == {"risk": changed}
    with pytest.raises(KeyError):
        project.populations_of("unknown")


def test_a_numeric_formula_is_the_number(tmp_path: Path) -> None:
    from examples.panels.population import RISK
    from sbmlsim.population import LogNormal, Normal

    assert Normal(name="X", mean="1.5", sd="2").mean == 1.5
    assert Normal(name="X", mean="1.5", sd=2.0) == Normal(name="X", mean=1.5, sd=2.0)
    with pytest.raises(ValueError, match="not finite"):
        Normal(name="X", mean="nan", sd=1.0)
    draws = (
        LogNormal(name="FUPTAKE", s="0.5", scale="1e-3"),
        *RISK.population.draws[1:],
    )
    changed = RISK.model_copy(
        update={"population": RISK.population.model_copy(update={"draws": draws})}
    )
    out = _lobule_with(tmp_path, changed)
    assert read_panels(out).populations["risk"] == changed


def test_the_seed_of_a_band_round_trips_at_its_largest_and_no_further(
    tmp_path: Path, minimal: Panel
) -> None:
    """The annotation and the payload agree with the 64 bits of `MAX_SEED`."""
    from sbmlsim.panel import MAX_SEED, panel_from_payload, panel_payload

    simulation = minimal.simulation.model_copy(
        update={"uncertainty": PanelUncertainty(seed=MAX_SEED)}
    )
    largest = minimal.model_copy(update={"simulation": simulation})
    write_panels(SBML_IN, tmp_path / "m.xml", [largest])
    panels, problems = panels_from_sbml(tmp_path / "m.xml")
    assert problems == ()
    assert panels == {largest.id: largest}
    assert panel_from_payload(panel_payload(largest)) == largest
    # a text of the annotation above it is a problem of its panel
    text = (tmp_path / "m.xml").read_text(encoding="utf-8")
    (tmp_path / "over.xml").write_text(
        text.replace(f'seed="{MAX_SEED}"', f'seed="{MAX_SEED + 1}"'), encoding="utf-8"
    )
    panels, problems = panels_from_sbml(tmp_path / "over.xml")
    assert panels == {}
    assert len(problems) == 1
    assert problems[0].panel_id == largest.id
    assert "less than or equal to" in problems[0].reason
