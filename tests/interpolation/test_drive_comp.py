"""Driving a model through a comp model with interpolated data."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lxml import etree
from sbmlutils.factory import (
    InitialAssignment,
    Objective,
    Package,
    Parameter,
)
from sbmlutils.native import (
    RustDocument,
    flatten_document,
    open_document,
    validate_document,
)

from sbmlsim.interpolation import Interpolation
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator
from tests.interpolation.interpolation_models import OPTIONS, uptake_model, write_model
from tests.unit_models import find_element

TIMECOURSE = pd.DataFrame(
    {
        "time": [0.0, 2.0, 4.0, 6.0],
        "glc_ext": [5.0, 8.0, 6.0, 5.0],
        "f": [1.0, 2.0, 0.5, 1.0],
        "ext": [2.0, 2.5, 2.0, 1.5],
    }
)


def _interpolation(*columns: str) -> Interpolation:
    """The linear interpolation of the time course, x and the columns."""
    return Interpolation(TIMECOURSE[["time", *columns]], method="linear")


_C = "{http://www.sbml.org/sbml/level3/version1/comp/version1}"
_FBC = "{http://www.sbml.org/sbml/level3/version1/fbc/version2}"


def _root(doc: RustDocument) -> etree._Element:
    return etree.fromstring(doc.xml.encode())


def _sources(doc: RustDocument, directory: Path) -> dict[str, Path]:
    return {
        source: directory / source
        for external in _root(doc).iter(_C + "externalModelDefinition")
        if (source := external.get(_C + "source"))
    }


def _errors(doc: RustDocument, directory: Path) -> list[str]:
    """Get validation errors including external dependencies."""
    report = validate_document(
        doc, sources=_sources(doc, directory), validation_options=OPTIONS
    )
    return [
        f["message"] for f in report["findings"] if f["severity"] in {"error", "fatal"}
    ]


def _flatten(source: Path, out: Path) -> etree._Element:
    """Flatten using the Rust reader and pass the same XML to the simulator."""
    doc = open_document(source)
    xml = flatten_document(doc, sources=_sources(doc, source.parent))
    out.write_text(xml, encoding="utf-8")
    return find_element(etree.fromstring(xml.encode()), "{*}model")


def _flat_id(flat: etree._Element, sid: str) -> str:
    """The id of an element of the original in the flattened model."""
    return sid if flat.find(f".//*[@id='{sid}']") is not None else f"uptake__{sid}"


def test_external_reference(tmp_path: Path) -> None:
    """The original is referenced relative to the comp file and is untouched."""
    path = write_model(uptake_model(), tmp_path / "uptake.xml")
    original = path.read_bytes()
    doc = _interpolation("glc_ext").drive_comp(path, filepath=tmp_path / "driven.xml")
    assert path.read_bytes() == original
    assert (tmp_path / "driven.xml").exists()
    emd = find_element(_root(doc), ".//" + _C + "externalModelDefinition")
    assert emd.get(_C + "source") == "uptake.xml"
    assert emd.get(_C + "modelRef") == "uptake"
    top = find_element(_root(doc), "{*}model")
    assert top.get("id") == "uptake_driven"
    assert find_element(top, ".//" + _C + "submodel").get(_C + "modelRef") == "uptake"
    assert _errors(doc, tmp_path) == []


def test_external_reference_in_other_directory(tmp_path: Path) -> None:
    """The source is relative to the directory of the comp file."""
    path = write_model(uptake_model(), tmp_path / "models" / "uptake.xml")
    out = tmp_path / "out" / "driven.xml"
    out.parent.mkdir()
    doc = _interpolation("f").drive_comp(path, filepath=out)
    emd = find_element(_root(doc), ".//" + _C + "externalModelDefinition")
    assert emd.get(_C + "source") == "../models/uptake.xml"
    flat = _flatten(out, tmp_path / "flat.xml")
    assert flat.find(".//{*}assignmentRule[@variable='f']") is not None


def test_absolute_reference_without_filepath(tmp_path: Path) -> None:
    """Without a file the source is absolute and the document checks."""
    path = write_model(uptake_model(), tmp_path / "uptake.xml")
    doc = _interpolation("f").drive_comp(path)
    emd = find_element(_root(doc), ".//" + _C + "externalModelDefinition")
    assert Path(emd.attrib[_C + "source"]) == path.resolve()
    assert _errors(doc, tmp_path) == []


def test_embed(tmp_path: Path) -> None:
    """`embed=True` copies the original in, also from a string or a document."""
    path = write_model(uptake_model(), tmp_path / "uptake.xml")
    for source in (
        path,
        path.read_text(encoding="utf-8"),
        open_document(path),
    ):
        doc = _interpolation("f").drive_comp(source, embed=True)
        plugin = _root(doc)
        assert plugin.find(".//" + _C + "externalModelDefinition") is None
        assert len(plugin.findall(".//" + _C + "modelDefinition//{*}reaction")) == 2
        assert _errors(doc, tmp_path) == []


def test_string_without_embed_raises(tmp_path: Path) -> None:
    """A string or a document has no file to reference."""
    path = write_model(uptake_model(), tmp_path / "uptake.xml")
    with pytest.raises(ValueError, match="embed=True"):
        _interpolation("f").drive_comp(path.read_text(encoding="utf-8"))


def test_species_target_placeholders(tmp_path: Path) -> None:
    """A species is replaced by a species, its compartment by the original's."""
    path = write_model(uptake_model(), tmp_path / "uptake.xml")
    top = find_element(_root(_interpolation("glc_ext").drive_comp(path)), "{*}model")
    species = find_element(top, ".//{*}species[@id='glc_ext']")
    assert species.get("boundaryCondition") == "true"
    assert species.get("constant") == "false"
    replaced = find_element(species, ".//" + _C + "replacedElement")
    assert (replaced.get(_C + "submodelRef"), replaced.get(_C + "idRef")) == (
        "uptake",
        "glc_ext",
    )
    compartment = find_element(top, ".//{*}compartment[@id='ext']")
    replaced_by = find_element(compartment, _C + "replacedBy")
    assert (replaced_by.get(_C + "submodelRef"), replaced_by.get(_C + "idRef")) == (
        "uptake",
        "ext",
    )


def test_reference_through_port(tmp_path: Path) -> None:
    """An element with a port of the original is referenced by its port."""
    model = uptake_model()
    model.parameters[1].port = True
    path = write_model(model, tmp_path / "uptake.xml")
    top = find_element(_root(_interpolation("f").drive_comp(path)), "{*}model")
    replaced = find_element(top, ".//{*}parameter[@id='f']//" + _C + "replacedElement")
    assert replaced.get(_C + "portRef") == "f_port"


def test_initial_assignment_with_metaid_is_deleted(tmp_path: Path) -> None:
    """An initial assignment with a metaid is deleted from the submodel."""
    model = uptake_model()
    model.assignments = [InitialAssignment("f", "2 * k", metaId="meta_ia_f")]
    path = write_model(model, tmp_path / "uptake.xml")
    doc = _interpolation("f").drive_comp(path)
    submodel = find_element(_root(doc), ".//" + _C + "submodel")
    assert (
        find_element(submodel, ".//" + _C + "deletion").get(_C + "metaIdRef")
        == "meta_ia_f"
    )
    assert _errors(doc, tmp_path) == []


def test_initial_assignment_without_metaid_raises(tmp_path: Path) -> None:
    """Without a metaid the initial assignment cannot be deleted."""
    model = uptake_model()
    model.assignments = [InitialAssignment("f", "2 * k")]
    path = write_model(model, tmp_path / "uptake.xml")
    doc = etree.parse(str(path)).getroot()
    find_element(doc, ".//{*}initialAssignment").attrib.pop("metaid", None)
    doc.getroottree().write(str(path))
    with pytest.raises(ValueError, match="`drive`"):
        _interpolation("f").drive_comp(path)


def test_level_2_raises(tmp_path: Path) -> None:
    """Comp is a Level 3 package."""
    path = write_model(uptake_model(), tmp_path / "uptake.xml", level=2, version=4)
    with pytest.raises(ValueError, match="Level 3"):
        _interpolation("f").drive_comp(path)


def test_embedding_hierarchical_model_raises(tmp_path: Path) -> None:
    """A model with comp content is referenced, not embedded."""
    path = write_model(uptake_model(), tmp_path / "uptake.xml")
    driven = tmp_path / "driven.xml"
    _interpolation("f").drive_comp(path, filepath=driven)
    with pytest.raises(ValueError, match="hierarchical"):
        _interpolation("glc_ext").drive_comp(driven, embed=True)


SCENARIOS: dict[str, tuple[pd.DataFrame, dict[str, str] | None]] = {
    "parameter": (TIMECOURSE[["time", "f"]], None),
    "species": (TIMECOURSE[["time", "glc_ext"]], None),
    "compartment": (TIMECOURSE[["time", "ext"]], None),
    "species in driven compartment": (TIMECOURSE[["time", "glc_ext", "ext"]], None),
    "model quantity as x": (
        pd.DataFrame({"f": [0.0, 1.0, 2.0], "rate": [0.0, 0.25, 1.0]}),
        {"rate": "k"},
    ),
}


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("embed", [False, True])
def test_comp_equals_in_place(tmp_path: Path, scenario: str, embed: bool) -> None:
    """The flattened comp model simulates as the model driven in place."""
    data, targets = SCENARIOS[scenario]
    interpolation = Interpolation(data, method="linear")
    path = write_model(uptake_model(), tmp_path / "uptake.xml")
    in_place = tmp_path / "in_place.xml"
    interpolation.drive(path, targets, filepath=in_place)
    comp = tmp_path / "comp.xml"
    doc = interpolation.drive_comp(path, targets, filepath=comp, embed=embed)
    assert _errors(doc, tmp_path) == []
    flat = tmp_path / "flat.xml"
    flat_model = _flatten(comp, flat)

    simulator = Simulator(n_workers=1)
    in_place_loaded = simulator.load(in_place)
    flat_loaded = simulator.load(flat)
    ids = ["glc", "glc_ext", "ext", "f", "k"]
    in_place_loaded.set_selections(["time", *ids])
    flat_loaded.set_selections(["time", *[_flat_id(flat_model, sid) for sid in ids]])
    simulation = Simulation(end=6, steps=12)
    in_place_result = simulator.simulate(in_place_loaded, simulation)
    flat_result = simulator.simulate(flat_loaded, simulation)
    np.testing.assert_allclose(
        flat_result.values, in_place_result.values, rtol=1e-6, atol=1e-9
    )


def test_embed_fbc_model_is_readable(tmp_path: Path) -> None:
    """An embedded model with fbc is written once per attribute and flattens."""
    model = uptake_model()
    model.packages = [Package.FBC_V2]
    model.objectives = [
        Objective("obj", objectiveType="maximize", fluxObjectives={"UPTAKE": 1.0})
    ]
    path = write_model(model, tmp_path / "uptake.xml")
    comp = tmp_path / "driven.xml"
    _interpolation("f").drive_comp(path, filepath=comp, embed=True)
    doc = open_document(comp)
    assert _errors(doc, tmp_path) == []
    definition = find_element(_root(doc), ".//" + _C + "modelDefinition")
    assert _FBC + "strict" in definition.attrib
    assert _FBC + "strict" in find_element(_root(doc), "{*}model").attrib
    assert len(definition.findall(".//" + _FBC + "objective")) == 1
    assert len(definition.findall(".//{*}reaction")) == 2


def test_embed_keeps_ports(tmp_path: Path) -> None:
    """An embedded model keeps its ports, the references go through them."""
    model = uptake_model()
    model.parameters[1].port = True
    path = write_model(model, tmp_path / "uptake.xml")
    comp = tmp_path / "driven.xml"
    doc = _interpolation("f").drive_comp(path, filepath=comp, embed=True)
    definition = find_element(_root(doc), ".//" + _C + "modelDefinition")
    assert find_element(definition, ".//" + _C + "port").get(_C + "id") == "f_port"
    assert _errors(open_document(comp), tmp_path) == []
    assert _flatten(comp, tmp_path / "flat.xml") is not None


@pytest.mark.parametrize("embed", [False, True])
def test_submodel_id_equal_to_element_id(tmp_path: Path, embed: bool) -> None:
    """A model without an id is named by an id none of its elements has.

    The submodel and the model definition are named after the model, and the
    placeholders of the top model take the ids of its elements.
    """
    model = uptake_model()
    model.parameters.append(Parameter("model", 1.0))
    path = write_model(model, tmp_path / "uptake.xml")
    doc = etree.parse(str(path)).getroot()
    find_element(doc, "{*}model").attrib.pop("id")
    doc.getroottree().write(str(path))
    data = pd.DataFrame({"time": [0.0, 1.0], "model": [1.0, 2.0]})
    comp = tmp_path / "driven.xml"
    driven = Interpolation(data).drive_comp(path, filepath=comp, embed=embed)
    assert _errors(driven, tmp_path) == []
    submodel = find_element(_root(driven), ".//" + _C + "submodel")
    assert submodel.get(_C + "id") == "model_1"
    assert find_element(_root(driven), "{*}model").get("id") == "model_1_driven"
    assert _flatten(comp, tmp_path / "flat.xml") is not None


def test_reference_on_other_drive_is_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows a file on another drive has no relative path, it is absolute."""

    def relpath(path: str, start: str) -> str:
        raise ValueError(f"path is on mount 'C:', start on mount 'D:': {path} {start}")

    monkeypatch.setattr(os.path, "relpath", relpath)
    path = write_model(uptake_model(), tmp_path / "uptake.xml")
    doc = _interpolation("f").drive_comp(path, filepath=tmp_path / "driven.xml")
    emd = find_element(_root(doc), ".//" + _C + "externalModelDefinition")
    assert Path(emd.attrib[_C + "source"]) == path.resolve()
