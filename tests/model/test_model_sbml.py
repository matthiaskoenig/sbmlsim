"""The SBML model of sbmlsim and the loading of a model."""

from pathlib import Path
from typing import Any

import libsbml
import pytest

from sbmlsim.model import AbstractModel, SBMLModel, load_model
from sbmlsim.model.model_resources import Source
from sbmlsim.model.model_sbml import description, to_level3
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.resources import DEMO_SBML, HCTZ_SBML, MIDAZOLAM_SBML, REPRESSILATOR_SBML
from sbmlsim.units import Quantity, UnitRegistry
from tests.simulator.models import PROBE
from tests.simulator.models import sbml as probe_sbml


def _with_membrane() -> str:
    """Get the probe model with a compartment without a size."""
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(probe_sbml())
    model: libsbml.Model = doc.getModel()
    membrane: libsbml.Compartment = model.createCompartment()
    membrane.setId("M")
    membrane.setSpatialDimensions(2)
    membrane.setConstant(True)
    membrane.setSize(float("nan"))
    return libsbml.writeSBMLToString(doc)


def _with_unsized_compartment() -> str:
    """Get the probe model with a compartment without a size attribute."""
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(probe_sbml())
    model: libsbml.Model = doc.getModel()
    compartment: libsbml.Compartment = model.createCompartment()
    compartment.setId("U")
    compartment.setSpatialDimensions(0)
    compartment.setConstant(True)
    return libsbml.writeSBMLToString(doc)


def _with_species_reference_ids() -> str:
    """Get the probe model whose reaction J1 has species references with ids.

    The product `B` is a boundary species, the reactant `A` a floating one;
    the stoichiometry of `B` is variable, set by an assignment rule.
    """
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(probe_sbml())
    model: libsbml.Model = doc.getModel()
    model.getSpecies("B").setBoundaryCondition(True)
    reaction: libsbml.Reaction = model.getReaction("J1")
    reaction.getReactant(0).setId("A_sr")
    product: libsbml.SpeciesReference = reaction.getProduct(0)
    product.setId("B_sr")
    product.setConstant(False)
    rule: libsbml.AssignmentRule = model.createAssignmentRule()
    rule.setVariable("B_sr")
    rule.setMath(libsbml.parseL3Formula("2"))
    return libsbml.writeSBMLToString(doc)


@pytest.mark.parametrize(
    "sbml", [REPRESSILATOR_SBML, DEMO_SBML, MIDAZOLAM_SBML, HCTZ_SBML]
)
def test_default_selections_are_the_ones_of_the_model(sbml: Path) -> None:
    """The selections from the SBML are the ones roadrunner selects by default, in its order."""
    model = SBMLModel(source=sbml)
    assert model.selections is not None
    assert model.default_selections() == model.selections


def test_default_selections_are_in_the_order_of_roadrunner() -> None:
    """The entities without a rule come first in every kind, the ones of a rule after them in the order of the SBML."""
    model = SBMLModel(source=probe_sbml(RULED))
    assert model.selections is not None
    assert model.default_selections() == model.selections
    assert model.selections[:8] == ["time", "s1", "s4", "s2", "s3", "b2", "b1", "b3"]
    assert model.selections[8:13] == ["p1", "p4", "p5", "p2", "p3"]
    assert model.selections[13:17] == ["J1", "c1", "c2", "c3"]


def test_default_selections_without_a_compartment_without_a_size() -> None:
    """A compartment without a size has no value and is not selected."""
    model = SBMLModel(source=_with_membrane())
    assert "M" not in model.default_selections()
    assert model.selections is not None
    assert set(model.default_selections()) == set(model.selections)


def test_default_selections_without_the_added_parameters() -> None:
    """The parameters added to a model are not selected by default."""
    model = SBMLModel(source=probe_sbml(), parameters={"added": 2.0})
    assert "added" not in model.default_selections()
    assert model.selections is not None
    assert set(model.default_selections()) == set(model.selections)


def test_load_model_loads_a_model_of_the_engine_core() -> None:
    """The model of a description is a `SBMLModel`."""
    model = load_model(AbstractModel(source=DEMO_SBML))
    assert isinstance(model, SBMLModel)
    assert model.engine == "core"
    assert load_model(model) is model


def test_default_selections_with_a_compartment_without_a_size_attribute() -> None:
    """roadrunner gives a compartment without a size the size 1 and selects it."""
    model = SBMLModel(source=_with_unsized_compartment())
    assert model.selections is not None
    assert "U" in model.selections
    assert set(model.default_selections()) == set(model.selections)


def test_default_selections_with_species_references_with_ids() -> None:
    """A species reference of a boundary species is a global parameter of roadrunner."""
    model = SBMLModel(source=_with_species_reference_ids())
    assert model.selections is not None
    assert "B_sr" in model.selections and "A_sr" not in model.selections
    assert set(model.default_selections()) == set(model.selections)


def test_a_model_is_reloaded_from_its_description() -> None:
    """The SBML, parameters, changes, explicit selections, id and registry carry over."""
    ureg = UnitRegistry(on_redefinition="ignore")
    first = SBMLModel(
        source=probe_sbml(),
        sid="probe",
        name="the probe",
        changes={"k1": 2.0},
        selections=["time", "B"],
        parameters={"added": 3.0},
    )
    assert first.selections_given
    model = load_model(first, ureg=ureg, reload=True)
    assert isinstance(model, SBMLModel) and model is not first
    assert model.sbml == first.sbml
    assert (model.sid, model.name) == ("probe", "the probe")
    assert model.parameters == {"added": 3.0}
    assert model.selections == ["time", "B"] and model.selections_given
    assert model.uinfo.ureg is ureg
    change = model.changes["k1"]
    assert isinstance(change, Quantity) and change.magnitude == 2.0


def test_a_reloaded_model_gets_the_default_selections() -> None:
    """Default selections are not carried over as given selections."""
    first = SBMLModel(source=probe_sbml())
    assert not first.selections_given
    model = load_model(first, reload=True)
    assert model.selections is not None and not model.selections_given
    assert set(model.selections) == set(model.default_selections())


def test_the_selections_given_follow_set_selections() -> None:
    """`set_selections(None)` selects the defaults, a list is given."""
    model = SBMLModel(source=probe_sbml())
    assert not model.selections_given
    model.set_selections(["time", "A"])
    assert model.selections_given
    model.set_selections(None)
    assert not model.selections_given


def test_load_model_of_a_path_and_of_a_loaded_model() -> None:
    """A path is loaded, a loaded model is the model itself, as it is."""
    model = load_model(DEMO_SBML)
    assert isinstance(model, SBMLModel)
    ureg = UnitRegistry(on_redefinition="ignore")
    same = load_model(model, ureg=ureg)
    assert same is model
    assert model.uinfo.ureg is not ureg


def test_reload_loads_a_model_again() -> None:
    """With the registry given, from its description."""
    model = load_model(DEMO_SBML)
    ureg = UnitRegistry(on_redefinition="ignore")
    again = load_model(model, ureg=ureg, reload=True)
    assert isinstance(again, SBMLModel) and again is not model
    assert again.uinfo.ureg is ureg
    assert again.sbml == model.sbml
    assert again.selections == model.selections and not again.selections_given


def test_the_description_of_a_model_keeps_its_file_and_its_sbml(
    tmp_path: Path,
) -> None:
    """The SBML as loaded with the path of its file, so a rewrite changes nothing."""
    path = tmp_path / "model.xml"
    path.write_text(probe_sbml(), encoding="utf-8")
    model = SBMLModel(source=path, selections=["time", "A"])
    rewritten = probe_sbml(PROBE.replace("k1 = 0.8", "k1 = 0.1"))
    assert rewritten != model.sbml
    path.write_text(rewritten, encoding="utf-8")

    described = description(model)
    assert described.source.path == path.resolve()
    assert described.source.content == model.sbml
    # the JSON refers to the file
    assert described.source.to_dict()["content"] is None
    assert described.selections == ["time", "A"]
    again = load_model(model, reload=True)
    assert again.source.path == path.resolve()
    assert again.sbml == model.sbml


def test_load_model_keeps_the_description() -> None:
    """Changes, parameters, selections and the id of a description are loaded."""
    description = AbstractModel(
        source=probe_sbml(),
        sid="probe",
        changes={"k1": 2.0},
        selections=["time", "A"],
        parameters={"added": 3.0},
    )
    model = load_model(description)
    assert model.sid == "probe"
    assert model.selections == ["time", "A"]
    assert model.parameters == {"added": 3.0}
    change = model.changes["k1"]
    assert isinstance(change, Quantity) and change.magnitude == 2.0


def test_the_label_is_the_id_or_the_id_of_the_sbml_model() -> None:
    """A model is named by its id, else by the id of its SBML model."""
    assert SBMLModel(source=REPRESSILATOR_SBML, sid="r").label == "r"
    model = SBMLModel(source=REPRESSILATOR_SBML)
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromFile(str(REPRESSILATOR_SBML))
    assert model.label == doc.getModel().getId()


def test_the_value_of_a_selection() -> None:
    """`value` is the current value, `has_selection` whether there is one."""
    model = SBMLModel(source=probe_sbml())
    assert model.has_selection("k1")
    assert not model.has_selection("no_entity")
    assert model.value("k1") == model.loaded_value("k1")


def test_the_integrator_state_has_the_absolute_tolerance_of_the_model() -> None:
    """The settings of the integrator, the absolute tolerance as given."""
    model = SBMLModel(source=probe_sbml())
    tolerance = AbsoluteTolerance(amount=1e-9)
    model.set_integrator_settings(absolute_tolerance=tolerance, relative_tolerance=1e-8)
    name, settings = model.integrator_state()
    assert name == "cvode"
    values = dict(settings)
    assert values["absolute_tolerance"] == tolerance
    assert values["relative_tolerance"] == 1e-8
    assert [k for k, _ in settings] == sorted(values)


#: entities of every kind with and without rules, in an order which tells the
#: order of roadrunner apart from the order of the SBML
RULED = """
model ruled
  compartment c1 = 1
  compartment c2 = 2
  compartment c3 = 3
  c2 := 2 * c1
  c3' = 0.1
  species s1 in c1 = 1
  species s2 in c1 = 2
  species s3 in c1 = 3
  species s4 in c1 = 4
  species $b1 in c1 = 5
  species $b2 in c1 = 6
  species $b3 in c1 = 7
  s2 := 2 * s1
  s3' = 1
  b1 := 3 * s1
  b3' = 1
  p1 = 1
  p2 = 2
  p3 = 3
  p4 = 4
  p5 = 5
  p3 := p1 + 1
  p2' = 1
  p5 = 3 * p1
  E: at (time > 1): p4 = 2
  J1: s1 -> s4; p1 * s1
end
"""


def test_a_level_2_model_is_converted_at_load() -> None:
    """A model of level 2 is level 3 version 2 in `sbml`, as every engine gets it."""
    model = SBMLModel(source=REPRESSILATOR_SBML)
    assert "level3/version2" in model.sbml


def test_a_level_3_model_is_not_rewritten() -> None:
    """A level 3 version 2 document comes back as the text it was given."""
    sbml = Path(HCTZ_SBML).read_text(encoding="utf-8")
    assert to_level3(sbml, "hctz") == sbml


def test_a_level_3_version_1_model_is_not_rewritten() -> None:
    """A level 3 version 1 document is not upgraded, its text is kept."""
    sbml = Path(MIDAZOLAM_SBML).read_text(encoding="utf-8")
    assert to_level3(sbml, "midazolam") == sbml


def test_a_document_which_cannot_be_converted_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused conversion raises a `ValueError` naming the model, level, version."""
    # libsbml converts every level 1 document we tried, so the refusal is forced
    monkeypatch.setattr(
        libsbml.SBMLDocument, "setLevelAndVersion", lambda *args, **kwargs: False
    )
    _no_conversion_kept(monkeypatch)
    sbml = Path(REPRESSILATOR_SBML).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match=r"'toy' of level 2 version 3"):
        to_level3(sbml, "toy")


def test_a_converted_model_simulates_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """The repressilator of level 2 gives the same trajectory converted or raw.

    The engine core compiles a model of level 2 as well, so the raw model is
    the one the conversion is left out of.
    """
    import numpy as np

    from sbmlsim.model import model_sbml
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

    simulator = Simulator(absolute_tolerance=1e-12, relative_tolerance=1e-10)
    simulation = Simulation(end=100, steps=100)
    converted_model = SBMLModel(source=REPRESSILATOR_SBML)
    assert "level3/version2" in converted_model.sbml
    converted = simulator.simulate(converted_model, simulation).values
    monkeypatch.setattr(model_sbml, "to_level3", lambda sbml, label: sbml)
    raw_model = SBMLModel(source=REPRESSILATOR_SBML)
    assert "level2" in raw_model.sbml
    raw = simulator.simulate(raw_model, simulation).values
    assert raw.shape == converted.shape
    deviation = float(np.max(np.abs(raw - converted) / (np.abs(raw) + 1e-9)))
    # 1e-8 leaves room for integrator noise and still fails when the
    # conversion rescales a rate law or moves a constant
    assert deviation < 1e-8


def _level_2_with_a_fast_reaction(level: int = 2, version: int = 4) -> str:
    """Build a document of a level below 3 (or level 3 version 1) with a fast reaction."""
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(probe_sbml(PROBE))
    assert doc.setLevelAndVersion(level, version)
    doc.getModel().getReaction("J1").setFast(True)
    return str(libsbml.writeSBMLToString(doc))


def test_a_conversion_which_drops_a_feature_raises() -> None:
    """A fast reaction has no level 3 version 2 encoding, libsbml logs it and converts."""
    text = _level_2_with_a_fast_reaction()
    with pytest.raises(ValueError, match=r"'toy' of level 2 version 4") as raised:
        to_level3(text, "toy")
    assert "fast reaction" in str(raised.value)
    assert "'J1'" in str(raised.value)


def test_a_level_2_model_without_such_a_feature_converts() -> None:
    """The same document without the fast reaction converts to level 3 version 2."""
    text = _level_2_with_a_fast_reaction().replace('fast="true"', 'fast="false"')
    converted = libsbml.readSBMLFromString(to_level3(text, "toy"))
    assert (converted.getLevel(), converted.getVersion()) == (3, 2)


def test_a_level_3_model_with_a_fast_reaction_is_returned_unchanged() -> None:
    """Nothing is converted and so nothing is lost, the document is not refused."""
    text = _level_2_with_a_fast_reaction(3, 1)
    assert to_level3(text, "toy") == text


def test_a_conversion_which_logs_only_a_warning_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an entry of the severity error or above refuses, a warning does not."""
    original = libsbml.SBMLDocument.setLevelAndVersion
    logged: list[int] = []

    def warn(self: libsbml.SBMLDocument, *args: Any, **kwargs: Any) -> bool:
        done = original(self, *args, **kwargs)
        self.getErrorLog().add(
            libsbml.SBMLError(
                93001,
                3,
                2,
                "a warning of the conversion",
                0,
                0,
                libsbml.LIBSBML_SEV_WARNING,
                libsbml.LIBSBML_CAT_SBML_L2V4_COMPAT,
            )
        )
        logged.append(self.getErrorLog().getNumErrors())
        return done

    monkeypatch.setattr(libsbml.SBMLDocument, "setLevelAndVersion", warn)
    _no_conversion_kept(monkeypatch)
    text = Path(REPRESSILATOR_SBML).read_text(encoding="utf-8")
    assert "level3/version2" in to_level3(text, "toy")
    # the warning is in the log, so the success is the threshold's doing
    assert logged == [1]


def test_an_unreadable_text_is_returned_unchanged() -> None:
    """The engine reports the read error, not an empty converted model."""
    assert to_level3("not xml at all", "toy") == "not xml at all"


def test_a_partially_read_document_is_returned_unchanged() -> None:
    """A document libsbml read a part of is not converted either.

    Its level is set from the header, so a conversion would succeed and hand
    the engine the part libsbml managed to read instead of the text and the
    read error of the engine.
    """
    broken = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" '
        'version="4"><model id="m"><listOfSpecies>'
        '<species id="S1" compartment="c" initialAmount="1"/>'
        "</listOfCompartments></model></sbml>"
    )
    document: libsbml.SBMLDocument = libsbml.readSBMLFromString(broken)
    log: libsbml.SBMLErrorLog = document.getErrorLog()
    severities = [
        log.getError(i).getSeverity()
        for i in range(log.getNumErrors())
        if log.getError(i).isError() or log.getError(i).isFatal()
    ]
    # the read failed on the mismatched tag while the level stayed 2
    assert document.getLevel() == 2
    assert severities
    assert to_level3(broken, "toy") == broken


def _no_conversion_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forget the conversion `to_level3` keeps, so the next one converts."""
    from sbmlsim.model import model_sbml

    monkeypatch.setattr(model_sbml, "_LAST_CONVERTED", None)


def _counted_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Count the reads of SBML text by libsbml, with no document or conversion kept."""
    from sbmlsim.model import symbols

    monkeypatch.setattr(symbols._LAST_READ, "value", None)
    _no_conversion_kept(monkeypatch)
    reads: list[str] = []
    read = libsbml.readSBMLFromString

    def counted(text: str) -> libsbml.SBMLDocument:
        reads.append(text)
        return read(text)

    monkeypatch.setattr(libsbml, "readSBMLFromString", counted)
    return reads


def test_the_load_of_a_model_reads_its_sbml_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The level, comp, symbols, units, label and selections share one read.

    Every read of the HCTZ model of pkdb_models took 0.11 s, and the load of
    the model in the engine core read it six times (0.94 s against 0.32 s).
    """
    reads = _counted_reads(monkeypatch)
    model = load_model(AbstractModel(source=HCTZ_SBML))
    assert model.label
    assert model.symbols.species
    assert model.selections
    text = model.sbml
    assert reads == [text]
    # a second model of the same SBML reads it no more
    reads.clear()
    load_model(AbstractModel(source=HCTZ_SBML), reload=True)
    assert reads == []


def test_the_document_read_once_is_the_one_of_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another text is read again, the same text is not; a conversion converts its own."""
    from sbmlsim.model.symbols import read_document

    reads = _counted_reads(monkeypatch)
    level3 = Path(HCTZ_SBML).read_text(encoding="utf-8")
    doc = read_document(level3)
    assert read_document(level3) is doc
    assert read_document(probe_sbml()) is not doc
    assert len(reads) == 2
    # the conversion of a level 2 model changes a document of its own, the
    # shared one keeps its level
    level2 = Path(REPRESSILATOR_SBML).read_text(encoding="utf-8")
    shared = read_document(level2)
    assert shared.getLevel() == 2
    converted = to_level3(level2, "repressilator")
    assert "level3/version2" in converted
    assert shared.getLevel() == 2
    # the converted document is the one kept now
    assert read_document(converted) is not shared
    assert read_document(converted).getLevel() == 3
    # the conversion read a document of its own, the converted one is not read
    assert reads[2:] == [level2, level2]


def test_the_units_of_a_model_read_once_are_the_ones_read_again() -> None:
    """The units of the shared document are the ones `UnitsInformation.from_sbml` reads."""
    from sbmlsim.units import UnitsInformation

    model = load_model(AbstractModel(source=MIDAZOLAM_SBML))
    again = UnitsInformation.from_sbml(sbml=model.sbml, ureg=model.uinfo.ureg)
    assert dict(model.uinfo) == dict(again)
    assert model.uinfo.model_uid_dict == again.model_uid_dict


def test_a_string_is_the_sbml_and_a_path_is_read(tmp_path: Path) -> None:
    """A string is the SBML, a path is read without its byte order mark."""
    text = probe_sbml()
    assert load_model(text).sbml == text
    path = tmp_path / "model.xml"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    for source in (path, str(path)):
        assert load_model(source).sbml == text


def test_a_file_is_read_in_the_encoding_of_its_declaration(tmp_path: Path) -> None:
    """A file of another encoding than UTF-8 is read in the one it declares."""
    text = probe_sbml().replace('encoding="UTF-8"', 'encoding="ISO-8859-1"', 1)
    assert 'encoding="ISO-8859-1"' in text
    text = text.replace("<model ", '<model name="Ödem" ', 1)
    path = tmp_path / "latin.xml"
    path.write_bytes(text.encode("latin-1"))
    model = load_model(path)
    assert 'name="Ödem"' in model.sbml
    assert 'encoding="UTF-8"' in model.sbml
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(model.sbml)
    assert doc.getModel().getName() == "Ödem"


def test_a_file_of_utf_16_is_read(tmp_path: Path) -> None:
    """A file with the byte order mark of UTF-16 is read as UTF-16."""
    text = probe_sbml().replace('encoding="UTF-8"', 'encoding="UTF-16"', 1)
    path = tmp_path / "utf16.xml"
    path.write_bytes(text.encode("utf-16"))
    # the text names the encoding it is read in
    assert load_model(path).sbml == probe_sbml()


def test_the_line_ends_of_a_file_are_the_ones_of_xml(tmp_path: Path) -> None:
    """A file with the line ends of windows reads as the same SBML.

    A checkout of git on windows ends the lines of a text file with CR LF;
    XML reads every line end as LF, and so does the read of a file, so a
    model and the hash of its SBML are the same on every platform.
    """
    text = probe_sbml()
    assert "\n" in text and "\r" not in text
    for ending in ("\r\n", "\r"):
        path = tmp_path / "model.xml"
        path.write_bytes(text.replace("\n", ending).encode("utf-8"))
        assert load_model(path).sbml == text
        path.write_bytes(text.replace("\n", ending).encode("utf-16"))
        assert load_model(path).sbml == text


def test_an_unknown_encoding_names_the_file(tmp_path: Path) -> None:
    """An encoding python does not know is refused naming the file and it."""
    text = probe_sbml().replace('encoding="UTF-8"', 'encoding="no-such-codec"', 1)
    path = tmp_path / "unknown.xml"
    path.write_bytes(text.encode("utf-8"))
    with pytest.raises(ValueError, match="no-such-codec"):
        load_model(path)


def test_a_url_is_no_source(tmp_path: Path) -> None:
    """A model is read from a file or the SBML itself, not downloaded."""
    with pytest.raises(OSError, match="does not exist"):
        Source.from_source(
            "https://www.ebi.ac.uk/biomodels/BIOMD0000000012", base_dir=tmp_path
        )


def test_a_model_below_level_3_is_read_once_and_converted_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text of a model of level 2 is read once, its converted text never.

    The conversion changes the document it reads for the level, which it
    read itself; before, the text was read for the level and again for the
    conversion, 0.35 s each for BIOMD0000000470 (2.7 MB), and the converted
    text once more for the reads of the model, which take the converted
    document now.
    """
    reads = _counted_reads(monkeypatch)
    model = load_model(AbstractModel(source=REPRESSILATOR_SBML))
    original = Path(REPRESSILATOR_SBML).read_text(encoding="utf-8")
    assert reads == [original]
    assert model.symbols.species and model.uinfo["time"] and model.label
    # a second model of the same text converts nothing and reads nothing
    reads.clear()
    load_model(AbstractModel(source=REPRESSILATOR_SBML))
    assert reads == []


def test_a_conversion_is_kept_with_its_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The converted text of the last conversion is kept, its document is the kept one."""
    from sbmlsim.model import model_sbml
    from sbmlsim.model.symbols import read_document

    reads = _counted_reads(monkeypatch)
    original = Path(REPRESSILATOR_SBML).read_text(encoding="utf-8")
    converted = to_level3(original, "repressilator")
    doc = read_document(converted)
    assert reads == [original]
    assert doc.getLevel() == 3
    assert doc.getNumErrors() == 0
    # it is the document a read of the converted text gives
    assert libsbml.writeSBMLToString(doc) == converted
    converts: list[str] = []
    real = libsbml.SBMLDocument.setLevelAndVersion

    def counted(self: libsbml.SBMLDocument, *args: Any, **kwargs: Any) -> bool:
        converts.append(self.getModel().getId())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(libsbml.SBMLDocument, "setLevelAndVersion", counted)
    assert to_level3(original, "repressilator") is converted
    assert converts == []
    assert model_sbml._LAST_CONVERTED is not None


def test_a_conversion_of_a_number_libsbml_writes_otherwise_reads_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A number of more digits than libsbml writes keeps no converted document.

    libsbml writes 15 significant digits, so the converted text has another
    double than the document it was written from, and the reads of the model
    take the double of the text the engine compiles.
    """
    from sbmlsim.model.symbols import read_document

    reads = _counted_reads(monkeypatch)
    original = Path(REPRESSILATOR_SBML).read_text(encoding="utf-8")
    assert 'value="0.5"' in original
    precise = original.replace('value="0.5"', 'value="0.50000000000000011"', 1)
    converted = to_level3(precise, "repressilator")
    assert reads == [precise]
    doc = read_document(converted)
    assert reads == [precise, converted]
    values = [p.getValue() for p in doc.getModel().getListOfParameters()]
    assert 0.500000000000000 in values and 0.50000000000000011 not in values


@pytest.mark.parametrize(
    ("text", "round_trips"),
    [
        ('<p value="0.3"/>', True),
        ("<p value='0.000277777777777778'/>", True),
        ('<p value="0.30000000000000004"/>', False),
        ('<p value="1.0000000000000000000" n="12300000000000000000000"/>', True),
        ("<cn> 1.2345678901234567 </cn>", False),
        ('<cn type="integer"> 12 </cn>', True),
        ('<cn type="e-notation"> 1 <sep/> -3 </cn>', True),
        ('<cn type="e-notation"> 1.23456789012345678 <sep/> 2 </cn>', False),
        ('<p id="_1234567890123456789" value="NaN"/>', True),
        ('<p value="-1.5e-300"/>', True),
    ],
)
def test_a_number_round_trips_with_the_digits_libsbml_writes(
    text: str, round_trips: bool
) -> None:
    """A number of at most 15 significant digits reads back as the same double."""
    from sbmlsim.model.model_sbml import _round_trips

    assert _round_trips(text) is round_trips


def test_a_document_of_level_3_read_for_its_level_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`to_level3` keeps the document of level 3 it read, `read_document` gives it."""
    from sbmlsim.model.symbols import read_document

    reads = _counted_reads(monkeypatch)
    text = Path(HCTZ_SBML).read_text(encoding="utf-8")
    assert to_level3(text, "hctz") == text
    doc = read_document(text)
    assert reads == [text]
    assert doc.getLevel() == 3


def test_a_kept_document_is_not_shared_between_threads() -> None:
    """A thread reads its own document: libsbml documents crashed shared ones."""
    import threading

    from sbmlsim.model import symbols

    text = Path(REPRESSILATOR_SBML).read_text(encoding="utf-8")
    mine = symbols.read_document(text)
    seen: list[object] = []

    def other() -> None:
        assert symbols.kept_document(text) is None
        seen.append(symbols.read_document(text))

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert seen and seen[0] is not mine
    assert symbols.read_document(text) is mine


def test_the_units_of_reactions_are_derived_at_their_first_read() -> None:
    """The units of the kinetic laws are derived when one of them is read.

    They are the units derived at once, in the same order, and a plan is
    compiled and checked without them.
    """
    import copy
    import threading

    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator
    from sbmlsim.units import UnitsInformation

    model = load_model(AbstractModel(source=MIDAZOLAM_SBML, sid="lazy_units"))
    uinfo = model.uinfo
    reactions = {r for r in model.default_selections() if r in uinfo.derived}
    assert reactions
    eager = UnitsInformation.from_sbml(sbml=model.sbml, ureg=uinfo.ureg)
    assert eager.derived == uinfo.derived
    assert uinfo._pending is not None
    # the entities, a plan and its check read no derived unit
    assert uinfo["time"] == eager["time"]
    species = next(iter(model.symbols.species))
    assert uinfo[species] == eager[species]
    assert species in uinfo
    Simulator().simulate(model, Simulation(end=1, steps=2))
    assert uinfo._pending is not None
    # a reaction derives them all, the units derived at once in their order
    reaction = next(iter(reactions))
    assert uinfo[reaction] == eager[reaction]
    assert uinfo._pending is None
    assert list(uinfo.udict.items()) == list(eager.udict.items())

    # in another thread, from a document of its own, and for a copy
    other = load_model(
        AbstractModel(source=MIDAZOLAM_SBML, sid="lazy_units"), reload=False
    ).uinfo
    derived: list[dict[str, str]] = []
    thread = threading.Thread(target=lambda: derived.append(dict(other)))
    thread.start()
    thread.join()
    assert derived == [dict(eager)]
    for clone in (
        load_model(AbstractModel(source=MIDAZOLAM_SBML)).uinfo.copy(),
        copy.deepcopy(load_model(AbstractModel(source=MIDAZOLAM_SBML)).uinfo),
    ):
        assert clone._pending is None
        assert dict(clone) == dict(eager)
