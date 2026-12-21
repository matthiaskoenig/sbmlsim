"""The SBML model of sbmlsim and the loading of a model."""

from pathlib import Path
from typing import Any

import pytest
from lxml import etree
from sbmlutils.native import inspect_sbml

from sbmlsim.model import AbstractModel, SBMLModel, load_model
from sbmlsim.model.model_resources import Source
from sbmlsim.model.model_sbml import description
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.resources import DEMO_SBML, HCTZ_SBML, MIDAZOLAM_SBML, REPRESSILATOR_SBML
from sbmlsim.units import Quantity, UnitRegistry
from tests.simulator.models import PROBE
from tests.simulator.models import sbml as probe_sbml
from tests.unit_models import find_element, mathml, xml


def _with_membrane() -> str:
    """Get the probe model with a compartment without a size."""
    doc = etree.fromstring(probe_sbml().encode())
    etree.SubElement(
        find_element(doc, ".//{*}listOfCompartments"),
        "compartment",
        id="M",
        spatialDimensions="2",
        constant="true",
        size="NaN",
    )
    return xml(doc)


def _with_unsized_compartment() -> str:
    """Get the probe model with a compartment without a size attribute."""
    doc = etree.fromstring(probe_sbml().encode())
    etree.SubElement(
        find_element(doc, ".//{*}listOfCompartments"),
        "compartment",
        id="U",
        spatialDimensions="0",
        constant="true",
    )
    return xml(doc)


def _with_species_reference_ids() -> str:
    """Get the probe model whose reaction J1 has species references with ids.

    The product `B` is a boundary species, the reactant `A` a floating one;
    the stoichiometry of `B` is variable, set by an assignment rule.
    """
    doc = etree.fromstring(probe_sbml().encode())
    model = find_element(doc, "{*}model")
    find_element(model, ".//{*}species[@id='B']").set("boundaryCondition", "true")
    reaction = find_element(model, ".//{*}reaction[@id='J1']")
    find_element(reaction, "{*}listOfReactants/{*}speciesReference").set("id", "A_sr")
    product = find_element(reaction, "{*}listOfProducts/{*}speciesReference")
    product.set("id", "B_sr")
    product.set("constant", "false")
    rules = model.find("{*}listOfRules")
    if rules is None:
        rules = etree.Element("listOfRules")
        find_element(model, "{*}listOfReactions").addprevious(rules)
    etree.SubElement(rules, "assignmentRule", variable="B_sr").append(mathml("2"))
    return xml(doc)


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
    assert model.label == inspect_sbml(REPRESSILATOR_SBML)["id"]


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


def _level_2_with_a_fast_reaction(level: int = 2, version: int = 4) -> str:
    """Build a document of a level below 3 (or level 3 version 1) with a fast reaction."""
    doc = etree.fromstring(probe_sbml(PROBE).encode())
    doc.set("level", str(level))
    doc.set("version", str(version))
    find_element(doc, ".//{*}reaction[@id='J1']").set("fast", "true")
    namespace = f"level{level}/version{version}" + ("/core" if level == 3 else "")
    return xml(doc).replace("level3/version2/core", namespace)


def _counted_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Count the reads of SBML text by the native reader, with no document kept."""
    from sbmlsim.model import symbols

    monkeypatch.setattr(symbols._LAST_READ, "value", None)
    reads: list[str] = []
    read = symbols.open_document

    def counted(text: str) -> symbols.RustDocument:
        reads.append(text)
        return read(text)

    monkeypatch.setattr(symbols, "open_document", counted)
    return reads


def test_the_document_read_once_is_the_one_of_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another text is read again, the same text is not."""
    from sbmlsim.model.symbols import read_document

    reads = _counted_reads(monkeypatch)
    level3 = Path(HCTZ_SBML).read_text(encoding="utf-8")
    doc = read_document(level3)
    assert read_document(level3) is doc
    assert read_document(probe_sbml()) is not doc
    assert len(reads) == 2


def test_the_units_of_a_model_read_once_are_the_ones_read_again() -> None:
    """The units of the shared document are the ones `UnitsInformation.from_sbml` reads."""
    from sbmlsim.units import UnitsInformation

    model = load_model(AbstractModel(source=MIDAZOLAM_SBML))
    again = UnitsInformation.from_sbml(sbml=model.sbml, ureg=model.uinfo.ureg)
    assert dict(model.uinfo) == dict(again)
    assert model.uinfo.unit_ids == again.unit_ids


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
    assert inspect_sbml(model.sbml)["name"] == "Ödem"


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


def test_a_kept_document_is_not_shared_between_threads() -> None:
    """Each thread keeps its own snapshot."""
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


def test_a_level_2_model_is_compiled_as_it_is() -> None:
    """A model of level 2 is the SBML of its file, which sbmlsim-core reads as it is."""
    text = Path(REPRESSILATOR_SBML).read_text(encoding="utf-8")
    model = SBMLModel(source=REPRESSILATOR_SBML)
    assert model.sbml == text
    assert "level2" in model.sbml


def test_a_level_2_model_simulates_as_its_conversion_to_level_3() -> None:
    """The Level 2 repressilator gives the trajectory of its Level 3 equivalent.

    sbmlsim compiled the conversion of libsbml to level 3 version 2 before 0.69.
    """
    import numpy as np

    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

    simulator = Simulator(absolute_tolerance=1e-12, relative_tolerance=1e-10)
    simulation = Simulation(end=100, steps=100)
    root = etree.parse(str(REPRESSILATOR_SBML)).getroot()
    root.set("level", "3")
    root.set("version", "2")
    model = find_element(root, "{*}model")
    model.attrib.update(
        {
            "timeUnits": "time",
            "substanceUnits": "substance",
            "volumeUnits": "volume",
            "extentUnits": "substance",
        }
    )
    # Spell out the implicit Level 2 defaults used by this model.
    defaults = {
        "unit": {"scale": "0", "exponent": "1", "multiplier": "1"},
        "compartment": {"constant": "true", "spatialDimensions": "3"},
        "parameter": {"constant": "true"},
        "species": {
            "constant": "false",
            "boundaryCondition": "false",
            "hasOnlySubstanceUnits": "false",
        },
        "speciesReference": {"constant": "true"},
    }
    for kind, attrs in defaults.items():
        for element in model.findall(f".//{{*}}{kind}"):
            for name, value in attrs.items():
                if name not in element.attrib:
                    element.set(name, value)
    converted_xml = xml(root).replace("level2/version3", "level3/version2/core")
    converted = simulator.simulate(SBMLModel(source=converted_xml), simulation).values
    raw = simulator.simulate(SBMLModel(source=REPRESSILATOR_SBML), simulation).values
    assert raw.shape == converted.shape
    deviation = float(np.max(np.abs(raw - converted) / (np.abs(raw) + 1e-9)))
    assert deviation < 1e-8


def test_the_load_of_a_model_reads_no_extra_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The symbols, units, selections, ids and label are read by sbmlsim-core.

    `sbmlsim_core.model_info` reads them of the text in Rust, once per text:
    a model loaded again reads nothing.
    """
    from sbmlsim.engine import import_core
    from sbmlsim.model import model_sbml, symbols

    def refused(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("an extra document is read")

    monkeypatch.setattr(symbols, "open_document", refused)
    monkeypatch.setattr(model_sbml, "_INFO", {})
    core = import_core()
    read = core.model_info
    reads: list[str] = []

    def counted(sbml: str) -> dict[str, Any]:
        reads.append(sbml)
        return read(sbml)

    monkeypatch.setattr(core, "model_info", counted)
    for source in (HCTZ_SBML, REPRESSILATOR_SBML, DEMO_SBML):
        model = load_model(AbstractModel(source=source))
        assert model.label
        assert model.symbols.species
        assert model.selections
        assert model.uinfo["time"]
        assert model.sbml_ids().species
    assert len(reads) == 3
    model = load_model(AbstractModel(source=HCTZ_SBML))
    assert len(reads) == 3
    # a simulation and a scan of it read none either
    from sbmlsim.simulation import Dimension, Scan, Simulation
    from sbmlsim.simulator import Simulator

    simulation = Simulation(end=60, steps=10)
    Simulator(n_workers=1).simulate(model, simulation)
    parameter = model.sbml_ids().constant_parameters[0]
    value = model.loaded_value(parameter)
    scan = Scan(simulation, [Dimension("p", values={parameter: [value, 2 * value]})])
    Simulator(n_workers=1).run(model, scan)


def test_a_model_with_a_fast_reaction_is_refused() -> None:
    """A fast reaction is refused by the compiler of sbmlsim-core, at every level."""
    from sbmlsim.engine import UnsupportedModelError

    for level, version in ((2, 4), (3, 1)):
        with pytest.raises(UnsupportedModelError, match="fast"):
            load_model(_level_2_with_a_fast_reaction(level, version))


def test_the_units_of_the_reactions_are_derived_by_the_engine() -> None:
    """The units of the reactions are the ones libsbml derives for their kinetic laws.

    sbmlsim-core ports what libsbml derives (`derived`); they are no part of
    the contract of the units of a plan, a change never sets them.
    """
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator
    from sbmlsim.simulator.plan import model_units

    model = load_model(AbstractModel(source=MIDAZOLAM_SBML))
    reactions = [r for r in model.default_selections() if r in model.uinfo.derived]
    assert reactions
    assert all(model.uinfo[r] for r in reactions)
    plan = Simulator().compile(model, Simulation(end=1, steps=2))
    assert plan.units == model_units(model.uinfo)
    assert not {key for key, _, _ in plan.units} & model.uinfo.derived
