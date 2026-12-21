"""Tests of the record of a derivation of a model."""

import copy
import dataclasses
import pickle
import sys
from collections.abc import Callable
from pathlib import Path
from xml.dom.minidom import Element, parseString

import pytest

from sbmlsim.engine import core_module
from sbmlsim.model.provenance import (
    NAMESPACE,
    Derivation,
    child,
    derivation_of,
    entries,
    model_element,
    record_derivation,
    strip_derivation,
)
from sbmlsim.sciml import (
    Hybridization,
    Network,
    NetworkInput,
    NetworkPattern,
    compile_network,
)
from tests.sciml.hybrid import (
    MODEL_PATH,
    add_event,
    add_rule,
    append_element,
    feed_forward,
    group,
    parameter,
    set_formula,
)

#: an RDF annotation without a `metaid`, as the models of the PEtab SciML
#: test suite carry it
RDF = (
    '<annotation><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/">'
    '<rdf:Description rdf:about="#x"><dc:creator>who</dc:creator></rdf:Description>'
    "</rdf:RDF></annotation>"
)


def _read(path: Path) -> Element:
    return model_element(path)


def _recorded(
    model: Element, source: Path, created: list[str], targets: dict[str, bool]
) -> Element:
    """Apply just a record to exercise malformed or incomplete derivations."""
    record = record_derivation(model, source, created, targets)
    return model_element(
        core_module("sbml").network_edit(
            model.ownerDocument.toxml(), {"derivation": record.xml()}
        )
    )


def _rhs(network: Network) -> Hybridization:
    return Hybridization(
        network=network,
        pattern=NetworkPattern.RHS,
        model="lv",
        inputs={
            "net1__input0__0": NetworkInput(formula="prey"),
            "net1__input0__1": NetworkInput(formula="predator"),
        },
        outputs={"net1__output0__0": "gamma"},
    )


def test_a_model_without_annotation_gets_the_record(tmp_path: Path) -> None:
    model = _read(MODEL_PATH)
    assert derivation_of(model) is None
    model = _recorded(model, Path("lv.xml"), ["a", "b"], {"gamma": True})
    path = tmp_path / "derived.xml"
    path.write_bytes(model.ownerDocument.toxml(encoding="UTF-8"))
    derivation = derivation_of(_read(path))
    assert derivation == Derivation("lv.xml", ("a", "b"), (("gamma", True),))


def test_the_record_keeps_an_rdf_annotation_without_metaid(tmp_path: Path) -> None:
    model = _read(MODEL_PATH)
    _annotated(model, RDF.removeprefix("<annotation>").removesuffix("</annotation>"))
    model = _recorded(model, Path("lv.xml"), ["a"], {})
    path = tmp_path / "derived.xml"
    path.write_bytes(model.ownerDocument.toxml(encoding="UTF-8"))
    model = _read(path)
    annotation = child(model, "annotation")
    assert annotation is not None
    names = {
        node.localName for node in annotation.childNodes if isinstance(node, Element)
    }
    assert names == {"RDF", "derived"}
    assert derivation_of(model) == Derivation("lv.xml", ("a",))
    assert NAMESPACE in annotation.toxml()


def test_a_second_derivation_extends_the_record(tmp_path: Path) -> None:
    model = _read(MODEL_PATH)
    model = _recorded(model, Path("lv.xml"), ["a"], {"gamma": True})
    model = _recorded(model, Path("lv_sciml.xml"), ["b"], {"a": False, "beta": True})
    derivation = derivation_of(model)
    # the source stays, a target which the first derivation created is no target
    assert derivation == Derivation(
        "lv.xml", ("a", "b"), (("gamma", True), ("beta", True))
    )
    annotation = child(model, "annotation")
    assert annotation is not None and len(annotation.childNodes) == 1


def test_strip_gives_the_source_model_back(tmp_path: Path) -> None:
    network = feed_forward()
    compiled = compile_network(MODEL_PATH, [_rhs(network)], tmp_path / "lv_sciml.xml")
    derivation = derivation_of(_read(compiled))
    assert derivation is not None
    assert derivation.source == "lotka_volterra.xml"
    assert set(network.parameter_ids()) <= set(derivation.created)
    assert dict(derivation.targets) == {"gamma": True}

    document, stripped = strip_derivation(compiled)
    assert stripped == derivation
    model = model_element(document)
    source = _read(MODEL_PATH)
    for name in ("listOfRules", "listOfParameters"):
        assert len(list(entries(model, name))) == len(list(entries(source, name)))
    assert parameter(model, "gamma").getAttribute("constant") == parameter(
        source, "gamma"
    ).getAttribute("constant")
    assert derivation_of(document) is None
    assert model.toxml() == source.toxml()
    assert document.encode() == MODEL_PATH.read_bytes()


def test_strip_refuses_a_model_which_is_not_derived() -> None:
    with pytest.raises(ValueError, match="is not derived from a model"):
        strip_derivation(MODEL_PATH)


def test_strip_names_a_created_parameter_which_is_missing(tmp_path: Path) -> None:
    model = _read(MODEL_PATH)
    model = _recorded(model, Path("lv.xml"), ["missing"], {})
    path = tmp_path / "derived.xml"
    path.write_bytes(model.ownerDocument.toxml(encoding="UTF-8"))
    with pytest.raises(ValueError, match="has no parameter 'missing'"):
        strip_derivation(path)


def _compiled(tmp_path: Path) -> Path:
    return compile_network(
        MODEL_PATH, [_rhs(feed_forward())], tmp_path / "lv_sciml.xml"
    )


def _edited(tmp_path: Path, edit: Callable[[Element], None]) -> Path:
    """Edit a compiled model by hand and write it."""
    path = _compiled(tmp_path)
    model = _read(path)
    edit(model)
    path.write_bytes(model.ownerDocument.toxml(encoding="UTF-8"))
    return path


def _new_rule(model: Element) -> None:
    append_element(
        group(model, "listOfParameters"), "parameter", id="x", constant="false"
    )
    add_rule(model, "x", "net1__output0__0 * 2")


def _new_kinetic_law(model: Element) -> None:
    law = model.getElementsByTagName("kineticLaw")[0]
    set_formula(law, "alpha * prey + net1__layer1__bias__0")


def _new_event(model: Element) -> None:
    add_event(model, "time > 5", {"alpha": "net1__output0__0"})


def _new_initial_assignment(model: Element) -> None:
    item = append_element(
        group(model, "listOfInitialAssignments"), "initialAssignment", symbol="beta"
    )
    set_formula(item, "net1__layer1__bias__1")


@pytest.mark.parametrize(
    ("edit", "element", "created"),
    [
        (_new_rule, "assignmentRule 'x'", "net1__output0__0"),
        (_new_kinetic_law, "kineticLaw of the reaction 'v1'", "net1__layer1__bias__0"),
        (_new_event, "eventAssignment of 'alpha'", "net1__output0__0"),
        (
            _new_initial_assignment,
            "initialAssignment of 'beta'",
            "net1__layer1__bias__1",
        ),
    ],
)
def test_strip_refuses_a_hand_edit_which_refers_to_a_created_parameter(
    tmp_path: Path, edit: Callable[[Element], None], element: str, created: str
) -> None:
    path = _edited(tmp_path, edit)
    with pytest.raises(ValueError) as error:
        strip_derivation(path)
    message = str(error.value)
    assert path.name in message
    assert element in message
    assert f"'{created}'" in message


def _target(model: Element) -> Element:
    return next(
        rule
        for rule in entries(model, "listOfRules")
        if rule.getAttribute("variable") == "gamma"
    )


def _constant_rule(model: Element) -> None:
    set_formula(_target(model), "0.5")


def _foreign_rule(model: Element) -> None:
    set_formula(_target(model), "alpha")


def _removed_rule(model: Element) -> None:
    rule = _target(model)
    assert rule.parentNode is not None
    rule.parentNode.removeChild(rule)


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (_constant_rule, "does not refer to an output"),
        (_foreign_rule, "refers to 'alpha'"),
        (_removed_rule, "has no rule"),
    ],
)
def test_strip_refuses_a_target_whose_rule_is_not_the_one_of_the_network(
    tmp_path: Path, edit: Callable[[Element], None], problem: str
) -> None:
    path = _edited(tmp_path, edit)
    with pytest.raises(ValueError) as error:
        strip_derivation(path)
    message = str(error.value)
    assert path.name in message
    assert "'gamma'" in message
    assert problem in message


@pytest.mark.parametrize("name", ["a&b.xml", 'q"b.xml', "a<b>'c.xml"])
def test_the_record_escapes_the_name_of_its_source(tmp_path: Path, name: str) -> None:
    """The name is written into the annotation and read back unchanged."""
    model = _read(MODEL_PATH)
    model = _recorded(model, Path(name), ["a"], {"gamma": True})
    path = tmp_path / "derived.xml"
    path.write_bytes(model.ownerDocument.toxml(encoding="UTF-8"))
    assert derivation_of(_read(path)) == Derivation(name, ("a",), (("gamma", True),))


@pytest.mark.parametrize(
    "name",
    [
        "a&b.xml",
        pytest.param(
            'q"b.xml',
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason='windows forbids " in a file name'
            ),
        ),
        pytest.param(
            "a<b>'c.xml",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="windows forbids <> in a file name"
            ),
        ),
    ],
)
def test_a_source_with_xml_characters_in_its_name(tmp_path: Path, name: str) -> None:
    source = tmp_path / name
    source.write_bytes(MODEL_PATH.read_bytes())
    compiled = compile_network(source, [_rhs(feed_forward())], tmp_path / "c.xml")
    derivation = derivation_of(_read(compiled))
    assert derivation is not None
    assert derivation.source == name
    document, derivation = strip_derivation(compiled)
    assert derivation.source == name
    assert model_element(document).toxml() == _read(source).toxml()


def test_a_derivation_is_hashable_and_immutable() -> None:
    derivation = Derivation("lv.xml", ("a",), (("gamma", True),))
    assert hash(derivation) == hash(Derivation("lv.xml", ("a",), (("gamma", True),)))
    assert hash(derivation) != hash(Derivation("lv.xml", ("a",), (("gamma", False),)))
    with pytest.raises(dataclasses.FrozenInstanceError):
        derivation.targets = ()  # ty: ignore[invalid-assignment]


def test_a_derivation_is_a_value_which_pickles_and_copies() -> None:
    derivation = Derivation("lv.xml", ("a", "b"), (("gamma", True), ("beta", False)))
    assert pickle.loads(pickle.dumps(derivation)) == derivation
    assert copy.deepcopy(derivation) == derivation
    assert dataclasses.asdict(derivation)["targets"] == (
        ("gamma", True),
        ("beta", False),
    )


def test_strip_restores_a_target_which_was_not_constant(tmp_path: Path) -> None:
    model = _read(MODEL_PATH)
    parameter(model, "gamma").setAttribute("constant", "false")
    source = tmp_path / "lv_variable.xml"
    source.write_bytes(model.ownerDocument.toxml(encoding="UTF-8"))
    compiled = compile_network(source, [_rhs(feed_forward())], tmp_path / "c.xml")
    derivation = derivation_of(_read(compiled))
    assert derivation is not None
    assert dict(derivation.targets) == {"gamma": False}
    stripped, _ = strip_derivation(compiled)
    assert (
        parameter(model_element(stripped), "gamma").getAttribute("constant") == "false"
    )
    assert model_element(stripped).toxml() == _read(source).toxml()


def test_strip_names_a_target_which_is_missing(tmp_path: Path) -> None:
    model = _read(MODEL_PATH)
    model = _recorded(model, Path("lv.xml"), [], {"missing": True})
    path = tmp_path / "derived.xml"
    path.write_bytes(model.ownerDocument.toxml(encoding="UTF-8"))
    with pytest.raises(ValueError, match="has no parameter 'missing'"):
        strip_derivation(path)


def _annotated(model: Element, record: str) -> None:
    annotation = append_element(model, "annotation")
    annotation.appendChild(
        model.ownerDocument.importNode(parseString(record).documentElement, True)
    )


def test_a_record_without_a_source_is_refused() -> None:
    model = _read(MODEL_PATH)
    _annotated(model, f'<derived xmlns="{NAMESPACE}"><created>a</created></derived>')
    with pytest.raises(ValueError, match="without the source"):
        derivation_of(model)


def test_a_record_with_a_bad_constant_is_refused() -> None:
    model = _read(MODEL_PATH)
    _annotated(
        model,
        f'<derived xmlns="{NAMESPACE}" source="lv.xml">'
        '<target id="gamma" constant="yes"/></derived>',
    )
    with pytest.raises(ValueError, match="target 'gamma' and constant 'yes'"):
        derivation_of(model)


def test_strip_preserves_prefixed_source_xml(tmp_path: Path) -> None:
    """Removing a network preserves namespace prefixes, comments and literal text."""
    import sympy

    from sbmlsim.sciml.formula import expression_to_mathml

    xml = (
        '<s:sbml xmlns:s="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">'
        '<s:model id="probe"><s:annotation><foreign xmlns="urn:custom">Café</foreign>'
        "</s:annotation><!--keep--><s:listOfParameters>"
        '<s:parameter id="target" constant="true" value="0.10000000000000001"/>'
        "</s:listOfParameters></s:model></s:sbml>"
    )
    path = tmp_path / "compiled.xml"
    record = Derivation("probe.xml", ("added",), (("target", True),))
    edited = core_module("sbml").network_edit(
        xml,
        {
            "parameters": [("added", 3.0)],
            "rules": [("target", expression_to_mathml(sympy.Symbol("added")))],
            "constants": {"target": False},
            "derivation": record.xml(),
        },
    )
    assert "<s:assignmentRule" in edited
    path.write_text(edited, encoding="utf-8")
    assert strip_derivation(path) == (xml, record)


def test_native_network_edit_rejects_non_assignment_rule_removal() -> None:
    """A derivation never grants permission to strip a model's rate rule."""
    native = core_module("sbml")
    xml = native.build(
        {
            "id": "probe",
            "parameters": [{"id": "x", "constant": False, "value": 1.0}],
            "rules": [{"kind": "rate", "variable": "x", "math": "1"}],
        }
    )
    with pytest.raises(ValueError, match="not an assignment rule"):
        native.network_edit(xml, {"remove_rules": ["x"]})
