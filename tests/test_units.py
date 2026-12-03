"""Test units."""

import logging
import math
import re
from pathlib import Path

import libsbml
import numpy as np
import pytest

from sbmlsim.resources import DEMO_SBML, HCTZ_SBML, MIDAZOLAM_SBML, REPRESSILATOR_SBML
from sbmlsim.units import (
    Quantity,
    UnitRegistry,
    Units,
    UnitsInformation,
    define_unit,
    sbml_unit_kinds,
    unit_signature,
    ureg,
)

LOTKA_VOLTERRA_SBML = Path(__file__).parent / "data" / "models" / "lotka_volterra.xml"

sbml_paths: list[Path] = [
    DEMO_SBML,
    MIDAZOLAM_SBML,
    REPRESSILATOR_SBML,
]


@pytest.mark.parametrize("sbml_path", sbml_paths)
def test_units_from_sbml(sbml_path: Path) -> None:
    """Test reading units from SBML models."""
    uinfo = UnitsInformation.from_sbml(sbml_path)
    check_uinfo(uinfo)


@pytest.mark.parametrize("sbml_path", sbml_paths)
def test_units_from_doc(sbml_path: Path) -> None:
    """Test reading units from SBML models."""
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromFile(str(sbml_path))
    uinfo = UnitsInformation.from_sbml_doc(doc)
    check_uinfo(uinfo)


def test_a_document_without_a_model() -> None:
    """A document without a model has no units to read."""
    doc = libsbml.SBMLDocument(3, 2)
    with pytest.raises(ValueError, match="No model found in SBMLDocument"):
        UnitsInformation.from_sbml_doc(doc)


def test_package_registry() -> None:
    """The registry of the package knows the units sbmlsim defines."""
    from sbmlsim.units import ureg

    assert isinstance(ureg, UnitRegistry)
    assert ureg("percent").to("dimensionless").magnitude == 0.01


def test_units_information_uses_the_registry_of_the_package_by_default() -> None:
    """Units information needs no registry, it has the one of the package."""
    from sbmlsim.units import ureg

    uinfo = UnitsInformation({"cp": "ng/ml"})
    assert uinfo.ureg is ureg
    assert uinfo.copy().ureg is ureg


@pytest.mark.parametrize("unit", ["IU", "IU/ml", "IU_per_ml", "µIU/ml", "mg/IU"])
def test_the_package_registry_has_no_international_unit(unit: str) -> None:
    """An international unit is specific to a substance, the registry has none (#263).

    An `IU` of the registry was a mass of insulin, so data in `IU/ml` of any
    other substance was read as a mass concentration of insulin. The error says
    how to define one, and that a model resolves its own unit ids.
    """
    from pint.errors import UndefinedUnitError

    from sbmlsim import Q

    with pytest.raises(UndefinedUnitError) as info:
        Q(1, unit)
    notes = "\n".join(info.value.__notes__)
    assert "no international unit" in notes
    assert "#263" in notes
    assert 'define_unit("IU_insulin = 0.0347 * mg")' in notes
    assert 'define_unit("IU = count")' in notes
    assert "model.Q" in notes


def test_only_an_international_unit_has_the_note_of_one() -> None:
    """The note of an international unit is not added to another undefined unit."""
    from pint.errors import UndefinedUnitError

    from sbmlsim import Q

    with pytest.raises(UndefinedUnitError) as info:
        Q(1, "cpm")
    assert "international unit" not in "\n".join(info.value.__notes__)
    # a quantity of a model without a unit definition `IU` has it
    with pytest.raises(UndefinedUnitError) as info:
        UnitsInformation.from_sbml(LOTKA_VOLTERRA_SBML).quantity(5.0, "mIU/ml")
    assert "no international unit" in "\n".join(info.value.__notes__)


def check_uinfo(uinfo: UnitsInformation) -> None:
    """Check UnitsInformation."""
    assert uinfo
    assert isinstance(uinfo, UnitsInformation)
    assert uinfo.udict
    assert isinstance(uinfo.udict, dict)
    assert uinfo.ureg
    assert isinstance(uinfo.ureg, UnitRegistry)


def create_udef_examples() -> list[tuple[libsbml.UnitDefinition | None, str]]:
    """Create example UnitDefinitions for testing."""
    udef0 = libsbml.UnitDefinition(3, 1)

    # s
    udef1 = libsbml.UnitDefinition(3, 1)
    u1: libsbml.Unit = udef1.createUnit()
    u1.setId("u1")
    u1.setKind(libsbml.UNIT_KIND_SECOND)
    u1.setMultiplier(1.0)
    u1.setExponent(1)
    u1.setScale(0)

    # 1/mmole
    udef2 = libsbml.UnitDefinition(3, 1)
    u2: libsbml.Unit = udef2.createUnit()
    u2.setId("u2")
    u2.setKind(libsbml.UNIT_KIND_MOLE)
    u2.setMultiplier(1.0)
    u2.setExponent(-1)
    u2.setScale(-3)

    return [
        (None, "None"),
        (udef0, ""),
        (udef1, "s"),
        (udef2, "1/mmol"),
    ]


udef_examples = create_udef_examples()


@pytest.mark.parametrize("udef, s", udef_examples)
def test_udef_to_str(udef: libsbml.UnitDefinition, s: str) -> None:
    """Test UnitDefinition to string."""
    _ = libsbml.UnitDefinition.printUnits(udef)
    s2 = Units.udef_to_str(udef)
    assert s2 == s


def test_the_missing_units_of_a_model_are_one_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A model without units is one line at INFO and one per entity at DEBUG."""
    with caplog.at_level(logging.DEBUG, logger="sbmlsim.units"):
        uinfo = UnitsInformation.from_sbml(LOTKA_VOLTERRA_SBML)
    records = [r for r in caplog.records if r.name == "sbmlsim.units"]

    assert [r.levelno for r in records if r.levelno > logging.DEBUG] == [logging.INFO]
    info = next(r.getMessage() for r in records if r.levelno == logging.INFO)
    assert "'lv'" in info
    assert "7 entities" in info
    debug = "\n".join(r.getMessage() for r in records if r.levelno == logging.DEBUG)
    for entity in ["time", "[prey]", "[predator]", "v1", "v2", "v3", "v4"]:
        assert f"'{entity}'" in debug
    # the units are the ones read before
    assert uinfo["time"] == "second"
    assert uinfo["[prey]"] == ""


def _model_with_unit(
    uid: str, kind: int, scale: int = 0, multiplier: float = 1.0
) -> str:
    """Get the SBML of a model with one parameter in the unit `uid`."""
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId(f"m_{uid}_{kind}")
    udef = model.createUnitDefinition()
    udef.setId(uid)
    unit = udef.createUnit()
    unit.setKind(kind)
    unit.setExponent(1)
    unit.setScale(scale)
    unit.setMultiplier(multiplier)
    p = model.createParameter()
    p.setId("p")
    p.setValue(1.0)
    p.setConstant(True)
    p.setUnits(uid)
    return libsbml.writeSBMLToString(doc)


def test_q_is_the_quantity_of_the_package_registry() -> None:
    """`sbmlsim.Q` creates quantities of `sbmlsim.units.ureg`."""
    from sbmlsim import Q
    from sbmlsim.units import ureg

    assert Q(1, "mg")._REGISTRY is ureg


def test_one_unit_id_in_two_models_converts_per_model() -> None:
    """Two models which define one unit id differently keep their own units."""
    from sbmlsim import Q

    u_gram = UnitsInformation.from_sbml(
        _model_with_unit("u1", libsbml.UNIT_KIND_GRAM, scale=-3)
    )
    u_mole = UnitsInformation.from_sbml(
        _model_with_unit("u1", libsbml.UNIT_KIND_MOLE, scale=-3)
    )
    assert Q(1, "g").to(u_gram["p"]).magnitude == pytest.approx(1000.0)
    assert Q(1, "mol").to(u_mole["p"]).magnitude == pytest.approx(1000.0)


def test_the_unit_ids_of_a_model_are_not_defined_in_the_registry() -> None:
    """The units of a model are expressions, the registry knows no model ids."""
    from pint.errors import UndefinedUnitError

    from sbmlsim.units import ureg

    UnitsInformation.from_sbml(
        _model_with_unit("u_not_in_registry", libsbml.UNIT_KIND_GRAM)
    )
    with pytest.raises(UndefinedUnitError):
        ureg("u_not_in_registry")


def _udef(*units: tuple[int, float, int, int]) -> libsbml.UnitDefinition:
    """Create a unit definition of `(kind, multiplier, scale, exponent)` units."""
    udef = libsbml.UnitDefinition(3, 1)
    for kind, multiplier, scale, exponent in units:
        u: libsbml.Unit = udef.createUnit()
        u.setKind(kind)
        u.setMultiplier(multiplier)
        u.setScale(scale)
        u.setExponent(exponent)
    return udef


@pytest.mark.parametrize(
    "udef, s",
    [
        (
            _udef(
                (libsbml.UNIT_KIND_MOLE, 1.0, -3, 1),
                (libsbml.UNIT_KIND_SECOND, 60.0, 0, -1),
            ),
            "mmol/min",
        ),
        (
            _udef(
                (libsbml.UNIT_KIND_MOLE, 1.0, -3, 1),
                (libsbml.UNIT_KIND_LITRE, 1.0, 0, -1),
                (libsbml.UNIT_KIND_SECOND, 3600.0, 0, -1),
            ),
            "mmol/(l * hr)",
        ),
        (_udef((libsbml.UNIT_KIND_METRE, 1.0, -3, 2)), "mm^2"),
        (_udef((libsbml.UNIT_KIND_GRAM, 1.0, 3, 1)), "kg"),
        (_udef((libsbml.UNIT_KIND_LITRE, 1.0, -6, 1)), "ul"),
        (_udef((libsbml.UNIT_KIND_MOLE, 2.0, -3, 2)), "(2.0*mmol)^2"),
    ],
)
def test_udef_to_str_is_readable(udef: libsbml.UnitDefinition, s: str) -> None:
    """A unit definition is written with the prefixes and names of pint."""
    assert Units.udef_to_str(udef) == s


@pytest.mark.parametrize(
    "units",
    [
        ((libsbml.UNIT_KIND_MOLE, 1.0, -3, 2),),
        ((libsbml.UNIT_KIND_METRE, 1.0, -2, -3),),
        ((libsbml.UNIT_KIND_GRAM, 1.0, -5, 2), (libsbml.UNIT_KIND_SECOND, 7.0, 1, -2)),
        ((libsbml.UNIT_KIND_ITEM, 1.0, 0, 1),),
    ],
)
def test_udef_to_str_parses(units: tuple[tuple[int, float, int, int], ...]) -> None:
    """Every unit definition is a unit pint parses, also with a scale and an exponent."""
    from sbmlsim.units import ureg

    ureg(Units.udef_to_str(_udef(*units)))


def test_udef_to_str_folds_a_decimal_multiplier_into_the_prefix() -> None:
    """A multiplier of 0.001 with the scale 0 is the prefix milli."""
    assert Units.udef_to_str(_udef((libsbml.UNIT_KIND_MOLE, 0.001, 0, 1))) == "mmol"
    assert Units.udef_to_str(_udef((libsbml.UNIT_KIND_GRAM, 1000.0, 0, 1))) == "kg"


def test_every_unit_of_a_model_is_a_unit_without_a_factor() -> None:
    """Every unit of a model parses as a unit, which a quantity needs."""
    from sbmlsim.units import ureg

    uinfo = UnitsInformation.from_sbml(HCTZ_SBML)
    for unit in set(uinfo.udict.values()):
        ureg.parse_units(unit)


def test_a_unit_with_a_factor_of_two_models_is_defined_per_model() -> None:
    """A unit pint cannot write without a factor is defined once per definition."""
    from sbmlsim import Q

    u_a = UnitsInformation.from_sbml(
        _model_with_unit("u_factor", libsbml.UNIT_KIND_GRAM, scale=0, multiplier=7.0)
    )
    u_b = UnitsInformation.from_sbml(
        _model_with_unit("u_factor", libsbml.UNIT_KIND_GRAM, scale=0, multiplier=3.0)
    )
    assert Q(21, "g").to(u_a["p"]).magnitude == pytest.approx(3.0)
    assert Q(21, "g").to(u_b["p"]).magnitude == pytest.approx(7.0)


#: the units of the unit definitions of the tests, `(kind, multiplier, scale,
#: exponent)`
MILLIGRAM = (libsbml.UNIT_KIND_GRAM, 1.0, -3, 1)
GRAM = (libsbml.UNIT_KIND_GRAM, 1.0, 0, 1)
KILOGRAM = (libsbml.UNIT_KIND_GRAM, 1.0, 3, 1)
MINUTE = (libsbml.UNIT_KIND_SECOND, 60.0, 0, 1)
PER_MINUTE = (libsbml.UNIT_KIND_SECOND, 60.0, 0, -1)
SECOND = (libsbml.UNIT_KIND_SECOND, 1.0, 0, 1)
COUNT = (libsbml.UNIT_KIND_ITEM, 1.0, 0, 1)


def _sbml_with_units(**definitions: tuple[tuple[int, float, int, int], ...]) -> str:
    """Get the SBML of a model with the unit definitions, a parameter in each."""
    # the level and version of the unit definitions of `_udef`
    doc = libsbml.SBMLDocument(3, 1)
    model = doc.createModel()
    model.setId(f"m_{'_'.join(definitions)}")
    for uid, units in definitions.items():
        udef = _udef(*units)
        udef.setId(uid)
        assert model.addUnitDefinition(udef) == libsbml.LIBSBML_OPERATION_SUCCESS
        p = model.createParameter()
        p.setId(f"p_{uid}")
        p.setValue(1.0)
        p.setConstant(True)
        p.setUnits(uid)
    return libsbml.writeSBMLToString(doc)


def _uinfo(**definitions: tuple[tuple[int, float, int, int], ...]) -> UnitsInformation:
    """Get the units of a model with the unit definitions."""
    return UnitsInformation.from_sbml(_sbml_with_units(**definitions))


def test_q_takes_pint_units_and_names_the_quantities_of_a_model() -> None:
    """`Q` does not know the unit ids of a model, its error names the ones which do (#268)."""
    from pint.errors import UndefinedUnitError

    import sbmlsim
    from sbmlsim import Q, units

    assert sbmlsim.Q is units.Q
    # the class methods of the quantities and the check of an instance
    doses = Q.from_list([Q(1.0, "mg"), Q(2.0, "mg")])
    assert list(doses.to("g").magnitude) == pytest.approx([1e-3, 2e-3])
    assert isinstance(doses, Q)  # ty: ignore[invalid-argument-type]
    assert not isinstance(1.0, Q)  # ty: ignore[invalid-argument-type]
    _uinfo(mg_per_min=(MILLIGRAM, PER_MINUTE))
    with pytest.raises(UndefinedUnitError) as info:
        Q(0, "mg_per_min")
    notes = "\n".join(info.value.__notes__)
    assert "model.Q" in notes
    assert "experiment.Q" in notes


def test_the_unit_ids_of_a_model_are_kept() -> None:
    """The units information of a model has the expression of every unit id."""
    uinfo = _uinfo(mg_per_min=(MILLIGRAM, PER_MINUTE))
    assert uinfo.unit_ids["mg_per_min"] == "mg/min"
    assert uinfo["p_mg_per_min"] == "mg/min"


@pytest.mark.parametrize(
    "unit, pint_unit",
    [
        ("mg_per_min", "mg/min"),
        # a unit id with units of pint
        ("mg_per_min/kg", "mg/min/kg"),
        ("kg*mg_per_min", "kg*mg/min"),
        ("1/min_unit", "1/min"),
        # the expression is one factor, the power applies to all of it
        ("mg_per_min^2", "mg^2/min^2"),
        ("mg_per_min**-1", "min/mg"),
        # units of pint only
        ("mg/min", "mg/min"),
        ("µg/min", "µg/min"),
    ],
)
def test_a_quantity_of_a_model_resolves_its_unit_ids(unit: str, pint_unit: str) -> None:
    """Every identifier of a unit string which is a unit id is its expression."""
    from sbmlsim import Q

    uinfo = _uinfo(mg_per_min=(MILLIGRAM, PER_MINUTE), min_unit=(MINUTE,))
    quantity = uinfo.quantity(2.0, unit)
    assert quantity._REGISTRY is uinfo.ureg
    assert quantity.to(pint_unit).magnitude == pytest.approx(2.0)
    assert quantity.dimensionality == Q(1.0, pint_unit).dimensionality


def test_a_unit_id_is_replaced_as_a_whole_identifier() -> None:
    """An id inside a longer identifier or in an expression is not replaced."""
    # the model means a gram by `mg`, its unit id wins over the unit of pint
    uinfo = _uinfo(mg=(GRAM,), mg_per_min=(MILLIGRAM, PER_MINUTE))
    assert uinfo.unit_ids["mg"] == "g"
    assert uinfo.quantity(1.0, "mg").to("g").magnitude == pytest.approx(1.0)
    assert uinfo.quantity(1.0, "mg/min").to("g/min").magnitude == pytest.approx(1.0)
    # neither inside `mg_per_min` nor inside its expression `mg/min`
    assert uinfo.resolve_unit("mg_per_min") == "mg/min"
    assert uinfo.resolve_unit("mg_per_min/kg") == "(mg/min)/kg"
    assert uinfo.quantity(1.0, "mg_per_min").to("mg/min").magnitude == pytest.approx(
        1.0
    )


def test_the_exponent_of_a_number_is_no_unit_id() -> None:
    """The `e` of `1e-3` is part of the number, a unit id `e` is not replaced in it."""
    from sbmlsim.units import replace_unit_ids, unit_identifiers

    assert unit_identifiers("1e-3*mg_per_min/kg^2.5E+1") == ["mg_per_min", "kg"]
    assert replace_unit_ids("1e-3*e/e2^1e1", {"e": "s", "e2": "min"}) == (
        "1e-3*s/min^1e1"
    )
    uinfo = _uinfo(e=(SECOND,))
    assert uinfo.resolve_unit("1e-3*e^2") == "1e-3*s^2"


def test_a_unit_id_of_one_name_is_replaced_without_brackets() -> None:
    """`1/hr` of a model with the unit id `hr` stays `1/hr`, an expression gets brackets."""
    from sbmlsim.units import replace_unit_ids

    assert replace_unit_ids("1/hr", {"hr": "hr"}) == "1/hr"
    assert replace_unit_ids("mpm^2/kg", {"mpm": "mg/min"}) == "(mg/min)^2/kg"
    assert replace_unit_ids("1/x", {"x": ""}) == "1/dimensionless"


def test_a_dimensionless_unit_id_is_a_quantity() -> None:
    """The expression of a dimensionless unit definition is empty, its id resolves."""
    uinfo = _uinfo(ratio=((libsbml.UNIT_KIND_DIMENSIONLESS, 1.0, 0, 1),))
    assert uinfo.unit_ids["ratio"] == ""
    assert uinfo.quantity(2.0, "ratio/min").to("1/min").magnitude == pytest.approx(2.0)


def test_a_unit_id_with_a_factor_is_a_quantity() -> None:
    """A unit pint writes only with a factor is defined in the registry and resolves."""
    uinfo = _uinfo(u_factor_q=((libsbml.UNIT_KIND_GRAM, 7.0, 0, 1),))
    assert uinfo.quantity(1.0, "u_factor_q").to("g").magnitude == pytest.approx(7.0)
    assert uinfo.quantity(1.0, "u_factor_q/ml").to("g/ml").magnitude == pytest.approx(
        7.0
    )


def test_a_unit_id_with_a_factor_of_two_models_is_a_quantity_of_each() -> None:
    """The factor units of one id in two models, `<id>_<hash>` each, resolve."""
    from sbmlsim.model import SBMLModel

    a = SBMLModel(
        source=_sbml_with_units(u_collision=((libsbml.UNIT_KIND_GRAM, 5.0, 0, 1),))
    )
    b = SBMLModel(
        source=_sbml_with_units(u_collision=((libsbml.UNIT_KIND_GRAM, 11.0, 0, 1),))
    )
    names = {a.uinfo.unit_ids["u_collision"], b.uinfo.unit_ids["u_collision"]}
    assert len(names) == 2
    assert all(re.fullmatch(r"u_collision_[0-9a-f]{8}", name) for name in names)
    assert a.Q(1.0, "u_collision").to("g").magnitude == pytest.approx(5.0)
    assert b.Q(1.0, "u_collision").to("g").magnitude == pytest.approx(11.0)
    assert b.Q(2.0, "u_collision/ml").to("g/ml").magnitude == pytest.approx(22.0)


def test_a_model_defines_its_own_international_unit() -> None:
    """A model with a unit definition `IU` resolves it, the package registry has none."""
    from pint.errors import UndefinedUnitError

    uinfo = _uinfo(IU=(COUNT,))
    assert uinfo.quantity(5.0, "IU/ml").to("1/ml").magnitude == pytest.approx(5.0)
    with pytest.raises(UndefinedUnitError):
        UnitsInformation.from_sbml(LOTKA_VOLTERRA_SBML).quantity(5.0, "IU/ml")


def test_a_unit_which_is_no_unit_id_raises_the_error_of_pint() -> None:
    """A unit of neither pint nor the model raises `UndefinedUnitError`."""
    from pint.errors import UndefinedUnitError

    uinfo = _uinfo(mg_per_min=(MILLIGRAM, PER_MINUTE))
    with pytest.raises(UndefinedUnitError):
        uinfo.quantity(1.0, "mg_per_hr")


def test_a_copy_of_the_units_information_owns_its_dicts() -> None:
    """A copy has the unit ids, its own dicts and the registry of the original."""
    import copy

    uinfo = _uinfo(mg_per_min=(MILLIGRAM, PER_MINUTE))
    for clone in [uinfo.copy(), copy.copy(uinfo), copy.deepcopy(uinfo)]:
        assert clone.unit_ids == uinfo.unit_ids
        assert clone.unit_ids is not uinfo.unit_ids
        assert dict(clone) == dict(uinfo)
        assert clone.udict is not uinfo.udict
        assert clone.ureg is uinfo.ureg
        clone.unit_ids["mg_per_min"] = "g/min"
        clone["p_mg_per_min"] = "g/min"
        assert uinfo.unit_ids["mg_per_min"] == "mg/min"
        assert uinfo["p_mg_per_min"] == "mg/min"


def test_a_model_creates_quantities_of_its_unit_ids() -> None:
    """`SBMLModel.Q` is the quantity of the units of its model."""
    from sbmlsim.model import SBMLModel

    model = SBMLModel(
        source=_sbml_with_units(mg_per_min=(MILLIGRAM, PER_MINUTE), kg=(KILOGRAM,))
    )
    dose = model.Q(2.0, "mg_per_min/kg")
    assert dose.to("mg/min/kg").magnitude == pytest.approx(2.0)
    assert model.Q(3.0, "mg").to("g").magnitude == pytest.approx(0.003)


def test_a_quantity_of_a_model_takes_a_unit_of_pint() -> None:
    """A unit of pint, e.g. the units of a quantity, is taken as it is, as by `Q`."""
    from sbmlsim import Q
    from sbmlsim.model import SBMLModel
    from sbmlsim.units import ureg

    source = _sbml_with_units(mg_per_min=(MILLIGRAM, PER_MINUTE))
    uinfo = UnitsInformation.from_sbml(source)
    model = SBMLModel(source=source)
    rate = model.Q(2.0, "mg_per_min")
    for unit in [ureg.mg, Q(1.0, "mg/min").units, rate.units]:
        for quantity in [uinfo.quantity(3.0, unit), model.Q(3.0, unit)]:
            assert quantity.units == unit
            assert quantity.magnitude == 3.0


def _unit_definition(
    units: list[tuple[int, float, int, float]],
) -> libsbml.UnitDefinition:
    """A unit definition of (kind, exponent, scale, multiplier)."""
    udef = libsbml.UnitDefinition(3, 2)
    for kind, exponent, scale, multiplier in units:
        unit = udef.createUnit()
        unit.setKind(kind)
        unit.setExponent(exponent)
        unit.setScale(scale)
        unit.setMultiplier(multiplier)
    return udef


KIND_MOLE, KIND_SECOND, KIND_GRAM, KIND_DIMENSIONLESS = (
    libsbml.UNIT_KIND_MOLE,
    libsbml.UNIT_KIND_SECOND,
    libsbml.UNIT_KIND_GRAM,
    libsbml.UNIT_KIND_DIMENSIONLESS,
)


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        # mmol/min written with a multiplier and with a scale and a multiplier
        (
            [(KIND_MOLE, 1, -3, 1.0), (KIND_SECOND, -1, 0, 60.0)],
            [(KIND_SECOND, -1, 0, 60000.0), (KIND_MOLE, 1, 0, 1.0)],
            True,
        ),
        # the units of one kind are merged, a dimensionless unit is a factor
        (
            [
                (KIND_MOLE, 1, 0, 1.0),
                (KIND_MOLE, 1, 0, 1.0),
                (KIND_DIMENSIONLESS, 1, 0, 2.0),
            ],
            [(KIND_MOLE, 2, 0, 1.0), (KIND_DIMENSIONLESS, 1, 0, 2.0)],
            True,
        ),
        # cancelled kinds are left out
        (
            [(KIND_GRAM, 1, 0, 1.0), (KIND_GRAM, -1, 0, 1.0)],
            [(KIND_DIMENSIONLESS, 1, 0, 1.0)],
            True,
        ),
        ([(KIND_MOLE, 1, 0, 1.0)], [(KIND_MOLE, 1, -3, 1.0)], False),
        ([(KIND_MOLE, 1, 0, 1.0)], [(KIND_GRAM, 1, 0, 1.0)], False),
        ([(KIND_MOLE, 1, 0, 1.0)], [(KIND_MOLE, 2, 0, 1.0)], False),
    ],
)
def test_the_signature_of_a_unit(
    a: list[tuple[int, float, int, float]],
    b: list[tuple[int, float, int, float]],
    same: bool,
) -> None:
    """Two unit definitions of the same unit have the same signature."""
    (kinds_a, factor_a), (kinds_b, factor_b) = (
        unit_signature(_unit_definition(a)),
        unit_signature(_unit_definition(b)),
    )
    assert bool(kinds_a == kinds_b and np.isclose(factor_a, factor_b)) == same


def test_a_derived_unit_is_matched_with_its_unit_definition() -> None:
    """The derived unit of a kinetic law is the unit definition of its unit.

    Without `libsbml.UnitDefinition.areIdentical`, which keeps memory on every
    call for a unit with a multiplier (sbmlteam/libsbml#503).
    """
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setTimeUnits("min")
    model.setSubstanceUnits("mmole")
    model.setExtentUnits("mmole")
    for sid, units in [
        ("min", [(KIND_SECOND, 1, 0, 60.0)]),
        ("mmole", [(KIND_MOLE, 1, -3, 1.0)]),
        ("mmole_per_min", [(KIND_MOLE, 1, -3, 1.0), (KIND_SECOND, -1, 0, 60.0)]),
        ("per_min", [(KIND_SECOND, -1, 0, 60.0)]),
    ]:
        udef = model.createUnitDefinition()
        udef.setId(sid)
        for kind, exponent, scale, multiplier in units:
            unit = udef.createUnit()
            unit.setKind(kind)
            unit.setExponent(exponent)
            unit.setScale(scale)
            unit.setMultiplier(multiplier)
    compartment = model.createCompartment()
    compartment.setId("c")
    compartment.setSize(1.0)
    compartment.setConstant(True)
    compartment.setUnits("litre")
    species = model.createSpecies()
    species.setId("S")
    species.setCompartment("c")
    species.setInitialAmount(1.0)
    species.setSubstanceUnits("mmole")
    species.setHasOnlySubstanceUnits(True)
    species.setBoundaryCondition(False)
    species.setConstant(False)
    k = model.createParameter()
    k.setId("k")
    k.setValue(0.1)
    k.setUnits("per_min")
    k.setConstant(True)
    reaction = model.createReaction()
    reaction.setId("R")
    reaction.setReversible(False)
    reactant = reaction.createReactant()
    reactant.setSpecies("S")
    reactant.setStoichiometry(1.0)
    reactant.setConstant(True)
    reaction.createKineticLaw().setMath(libsbml.parseL3Formula("k * S"))
    uinfo = UnitsInformation.from_sbml_doc(doc)
    assert uinfo.udict["R"] == uinfo.unit_ids["mmole_per_min"]


def test_the_default_units_of_level_2_are_redefined_by_the_repressilator() -> None:
    """The repressilator (Level 2) redefines `time`, `substance` and `volume`."""
    uinfo = UnitsInformation.from_sbml(REPRESSILATOR_SBML)

    assert uinfo["time"] == "min"
    assert uinfo["PX"] == "item"
    assert uinfo["[PX]"] == "item/fl"
    assert uinfo["cell"] == "fl"


def _sbml_level_2(
    version: int, redefine_time: bool = False, spatial_size_units: bool = False
) -> str:
    """Get the SBML of a Level 2 model without units on its entities.

    The compartments have three, two, one and zero spatial dimensions, each with
    a species; with `spatial_size_units` the species of three dimensions has the
    spatial size units `fl`.
    """
    doc = libsbml.SBMLDocument(2, version)
    model = doc.createModel()
    model.setId(f"l2v{version}")
    if redefine_time:
        udef = model.createUnitDefinition()
        udef.setId("time")
        unit = udef.createUnit()
        unit.setKind(libsbml.UNIT_KIND_SECOND)
        unit.setExponent(1)
        unit.setScale(0)
        unit.setMultiplier(3600.0)
    if spatial_size_units:
        udef = model.createUnitDefinition()
        udef.setId("fl")
        unit = udef.createUnit()
        unit.setKind(libsbml.UNIT_KIND_LITRE)
        unit.setExponent(1)
        unit.setScale(-15)
        unit.setMultiplier(1.0)
    for cid, dimensions in [("c3", 3), ("c2", 2), ("c1", 1), ("c0", 0)]:
        compartment = model.createCompartment()
        compartment.setId(cid)
        compartment.setSpatialDimensions(dimensions)
        if dimensions:
            compartment.setSize(1.0)
        species = model.createSpecies()
        species.setId(f"S_{cid}")
        species.setCompartment(cid)
        species.setInitialAmount(1.0)
        if spatial_size_units and dimensions == 3:
            assert (
                species.setSpatialSizeUnits("fl") == libsbml.LIBSBML_OPERATION_SUCCESS
            )
    p = model.createParameter()
    p.setId("p")
    p.setValue(1.0)
    return libsbml.writeSBMLToString(doc)


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_the_default_units_of_level_2(version: int) -> None:
    """An entity of Level 2 without units has the predefined unit of its kind."""
    uinfo = UnitsInformation.from_sbml(_sbml_level_2(version))

    assert uinfo["time"] == "second"
    assert uinfo["c3"] == "litre"
    assert uinfo["c2"] == "meter^2"
    assert uinfo["c1"] == "meter"
    assert uinfo["c0"] == ""
    for cid in ["c3", "c2", "c1", "c0"]:
        assert uinfo[f"S_{cid}"] == "mole"
    assert uinfo["[S_c3]"] == "mole/litre"
    assert uinfo["[S_c2]"] == "mole/meter^2"
    assert uinfo["[S_c1]"] == "mole/meter"
    # a compartment of zero dimensions has no size
    assert uinfo["[S_c0]"] == ""
    # a parameter has no default unit
    assert uinfo["p"] == ""


def test_a_level_2_model_redefines_its_time() -> None:
    """A unit definition `time` is the time of a Level 2 model."""
    uinfo = UnitsInformation.from_sbml(_sbml_level_2(4, redefine_time=True))

    assert uinfo["time"] == "hr"


@pytest.mark.parametrize("version", [1, 2])
def test_the_spatial_size_units_of_a_species(version: int) -> None:
    """The concentration of a species of Level 2 Version 1 and 2 is per its spatial size."""
    uinfo = UnitsInformation.from_sbml(_sbml_level_2(version, spatial_size_units=True))

    assert uinfo["c3"] == "litre"
    assert uinfo["[S_c3]"] == "mole/fl"


def test_the_default_units_of_level_1() -> None:
    """A compartment of Level 1 without units is a volume, a species a substance."""
    doc = libsbml.SBMLDocument(1, 2)
    model = doc.createModel()
    model.setId("l1")
    compartment = model.createCompartment()
    compartment.setId("c")
    compartment.setVolume(1.0)
    species = model.createSpecies()
    species.setId("S")
    species.setCompartment("c")
    species.setInitialAmount(1.0)

    uinfo = UnitsInformation.from_sbml(libsbml.writeSBMLToString(doc))

    assert uinfo["time"] == "second"
    assert uinfo["c"] == "litre"
    assert uinfo["S"] == "mole"
    assert uinfo["[S]"] == "mole/litre"


def test_an_entity_of_level_3_has_no_default_unit() -> None:
    """Level 3 has no predefined units, an entity without units has none."""
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId("l3")
    compartment = model.createCompartment()
    compartment.setId("c")
    compartment.setSize(1.0)
    compartment.setSpatialDimensions(3.0)
    compartment.setConstant(True)
    species = model.createSpecies()
    species.setId("S")
    species.setCompartment("c")
    species.setInitialAmount(1.0)
    species.setHasOnlySubstanceUnits(False)
    species.setBoundaryCondition(False)
    species.setConstant(False)

    uinfo = UnitsInformation.from_sbml(libsbml.writeSBMLToString(doc))

    assert uinfo["time"] == "second"
    assert uinfo["c"] == ""
    assert uinfo["S"] == ""
    assert uinfo["[S]"] == ""


def test_a_number_of_a_change_is_in_the_unit_of_the_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A number of the changes of a model is documented to be in its unit, no warning."""
    uinfo = UnitsInformation.from_sbml(REPRESSILATOR_SBML)
    with caplog.at_level(logging.DEBUG, logger="sbmlsim.units"):
        changes = UnitsInformation.normalize_changes({"X": 5.0}, uinfo=uinfo)

    x = changes["X"]
    assert isinstance(x, Quantity)
    assert x.magnitude == 5.0
    assert str(x.units) == "item"
    assert [r for r in caplog.records if r.levelno > logging.DEBUG] == []


def test_a_change_in_a_wrong_unit_raises() -> None:
    """A quantity which is not in a unit of its target names both units."""
    from sbmlsim import Q

    uinfo = UnitsInformation.from_sbml(REPRESSILATOR_SBML)
    with pytest.raises(ValueError, match=r"'5\.0 second' of 'X'.*'item'"):
        UnitsInformation.normalize_changes({"X": Q(5.0, "s")}, uinfo=uinfo)


@pytest.mark.parametrize("quantity", [False, True])
def test_a_change_of_no_entity_of_the_model_raises(quantity: bool) -> None:
    """A change of a target the model has not names the target."""
    from sbmlsim import Q

    uinfo = UnitsInformation.from_sbml(REPRESSILATOR_SBML)
    change: Quantity | float = Q(5.0, "item") if quantity else 5.0
    with pytest.raises(ValueError, match="'nope'"):
        UnitsInformation.normalize_changes({"nope": change}, uinfo=uinfo)


def test_a_model_with_a_change_in_a_wrong_unit_raises() -> None:
    """The changes of a model are converted when it is loaded."""
    from sbmlsim import Q
    from sbmlsim.model import SBMLModel

    with pytest.raises(ValueError, match="'X'"):
        SBMLModel(REPRESSILATOR_SBML, changes={"X": Q(5.0, "s")})


@pytest.mark.parametrize(
    ("numerator", "denominator", "expected"),
    [
        ("mmol", "l", "mmol/l"),
        ("mmol", "m^3", "mmol/m^3"),
        ("item", "", "item"),
        ("", "l", "1/l"),
        ("mg/kg", "l", "(mg/kg)/l"),
    ],
)
def test_the_quotient_of_units_is_read_by_pint(
    numerator: str, denominator: str, expected: str
) -> None:
    """A dimensionless volume gives a concentration of the substance unit."""
    from sbmlsim.units import ureg

    quotient = Units.quotient(numerator, denominator)
    assert quotient == expected
    ureg.parse_expression(quotient)


def test_a_unit_is_defined_once() -> None:
    name = "IU_sbmlsim_test_once"
    assert define_unit(f"{name} = 0.5 * mg") == name
    assert define_unit(f"{name} = 0.5*mg") == name
    assert ureg.Quantity(2, f"µ{name}").to("ng").magnitude == pytest.approx(1.0)


def test_a_unit_is_defined_in_a_registry_of_its_own() -> None:
    registry = UnitRegistry()
    assert define_unit("IU_sbmlsim_test_own = 0.5 * mg", registry) == (
        "IU_sbmlsim_test_own"
    )
    assert "IU_sbmlsim_test_own" in registry
    assert "IU_sbmlsim_test_own" not in ureg


def test_a_unit_with_another_value_is_an_error() -> None:
    define_unit("IU_sbmlsim_test_other = 0.5 * mg")
    with pytest.raises(ValueError, match="IU_sbmlsim_test_other"):
        define_unit("IU_sbmlsim_test_other = 0.6 * mg")


def test_a_count_is_a_unit() -> None:
    define_unit("IU_sbmlsim_test_count = count")
    assert ureg.Quantity(3, "IU_sbmlsim_test_count/ml").to(
        "1/ml"
    ).magnitude == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("expression", "error"),
    [
        ("0.6 * microgramm", "'microgramm' is not defined"),
        ("0.6 * * mg", "missing unary operator"),
        ("(0.6 * mg", "unexpected EOF"),
        ("mg ** mg", "Cannot convert"),
        ("0.6 * mg / 0", "division by zero"),
    ],
)
def test_an_expression_which_pint_refuses_is_an_error(
    expression: str, error: str
) -> None:
    with pytest.raises(ValueError, match=rf"'IU_sbmlsim_test_refused'.*{error}"):
        define_unit(f"IU_sbmlsim_test_refused = {expression}")
    assert "IU_sbmlsim_test_refused" not in ureg


@pytest.mark.parametrize("definition", ["IU_x", "IU_x =", "= 0.5 * mg", "1IU = mg"])
def test_a_definition_needs_a_name_and_an_expression(definition: str) -> None:
    with pytest.raises(ValueError, match="<name> = <expression>"):
        define_unit(definition)


def _registry_names(registry) -> tuple:
    """Get the units, prefixes and dimensions of a registry before it is used."""
    return (
        sorted(registry._units),
        sorted(registry._prefixes),
        sorted(registry._dimensions),
    )


def _registry_state(registry) -> tuple:
    """Get the root units of some units of a registry."""
    return (
        {
            name: str(registry.get_root_units(name))
            for name in ("none", "item", "percent", "mg", "min", "mol/l")
        },
    )


def test_cached_registry_equals_uncached(tmp_path, monkeypatch):
    """A registry from the cache has the definitions of one built without it."""
    from sbmlsim import units

    monkeypatch.setenv(units.CACHE_ENV, str(tmp_path / "cache"))
    cold = units._create_registry()  # fills the cache
    cold_names = _registry_names(cold)
    folder = units.cache_folder()
    assert folder is not None and any(folder.glob("*.pickle"))
    assert not [p for p in folder.parent.iterdir() if p != folder]
    warm = units._create_registry()  # reads it
    monkeypatch.setenv(units.CACHE_ENV, "")
    assert units.cache_folder() is None
    plain = units._create_registry()
    assert cold_names == _registry_names(warm)
    # pint adds the prefixed names it met while it parsed the definitions (e.g.
    # `kilometer`) to its units, which the cache does not replay: they are
    # resolved from their prefix and unit on first use, to the same unit
    assert set(cold_names[0]) <= set(_registry_names(plain)[0])
    for name in set(_registry_names(plain)[0]) - set(cold_names[0]):
        assert str(warm.get_root_units(name)) == str(plain.get_root_units(name))
    assert cold_names[1:] == _registry_names(plain)[1:]
    assert _registry_state(cold) == _registry_state(plain)
    for name in sorted(cold_names[0]):
        assert str(warm.get_root_units(name)) == str(plain.get_root_units(name)), name
    assert _registry_state(warm) == _registry_state(plain)
    assert "IU" not in warm._units


def test_unusable_cache_gives_a_registry(tmp_path, monkeypatch):
    """A cache folder which cannot be created does not fail."""
    from sbmlsim import units

    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv(units.CACHE_ENV, str(blocker / "cache"))
    assert units._create_registry().Quantity(1, "mg").to("g").magnitude == 0.001


def test_the_unit_definitions_of_the_engine_core_are_the_ones_of_sbmlsim() -> None:
    """A unit definition pint has no unit of is named and defined alike.

    sbmlsim-core names such a unit definition by its id (or `<id>_<n>`) in the
    units of its description `model/2` and carries its expression in
    `unit_definitions`, which is the expression `Units.udef_to_str` gives and
    with which sbmlsim defines the name in its registry.
    """
    pytest.importorskip("sbmlsim_core")
    from sbmlsim.engine import import_core

    path = Path(__file__).parent / "data" / "units" / "units_rules.xml"
    sbml = path.read_text(encoding="utf-8")
    description = import_core().compile_sbml(sbml, optimize=False).description
    definitions = description["unit_definitions"]
    assert {"odd", "m4", "mult_scale", "hr_2"} <= set(definitions)
    doc = libsbml.readSBMLFromFile(str(path))
    udefs = {u.getId(): u for u in doc.getModel().getListOfUnitDefinitions()}
    uinfo = UnitsInformation.from_sbml(path)
    for name, expression in definitions.items():
        uid = name if name in udefs else name.rsplit("_", 1)[0]
        assert Units.udef_to_str(udefs[uid]) == expression, name
        # the name sbmlsim gives the definition in its registry is that unit
        defined = ureg.Quantity(1.0, uinfo.unit_ids[uid]).to_base_units()
        written = ureg(expression).to_base_units()
        assert defined.units == written.units, name
        assert defined.magnitude == pytest.approx(written.magnitude, rel=1e-12), name


#: two models of the same unit id of a small factor, which is no prefix:
#: `2.5e-12 g/ml` and `7.1e-12 g/ml`, a quantity of a substance in a fluid
TINY_UNITS = [
    f"""
model tiny_{n}
  unit xu_sbmlsim_test_tiny = {factor} gram / litre
  c = 1 xu_sbmlsim_test_tiny; c has xu_sbmlsim_test_tiny
end
"""
    for n, factor in [(1, 2.5e-9), (2, 7.1e-9)]
]


def test_two_units_of_one_id_and_a_small_factor_are_two_units() -> None:
    """The second unit of an id of another small factor gets a name of its own.

    The factors of both are below 1e-8 in base units, which an absolute
    tolerance of that size counted as one unit, so the second model converted
    with the factor of the first one.
    """
    from sbmlsim.units import UnitsInformation
    from tests.simulator.models import sbml

    first, second = (UnitsInformation.from_sbml(sbml(model)) for model in TINY_UNITS)
    assert first["c"] != second["c"]
    for uinfo, factor in [(first, 2.5e-9), (second, 7.1e-9)]:
        quantity = ureg.Quantity(1.0, uinfo["c"])
        assert quantity.to_base_units().magnitude == pytest.approx(factor, rel=1e-12)


def test_a_unit_of_pint_rounded_is_the_unit_of_pint() -> None:
    from sbmlsim.units import _same_unit

    # the mmHg of pkdb_models and of `units_rules.xml`, eight and six digits
    for factor in [133.32239, 133.322]:
        assert _same_unit(ureg.Quantity(1, "mmHg"), ureg.Quantity(factor, "N/m^2"))
    assert not _same_unit(ureg.Quantity(1, "mmHg"), ureg.Quantity(133.4, "N/m^2"))
    # a factor below every absolute tolerance is compared relatively
    assert not _same_unit(
        ureg.Quantity(2.5e-12, "g/ml"), ureg.Quantity(7.1e-12, "g/ml")
    )


#: unit definitions of a scaled dimensionless unit, `(kind, multiplier, scale,
#: exponent)` per unit, and the factor of the unit to its base units
SCALED_DIMENSIONLESS = [
    ([("dimensionless", 2.0, 0, 1)], 2.0, ""),
    ([("dimensionless", math.pi / 180, 0, 1)], math.pi / 180, ""),
    ([("dimensionless", 2.0, 0, 2)], 4.0, ""),
    ([("dimensionless", 2.5, -3, 1)], 2.5e-3, ""),
    ([("dimensionless", 0.5, 0, 1), ("second", 1.0, 0, -1)], 0.5, "1 / second"),
    ([("dimensionless", 0.5, 0, -1), ("second", 1.0, 0, -1)], 2.0, "1 / second"),
]


@pytest.mark.parametrize(("units", "factor", "unit"), SCALED_DIMENSIONLESS)
def test_a_scaled_dimensionless_unit_is_a_unit_of_pint(
    units: list[tuple[str, float, int, int]], factor: float, unit: str
) -> None:
    """A dimensionless unit with a factor, alone or in a compound unit.

    Its string was `(2.0*)`, which pint does not read, so a model of such a
    unit definition did not load.
    """
    doc = libsbml.SBMLDocument(3, 2)
    udef = doc.createModel().createUnitDefinition()
    udef.setId("scaled")
    for kind, multiplier, scale, exponent in units:
        u = udef.createUnit()
        u.setKind(libsbml.UnitKind_forName(kind))
        u.setMultiplier(multiplier)
        u.setScale(scale)
        u.setExponent(exponent)
    quantity = ureg(Units.udef_to_str(udef)).to_base_units()
    assert quantity.magnitude == pytest.approx(factor, rel=1e-12)
    assert str(quantity.units) == (unit or "dimensionless")


def test_a_model_of_scaled_dimensionless_units_loads_and_simulates(
    tmp_path: Path,
) -> None:
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId("scaled_dimensionless")
    model.setTimeUnits("second")
    # the units stay defined in the registry of the package for the process and
    # a request of sbmlsim-core carries every one an identifier of it names, so
    # their ids are ones no other test names (`two` is a model key of a fit)
    for uid, units in [
        ("scaled_two", [("dimensionless", 2.0, 0, 1)]),
        ("scaled_deg", [("dimensionless", math.pi / 180, 0, 1)]),
        (
            "scaled_half_per_s",
            [("dimensionless", 0.5, 0, 1), ("second", 1.0, 0, -1)],
        ),
    ]:
        udef = model.createUnitDefinition()
        udef.setId(uid)
        for kind, multiplier, scale, exponent in units:
            u = udef.createUnit()
            u.setKind(libsbml.UnitKind_forName(kind))
            u.setMultiplier(multiplier)
            u.setScale(scale)
            u.setExponent(exponent)
    for pid, unit, value in [
        ("a", "scaled_two", 1.0),
        ("phi", "scaled_deg", 30.0),
        ("k", "scaled_half_per_s", 0.2),
        ("x", "dimensionless", 1.0),
    ]:
        p = model.createParameter()
        p.setId(pid)
        p.setValue(value)
        p.setUnits(unit)
        p.setConstant(pid != "x")
    rule = model.createRateRule()
    rule.setVariable("x")
    rule.setMath(libsbml.parseL3Formula("-k * x"))
    path = tmp_path / "scaled_dimensionless.xml"
    libsbml.writeSBMLToFile(doc, str(path))

    loaded = Simulator(n_workers=1).load(path)
    factors = {
        pid: ureg.Quantity(1.0, loaded.uinfo[pid]).to_base_units().magnitude
        for pid in ["a", "phi", "k"]
    }
    assert factors == pytest.approx({"a": 2.0, "phi": math.pi / 180, "k": 0.5})
    result = Simulator(n_workers=1).simulate(loaded, Simulation(end=1.0))
    assert result["x"][-1] == pytest.approx(math.exp(-0.2), rel=1e-5)


def _avogadro_model(version: int) -> str:
    """A model of level 3 whose unit definition `per_n` uses the kind avogadro."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version{version}/core" level="3" version="{version}">
  <model id="m" substanceUnits="item" timeUnits="second" extentUnits="item">
    <listOfUnitDefinitions>
      <unitDefinition id="mole_n">
        <listOfUnits>
          <unit kind="avogadro" exponent="1" scale="0" multiplier="1"/>
        </listOfUnits>
      </unitDefinition>
      <unitDefinition id="per_n">
        <listOfUnits>
          <unit kind="avogadro" exponent="-1" scale="0" multiplier="1"/>
        </listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>
    <listOfParameters>
      <parameter id="k" value="1" units="per_n" constant="true"/>
    </listOfParameters>
  </model>
</sbml>"""


@pytest.mark.parametrize(("version", "value"), [(1, 6.02214179e23), (2, 6.02214076e23)])
def test_the_unit_kind_avogadro_is_the_count_of_its_version(
    version: int, value: float
) -> None:
    """The kind avogadro loads as the dimensionless constant of the version."""
    from sbmlsim.model.model_sbml import load_model

    uinfo = UnitsInformation.from_sbml(_avogadro_model(version))
    assert ureg.Quantity(1.0, uinfo["k"]).to(
        "dimensionless"
    ).magnitude == pytest.approx(1.0 / value, rel=1e-12)
    # loads on the engine core
    model = load_model(_avogadro_model(version))
    assert model.uinfo["k"] == uinfo["k"]


def celsius_model(units: str = "temperature") -> str:
    """A model of level 2 version 1 whose temperature `T` is in degrees Celsius.

    The unit definition `temperature` is the unit kind celsius alone, the
    temperature on the Celsius scale; `per_degC_min` uses the kind in a product,
    a step of the scale per minute. `T` declares `units` (the definition or
    the kind itself) and `x` grows with it.
    """
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2" level="2" version="1">
  <model id="celsius_l2v1">
    <listOfUnitDefinitions>
      <unitDefinition id="temperature">
        <listOfUnits>
          <unit kind="celsius"/>
        </listOfUnits>
      </unitDefinition>
      <unitDefinition id="per_degC_min">
        <listOfUnits>
          <unit kind="celsius" exponent="-1"/>
          <unit kind="second" exponent="-1" multiplier="60"/>
        </listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments>
      <compartment id="c" size="1"/>
    </listOfCompartments>
    <listOfParameters>
      <parameter id="T" value="37" units="{units}"/>
      <parameter id="k" value="0.01" units="per_degC_min"/>
      <parameter id="x" value="1" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k</ci><ci>T</ci></apply>
        </math>
      </rateRule>
    </listOfRules>
  </model>
</sbml>"""


@pytest.mark.parametrize("units", ["temperature", "celsius"])
def test_the_unit_kind_celsius_is_the_temperature_in_degrees_celsius(
    units: str,
) -> None:
    """The kind celsius of level 2 version 1 is pint's `degC`, alone; a step in a product."""
    uinfo = UnitsInformation.from_sbml(celsius_model(units))
    assert ureg.Quantity(37.0, uinfo["T"]).to("kelvin").magnitude == pytest.approx(
        310.15
    )
    assert uinfo.unit_ids["temperature"] == "degC"
    # in a product the kind is a step of the scale, the size of a kelvin
    step = ureg.Quantity(1.0, uinfo["k"]).to_base_units()
    assert step.magnitude == pytest.approx(1 / 60)
    assert step.dimensionality == {"[temperature]": -1, "[time]": -1}


@pytest.mark.parametrize("units", ["temperature", "celsius"])
def test_a_model_of_the_unit_kind_celsius_simulates_with_its_temperatures(
    tmp_path: Path, units: str
) -> None:
    """A temperature in °C or K is set as the °C of the model."""
    from sbmlsim import Q
    from sbmlsim.simulation import Dimension, Scan, Simulation
    from sbmlsim.simulator import Simulator

    path = tmp_path / "celsius.xml"
    path.write_text(celsius_model(units), encoding="utf-8")
    simulator = Simulator(n_workers=1)
    model = simulator.load(path)

    result = simulator.simulate(model, Simulation(end=1.0))
    assert result["T"][-1] == 37.0
    assert result["x"][-1] == pytest.approx(1.37)
    for value in (Q(40.0, "degC"), Q(313.15, "kelvin")):
        result = simulator.simulate(
            model, Simulation(end=1.0, preinit_changes={"T": value})
        )
        assert result["T"][-1] == pytest.approx(40.0)
    scan = Scan(
        Simulation(end=1.0), [Dimension("t", values={"T": Q([20, 30], "degC")})]
    )
    res = simulator.run(model, scan)
    np.testing.assert_allclose(res.ds["T"].values[:, -1], [20.0, 30.0])
    np.testing.assert_allclose(
        res.q["T"].to("kelvin").magnitude[:, -1], [293.15, 303.15]
    )


def test_the_unit_kind_celsius_is_spelled_as_sbml_spells_it() -> None:
    """libsbml writes the kind `Celsius`, which sbmlsim-core reads as `celsius`."""
    written = libsbml.writeSBMLToString(libsbml.readSBMLFromString(celsius_model()))
    assert 'kind="Celsius"' in written
    spelled = sbml_unit_kinds(written)
    assert 'kind="Celsius"' not in spelled
    assert spelled.count('kind="celsius"') == 2
    assert spelled.replace('kind="celsius"', 'kind="Celsius"') == written
    assert sbml_unit_kinds(DEMO_SBML.read_text(encoding="utf-8")) == (
        DEMO_SBML.read_text(encoding="utf-8")
    )


#: a model of level 2 whose ids exercise the lookup of the elements of the
#: units: a parameter of a kinetic law shares the id of a global parameter,
#: another one is its own, a reaction and a species reference have ids
SHADOWED_IDS_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="shadowed">
    <listOfCompartments>
      <compartment id="c" size="1"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="c" initialAmount="1"/>
      <species id="P" compartment="c" initialAmount="0"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="2" units="per_second"/>
    </listOfParameters>
    <listOfUnitDefinitions>
      <unitDefinition id="per_second">
        <listOfUnits><unit kind="second" exponent="-1"/></listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>
    <listOfReactions>
      <reaction id="r" reversible="false">
        <listOfReactants><speciesReference id="sr" species="S"/></listOfReactants>
        <listOfProducts><speciesReference species="P"/></listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci> k </ci><ci> own </ci><ci> S </ci></apply>
          </math>
          <listOfParameters>
            <parameter id="k" value="3"/>
            <parameter id="own" value="1"/>
          </listOfParameters>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""


def _pointer(element: libsbml.SBase) -> int:
    """Get the address of the C++ object of an element of libsbml."""
    return int(element.this)  # ty: ignore[missing-attribute]


def _lookup_documents() -> list[libsbml.SBMLDocument]:
    """Documents of every level, as read and as level 3 version 2."""
    from sbmlsim.model.model_sbml import read_sbml_file, to_level3

    texts = [
        read_sbml_file(Path(p))
        for p in (DEMO_SBML, MIDAZOLAM_SBML, REPRESSILATOR_SBML, HCTZ_SBML)
    ] + [SHADOWED_IDS_SBML]
    texts += [to_level3(text, "lookup") for text in texts]
    return [libsbml.readSBMLFromString(text) for text in texts]


@pytest.mark.parametrize("doc", _lookup_documents())
def test_the_elements_of_the_units_are_the_ones_of_get_element_by_sid(
    doc: libsbml.SBMLDocument,
) -> None:
    """`_ElementsBySId` gives the element `Model.getElementBySId` gives, for every id.

    The same element, not an equal one, also for the id of a local parameter,
    which a global parameter shares or which is its own.
    """
    from sbmlsim.units import _ElementsBySId

    model: libsbml.Model = doc.getModel()
    model.populateAllElementIdList()
    ids: libsbml.IdList = model.getAllElementIdList()
    element_of = _ElementsBySId(model)
    assert ids.size() > 0
    for k in range(ids.size()):
        sid = ids.at(k)
        expected = model.getElementBySId(sid)
        found = element_of(sid)
        assert type(found) is type(expected), sid
        if found is not None and expected is not None:
            assert _pointer(found) == _pointer(expected), sid


def test_the_units_of_shadowed_ids() -> None:
    """The global parameter keeps its unit, a reaction gets the unit of its rate."""
    from sbmlsim.model.model_sbml import to_level3

    doc = libsbml.readSBMLFromString(to_level3(SHADOWED_IDS_SBML, "shadowed"))
    uinfo = UnitsInformation.from_sbml_doc(doc)
    assert uinfo["k"] == "1/s"
    assert "r" in uinfo.udict


@pytest.mark.parametrize("rtol, atol", [(1e-05, 1e-08), (1e-05, 1e-09), (1e-12, 0.0)])
def test_isclose_of_numbers_is_the_one_of_numpy(rtol: float, atol: float) -> None:
    """`_isclose` decides as `numpy.isclose` does, also for infinities and NaN."""
    from sbmlsim.units import _isclose

    values = [
        0.0,
        -0.0,
        1.0,
        1.0 + 1e-6,
        1.0 + 1e-4,
        1.0 - 1e-13,
        1e-9,
        -1e-9,
        3.0,
        1e300,
        -1e300,
        5e-324,
        math.inf,
        -math.inf,
        math.nan,
        float(np.log10(1000.0)),
    ]
    for a in values:
        for b in values:
            expected = bool(np.isclose(a, b, rtol=rtol, atol=atol))
            assert _isclose(a, b, rtol=rtol, atol=atol) is expected, (a, b)


def test_every_element_is_taken_in_the_order_of_the_list() -> None:
    """`_all_elements` gives the elements of `getListOfAllElements` in its order."""
    from sbmlsim.resources import MIDAZOLAM_SBML
    from sbmlsim.units import _all_elements

    doc = libsbml.readSBMLFromFile(str(MIDAZOLAM_SBML))
    model = doc.getModel()
    listed = [(type(e).__name__, int(e.this)) for e in model.getListOfAllElements()]
    taken = [(type(e).__name__, int(e.this)) for e in _all_elements(model)]
    assert len(listed) > 100
    assert taken == listed


def _rate_model(order: list[tuple[int, int, int]]) -> str:
    """A model whose kinetic law calls a function of a parameter of a unit of three kinds."""
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    model.setId("m")
    model.setTimeUnits("second")
    model.setSubstanceUnits("item")
    model.setExtentUnits("item")
    ml = model.createUnitDefinition()
    ml.setId("ml")
    unit = ml.createUnit()
    unit.setKind(libsbml.UNIT_KIND_LITRE)
    unit.setExponent(1)
    unit.setScale(-3)
    unit.setMultiplier(1)
    rate = model.createUnitDefinition()
    rate.setId("rate")
    for kind, exponent, scale in order:
        unit = rate.createUnit()
        unit.setKind(kind)
        unit.setExponent(exponent)
        unit.setScale(scale)
        unit.setMultiplier(1)
    compartment = model.createCompartment()
    compartment.setId("plasma")
    compartment.setSize(1)
    compartment.setUnits("ml")
    compartment.setConstant(True)
    parameter = model.createParameter()
    parameter.setId("lam")
    parameter.setValue(1)
    parameter.setUnits("rate")
    parameter.setConstant(True)
    function = model.createFunctionDefinition()
    function.setId("f")
    function.setMath(libsbml.parseL3Formula("lambda(v, v)"))
    reaction = model.createReaction()
    reaction.setId("src")
    reaction.setReversible(False)
    reaction.createKineticLaw().setMath(libsbml.parseL3Formula("plasma * f(lam)"))
    return libsbml.writeSBMLToString(doc)


@pytest.mark.parametrize(
    "order",
    [
        [(libsbml.UNIT_KIND_SECOND, -1, 0), (libsbml.UNIT_KIND_LITRE, -1, 3)],
        [(libsbml.UNIT_KIND_LITRE, -1, 3), (libsbml.UNIT_KIND_SECOND, -1, 0)],
    ],
)
def test_a_derived_unit_does_not_depend_on_the_unit_ids_read_before(
    order: list[tuple[int, int, int]],
) -> None:
    """The derived unit is the one of the unit definitions in the order of their kinds.

    `Units.udef_to_str` orders the units of a unit definition of the model it
    reads (`model_uid_dict`), and libsbml combines the units of a formula in
    the order of the units of their definitions: the copy without function
    calls whose units are derived has them ordered, so the unit is the same
    whether the unit ids were read before (`item/Ms` and `uitem/s` of the same
    unit before).
    """
    import sbmlsim.units as units_module

    text = _rate_model([*order, (libsbml.UNIT_KIND_ITEM, 1, 0)])
    derived: list[str] = []
    for read_ids in (False, True):
        doc = libsbml.readSBMLFromString(text)
        if read_ids:
            UnitsInformation.model_uid_dict(doc.getModel(), ureg=ureg)
        units_module._EXPANDED.value = None
        derived.append(UnitsInformation.from_sbml_doc(doc)["src"])
    lazy = UnitsInformation.from_sbml_doc(libsbml.readSBMLFromString(text), sbml=text)
    assert derived == ["uitem/s", "uitem/s"]
    assert lazy["src"] == "uitem/s"


#: a model of level 3 with ids of every kind of `_ElementsBySId`: a local
#: parameter shadows a global parameter, another one and a unit definition
#: have ids no SId of the model has, a function definition and an event have
#: their own
LOCAL_IDS_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="local_ids">
    <listOfFunctionDefinitions>
      <functionDefinition id="f">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <lambda><bvar><ci> x </ci></bvar><ci> x </ci></lambda>
        </math>
      </functionDefinition>
    </listOfFunctionDefinitions>
    <listOfUnitDefinitions>
      <unitDefinition id="per_second">
        <listOfUnits>
          <unit kind="second" exponent="-1" scale="0" multiplier="1"/>
        </listOfUnits>
      </unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments>
      <compartment id="c" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true"
        boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="2" units="per_second" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r" reversible="false">
        <listOfReactants>
          <speciesReference species="S" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci> k </ci><ci> own </ci><apply><ci> f </ci><ci> S </ci></apply></apply>
          </math>
          <listOfLocalParameters>
            <localParameter id="k" value="3"/>
            <localParameter id="own" value="1"/>
          </listOfLocalParameters>
        </kineticLaw>
      </reaction>
    </listOfReactions>
    <listOfEvents>
      <event id="ev" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><lt/><ci> S </ci><cn> 0.5 </cn></apply>
          </math>
        </trigger>
        <listOfEventAssignments>
          <eventAssignment variable="S">
            <math xmlns="http://www.w3.org/1998/Math/MathML"><cn> 1 </cn></math>
          </eventAssignment>
        </listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>
"""


def test_an_id_no_sid_of_the_model_has_is_looked_up_never() -> None:
    """An id of local parameters or unit definitions only is none, without a walk.

    `Model.getElementBySId` walks the model for every id, 0.52 s of the 2028
    local parameters of BIOMD0000000497; the only element of a function
    definition or an event is read once as well, and every id is the element
    `Model.getElementBySId` gives.
    """
    from sbmlsim.units import _ElementsBySId

    doc = libsbml.readSBMLFromString(LOCAL_IDS_SBML)
    assert doc.getNumErrors() == 0
    model: libsbml.Model = doc.getModel()
    element_of = _ElementsBySId(model)
    for sid in ("own", "per_second", "f", "ev", "k", "r", "S", "c"):
        expected = model.getElementBySId(sid)
        found = element_of(sid)
        assert type(found) is type(expected), sid
        if found is not None and expected is not None:
            assert _pointer(found) == _pointer(expected), sid
    assert element_of("own") is None and element_of("per_second") is None
    # looked up are the global parameter which a local parameter shadows and
    # the species of an event assignment, whose id libsbml gives as its own
    assert set(element_of._looked_up) == {"k", "S"}


def test_a_copy_without_function_calls_is_kept_per_thread() -> None:
    """A thread never reads the copy without function calls of another thread.

    A document of libsbml is not safe to share between threads (0.67.1); the
    copy is made and kept by the thread which derives the units.
    """
    import threading

    from sbmlsim.units import _without_function_calls

    text = _rate_model([(libsbml.UNIT_KIND_SECOND, -1, 0)])
    doc = libsbml.readSBMLFromString(text)
    mine = _without_function_calls(doc)
    assert mine is not None
    assert _without_function_calls(doc) is mine
    theirs: list[object] = []
    thread = threading.Thread(
        target=lambda: theirs.append(_without_function_calls(doc))
    )
    thread.start()
    thread.join()
    assert theirs[0] is not None and theirs[0] is not mine
    assert _without_function_calls(doc) is mine


def test_the_units_of_models_read_on_threads_at_once_are_the_ones_of_one_thread() -> (
    None
):
    """Eight threads read the derived units of different models and of the same one.

    Every thread reads its own documents and copies; the units are the ones
    read on one thread.
    """
    import random
    import threading

    from sbmlsim.model import load_model

    texts = [
        _rate_model(
            [
                (libsbml.UNIT_KIND_SECOND, -1, scale),
                (libsbml.UNIT_KIND_LITRE, -1, 3),
                (libsbml.UNIT_KIND_ITEM, 1, 0),
            ]
        )
        for scale in range(4)
    ]
    expected = [
        dict(UnitsInformation.from_sbml_doc(libsbml.readSBMLFromString(t)))
        for t in texts
    ]
    shared = load_model(texts[0])
    problems: list[str] = []

    def read(seed: int) -> None:
        rng = random.Random(seed)
        try:
            for _ in range(15):
                k = rng.randrange(len(texts)) if seed % 2 else 0
                if dict(load_model(texts[k]).uinfo) != expected[k]:
                    problems.append(f"model {k}")
                eager = UnitsInformation.from_sbml_doc(
                    libsbml.readSBMLFromString(texts[k])
                )
                if dict(eager) != expected[k]:
                    problems.append(f"eager {k}")
                if dict(shared.uinfo.copy()) != expected[0]:
                    problems.append("shared")
        except Exception as err:
            problems.append(repr(err))

    threads = [threading.Thread(target=read, args=(seed,)) for seed in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert problems == []
