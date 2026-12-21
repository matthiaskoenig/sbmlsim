"""The symbols of a model which a simulation can change."""

import pytest

from sbmlsim.engine import core_module
from sbmlsim.model.symbols import EVENT_PREFIX, ModelSymbols, TargetKind, selection_math
from sbmlsim.sbml_math import compile_math, math_formula
from tests.simulator.models import sbml


@pytest.fixture(scope="module")
def symbols() -> ModelSymbols:
    """Get the symbols of the probe model."""
    return ModelSymbols.from_sbml(sbml())


def test_kinds_of_the_probe(symbols: ModelSymbols) -> None:
    """Every target is a parameter, a compartment, an amount or a concentration."""
    assert symbols.kind("k1") is TargetKind.PARAMETER
    assert symbols.kind("C") is TargetKind.COMPARTMENT
    assert symbols.kind("A") is TargetKind.SPECIES_AMOUNT
    assert symbols.kind("[A]") is TargetKind.SPECIES_CONCENTRATION
    assert "X" in symbols.only_substance
    assert "pinit" in symbols.initial_assignments
    assert symbols.species_compartment["A"] == "C"


def test_an_assignment_rule_is_no_target(symbols: ModelSymbols) -> None:
    """The target of an assignment rule cannot be changed."""
    with pytest.raises(ValueError, match=r"'kk'.*assignment rule"):
        symbols.kind("kk")


def test_an_unknown_id_is_no_target(symbols: ModelSymbols) -> None:
    """An id the model does not have is an error which names it."""
    with pytest.raises(ValueError, match="'nope'"):
        symbols.kind("nope")
    with pytest.raises(ValueError, match=r"'k1'.*species"):
        symbols.kind("[k1]")


def test_entity(symbols: ModelSymbols) -> None:
    """The entity of a concentration is its species."""
    assert symbols.entity("[A]") == "A"
    assert symbols.entity("k1") == "k1"


def test_symbols_from_a_file(tmp_path) -> None:
    """A model is read from a file as well."""
    path = tmp_path / "probe.xml"
    path.write_text(sbml(), encoding="utf-8")
    assert ModelSymbols.from_sbml(path).kind("k2") is TargetKind.PARAMETER


def test_dependencies_with_sciml_imported() -> None:
    """The dependencies are read with SciML loaded."""
    import sbmlsim.sciml  # noqa: F401

    symbols = ModelSymbols.from_sbml(sbml())
    assert symbols.initial_assignment_dependencies is not None
    assert symbols.initial_assignment_dependencies["B"] == frozenset({"b0"})


def _event_model(events: list[dict]) -> str:
    """Create the event fixtures with the native Level 3 writer."""
    return core_module("sbml").build(
        {
            "id": "event_model",
            "level3_formulas": True,
            "parameters": [
                {"id": "q", "value": 0},
                {"id": "X", "value": 0, "constant": False},
            ],
            "events": events,
        }
    )


def test_the_math_of_an_event_has_no_units() -> None:
    """An event's numeric literals lose their units for evaluation (#293)."""
    xml = _event_model(
        [
            {
                "id": "E",
                "trigger": "q > 0.5 dimensionless",
                "priority": "2 dimensionless",
                "initial_value": False,
                "assignments": [{"variable": "X", "math": "1e-3 mole + q"}],
            }
        ]
    )
    assert "dimensionless" in xml
    (symbols,) = ModelSymbols.from_sbml(xml).events
    assert symbols.trigger is not None
    assert symbols.priority is not None
    assert "units" not in symbols.trigger + symbols.priority
    assert math_formula(symbols.trigger) == "q > 0.5"
    assert math_formula(symbols.priority) == "2"
    ((target, assignment),) = symbols.assignments
    # sbmlsim-core writes the number with its shortest digits
    assert (target, math_formula(assignment)) == ("X", "0.001 + q")
    assert compile_math(assignment).evaluate([2.0]) == 1e-3 + 2.0


def test_a_concentration_depends_on_its_compartment_of_a_rule() -> None:
    """The initial value of a species follows its compartment of a rule (#344)."""
    symbols = ModelSymbols.from_sbml(
        sbml(
            "model c\n"
            "  BW = 75; f = 0.1; c0 = 50\n"
            "  compartment V; compartment W = BW * f\n"
            "  V := BW * f\n"
            "  species S in V; species T in V = 2\n"
            "  species A in W = 3; substanceOnly species X in V = 4\n"
            "  S = c0\n"
            "  R = 2 * S\n"
            "end"
        )
    )
    dependencies = symbols.initial_assignment_dependencies
    assert dependencies is not None
    volume = frozenset({"V", "BW", "f"})
    assert dependencies["S"] == volume | {"c0"}
    assert dependencies["T"] == volume
    # a compartment of an initial assignment keeps the concentrations itself,
    # a species with only substance units keeps its amount
    assert "A" not in dependencies
    assert "X" not in dependencies
    assert symbols.initial_concentration_values == {"T": 2.0}
    # an initial assignment which reads the concentration after it
    assert symbols.initial_assignment_order == ("S", "T", "W", "R")


def test_an_event_without_an_id_is_named_by_its_position() -> None:
    """The messages of the executor name an event without an id by `EVENT_PREFIX` and its position."""
    xml = _event_model(
        [
            {
                "id": "E",
                "trigger": "q > 1",
                "initial_value": False,
                "assignments": [{"variable": "X", "math": "1"}],
            },
            {
                "trigger": "q > 2",
                "initial_value": False,
                "assignments": [{"variable": "X", "math": "2"}],
            },
        ]
    )
    first, second = ModelSymbols.from_sbml(xml).events
    assert first.eid == "E"
    assert second.eid == f"{EVENT_PREFIX}1"


def test_selection_math_uses_event_expansion() -> None:
    """Function arguments shadow species names and nested calls keep units off."""
    write = core_module("sbml").formula_mathml
    functions = {
        "twice": '<lambda xmlns="http://www.w3.org/1998/Math/MathML"><bvar><ci>S</ci></bvar><apply><plus/><ci>S</ci><ci>S</ci></apply></lambda>',
        "offset": write("lambda(x, twice(x) + 1 mole)"),
    }
    xml = selection_math(write("offset(q) + S"), frozenset({"S"}), functions)
    assert xml is not None
    assert "units" not in xml
    compiled = compile_math(xml)
    assert compiled.symbols == ("[S]", "q")
    assert compiled.evaluate([3, 5]) == 14
    assert selection_math(None, frozenset(), {}) is None


@pytest.mark.parametrize(
    ("definition", "error"),
    [
        ("lambda(x, f(x))", "Recursive function"),
        ("lambda(x, y, x + y)", "expects 2 arguments"),
        ("1 + x", "no MathML lambda"),
    ],
)
def test_selection_math_refuses_invalid_functions(definition: str, error: str) -> None:
    write = core_module("sbml").formula_mathml
    with pytest.raises(ValueError, match=error):
        selection_math(write("f(S)"), frozenset(), {"f": write(definition)})
