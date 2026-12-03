"""A model is time dependent if its math reads the time."""

import pytest

from sbmlsim.model.symbols import ModelSymbols
from tests.simulator.models import PROBE, sbml

CASES = {
    "rule": "model m\n  A = 1; k := 1 + time\n  J: A -> ; k*A\nend",
    "kinetic law": "model m\n  A = 1\n  J: A -> ; time*A\nend",
    "event trigger": "model m\n  A = 1\n  E: at time > 2: A = 5\nend",
    "event assignment": "model m\n  A = 1\n  E: at A < 0.5: A = time\n  J: A -> ; A\nend",
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_math_which_reads_the_time(case: str) -> None:
    """Every place a model reads the time makes it time dependent."""
    assert ModelSymbols.from_sbml(sbml(CASES[case])).time_dependent


def test_the_probe_is_not_time_dependent() -> None:
    """A model without the time is integrated in local time."""
    assert not ModelSymbols.from_sbml(sbml(PROBE)).time_dependent


def test_a_parameter_named_time_is_not_the_time() -> None:
    """The csymbol decides, not the identifier (case 01820)."""
    import libsbml

    doc = libsbml.readSBMLFromString(sbml(PROBE))
    model = doc.getModel()
    p = model.createParameter()
    p.setId("time_")
    p.setConstant(True)
    p.setValue(1.0)
    assert not ModelSymbols.from_sbml(libsbml.writeSBMLToString(doc)).time_dependent


def test_an_event_with_a_delay_is_time_dependent() -> None:
    """roadrunner keeps a pending event at a time of its clock (not in the math)."""
    model = "model m\n  A = 1\n  E: at 5 after (A < 0.5): A = 2\n  J: A -> ; A\nend"
    assert ModelSymbols.from_sbml(sbml(model)).time_dependent


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_time_spelled_with_a_character_reference_is_the_time(case: str) -> None:
    """The text decides whether the maths are walked, never that they read no time.

    Without the URL of the time in the text the maths are not walked, unless
    a character reference could spell it.
    """
    from sbmlsim.model.symbols import _may_read_time

    text = sbml(CASES[case])
    assert "symbols/time" in text and _may_read_time(text)
    spelled = text.replace("symbols/time", "symbols/&#116;ime")
    assert "symbols/time" not in spelled
    assert _may_read_time(spelled)
    assert ModelSymbols.from_sbml(spelled).time_dependent
    assert not _may_read_time(sbml(PROBE))
