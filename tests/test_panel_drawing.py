"""Tests of the bindings of a drawing of an app to the knobs of its pages."""

import pytest

from sbmlsim.panel import AppFigure, Choice, Knob
from sbmlsim.panel_drawing import (
    DRAWING_BINDINGS,
    DRAWING_EFFECTS,
    DrawingBinding,
    check_drawing_knobs,
    drawing_bindings,
)

FLOW = Knob(id="flow", label="flow", unit="ml/min", min=0.25, max=2.0, default=1.0)
MEDIUM = Knob(
    id="medium",
    label="medium change",
    kind="choice",
    choices=(Choice(label="none", value=0.0), Choice(label="one", value=1.0)),
    default=0.0,
)


def _svg(*elements: str) -> str:
    """Get a drawing of the elements."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
        + "".join(elements)
        + "</svg>"
    )


def test_the_vocabulary_holds_every_effect() -> None:
    """Every effect is a binding, and the knob and the origin are bindings."""
    assert set(DRAWING_EFFECTS) < set(DRAWING_BINDINGS)
    assert "data-bind" in DRAWING_BINDINGS
    assert len(set(DRAWING_BINDINGS)) == len(DRAWING_BINDINGS)


def test_reads_every_effect() -> None:
    """Every effect reads into its binding, in the order of the document."""
    bindings = drawing_bindings(
        _svg(
            '<path id="tube" data-bind="flow" data-bind-stroke="0.25:#c6dbef;2:navy" '
            'data-bind-stroke-dark="0.25:#4a6a8a;2:oklch(70% 0.1 250)"/>',
            '<rect id="a" data-bind="flow" data-bind-fill="0:red;1:rgb(0 0 255);2:#0f0"/>',
            '<path id="pump" data-bind="flow" data-bind-speed="1:2" '
            'data-bind-origin="5 5"/>',
            '<rect id="level" data-bind="flow" data-bind-level=""/>',
            '<rect id="op" data-bind="flow" data-bind-opacity="0.25:2"/>',
            '<path id="m" data-bind="medium" data-bind-map="0:currentColor;1:#e6550d"/>',
            '<text id="mark" data-bind="medium" data-bind-show="1">x</text>',
        )
    )
    assert bindings == (
        DrawingBinding(
            "tube",
            "flow",
            "data-bind-stroke",
            stops=((0.25, "#c6dbef"), (2.0, "navy")),
            dark=((0.25, "#4a6a8a"), (2.0, "oklch(70% 0.1 250)")),
        ),
        DrawingBinding(
            "a",
            "flow",
            "data-bind-fill",
            stops=((0.0, "red"), (1.0, "rgb(0 0 255)"), (2.0, "#0f0")),
        ),
        DrawingBinding(
            "pump", "flow", "data-bind-speed", period=(1.0, 2.0), origin=(5.0, 5.0)
        ),
        DrawingBinding("level", "flow", "data-bind-level"),
        DrawingBinding("op", "flow", "data-bind-opacity", span=(0.25, 2.0)),
        DrawingBinding(
            "m",
            "medium",
            "data-bind-map",
            stops=((0.0, "currentColor"), (1.0, "#e6550d")),
        ),
        DrawingBinding("mark", "medium", "data-bind-show", shown=(1.0,)),
    )
    check_drawing_knobs(bindings, {"flow": FLOW, "medium": MEDIUM}, "the page 'p'")


@pytest.mark.parametrize(
    ("element", "match"),
    [
        (
            '<path id="tube" data-bind="flow" data-bind-colour="0:red;1:blue"/>',
            r"element 'tube' with \['data-bind-colour'\], which is no binding",
        ),
        ('<path data-bind="flow" data-bind-fill="0:red;1:blue"/>', "which has no id"),
        (
            '<path id="tube" data-bind-fill="0:red;1:blue"/>',
            "'tube' with data-bind: a bound element names its knob",
        ),
        (
            '<path id="tube" data-bind="flow"/>',
            r"'tube' with data-bind: the element has the effects \[\]",
        ),
        (
            '<path id="tube" data-bind="flow" data-bind-fill="0:red;1:blue" '
            'data-bind-show="1"/>',
            "has exactly one of",
        ),
        (
            '<path id="tube" data-bind="2flow" data-bind-fill="0:red;1:blue"/>',
            "'2flow' is no SId",
        ),
        (
            '<path id="out" data-bind="readout:lobule.o2" data-bind-fill="0:red;1:blue"/>',
            "'out' with data-bind: the binding 'readout:lobule.o2' of a readout of a "
            "simulation is not supported yet",
        ),
        (
            '<path id="tube" data-bind="flow" data-bind-fill="0:red"/>',
            "data-bind-fill: '0:red' has 1 stops",
        ),
        (
            '<path id="tube" data-bind="flow" data-bind-fill="1:red;0:blue"/>',
            "do not ascend",
        ),
        (
            '<path id="tube" data-bind="flow" data-bind-fill="0:reed;1:blue"/>',
            "the colour 'reed' is no colour of CSS",
        ),
        (
            '<path id="tube" data-bind="flow" data-bind-fill="0:red;x:blue"/>',
            "the value 'x' is no number",
        ),
        (
            '<path id="tube" data-bind="flow" data-bind-fill="0:red;inf:blue"/>',
            "is no finite number",
        ),
        (
            '<path id="tube" data-bind="flow" data-bind-fill="0:red;1:blue" '
            'data-bind-fill-dark="0:red;2:blue"/>',
            r"data-bind-fill-dark: the values \[0.0, 2.0\] are not the values",
        ),
        (
            '<path id="tube" data-bind="flow" data-bind-fill="0:red;1:blue" '
            'data-bind-stroke-dark="0:red;1:blue"/>',
            "data-bind-stroke-dark: the dark variant of data-bind-stroke",
        ),
        (
            '<path id="pump" data-bind="flow" data-bind-speed="0:2"/>',
            "no positive value and seconds",
        ),
        (
            '<path id="pump" data-bind="flow" data-bind-speed="1:2" data-bind-origin="5"/>',
            "'5' is no point x y",
        ),
        (
            '<path id="pump" data-bind="flow" data-bind-show="1" data-bind-origin="5 5"/>',
            "data-bind-origin: the centre of a rotation",
        ),
        (
            '<path id="op" data-bind="flow" data-bind-opacity="2:1"/>',
            "the span '2:1' is no span",
        ),
        (
            '<path id="m" data-bind="medium" data-bind-map="1:red;1:blue"/>',
            "names a value twice",
        ),
        ('<path id="m" data-bind="medium" data-bind-show=""/>', "names no value"),
    ],
)
def test_refuses_a_binding_naming_the_element_and_the_reason(
    element: str, match: str
) -> None:
    """A binding which is unknown or does not parse is refused, naming its element."""
    with pytest.raises(ValueError, match=match):
        drawing_bindings(_svg(element))
    # and so is a figure of an app which draws it
    with pytest.raises(ValueError, match=match):
        AppFigure(svg=_svg(element), title="t", panels={})


def test_refuses_two_bound_elements_of_one_id() -> None:
    """A bound element has an id of its own."""
    one = '<path id="a" data-bind="flow" data-bind-show="1"/>'
    with pytest.raises(ValueError, match="two elements of the id 'a'"):
        drawing_bindings(_svg(one, one))


def test_a_drawing_without_bindings_has_none() -> None:
    """A drawing of no binding is read as it always was."""
    assert drawing_bindings(_svg('<path id="a" data-k="li"/>')) == ()


@pytest.mark.parametrize(
    ("element", "match"),
    [
        (
            '<path id="a" data-bind="speed" data-bind-show="1"/>',
            r"'a' to the knob 'speed', which is no knob of the page 'p'; its knobs are "
            r"\['flow', 'medium'\]",
        ),
        (
            '<path id="a" data-bind="medium" data-bind-show="1 3"/>',
            r"to the values \[3.0\] of the knob 'medium'",
        ),
        (
            '<path id="a" data-bind="flow" data-bind-map="1:red"/>',
            r"values \[1.0\] of the knob 'flow' of the page 'p', which are no values "
            r"of its choices \[\]",
        ),
        (
            '<path id="a" data-bind="medium" data-bind-level=""/>',
            "the level of a choice knob needs one",
        ),
    ],
)
def test_refuses_a_binding_of_a_knob_the_page_does_not_own(
    element: str, match: str
) -> None:
    """A binding follows a knob of the page, at values of its choices."""
    with pytest.raises(ValueError, match=match):
        check_drawing_knobs(
            drawing_bindings(_svg(element)),
            {"flow": FLOW, "medium": MEDIUM},
            "the page 'p'",
        )
