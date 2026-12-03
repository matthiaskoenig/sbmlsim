"""The bindings of a drawing of an app to the knobs of its pages.

The figure of an app (`sbmlsim.panel.AppFigure`) is an SVG drawing of the
model, e.g. a perfusion circuit, whose regions open knobs. Its elements may
follow the knobs as well: a tube coloured by the flow, a pump which turns
faster with it, the level of a reservoir, a marker shown for a protocol. A
drawing says so with attributes of its elements, declarative and without a
script, which a renderer (sbmlsim-web) applies whenever the knobs of the page
change, by setting style properties of the element alone. This module is the
vocabulary of those attributes (`DRAWING_BINDINGS`) and its reader, which
refuses an attribute, a value or a knob it does not know, so a drawing which a
renderer would apply otherwise, or not at all, never reaches a page.

An element is bound by `data-bind="<knob id>"`, its `id`, and exactly one
effect:

- `data-bind-fill` and `data-bind-stroke`: a colour ramp of two or three stops
  `value:colour` separated by `;`, the values ascending in the unit of the knob
  as it is declared, e.g. `0.25:#9ecae1;2:#08519c`; the colour of a value is
  interpolated between its stops in OKLab and clamped to the ends.
- `data-bind-speed`: a rotation whose period is inversely proportional to the
  value, `value:seconds` the period at one value, e.g. `1:2` for one turn in
  two seconds at 1 ml/min, stopped at 0 and below; its centre is
  `data-bind-origin="x y"` in the coordinates of the drawing, else the centre
  of the box of the element. A reader who asks for reduced motion sees no
  rotation.
- `data-bind-level`: the element drawn up to a level, from the bottom of its
  box, the share of the value in the range of a range knob, or in `low:high`
  where it is given.
- `data-bind-opacity`: the opacity from 0 at `low` to 1 at `high`, linear and
  clamped, `low:high`.
- `data-bind-map` and `data-bind-map-stroke`: the fill or the stroke of each
  choice of a choice knob or named stop of a range knob, `value:colour`
  separated by `;`, by the value of the choice; a value without an entry keeps
  the colour of the drawing.
- `data-bind-show`: the element shown at the values of choices separated by
  spaces, e.g. `1 2` (`display: inline`, so an element the drawing hides at the
  defaults of its knobs, `display="none"`, is shown), and hidden at any other.

A colour of a fill, a stroke or a map may have a variant for a dark scheme of
the page, `data-bind-fill-dark`, `data-bind-stroke-dark`, `data-bind-map-dark`
and `data-bind-map-stroke-dark`, of the stops of its light one with other
colours; a drawing without them draws its colours in either scheme. A colour is
a colour of CSS: `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, a named colour,
`currentColor` or a function `rgb()`, `hsl()`, `hwb()`, `lab()`, `lch()`,
`oklab()` or `oklch()`.

The drawing is drawn by its author at the defaults of its knobs, which is what
a page shows before it applied a state and what the drawing shows as a file
(the documentation of a model, its release): a renderer applies the state of
the knobs from the first frame it draws on, and sbmlsim writes nothing into the
drawing.

A binding to a readout of a simulation, e.g. the outflow coloured by the
oxygen a map shows at its time, is reserved as `data-bind="readout:<part
id>.<readout id>"` and refused as not supported yet, so it can be added
without a break of the contract.

The syntax is checked where the figure is declared (`check_drawing`); that a
knob is a knob of every page which shows the drawing and a value of a map or a
show is one of its choices is checked where the models of a service are
registered (`check_drawing_knobs`, `sbmlsim.serve.runner`), since the knobs are
read from the SBML of the model.
"""

from __future__ import annotations

import itertools
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from sbmlsim.panel import Knob

__all__ = [
    "DRAWING_BINDINGS",
    "DRAWING_EFFECTS",
    "DrawingBinding",
    "check_drawing",
    "check_drawing_knobs",
    "drawing_bindings",
]

#: the attributes of a drawing which bind an element to a knob, which
#: sbmlsim-web applies; a drawing names no other attribute which starts with
#: `data-bind`
DRAWING_BINDINGS: Final = (
    "data-bind",
    "data-bind-fill",
    "data-bind-fill-dark",
    "data-bind-stroke",
    "data-bind-stroke-dark",
    "data-bind-speed",
    "data-bind-origin",
    "data-bind-level",
    "data-bind-opacity",
    "data-bind-map",
    "data-bind-map-dark",
    "data-bind-map-stroke",
    "data-bind-map-stroke-dark",
    "data-bind-show",
)

#: the effects of a binding, of which a bound element has exactly one
DRAWING_EFFECTS: Final = (
    "data-bind-fill",
    "data-bind-stroke",
    "data-bind-speed",
    "data-bind-level",
    "data-bind-opacity",
    "data-bind-map",
    "data-bind-map-stroke",
    "data-bind-show",
)

#: the dark variant of an effect of colours, by the effect
_DARK: Final = {
    "data-bind-fill": "data-bind-fill-dark",
    "data-bind-stroke": "data-bind-stroke-dark",
    "data-bind-map": "data-bind-map-dark",
    "data-bind-map-stroke": "data-bind-map-stroke-dark",
}

#: the prefix of a binding to a readout of a simulation, which is reserved
READOUT_PREFIX: Final = "readout:"

_SID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_HEX = re.compile(r"#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")
_FUNCTION = re.compile(
    r"(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch)\([^()]*\)", re.IGNORECASE
)

#: the named colours of CSS Color 4, and `transparent`
_NAMED: Final = frozenset(
    [
        "aliceblue",
        "antiquewhite",
        "aqua",
        "aquamarine",
        "azure",
        "beige",
        "bisque",
        "black",
        "blanchedalmond",
        "blue",
        "blueviolet",
        "brown",
        "burlywood",
        "cadetblue",
        "chartreuse",
        "chocolate",
        "coral",
        "cornflowerblue",
        "cornsilk",
        "crimson",
        "cyan",
        "darkblue",
        "darkcyan",
        "darkgoldenrod",
        "darkgray",
        "darkgreen",
        "darkgrey",
        "darkkhaki",
        "darkmagenta",
        "darkolivegreen",
        "darkorange",
        "darkorchid",
        "darkred",
        "darksalmon",
        "darkseagreen",
        "darkslateblue",
        "darkslategray",
        "darkslategrey",
        "darkturquoise",
        "darkviolet",
        "deeppink",
        "deepskyblue",
        "dimgray",
        "dimgrey",
        "dodgerblue",
        "firebrick",
        "floralwhite",
        "forestgreen",
        "fuchsia",
        "gainsboro",
        "ghostwhite",
        "gold",
        "goldenrod",
        "gray",
        "green",
        "greenyellow",
        "grey",
        "honeydew",
        "hotpink",
        "indianred",
        "indigo",
        "ivory",
        "khaki",
        "lavender",
        "lavenderblush",
        "lawngreen",
        "lemonchiffon",
        "lightblue",
        "lightcoral",
        "lightcyan",
        "lightgoldenrodyellow",
        "lightgray",
        "lightgreen",
        "lightgrey",
        "lightpink",
        "lightsalmon",
        "lightseagreen",
        "lightskyblue",
        "lightslategray",
        "lightslategrey",
        "lightsteelblue",
        "lightyellow",
        "lime",
        "limegreen",
        "linen",
        "magenta",
        "maroon",
        "mediumaquamarine",
        "mediumblue",
        "mediumorchid",
        "mediumpurple",
        "mediumseagreen",
        "mediumslateblue",
        "mediumspringgreen",
        "mediumturquoise",
        "mediumvioletred",
        "midnightblue",
        "mintcream",
        "mistyrose",
        "moccasin",
        "navajowhite",
        "navy",
        "oldlace",
        "olive",
        "olivedrab",
        "orange",
        "orangered",
        "orchid",
        "palegoldenrod",
        "palegreen",
        "paleturquoise",
        "palevioletred",
        "papayawhip",
        "peachpuff",
        "peru",
        "pink",
        "plum",
        "powderblue",
        "purple",
        "rebeccapurple",
        "red",
        "rosybrown",
        "royalblue",
        "saddlebrown",
        "salmon",
        "sandybrown",
        "seagreen",
        "seashell",
        "sienna",
        "silver",
        "skyblue",
        "slateblue",
        "slategray",
        "slategrey",
        "snow",
        "springgreen",
        "steelblue",
        "tan",
        "teal",
        "thistle",
        "tomato",
        "turquoise",
        "violet",
        "wheat",
        "white",
        "whitesmoke",
        "yellow",
        "yellowgreen",
        "transparent",
        "currentcolor",
    ]
)


@dataclass(frozen=True)
class DrawingBinding:
    """The binding of one element of a drawing to a knob, see the module.

    Attributes:
        element: the `id` of the element.
        knob: the id of the knob it follows.
        effect: the attribute of its effect, one of `DRAWING_EFFECTS`.
        stops: the stops of a ramp or the entries of a map, `(value,
            colour)` in their order; none for another effect.
        dark: the stops of the dark variant, the values of `stops` with other
            colours; none without one.
        period: the value and the seconds of a turn at it of a rotation;
            `None` for another effect.
        origin: the centre of a rotation in the coordinates of the drawing;
            `None` for the centre of the box of the element.
        span: the values of `low` and `high` of a level or an opacity; `None`
            for the range of the knob or another effect.
        shown: the values of the choices at which the element is shown; none
            for another effect.
    """

    element: str
    knob: str
    effect: str
    stops: tuple[tuple[float, str], ...] = ()
    dark: tuple[tuple[float, str], ...] = ()
    period: tuple[float, float] | None = None
    origin: tuple[float, float] | None = None
    span: tuple[float, float] | None = None
    shown: tuple[float, ...] = ()

    def values(self) -> tuple[float, ...]:
        """Get the values of the knob the binding names: of a map or a show."""
        if self.effect in ("data-bind-map", "data-bind-map-stroke"):
            return tuple(value for value, _ in self.stops)
        return self.shown


class _Refused(ValueError):
    """The reason a value of a binding is refused, without the element."""


def _number(text: str, what: str) -> float:
    """Read a finite number of a binding."""
    try:
        value = float(text.strip())
    except ValueError:
        raise _Refused(f"{what} '{text.strip()}' is no number") from None
    if not math.isfinite(value):
        raise _Refused(f"{what} '{text.strip()}' is no finite number")
    return value


def _colour(text: str) -> str:
    """Read a colour of CSS of a binding."""
    colour = text.strip()
    if (
        _HEX.fullmatch(colour) is None
        and _FUNCTION.fullmatch(colour) is None
        and colour.lower() not in _NAMED
    ):
        raise _Refused(
            f"the colour '{colour}' is no colour of CSS: a hex colour, a named "
            "colour, currentColor or rgb(), hsl(), hwb(), lab(), lch(), oklab() "
            "or oklch()"
        )
    return colour


def _entries(text: str) -> tuple[tuple[float, str], ...]:
    """Read the entries `value:colour` separated by `;` of a ramp or a map."""
    entries = []
    for part in text.split(";"):
        if not part.strip():
            raise _Refused(f"'{text}' has an empty entry; an entry is value:colour")
        value, colon, colour = part.partition(":")
        if not colon:
            raise _Refused(f"the entry '{part.strip()}' is no value:colour")
        entries.append((_number(value, "the value"), _colour(colour)))
    return tuple(entries)


def _ramp(text: str) -> tuple[tuple[float, str], ...]:
    """Read a colour ramp of two or three stops in ascending values."""
    stops = _entries(text)
    if not 2 <= len(stops) <= 3:
        raise _Refused(f"'{text}' has {len(stops)} stops; a ramp has two or three")
    values = [value for value, _ in stops]
    if any(b <= a for a, b in itertools.pairwise(values)):
        raise _Refused(f"the values {values} of the ramp do not ascend")
    return stops


def _map(text: str) -> tuple[tuple[float, str], ...]:
    """Read a map of the values of choices to colours, each value once."""
    entries = _entries(text)
    values = [value for value, _ in entries]
    if len(set(values)) != len(values):
        raise _Refused(f"the map '{text}' names a value twice")
    return entries


def _pair(text: str, what: str) -> tuple[float, float]:
    """Read two numbers `a:b` of a binding."""
    first, colon, second = text.partition(":")
    if not colon:
        raise _Refused(f"'{text}' is no {what}")
    return _number(first, "the value"), _number(second, "the value")


def _span(text: str) -> tuple[float, float]:
    """Read a span `low:high`, low below high."""
    low, high = _pair(text, "span low:high")
    if not low < high:
        raise _Refused(f"the span '{text}' is no span: low is below high")
    return low, high


def _binding(element: ET.Element, attributes: Mapping[str, str]) -> DrawingBinding:
    """Read the binding of one element, the attributes of the binding given."""
    knob = attributes.get("data-bind")
    if knob is None:
        raise _Refused("data-bind: a bound element names its knob with data-bind")
    knob = knob.strip()
    if knob.startswith(READOUT_PREFIX):
        raise _Refused(
            f"data-bind: the binding '{knob}' of a readout of a simulation is not "
            "supported yet; a drawing follows the knobs of its page"
        )
    if _SID.fullmatch(knob) is None:
        raise _Refused(f"data-bind: '{knob}' is no SId of a knob")
    effects = [one for one in DRAWING_EFFECTS if one in attributes]
    if len(effects) != 1:
        raise _Refused(
            f"data-bind: the element has the effects {effects}; a bound element "
            f"has exactly one of {list(DRAWING_EFFECTS)}"
        )
    effect = effects[0]
    for attribute in attributes:
        dark_of = next((one for one, dark in _DARK.items() if dark == attribute), None)
        if dark_of is not None and dark_of != effect:
            raise _Refused(
                f"{attribute}: the dark variant of {dark_of}, which it has not"
            )
    if "data-bind-origin" in attributes and effect != "data-bind-speed":
        raise _Refused("data-bind-origin: the centre of a rotation, which it has not")
    text = attributes[effect]
    try:
        if effect in ("data-bind-fill", "data-bind-stroke"):
            stops = _ramp(text)
            dark = _dark(attributes, effect, stops)
            return DrawingBinding(_id(element), knob, effect, stops=stops, dark=dark)
        if effect in ("data-bind-map", "data-bind-map-stroke"):
            stops = _map(text)
            dark = _dark(attributes, effect, stops)
            return DrawingBinding(_id(element), knob, effect, stops=stops, dark=dark)
        if effect == "data-bind-speed":
            value, seconds = _pair(text, "rotation value:seconds")
            if value <= 0 or seconds <= 0:
                raise _Refused(f"'{text}' is no positive value and seconds of a turn")
            origin = attributes.get("data-bind-origin")
            return DrawingBinding(
                _id(element),
                knob,
                effect,
                period=(value, seconds),
                origin=None if origin is None else _origin(origin),
            )
        if effect == "data-bind-level":
            span = None if not text.strip() else _span(text)
            return DrawingBinding(_id(element), knob, effect, span=span)
        if effect == "data-bind-opacity":
            return DrawingBinding(_id(element), knob, effect, span=_span(text))
        values = tuple(_number(one, "the value") for one in text.split())
        if not values:
            raise _Refused("names no value of a choice")
        if len(set(values)) != len(values):
            raise _Refused(f"'{text}' names a value twice")
        return DrawingBinding(_id(element), knob, effect, shown=values)
    except _Refused as err:
        raise _Refused(f"{effect}: {err}") from None


def _origin(text: str) -> tuple[float, float]:
    """Read the centre `x y` of a rotation."""
    parts = text.split()
    if len(parts) != 2:
        raise _Refused(f"data-bind-origin: '{text}' is no point x y")
    return _number(parts[0], "the x"), _number(parts[1], "the y")


def _dark(
    attributes: Mapping[str, str],
    effect: str,
    stops: tuple[tuple[float, str], ...],
) -> tuple[tuple[float, str], ...]:
    """Read the dark variant of an effect of colours, of the values of its stops."""
    text = attributes.get(_DARK[effect])
    if text is None:
        return ()
    try:
        dark = _entries(text)
    except _Refused as err:
        raise _Refused(f"{_DARK[effect]}: {err}") from None
    if [value for value, _ in dark] != [value for value, _ in stops]:
        raise _Refused(
            f"{_DARK[effect]}: the values {[value for value, _ in dark]} are not the "
            f"values {[value for value, _ in stops]} of {effect}"
        )
    return dark


def _id(element: ET.Element) -> str:
    """Get the id of a bound element."""
    return element.get("id", "").strip()


def _local(name: str) -> str:
    """Get the local name of a tag or an attribute of the tree."""
    return name.rsplit("}", 1)[-1]


def drawing_bindings(svg: str) -> tuple[DrawingBinding, ...]:
    """Read the bindings of a drawing, see the module.

    Args:
        svg: the drawing as SVG text.

    Returns:
        The binding of every bound element, in the order of the document.

    Raises:
        ValueError: naming the element, its id or its tag and place where it
            has none, the attribute and the reason, for an attribute of the
            vocabulary which is unknown, a bound element without an id or two
            of one id, a binding without its knob, of no or of two effects, a
            value which does not parse, a colour which is no colour of CSS and
            a binding of a readout, which is reserved; for a drawing with a
            binding which is no XML.
    """
    if "data-bind" not in svg:
        # a drawing of no binding is not read, so a drawing a browser inserts as
        # it is, which need not be XML, is accepted as it always was
        return ()
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as err:
        raise ValueError(f"The drawing is no XML: {err}.") from err
    bindings = []
    seen: set[str] = set()
    for position, element in enumerate(root.iter()):
        attributes = {
            _local(name): value
            for name, value in element.attrib.items()
            if _local(name).startswith("data-bind")
        }
        if not attributes:
            continue
        where = (
            f"the element '{_id(element)}'"
            if _id(element)
            else f"the element <{_local(element.tag)}> (number {position} of the drawing)"
        )
        unknown = sorted(set(attributes).difference(DRAWING_BINDINGS))
        if unknown:
            raise ValueError(
                f"The drawing binds {where} with {unknown}, which is no binding of a "
                f"drawing; the bindings are {list(DRAWING_BINDINGS)} (`DRAWING_BINDINGS`)."
            )
        if not _id(element):
            raise ValueError(
                f"The drawing binds {where}, which has no id; a bound element has an "
                "id, which names it."
            )
        if _id(element) in seen:
            raise ValueError(
                f"The drawing binds two elements of the id '{_id(element)}'; a bound "
                "element has an id of its own."
            )
        seen.add(_id(element))
        try:
            bindings.append(_binding(element, attributes))
        except _Refused as err:
            raise ValueError(f"The drawing binds {where} with {err}.") from None
    return tuple(bindings)


def check_drawing(svg: str) -> None:
    """Check the syntax of the bindings of a drawing, see `drawing_bindings`.

    Raises:
        ValueError: as `drawing_bindings`.
    """
    drawing_bindings(svg)


def check_drawing_knobs(
    bindings: tuple[DrawingBinding, ...], knobs: Mapping[str, Knob], where: str
) -> None:
    """Check the knobs of the bindings of a drawing against the knobs of a page.

    Args:
        bindings: the bindings of the drawing (`drawing_bindings`).
        knobs: the knobs the shell of the page owns, by their ids, which a
            binding follows.
        where: the page and the model, which a problem names, e.g. `the page
            'p' of the app of the model 'm' in its variant 'v'`.

    Raises:
        ValueError: naming the element, the attribute, the knob and the page,
            for a knob the page does not own, a value of a map or a show which
            is no value of a choice or a named stop of the knob, and a level
            without a span of a knob which is no range knob.
    """
    for binding in bindings:
        knob = knobs.get(binding.knob)
        if knob is None:
            raise ValueError(
                f"The drawing binds the element '{binding.element}' to the knob "
                f"'{binding.knob}', which is no knob of {where}; its knobs are "
                f"{sorted(knobs)}."
            )
        choices = {choice.value for choice in knob.choices}
        unknown = sorted(set(binding.values()).difference(choices))
        if unknown:
            raise ValueError(
                f"The drawing binds the element '{binding.element}' with "
                f"{binding.effect} to the values {unknown} of the knob '{knob.id}' "
                f"of {where}, which are no values of its choices "
                f"{sorted(choices)}."
            )
        if (
            binding.effect == "data-bind-level"
            and binding.span is None
            and knob.kind != "range"
        ):
            raise ValueError(
                f"The drawing binds the element '{binding.element}' with "
                f"data-bind-level to the choice knob '{knob.id}' of {where} "
                "without a span low:high; the level of a choice knob needs one."
            )
