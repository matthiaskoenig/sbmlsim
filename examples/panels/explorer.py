"""An explorer page of the toy lobule: a drawing which follows its knobs, a card and scans.

The demo of an explorer, served by `python -m sbmlsim.serve` and run by the
end to end tests of sbmlsim-web:

    python -m sbmlsim.serve --model explorer=examples.panels.explorer:PROJECT

The page `explorer` shows the drawing of a perfusion with its reservoir, whose
pump opens the knob of the flow and whose reservoir opens the protocol of the
medium changes and the replaced fraction, and the card of every knob of the
page beside it (`AppPage.controls`, `both` by default), the map of the lobule
and the oxygen of three zones of the protocols of `examples.panels.protocols`.
It scans the flow over three values and the protocol, a choice knob without a
target whose choices are protocols of changes (`PanelChange.at`), over its
choices, a curve per protocol. The replaced fraction has its key values as
named stops, which the card draws as ticks of its slider. The elements of the
drawing follow the knobs (`sbmlsim.panel_drawing`): the impeller of the pump
turns with the flow, the tube to the liver is coloured by it, the reservoir is
filled to the replaced fraction, its outline is coloured by the protocol and
the mark of a medium change is shown for a protocol of changes.
"""

from pathlib import Path
from typing import Final

from examples.panels.lobule import FLOW
from examples.panels.lobule_model import MODEL_PATH
from examples.panels.protocols import FRACTION, MEDIUM, PROTOCOL_MAP, ZONES_PANEL
from sbmlsim.panel import App, AppFigure, AppPage, Choice, Knob, PageScan
from sbmlsim.project import Project

#: the replaced fraction with its key values as named stops
FRACTION_STOPS: Final = Knob.model_validate(
    {
        **FRACTION.model_dump(),
        "choices": (
            Choice(label="a quarter", value=0.25),
            Choice(label="half", value=0.5),
            Choice(label="all", value=1.0),
        ),
    }
)

#: the knobs of the parts of the explorer
KNOBS: Final = (FLOW, MEDIUM, FRACTION_STOPS)

#: the drawing of the perfusion with its reservoir: the pump a region of the
#: flow, the reservoir a region of the protocol of the medium changes and of
#: the replaced fraction, the liver a part which picks the map; its lines and
#: texts are `currentColor`, the colour of the text of the app. Its elements
#: follow the knobs (`sbmlsim.panel_drawing`): the impeller of the pump turns
#: with the flow, the tube to the liver is coloured by it, the level of the
#: reservoir is the replaced fraction, its outline is coloured by the protocol
#: and the mark of a medium change is shown for a protocol of changes
SETUP_SVG: Final = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 120">'
    '<g data-k="reservoir">'
    '<rect id="reservoir-level" x="15" y="36" width="54" height="45" fill="#6baed6" '
    'fill-opacity="0.45" data-bind="fraction" data-bind-level=""/>'
    '<path id="reservoir-outline" d="M14 36 v40 a6 6 0 0 0 6 6 h44 a6 6 0 0 0 6 -6 v-40" '
    'fill="none" stroke="currentColor" stroke-width="1.5" data-bind="medium" '
    'data-bind-map-stroke="1:#e6550d;2:#a63603" '
    'data-bind-map-stroke-dark="1:#fd8d3c;2:#fdae6b"/>'
    '<text x="42" y="104" text-anchor="middle" font-size="11" fill="currentColor">reservoir</text>'
    '<circle id="medium-mark" cx="60" cy="44" r="4" fill="#e6550d" display="none" data-bind="medium" '
    'data-bind-show="1 2"/></g>'
    '<g data-k="pump"><circle cx="132" cy="60" r="22" fill="none" stroke="currentColor"/>'
    '<path id="pump-impeller" d="M132 44 V76 M116 60 H148" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" data-bind="flow" data-bind-speed="1:2" '
    'data-bind-origin="132 60"/>'
    '<text x="132" y="104" text-anchor="middle" font-size="11" fill="currentColor">pump</text></g>'
    '<g data-k="liver"><path d="M250 40 h60 l10 20 l-10 20 h-60 l-10 -20 z" '
    'fill="none" stroke="currentColor"/>'
    '<text x="280" y="104" text-anchor="middle" font-size="11" fill="currentColor">liver</text></g>'
    '<path d="M70 60 H110" stroke="currentColor"/>'
    '<path id="tube" d="M154 60 H240" stroke="#6baed6" stroke-width="3" data-bind="flow" '
    'data-bind-stroke="0.25:#c6dbef;2:#08519c" '
    'data-bind-stroke-dark="0.25:#4a6a8a;2:#9ecae1"/>'
    "</svg>"
)

#: the project of the explorer of the toy lobule
PROJECT: Final = Project(
    name="explorer",
    title="Explorer of a toy lobule",
    root=Path(__file__).parent,
    variants={"lobule": MODEL_PATH},
    maps={PROTOCOL_MAP.id: PROTOCOL_MAP.model_copy(update={"knobs": KNOBS})},
    panels={ZONES_PANEL.id: ZONES_PANEL.model_copy(update={"knobs": KNOBS})},
    app=App(
        title="Explorer of a toy lobule",
        subtitle="the perfusion of a lobule of 20 zones, its settings and their scans",
        pages=(
            # an explorer: the drawing with its regions and a card of every
            # knob beside it (`controls="both"`, the default), a scan of the
            # flow over three values and of the protocol over its choices
            AppPage(
                id="explorer",
                title="Explorer",
                panels=(PROTOCOL_MAP.id, ZONES_PANEL.id),
                figure=True,
                shown=(PROTOCOL_MAP.id, ZONES_PANEL.id),
                scan=(
                    PageScan(knob="flow", values=(0.5, 1.0, 2.0)),
                    PageScan(knob="medium"),
                ),
            ),
        ),
        figure=AppFigure(
            svg=SETUP_SVG,
            title="Perfusion circuit",
            panels={"liver": (PROTOCOL_MAP.id,)},
            knobs={"pump": ("flow",), "reservoir": ("medium", "fraction")},
            values={"pump": "flow", "reservoir": "medium"},
        ),
    ),
)
