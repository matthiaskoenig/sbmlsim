"""The contracts of the pieces a web app embeds agree with the ones sbmlsim writes.

A web app (`sbmlsim.webapp.page`) embeds the bundle of the service
(`sbmlsim.serve.export`), the inline host of the installed sbmlsim-core, which
answers the routes from the bundle, and the vendored sbmlsim-web, which draws
the answers. An endpoint refuses a bundle of another contract and a renderer a
payload of another one, so a page whose pieces disagree answers every route
with an error, which no other test sees: the page is never run in a browser
by the tests of this package. Each contract is read out of the script by a
pattern which must be found exactly once, so a build which writes it in
another way fails here instead of passing unread.
"""

import json
import re
from importlib import resources

from sbmlsim.engine import core_module
from sbmlsim.panel import CONTRACT as PANEL_CONTRACT
from sbmlsim.panel import KNOB_ICONS, POPULATION_CONTRACT, POPULATION_RESULT_CONTRACT
from sbmlsim.panel_drawing import DRAWING_BINDINGS, DRAWING_EFFECTS
from sbmlsim.serve.export import CONTRACT as BUNDLE_CONTRACT


def _found(pattern: str, script: str) -> str:
    """Get the one text a pattern of a contract finds in a script."""
    found = re.findall(pattern, script)
    assert len(found) == 1, (pattern, found)
    return found[0]


def test_the_inline_host_reads_the_bundle_and_answers_the_panels_sbmlsim_writes() -> (
    None
):
    script = core_module("web").script()
    bundle = _found(r'\bBUNDLE_CONTRACT\s*=\s*"([^"]+)"', script)
    panel = _found(r'\bPANEL_CONTRACT\s*=\s*"([^"]+)"', script)
    population = _found(r'\bPOPULATION_CONTRACT\s*=\s*"([^"]+)"', script)
    result = _found(r'\bPOPULATION_RESULT_CONTRACT\s*=\s*"([^"]+)"', script)
    assert bundle == BUNDLE_CONTRACT
    assert panel == PANEL_CONTRACT
    assert population == POPULATION_CONTRACT
    assert result == POPULATION_RESULT_CONTRACT


def test_the_vendored_renderer_reads_the_panels_sbmlsim_writes() -> None:
    web = resources.files("sbmlsim") / "resources" / "web" / "sbmlsim-web"
    script = (web / "sbmlsim-web.iife.js").read_text(encoding="utf-8")
    panel = _found(r"\bpanel:`([^`]+)`,data:`paneldata/1`", script)
    assert panel == PANEL_CONTRACT
    population, result = _found(
        r"\bpopulation:`([^`]+)`,populationResult:`([^`]+)`", script
    )
    assert population == POPULATION_CONTRACT
    assert result == POPULATION_RESULT_CONTRACT
    version = json.loads((web / "VERSION.json").read_text(encoding="utf-8"))
    assert version["package"] == "sbmlsim-web"


def test_the_vendored_renderer_draws_every_icon_a_knob_may_name() -> None:
    """The list of the icons of sbmlsim-web is `KNOB_ICONS`, name for name.

    sbmlsim refuses an icon which is no name of `KNOB_ICONS` and sbmlsim-web
    draws one drawing per name of its own list (`KNOB_ICONS` of its contract,
    which a unit test of it checks against its drawings), so the two lists are
    one: a name sbmlsim allows and the vendored renderer does not know would be
    a knob drawn without its icon.
    """
    web = resources.files("sbmlsim") / "resources" / "web" / "sbmlsim-web"
    script = (web / "sbmlsim-web.iife.js").read_text(encoding="utf-8")
    listed = _found(r"=\[((?:`[a-z-]+`,)*`liver`(?:,`[a-z-]+`)*)\]", script)
    assert tuple(re.findall(r"`([a-z-]+)`", listed)) == KNOB_ICONS
    for name in KNOB_ICONS:
        # every name is a key of the drawings as well, quoted where it has a hyphen
        assert re.search(rf'[{{,]"?{re.escape(name)}"?:\[', script), name


def test_the_vendored_renderer_applies_every_binding_a_drawing_may_name() -> None:
    """The bindings of a drawing of sbmlsim-web are `DRAWING_BINDINGS`, name for name.

    sbmlsim refuses an attribute of a drawing which starts with `data-bind` and
    is no name of `DRAWING_BINDINGS` (`sbmlsim.panel_drawing`), and sbmlsim-web
    applies the names of its own list (`DRAWING_BINDINGS` of its `drawing.ts`),
    so the two lists are one: a binding sbmlsim allows and the vendored renderer
    does not know would be an element drawn as if it followed no knob.
    """
    web = resources.files("sbmlsim") / "resources" / "web" / "sbmlsim-web"
    script = (web / "sbmlsim-web.iife.js").read_text(encoding="utf-8")
    listed = _found(r"=\[(`data-bind`(?:,`data-bind-[a-z-]+`)*)\]", script)
    assert tuple(re.findall(r"`([a-z-]+)`", listed)) == DRAWING_BINDINGS
    effects = _found(
        r"=\[(`data-bind-fill`,`data-bind-stroke`(?:,`data-bind-[a-z-]+`)*)\]", script
    )
    assert tuple(re.findall(r"`([a-z-]+)`", effects)) == DRAWING_EFFECTS


def test_the_vendored_renderer_draws_the_thumb_of_a_slider_at_one_size() -> None:
    """The thumb of a slider of sbmlsim-web is `--_thumb` wide in every browser.

    The ticks of the named stops and the marks of a scan are placed on the
    travel of the thumb, which a native slider draws at the size of its browser
    (16 px in Chrome and Firefox, about 19 px in Safari); sbmlsim-web 0.14.1
    draws the thumb itself at the size the ticks are placed for, in WebKit and
    in Gecko, so a web app places its ticks right in every browser.
    """
    web = resources.files("sbmlsim") / "resources" / "web" / "sbmlsim-web"
    script = (web / "sbmlsim-web.iife.js").read_text(encoding="utf-8")
    assert ":host{--_thumb:16px}" in script
    for thumb in ("::-webkit-slider-thumb", "::-moz-range-thumb"):
        assert re.search(rf"{thumb}\{{[^}}]*width:var\(--_thumb\)", script), thumb


def test_the_vendored_renderer_starts_an_axis_of_a_quantity_at_0() -> None:
    """The panels of sbmlsim-web 0.14.2 start a value axis which is not negative at 0.

    A linear value axis whose curves and study means are all at 0 or above it,
    a value an integrator leaves a millionth of the span below 0 counted as 0,
    starts at 0 and cuts an error bar which reaches below 0 at the axis, as the
    renderer of sbmlsim-core 0.67.1 starts the axis of a static figure; the test
    of a quantity which is not negative is in the script once.
    """
    web = resources.files("sbmlsim") / "resources" / "web" / "sbmlsim-web"
    script = (web / "sbmlsim-web.iife.js").read_text(encoding="utf-8")
    _found(
        r"return (\w+)>=-1e-6\*Math\.max\(Math\.abs\(\1\),Math\.abs\(\w+\)\)", script
    )


def test_the_vendored_renderer_keeps_the_tick_labels_inside_the_track() -> None:
    """The tick labels of a slider of sbmlsim-web 0.14.2 stay inside its track.

    Every label is centred on its tick and shifted inside the track where it
    would reach past an end (`tickLabelBoxes`), and labels are thinned with a
    gap of 8 px, so the wide labels of the dose stops of a web app never start
    left of its slider.
    """
    web = resources.files("sbmlsim") / "resources" / "web" / "sbmlsim-web"
    script = (web / "sbmlsim-web.iife.js").read_text(encoding="utf-8")
    _found(
        r"Math\.max\(\w+,Math\.min\((\w+),\w+-\w+\)\);return\[\w+,\w+\+\w+\]", script
    )
    _found(r"function \w+\(\w+,\w+,\w+=8\)\{let \w+=Math\.min\(", script)


def test_the_vendored_shell_keeps_every_tab_title_on_one_line() -> None:
    """The tabs of the app of sbmlsim-web 0.14.3 are one row of one height.

    A title of a tab never breaks onto a second line of its tab, which made a
    row of tabs of one and of two lines on a phone (the creatinine app of
    pkdb_models at 390 px): the tab is one line (`white-space:nowrap`) and the
    row scrolls between its buttons where the tabs are wider than the app.
    """
    web = resources.files("sbmlsim") / "resources" / "web" / "sbmlsim-web"
    script = (web / "sbmlsim-web.iife.js").read_text(encoding="utf-8")
    _found(r"\.tab\{[^}]*(white-space:nowrap)[^}]*padding:8px 12px\}", script)
    assert ".nav.wrap .tab" not in script
