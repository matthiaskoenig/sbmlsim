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
