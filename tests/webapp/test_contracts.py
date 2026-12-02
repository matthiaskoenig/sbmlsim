"""The contracts of the pieces a web app embeds agree with the ones sbmlsim writes.

A web app (`sbmlsim.webapp.page`) embeds the bundle of the service
(`sbmlsim.serve.export`), the inline host of the installed sbmlsim-core, which
answers the routes from the bundle, and the vendored sbmlsim-web, which draws
the answers. An endpoint refuses a bundle of another contract and a renderer a
payload of another one, so a page whose pieces disagree answers every route
with an error, which no other test sees: the page is never run in a browser
by the tests of this package.
"""

import json
import re
from importlib import resources

import pytest

from sbmlsim.panel import CONTRACT as PANEL_CONTRACT
from sbmlsim.serve.export import CONTRACT as BUNDLE_CONTRACT

sbmlsim_core = pytest.importorskip("sbmlsim_core")

#: the guard waits for the floor of sbmlsim-core which reads `panelbundle/4`
#: and for the vendored sbmlsim-web which reads `panel/2`; it is strict, so it
#: fails once they are in and the marker is to be removed
PENDING = pytest.mark.xfail(
    strict=True,
    reason=(
        "enabled with the floor sbmlsim-core>=0.64.0 (panelbundle/4, panel/2) "
        "and the vendored sbmlsim-web 0.11.3 (panel/2)"
    ),
)


def _constant(script: str, name: str) -> str:
    """Get the text of a string constant `NAME = "..."` of the inline host."""
    found = re.findall(rf'\b{name}\s*=\s*"([^"]+)"', script)
    assert len(found) == 1, (name, found)
    return found[0]


@PENDING
def test_the_inline_host_reads_the_bundle_and_answers_the_panels_sbmlsim_writes() -> (
    None
):
    script = sbmlsim_core.web.script()
    assert _constant(script, "BUNDLE_CONTRACT") == BUNDLE_CONTRACT
    assert _constant(script, "PANEL_CONTRACT") == PANEL_CONTRACT


@PENDING
def test_the_vendored_renderer_reads_the_panels_sbmlsim_writes() -> None:
    web = resources.files("sbmlsim") / "resources" / "web" / "sbmlsim-web"
    script = (web / "sbmlsim-web.iife.js").read_text(encoding="utf-8")
    contracts = re.findall(r"panel:`([^`]+)`,data:`paneldata/1`", script)
    assert contracts == [PANEL_CONTRACT], contracts
    version = json.loads((web / "VERSION.json").read_text(encoding="utf-8"))
    assert version["package"] == "sbmlsim-web"
