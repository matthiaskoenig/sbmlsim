"""The payloads of the example panels, recorded before the population panels.

The population panels (sbmlsim 0.67) added an optional knob (`Knob.optional`)
and contracts of their own, and left the contracts `panel/2`, `mappanel/1`,
`livefigure/2` and `app/1` as they were, byte for byte. `RECORD` holds the
payloads of every panel, map panel, live figure and app of the projects of
`examples/panels` at the commit before them (94d72f74, sbmlsim 0.66.0 and the
population package without its panel), which `payloads()` gives again today,
so a test compares the two. The corners of the hexagons of the lobule maps
were computed with the cosine and sine of the C library, whose last bit
differs between platforms; they are exact halves and the correctly rounded
root since, and the record holds them (its geometry within 7e-16 of the one
of 94d72f74, every other number the same). Running the module writes the
record anew, which is only right at a commit whose payloads are the ones to
keep.
"""

import importlib
import json
from pathlib import Path
from typing import Any

from sbmlsim.live import derive_live_figures
from sbmlsim.panel import app_payload, live_payload, map_payload, panel_payload

#: the record of the payloads of the example panels
RECORD = Path(__file__).parent / "data" / "panel_payloads_0.66.json"

#: the projects of the example panels by their key
PROJECTS: dict[str, str] = {
    "hctz": "examples.panels.hctz:PROJECT",
    "hctz_variants": "examples.panels.hctz_variants:PROJECT_VARIANTS",
    "lobule": "examples.panels.lobule:PROJECT",
    "protocols": "examples.panels.protocols:PROJECT",
    "equilibrium": "examples.panels.equilibrium:PROJECT",
}


def payloads() -> dict[str, Any]:
    """Get the payloads of the example panels as JSON values.

    Returns:
        By the key of a project: the payload of its `app` and, by the name of
        every variant, the payloads of its `panels`, its `maps` and its `live`
        figures by their ids.
    """
    recorded: dict[str, Any] = {}
    for key, reference in PROJECTS.items():
        module, attribute = reference.split(":")
        project = getattr(importlib.import_module(module), attribute)
        app = project.load_app()
        entry: dict[str, Any] = {"app": app_payload(app) if app else None}
        for variant in project.variants:
            figures = list(project.live_figures_of(variant).values())
            entry[variant] = {
                "panels": {
                    pid: panel_payload(panel)
                    for pid, panel in project.panels_of(variant).items()
                },
                "maps": {
                    mid: map_payload(panel)
                    for mid, panel in project.maps_of(variant).items()
                },
                "live": {
                    fid: live_payload(figure)
                    for fid, figure in derive_live_figures(
                        project, figures, variant
                    ).items()
                },
            }
        recorded[key] = entry
    # through JSON, as a renderer reads them: a tuple is a list and a key a text
    return json.loads(json.dumps(recorded))


def dumps(recorded: dict[str, Any]) -> str:
    """Get the text of the record of payloads, as `RECORD` holds it.

    Args:
        recorded: the payloads, see `payloads`.

    Returns:
        The JSON, indented by one and of sorted keys, with a final newline.
    """
    return json.dumps(recorded, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    RECORD.write_text(dumps(payloads()), encoding="utf-8")
