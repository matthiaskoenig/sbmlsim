"""Templates of the HTML reports.

The reports of the simulation experiments and of the parameter fitting share
their design: `report_base.html` carries the style, the search, the filters and
the sortable tables, the reports fill in its blocks. A report needs no network,
it is opened from a file, archived or sent as it is, so its favicon, the one of
the documentation of sbmlsim, is a data URI in the page (`FAVICON`).
"""

import base64
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sbmlsim import RESOURCES_DIR
from sbmlsim._optional import optional

if TYPE_CHECKING:
    import jinja2

#: directory of the jinja2 templates
TEMPLATE_DIR: Path = RESOURCES_DIR / "templates"

#: the favicon of sbmlsim, a copy of `docs/images/brand/favicon.svg`
FAVICON: Path = RESOURCES_DIR / "brand" / "favicon.svg"


@cache
def favicon_uri() -> str:
    """Get the favicon of sbmlsim as a data URI, the `favicon` of the templates.

    A page without an icon makes the browser ask its server for
    `/favicon.ico`, which a folder of reports does not have, so every page
    logged a 404. The icon is embedded instead of linked: a report is opened
    from a file and has no root to link to. The SVG follows the colour scheme
    of the browser.

    Returns:
        The `data:image/svg+xml;base64,...` URI of the favicon.
    """
    data = base64.b64encode(FAVICON.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{data}"


def template_environment(template_dir: Path | None = None) -> jinja2.Environment:
    """Create the jinja2 environment of the reports.

    HTML is escaped, the markdown and latex templates are not touched.

    Args:
        template_dir: directory of the templates, the templates of the package
            by default.

    Returns:
        The environment the reports are rendered with.
    """
    with optional("reports", "jinja2"):
        import jinja2

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_dir or TEMPLATE_DIR)),
        autoescape=jinja2.select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["basename"] = basename
    # jinja2 types its globals by its defaults, while a global is any value
    names: dict[str, Any] = env.globals
    names["favicon"] = favicon_uri()
    return env


def basename(path: Path | str) -> str:
    """Get the name of the file of a path, the `basename` filter of the templates.

    A report shows the name of a file and links its path, which is relative to
    the report and can climb many directories.

    Args:
        path: path of the file, a string after the report data was stored as JSON.

    Returns:
        The last component of the path.
    """
    return Path(str(path).replace("\\", "/")).name
