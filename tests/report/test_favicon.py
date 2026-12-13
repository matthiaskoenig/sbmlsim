"""Test the favicon of the HTML reports.

A page without an icon makes the browser ask its server for `/favicon.ico`,
which a folder of reports does not have, so every report page logged a 404.
The reports embed the favicon of the documentation of sbmlsim as a data URI,
since a report is opened from a file and has no root to link an icon from.
"""

import base64
import re
from pathlib import Path

import pytest

from sbmlsim.report.document import Document, Section, p
from sbmlsim.report.render import HTMLRenderer
from sbmlsim.report.templates import (
    FAVICON,
    TEMPLATE_DIR,
    favicon_uri,
    template_environment,
)

#: the favicon of the documentation, which the copy of the package follows
DOCS_FAVICON = Path(__file__).parents[2] / "docs" / "images" / "brand" / "favicon.svg"

#: the templates which are pages of their own and extend the base of the reports
REPORT_TEMPLATES = sorted(
    path.name
    for path in TEMPLATE_DIR.glob("*.html")
    if '{% extends "report_base.html" %}' in path.read_text(encoding="utf-8")
)


def _icons(html: str) -> list[str]:
    """Get the targets of the icon links of a page."""
    return re.findall(r'<link rel="icon" type="image/svg\+xml" href="([^"]+)">', html)


def test_the_favicon_is_the_one_of_the_documentation() -> None:
    assert FAVICON.read_bytes() == DOCS_FAVICON.read_bytes()


def test_the_favicon_is_an_svg_data_uri() -> None:
    prefix = "data:image/svg+xml;base64,"
    uri = favicon_uri()
    assert uri.startswith(prefix)
    assert base64.b64decode(uri.removeprefix(prefix)) == FAVICON.read_bytes()


def test_the_base_of_the_reports_has_the_favicon() -> None:
    html = template_environment().get_template("report_base.html").render()
    assert _icons(html) == [favicon_uri()]


def test_every_report_extends_the_base_with_the_favicon() -> None:
    """The reports get their head from the base, so none has an icon of its own."""
    assert {"experiment.html", "fit_report.html", "index.html"} <= set(REPORT_TEMPLATES)
    for name in REPORT_TEMPLATES:
        assert "favicon" not in (TEMPLATE_DIR / name).read_text(encoding="utf-8"), name


@pytest.mark.parametrize("template_dir", [None, TEMPLATE_DIR])
def test_the_favicon_is_a_global_of_every_environment(
    template_dir: Path | None,
) -> None:
    assert template_environment(template_dir).globals["favicon"] == favicon_uri()


def test_a_document_page_has_the_favicon() -> None:
    page = HTMLRenderer().render(
        Document(title="Fit", blocks=(Section("A", (p("b"),)),))
    )
    assert _icons(page) == [favicon_uri()]
