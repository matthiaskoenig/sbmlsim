"""The page the PEtab app is served on."""

from __future__ import annotations

import re
from pathlib import Path

from scripts.petab_app import OUT, ROOT, asset_names

PAGE = ROOT / "docs" / "fit_in_the_browser.md"


def _loaded() -> list[Path]:
    """Get the files the page loads, resolved against the directory of its source."""
    text = PAGE.read_text(encoding="utf-8")
    return [
        (PAGE.parent / found).resolve()
        for found in re.findall(r'(?:src|href)="([^"]*petab_app/[^"]+)"', text)
    ]


WORKFLOW = ROOT / ".github" / "workflows" / "docs.yml"


def test_the_page_mounts_the_app_and_loads_its_files() -> None:
    """The page carries the one element the app mounts on and the files it needs."""
    text = PAGE.read_text(encoding="utf-8")
    assert text.count('id="sbmlsim-petab-app"') == 1
    # the paths are relative to the source file, which the site rewrites for the
    # directory URL of the page, see `test_the_page_loads_its_files_from_the_directory_of_the_build`
    assert '<script src="petab_app/app.js"></script>' in text
    assert '<link rel="stylesheet" href="petab_app/app.css">' in text


def test_every_file_the_page_loads_is_written_by_the_build() -> None:
    """A page which loads a file the build does not write is a 404 for the reader."""
    assert _loaded(), "the page loads nothing of the app"
    for path in _loaded():
        assert path.name in asset_names() or path.parent != OUT, path


def test_the_page_loads_its_files_from_the_directory_of_the_build() -> None:
    """A path of the page is relative to its source file, which the site rewrites for the URL.

    The page is served at `fit_in_the_browser/`, one level below the site,
    and the generator rewrites a relative path of the source by that level:
    `petab_app/app.js` of the source becomes `../petab_app/app.js` of the
    page and reaches `docs/petab_app/app.js`, as `images/outputs/...` of
    every other page becomes `../images/outputs/...`. A path which already
    climbs becomes `../../petab_app/app.js`, which leaves the site: the
    reader gets a 404 and a page whose app never loads.
    """
    for path in _loaded():
        assert path.is_relative_to(OUT), f"'{path}' is no file of the app"


def test_the_app_is_served_from_the_directory_of_the_page() -> None:
    """The out of the build is the directory the page loads its files from."""
    assert OUT == ROOT / "docs" / "petab_app"
    assert OUT.name == "petab_app"


def test_the_page_is_in_the_navigation_after_petab() -> None:
    """A page which is in no navigation is a page no reader finds."""
    nav = (ROOT / "zensical.toml").read_text(encoding="utf-8")
    assert '"fit_in_the_browser.md"' in nav
    assert nav.index('"petab.md"') < nav.index('"fit_in_the_browser.md"')


def test_the_petab_page_links_to_the_app() -> None:
    """A reader of the PEtab page is told the app is there."""
    assert "fit_in_the_browser.md" in (ROOT / "docs" / "petab.md").read_text(
        encoding="utf-8"
    )


def test_the_documentation_workflow_writes_the_app() -> None:
    """The published page is never served without the files of its app."""
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "scripts/petab_app.py" in workflow
    assert workflow.index("scripts/petab_app.py") < workflow.index("zensical build")


def test_the_files_of_the_app_are_not_committed() -> None:
    """The 10.6 MB of WebAssembly is generated from the installed engine, never committed."""
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "docs/petab_app/" in ignored


def test_the_page_says_how_to_write_the_files_of_the_app() -> None:
    """A reader who builds the documentation locally is told the command."""
    text = PAGE.read_text(encoding="utf-8")
    assert "scripts/petab_app.py" in text


def test_the_page_names_every_example_the_app_offers() -> None:
    """The table of the page and the dropdown of the app do not drift apart."""
    from sbmlsim.petab_app.examples import EXAMPLES

    text = PAGE.read_text(encoding="utf-8")
    for example in EXAMPLES:
        head = example.title.split(",")[0]
        assert head in text, example.title


def test_the_standalone_page_is_part_of_the_app() -> None:
    """`index.html` opens the app without the documentation around it."""
    assert "index.html" in asset_names()


def test_the_markdown_of_the_page_has_no_hard_wraps() -> None:
    """The convention of the documentation: a paragraph is one line."""
    lines = PAGE.read_text(encoding="utf-8").splitlines()
    fenced = False
    for line in lines:
        if line.startswith("```"):
            fenced = not fenced
        if fenced or not line.strip():
            continue
        assert not line.endswith(("  ", "\\")), line
