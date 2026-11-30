"""The pages of the documentation state what the code has.

The table of the fields of a project in `docs/project.md` names every field of
`sbmlsim.project.Project`, and no block of a page installs libroadrunner or
names its index of builds, which sbmlsim needs no longer since 0.61.
"""

import re
from pathlib import Path

import pytest

from sbmlsim.project import Project

DOCS = Path(__file__).parents[2] / "docs"
#: the index of the builds of libroadrunner, which sbmlsim up to 0.60 needed
INDEX = "https://matthiaskoenig.github.io/roadrunner-wheels/simple/"
#: a fenced block of shell commands
BLOCK = re.compile(r"^```bash\n(.*?)^```", re.DOTALL | re.MULTILINE)


def _table_fields(page: Path) -> set[str]:
    """Get the fields the first column of the tables of a page names."""
    names: set[str] = set()
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith("| `"):
            first = line.split("|")[1]
            names.update(re.findall(r"`([a-z_]+)`", first))
    return names


def test_the_fields_of_a_project_are_documented() -> None:
    documented = _table_fields(DOCS / "project.md")
    missing = sorted(set(Project.model_fields) - documented)
    assert missing == []


def _blocks() -> list[tuple[str, str]]:
    """Get every bash block of the pages with the name of its page."""
    return [
        (page.name, block)
        for page in sorted(DOCS.glob("*.md"))
        for block in BLOCK.findall(page.read_text(encoding="utf-8"))
    ]


@pytest.mark.parametrize(("page", "block"), _blocks())
def test_no_block_installs_libroadrunner(page: str, block: str) -> None:
    """`pip install sbmlsim` installs everything sbmlsim needs, from PyPI."""
    assert INDEX not in block, page
    assert "libroadrunner" not in block, page


def test_the_teaching_mode_installs_sbmlsim_alone() -> None:
    """The one block which installs sbmlsim and runs it at once."""
    blocks = [
        block
        for page, block in _blocks()
        if page == "serve.md" and "python -m sbmlsim.serve" in block
    ]
    assert blocks
    assert any('pip install "sbmlsim[web]"' in block for block in blocks)
