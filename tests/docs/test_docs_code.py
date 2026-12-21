"""The code blocks of the documentation run and their outputs are in the pages.

Every `python` block of a page runs, in the order of the page and in one
namespace, so a block uses what the blocks before it define, as a reader does.
`scripts/docs_outputs.py` writes what a block prints and draws below it; the
test fails when a page is out of step with its code. The text of an output is
not compared, it differs in the last digits between platforms.
"""

from pathlib import Path

import pytest

from scripts.docs_outputs import (
    DOCS_DIR,
    DURATION,
    PAGES,
    WALL_CLOCK,
    _clean,
    parse,
    run_page,
)

#: the advice of a failure
REGENERATE = "run `uv run python scripts/docs_outputs.py {page}`"


@pytest.mark.parametrize("page", PAGES)
def test_the_code_of_a_page_runs_and_its_outputs_are_shown(
    page: str, tmp_path: Path
) -> None:
    """The blocks of a page run, and every output and figure of them is shown."""
    _, blocks = parse((DOCS_DIR / page).read_text(encoding="utf-8"))
    assert blocks, f"'{page}' has no python blocks"
    results = run_page(page, tmp_path)
    advice = REGENERATE.format(page=page)
    for k, (block, result) in enumerate(zip(blocks, results, strict=True)):
        where = f"block {k + 1} of '{page}'"
        assert bool(result.stdout) == (block.output is not None), (
            f"{where} prints {'something' if result.stdout else 'nothing'} but "
            f"{'has no' if result.stdout else 'has an'} output, {advice}"
        )
        assert len(block.images) == len(result.figures), (
            f"{where} draws {len(result.figures)} figures but shows "
            f"{len(block.images)}, {advice}"
        )
        for image in block.images:
            assert (DOCS_DIR / image).is_file(), f"{where}: '{image}' is missing"
            assert image.endswith(".svg"), f"{where}: '{image}' is no SVG, {advice}"


def test_every_page_with_code_is_run() -> None:
    """A page with python blocks is one of the pages whose code is run."""
    pages = {
        str(path.relative_to(DOCS_DIR))
        for path in DOCS_DIR.glob("*.md")
        if parse(path.read_text(encoding="utf-8"))[1]
    }
    assert pages <= set(PAGES), f"pages whose code is not run: {pages - set(PAGES)}"


def test_the_wall_clock_time_of_a_run_is_no_output_of_a_page() -> None:
    """The optimizer time of a fit differs from run to run and is left out of a page."""
    printed = (
        "best cost           0.0496035\noptimizer time      0.1 s\n   run      cost"
    )
    assert (
        _clean(printed, Path("/nowhere"))
        == "best cost           0.0496035\n   run      cost"
    )
    assert WALL_CLOCK.match("optimizer time      12 s")
    pages = [(DOCS_DIR / page).read_text(encoding="utf-8") for page in PAGES]
    assert not [
        line for text in pages for line in text.splitlines() if WALL_CLOCK.match(line)
    ]


def test_the_durations_of_sbmlutils_are_cut_off() -> None:
    """A validation and a written file of sbmlutils print how long they took."""
    printed = (
        "valid <SBMLDocument>  0.002 s\n"
        "Partial Rust screening <SBMLDocument>  0 error(s), 0 warning(s), 0.003 s\n"
        "Partial Rust screening ./uptake.xml  0\nerror(s), 0 warning(s), 0.002 s\n"
        "SBML written to uptake.xml  model 'uptake', 0.00 s\n"
        "Flat SBML written to flat.xml  0.001 s\n"
        "the dose 1.5 s"
    )
    assert _clean(printed, Path("/nowhere")) == (
        "valid <SBMLDocument>\n"
        "Partial Rust screening <SBMLDocument>  0 error(s), 0 warning(s)\n"
        "Partial Rust screening ./uptake.xml  0 error(s), 0 warning(s)\n"
        "SBML written to uptake.xml  model 'uptake'\n"
        "Flat SBML written to flat.xml\n"
        "the dose 1.5 s"
    )
    pages = [(DOCS_DIR / page).read_text(encoding="utf-8") for page in PAGES]
    assert not [
        line for text in pages for line in text.splitlines() if DURATION.match(line)
    ]
