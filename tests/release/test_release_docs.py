"""Tests of the documentation site and the README of a release repository."""

import dataclasses
import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from sbmlsim.credibility import (
    CHECKS,
    Battery,
    CredibilityAssessment,
    Provenance,
    assess_table,
)
from sbmlsim.credibility.assessment import CredibilityAssessment as Assessment
from sbmlsim.fit.records import AdoptedRecord
from sbmlsim.licenses import License
from sbmlsim.release.build import BuildPaths
from sbmlsim.release.docs import DOI_FOLLOWS, PAGES, pages, write_docs
from sbmlsim.release.hooks import ReleaseHook
from sbmlsim.release.notes import fits_prefix
from sbmlsim.release.project import ProjectContext, write_project_files
from sbmlsim.release.settings import Author, FigurePage
from tests.credibility.tables import (
    PROVENANCE,
    battery_of,
    fit_table,
    verification_of,
)
from tests.credibility_toy.credibility import CREDIBILITY
from tests.credibility_toy.extensions import ARMS
from tests.project_toy import PROJECT, TOY_PATH
from tests.release.fakes import zensical

assert PROJECT.release is not None
SETTINGS = dataclasses.replace(PROJECT.release, archive="toy_model.omex")
PAGE_NAMES = [page for page, _ in PAGES]


@pytest.fixture(autouse=True)
def _distributions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the default variant of the toy the distributions of its fitted rate."""
    monkeypatch.setattr("sbmlsim.release.build.has_distributions", lambda *args: True)


def write(path: Path, text: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")


def adopted_ids(context: ProjectContext) -> list[str]:
    return list(context.project.adopted_fits().values())


def without_fits(context: ProjectContext) -> ProjectContext:
    """The context of a release without adopted fits."""
    project = context.project.replace(adopted=None, fits_dir=None)
    return dataclasses.replace(context, project=project)


@pytest.fixture
def release(toy_records: Path, tmp_path: Path) -> tuple[ProjectContext, Path]:
    """A built release repository of the toy model with an adopted fit."""
    model = PROJECT.replace(
        credibility=None,
        adopted=toy_records / "adopted.json",
        fits_dir=toy_records / "fits",
        release=SETTINGS,
    )
    path = tmp_path / "toy-model"
    (fit_id,) = adopted_ids_of(model)
    shutil.copytree(
        toy_records / "fits" / fit_id, path / "src/tests/project_toy/fits" / fit_id
    )
    model = model.replace(fits_dir=TOY_PATH / "fits")
    (path / BuildPaths.MODELS).mkdir(parents=True)
    shutil.copy(TOY_PATH / "models" / "toy.xml", path / BuildPaths.MODELS / "toy.xml")
    write(path / BuildPaths.MODELS / "toy.md", "# toy")
    write(path / BuildPaths.FIGURES / "toy_model.png", b"png")
    write(path / BuildPaths.FIGURES / "toy.png", b"png")
    write(path / "toy_model.omex", b"omex")
    # the simulation report of sbmlsim: `index.html` and `<experiment>/<experiment>.html`
    write(path / BuildPaths.SIMULATIONS / "index.html", "<html/>")
    for experiment in ("Decay", "Slow"):
        write(
            path / BuildPaths.SIMULATIONS / experiment / f"{experiment}.html", "<html/>"
        )
    write(path / BuildPaths.SIMULATIONS / "_figures" / "Decay_fig.svg", "<svg/>")
    for version in ("0.9.0", "0.10.0", "0.2.0"):
        write(path / "release-notes" / f"{version}.md", f"# Notes {version}\n\n## A\n")
    context = ProjectContext(
        project=model,
        reference="tests.project_toy:PROJECT",
        settings=SETTINGS,
        version="0.10.0",
        python="3.14",
        pythons=("3.14", "3.15"),
        dependencies=(),
        constraints=(),
        framework_path=None,
        year=2026,
        requires_python=">=3.14",
    )
    return context, path


def adopted_ids_of(project: Any) -> list[str]:
    return list(project.adopted_fits().values())


def test_docs_pages(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    write_project_files(context, path)
    written = write_docs(context, path)
    assert pages(context, path) == PAGES
    assert {p.name for p in (path / "docs").glob("*.md")} == {
        f"{p}.md" for p in PAGE_NAMES
    }
    assert path / "README.md" in written
    nav = tomllib.loads((path / "zensical.toml").read_text(encoding="utf-8"))[
        "project"
    ]["nav"]
    in_nav = {file for entry in nav for file in entry.values()}
    assert in_nav == {f"{page}.md" for page in PAGE_NAMES}
    assert path / "zensical.toml" in written
    assert (path / "docs" / "images" / "toy_model.png").is_file()
    assert path / "docs" / "images" / "toy_model.png" in written
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    assert "images/toy_model.png" in index
    assert (
        "Doe, J. (2026). *Toy model of the decay of a substance*. Zenodo. "
        "https://doi.org/10.5281/zenodo.0000000" in index
    )
    assert index.startswith("# Toy model of the decay of a substance\n")
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert "# Toy model of the decay of a substance\n" in readme
    assert "*Toy model of the decay of a substance*" in readme
    assert "Toy PK model" not in index + readme


def test_docs_have_unix_line_endings(release: tuple[ProjectContext, Path]) -> None:
    """The pages of the release are the same on every platform."""
    context, path = release
    for written in write_docs(context, path):
        if written.suffix == ".md":
            assert b"\r" not in written.read_bytes(), written


def test_docs_replaced(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    write(path / "docs" / "stale.md", "stale")
    write_docs(context, path)
    assert not (path / "docs" / "stale.md").exists()


def test_models_links(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    write_docs(context, path)
    models = (path / "docs" / "models.md").read_text(encoding="utf-8")
    raw = SETTINGS.raw_url
    # the report of SBML4humans takes the url of the model as query parameter
    report = quote(f"{raw}models/toy.xml", safe="")
    assert f"(https://sbml4humans.de/#/report?url={report})" in models
    assert f"({raw}models/toy.xml)" in models
    assert "https://github.com/sbmlsim/toy-model/blob/main/models/toy.md" in models
    assert (
        '![toy model diagram](images/toy.png){ style="max-height: 420px; '
        'width: auto; max-width: 100%" }' in models
    )
    assert f"({raw}toy_model.omex)" in models


def test_models_link_the_archive_of_the_model(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    write(path / "a_stale.omex", b"omex")  # e.g. an ignored file of another build
    write_docs(context, path)
    models = (path / "docs" / "models.md").read_text(encoding="utf-8")
    assert "toy_model.omex" in models
    assert "a_stale.omex" not in models
    settings = dataclasses.replace(SETTINGS, archive=None)
    write_docs(dataclasses.replace(context, settings=settings), path)
    assert ".omex" not in (path / "docs" / "models.md").read_text(encoding="utf-8")


def test_simulations_links(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    write_docs(context, path)
    page = (path / "docs" / "simulations.md").read_text(encoding="utf-8")
    site = SETTINGS.site_url
    assert f"{site}simulations/index.html" in page
    assert f"{site}simulations_uncertainty/index.html" in page
    assert "## Decay\n" in page
    assert f"[Report of Decay]({site}simulations/Decay/Decay.html)" in page
    assert f"[Report of Slow]({site}simulations/Slow/Slow.html)" in page
    assert "_figures" not in page
    assert "no experiment reports" not in page


def test_simulations_show_the_figures_of_the_experiments(
    release: tuple[ProjectContext, Path],
) -> None:
    """Every SVG of an experiment is on the page, drawn by the script of its spec."""
    context, path = release
    decay = path / BuildPaths.SIMULATIONS / "Decay"
    write(decay / "Decay_Fig10.svg", "<svg/>")
    write(decay / "Decay_Fig10.spec.js", "spec")
    write(decay / "Decay_Fig2.svg", "<svg/>")
    write(decay / "Decay_Fig2.spec.js", "spec")
    write(decay / "Decay_static.svg", "<svg/>")
    written = write_docs(context, path)
    page = (path / "docs" / "simulations.md").read_text(encoding="utf-8")
    fig2 = (
        '<figure class="release-figure" data-figure="simulations/Decay/Decay_Fig2" '
        'data-figure-spec-src="simulations/Decay/Decay_Fig2.spec.js">'
        '<img src="simulations/Decay/Decay_Fig2.svg" alt="Fig2" loading="lazy">'
        "<figcaption><b>Fig2</b></figcaption></figure>"
    )
    assert fig2 in page
    # in the order of their numbers; an SVG without its spec is the image only
    assert page.index("Decay_Fig2.svg") < page.index("Decay_Fig10.svg")
    assert (
        '<figure class="release-figure"><img src="simulations/Decay/Decay_static.svg"'
        in page
    )
    assert page.count('<script src="figures.js" defer></script>') == 1
    assert path / "docs" / "figures.js" in written
    assert (path / "docs" / "figures.js").stat().st_size > 0
    style = (path / "docs" / "stylesheets" / "figures.css").read_text(encoding="utf-8")
    assert ".release-figure[data-hydrated] > img" in style


def test_simulations_show_the_legends_of_the_figures(
    release: tuple[ProjectContext, Path],
) -> None:
    """The legend of a figure, of the serialized experiment, is its caption."""
    context, path = release
    decay = path / BuildPaths.SIMULATIONS / "Decay"
    write(decay / "Decay_Fig1.svg", "<svg/>")
    write(
        decay / "Decay.json",
        json.dumps({"figures": {"Fig1": {"caption": "A [mM] over time <h>."}}}),
    )
    write_docs(context, path)
    page = (path / "docs" / "simulations.md").read_text(encoding="utf-8")
    assert "<figcaption><b>Fig1</b>: A [mM] over time &lt;h&gt;.</figcaption>" in page
    configuration = tomllib.loads((path / "zensical.toml").read_text(encoding="utf-8"))
    assert configuration["project"]["extra_css"] == ["stylesheets/figures.css"]


def test_fit_shows_the_figures_of_its_report(
    release: tuple[ProjectContext, Path],
) -> None:
    """The figures of the results of the report of a fit, the profiles by page."""
    context, path = release
    fit_id = adopted_ids(context)[0]
    plots = path / BuildPaths.FITS / fit_id / "plots"
    for stem in (
        "goodness_of_fit",
        "profiles",
        "profiles_2",
        "profile_k",
        "posterior_samples",
        "posterior_samples_2",
    ):
        write(plots / f"{stem}.svg", "<svg/>")
        write(plots / f"{stem}.spec.js", "spec")
    write(plots / "Decay_fm_x.svg", "<svg/>")
    write_docs(context, path)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    site = f"fit/{fit_id}/plots"
    assert "### Goodness of fit\n" in page
    assert "### Profile likelihood, page 1 of 2\n" in page
    assert "### Profile likelihood, page 2 of 2\n" in page
    assert f'data-figure-spec-src="{site}/profiles_2.spec.js"' in page
    assert page.index(f"{site}/goodness_of_fit.svg") < page.index(
        f"{site}/profiles.svg"
    )
    # the marginals of the samples of the posterior, after the profiles
    assert "### Posterior samples, page 2 of 2\n" in page
    assert page.index(f"{site}/profiles_2.svg") < page.index(
        f"{site}/posterior_samples.svg"
    )
    # the profile of one parameter and the figures of the mappings are in the report
    assert "profile_k" not in page
    assert "Decay_fm_x" not in page
    assert "<figcaption>Prediction against the measured data points" in page
    assert page.count('<script src="figures.js" defer></script>') == 1


def test_fit_without_an_adopted_fit_says_so_alone(
    release: tuple[ProjectContext, Path],
) -> None:
    """A model without adopted fits has a fit page of that sentence, no intro of figures."""
    context, path = release
    write_docs(without_fits(context), path)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    assert page == "# Fit\n\nThe model has no adopted fit.\n"


def test_fit_introduces_the_interactive_figures_of_its_reports(
    release: tuple[ProjectContext, Path],
) -> None:
    """The intro of the adopted fits names the interactive figures when they have some."""
    context, path = release
    intro = "The adopted fits with their parameters and the figures of their reports."
    interactive = "Every figure is interactive"
    write_docs(context, path)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    assert page.startswith(f"# Fit\n\n{intro}\n\n## ")
    assert interactive not in page
    write(
        path / BuildPaths.FITS / adopted_ids(context)[0] / "plots" / "profiles.svg",
        "<svg/>",
    )
    write_docs(context, path)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    assert page.startswith(f"# Fit\n\n{intro} {interactive}: ")
    assert "The model has no adopted fit." not in page


def test_fit_links_the_methods_report(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    fit_id = adopted_ids(context)[0]
    write(path / BuildPaths.FITS / fit_id / "report.pdf", b"%PDF")
    write_docs(context, path)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    pdf = f"[Methods report (PDF)]({SETTINGS.site_url}fit/{fit_id}/report.pdf)"
    assert pdf in page


def test_running_recreates_the_fit_reports(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    write_docs(context, path)
    page = (path / "docs" / "running.md").read_text(encoding="utf-8")
    command = "uv run python -m sbmlsim.run report specs/report.json --out"
    assert f"{command} results/report\n" in page
    assert "uv run python -m sbmlsim.run list tests.project_toy:PROJECT\n" in page
    write_docs(without_fits(context), path)
    assert "specs/report.json" not in (path / "docs" / "running.md").read_text(
        encoding="utf-8"
    )


def test_running_and_the_readme_name_the_workflow_of_simrun(
    release: tuple[ProjectContext, Path],
) -> None:
    """The analyses run as one workflow of simrun, documented in both places."""
    context, path = release
    write_docs(context, path)
    command = (
        "uv run --group simrun simrun submit specs/analysis.yaml --source model=. "
        "--local\n"
    )
    page = (path / "docs" / "running.md").read_text(encoding="utf-8")
    assert "## simrun\n" in page
    assert command in page
    assert "uv run --group simrun simrun serve --local --stop\n" in page
    assert (
        "uv run --group simrun simrun outputs <run> simulate --local --to "
        "results/simulate\n" in page
    )
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert command in readme
    assert f"({SETTINGS.site_url}running.html#simrun)" in readme
    write_docs(dataclasses.replace(context, built_steps=()), path)
    assert "simrun" not in (path / "docs" / "running.md").read_text(encoding="utf-8")
    assert "simrun" not in (path / "README.md").read_text(encoding="utf-8")


def test_without_fits_no_confidence_interval(
    release: tuple[ProjectContext, Path],
) -> None:
    """A model without adopted fits has no simulations with a confidence interval."""
    context, path = release
    write_docs(context, path)
    assert "specs/uncertainty.json" in (path / "docs" / "running.md").read_text(
        encoding="utf-8"
    )
    write_docs(without_fits(context), path)
    assert "specs/uncertainty.json" not in (path / "docs" / "running.md").read_text(
        encoding="utf-8"
    )
    page = (path / "docs" / "simulations.md").read_text(encoding="utf-8")
    assert "simulations_uncertainty" not in page
    assert f"{SETTINGS.site_url}simulations/index.html" in page


def test_fit_table(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    write_docs(context, path)
    fit_id = adopted_ids(context)[0]
    record = AdoptedRecord.load(path / fits_prefix(context.project) / fit_id)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    assert f"{SETTINGS.site_url}fit/{fit_id}/index.html" in page
    # the build wrote no methods report
    assert "report.pdf" not in page
    for pid, parameter in record.parameters.items():
        (row,) = [line for line in page.splitlines() if line.startswith(f"| `{pid}`")]
        if parameter.ci_lower is None or parameter.ci_upper is None:
            assert "open" in row
        else:
            assert f"{parameter.ci_lower:.4g}" in row


def test_fit_table_is_a_block(release: tuple[ProjectContext, Path]) -> None:
    """The table of a fit is a block of its own, after the line of its links."""
    context, path = release
    write_docs(context, path)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    assert "/index.html)\n\n| Parameter |" in page
    fit_id = adopted_ids(context)[0]
    write(path / BuildPaths.FITS / fit_id / "report.pdf", b"%PDF")
    write_docs(context, path)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    assert "/report.pdf)\n\n| Parameter |" in page


def test_fit_table_open_interval(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    fit_id = adopted_ids(context)[0]
    directory = path / fits_prefix(context.project) / fit_id
    record = AdoptedRecord.load(directory)
    pid = next(iter(record.parameters))
    profiles = directory / "identifiability.json"
    text = profiles.read_text(encoding="utf-8")
    assert pid in text
    # open the interval of the parameter at both ends
    data = json.loads(text)
    entry = data["profiles"][pid]
    for key in ("ci_lower", "ci_upper"):
        entry[key] = None
    profiles.write_text(json.dumps(data), encoding="utf-8")
    reloaded = AdoptedRecord.load(directory).parameters[pid]
    if reloaded.ci_lower is not None:
        pytest.skip("the record format keeps the interval of the profile")
    write_docs(context, path)
    page = (path / "docs" / "fit.md").read_text(encoding="utf-8")
    (row,) = [x for x in page.splitlines() if x.startswith(f"| `{pid}`")]
    assert "open - open" in row


def test_release_notes_sorted(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    write_docs(context, path)
    page = (path / "docs" / "release-notes.md").read_text(encoding="utf-8")
    order = [page.index(f"Notes {v}") for v in ("0.10.0", "0.9.0", "0.2.0")]
    assert order == sorted(order)
    assert "\n## Notes 0.10.0" in page


def badge_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("[![")]


def test_badges(release: tuple[ProjectContext, Path]) -> None:
    """The README and the documentation show the same badges at their top."""
    context, path = release
    write_docs(context, path)
    readme = (path / "README.md").read_text(encoding="utf-8")
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    badges = badge_lines(readme)
    assert badges == badge_lines(index)
    repo = "https://github.com/sbmlsim/toy-model"
    expected = [
        "[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.0000000.svg)]"
        "(https://doi.org/10.5281/zenodo.0000000)",
        "[![Release](https://img.shields.io/github/v/release/sbmlsim/toy-model)]"
        f"({repo}/releases)",
        f"[![Documentation]({repo}/actions/workflows/docs.yml/badge.svg)]"
        f"({SETTINGS.site_url})",
        f"[![CI]({repo}/actions/workflows/ci.yml/badge.svg)]"
        f"({repo}/actions/workflows/ci.yml)",
        "[![Docker](https://img.shields.io/docker/v/sbmlsim/toy?sort=semver&label=docker)]"
        "(https://hub.docker.com/r/sbmlsim/toy)",
        "[![Python](https://img.shields.io/badge/python-3.14%20%7C%203.15-blue)]"
        "(https://www.python.org)",
        "[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-blue)]"
        "(https://opensource.org/license/MIT)",
        "[![Model license: CC BY-SA 4.0]"
        "(https://img.shields.io/badge/model%20license-CC%20BY--SA%204.0-lightgrey)]"
        "(https://creativecommons.org/licenses/by-sa/4.0/)",
    ]
    assert badges == expected
    # one paragraph of badges, on top of the README and below the title of the docs
    block = "\n".join(expected) + "\n\n"
    assert readme.startswith(block)
    assert index.startswith(f"# {SETTINGS.title}\n\n{block}")


def license_lines(text: str) -> list[str]:
    section = text.split("\n## License\n\n", 1)[1]
    return section.split("\n\n", 1)[0].splitlines()


def test_no_data_license(release: tuple[ProjectContext, Path]) -> None:
    """A release without a data license names the code, the docs and the models."""
    context, path = release
    assert SETTINGS.data_license is None
    write_docs(context, path)
    for page in (path / "README.md", path / "docs" / "index.md"):
        text = page.read_text(encoding="utf-8")
        assert "data license" not in text.lower()
        assert license_lines(text) == [
            "* Source Code: [MIT](https://opensource.org/license/MIT)",
            "* Documentation: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)",
            "* Models: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)",
        ]


def test_the_data_license(release: tuple[ProjectContext, Path]) -> None:
    """A data license is the last badge and the last line of the licenses."""
    context, path = release
    settings = dataclasses.replace(SETTINGS, data_license=License.CC_BY_4_0)
    write_docs(dataclasses.replace(context, settings=settings), path)
    readme = (path / "README.md").read_text(encoding="utf-8")
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    badge = (
        "[![Data license: CC BY 4.0]"
        "(https://img.shields.io/badge/data%20license-CC%20BY%204.0-lightgrey)]"
        "(https://creativecommons.org/licenses/by/4.0/)"
    )
    line = "* Data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"
    for text in (readme, index):
        badges = badge_lines(text)
        assert badges[-1] == badge
        assert badges[-2].startswith("[![Model license: CC BY-SA 4.0]")
        lines = license_lines(text)
        assert len(lines) == 4
        assert lines[-1] == line


def test_badges_image_of_another_registry(release: tuple[ProjectContext, Path]) -> None:
    """Only an image of Docker Hub has a badge, the registry of another is unknown."""
    context, path = release
    settings = dataclasses.replace(SETTINGS, docker_image="ghcr.io/sbmlsim/toy")
    write_docs(dataclasses.replace(context, settings=settings), path)
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert "Docker" not in "\n".join(badge_lines(readme))


def test_no_doi_no_doi_badge_and_citation(
    release: tuple[ProjectContext, Path],
) -> None:
    """A model without a DOI has no DOI badge and cites no bare doi.org."""
    context, path = release
    settings = dataclasses.replace(SETTINGS, doi=None)
    write_docs(dataclasses.replace(context, settings=settings), path)
    readme = (path / "README.md").read_text(encoding="utf-8")
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    assert "DOI" not in "\n".join(badge_lines(readme))
    assert "doi.org" not in readme
    assert "doi.org" not in index
    assert "None" not in readme
    assert "None" not in index
    assert DOI_FOLLOWS in readme
    assert DOI_FOLLOWS in index


def test_readme_thin(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    write_docs(context, path)
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert SETTINGS.site_url in readme
    assert len(readme.splitlines()) < 60
    assert (
        "uv run python -m sbmlsim.run simulate specs/simulate.json --out "
        "results/simulate\n" in readme
    )
    assert "10.5281/zenodo.0000000" in readme
    assert DOI_FOLLOWS not in readme


def test_the_diagrams_of_the_models(release: tuple[ProjectContext, Path]) -> None:
    """The SVGs of the factory beside the models are shown by the README and the site."""
    context, path = release
    for name in ("toy.svg", "toy_body.svg", "pathway.svg"):
        write(path / BuildPaths.MODELS / name, "<svg/>")
    written = write_docs(context, path)
    for name in ("toy.svg", "toy_body.svg", "pathway.svg"):
        assert path / "docs" / "images" / name in written
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert "## Model\n" in readme
    assert "![model overview](figures/toy_model.png)" in readme
    assert "![toy_body](models/toy_body.svg)" in readme
    assert "![pathway](models/pathway.svg)" in readme
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    assert "![toy](images/toy.svg)" in index
    assert "![pathway](images/pathway.svg)" in index
    models = (path / "docs" / "models.md").read_text(encoding="utf-8")
    # a model shows its own diagrams (`<stem>.svg`, `<stem>_<x>.svg`), not the others
    assert '![toy](images/toy.svg){ style="width: 100%" }' in models
    assert '![toy_body](images/toy_body.svg){ style="width: 100%" }' in models
    assert "images/pathway.svg" not in models


def test_the_body_of_a_model_comes_before_its_schematic(
    release: tuple[ProjectContext, Path],
) -> None:
    """The overview of the body with the bodies first, then the compartments."""
    context, path = release
    for name in ("toy.svg", "toy_body.svg", "toy_zoom.svg"):
        write(path / BuildPaths.MODELS / name, "<svg/>")
    write_docs(context, path)
    for text, folder in (
        ((path / "README.md").read_text(encoding="utf-8"), "models"),
        ((path / "docs" / "index.md").read_text(encoding="utf-8"), "images"),
    ):
        shown = [
            text.index(f"({folder}/toy{suffix}.svg)")
            for suffix in ("_body", "", "_zoom")
        ]
        assert shown == sorted(shown)


def test_the_index_embeds_the_snippet_of_a_diagram(
    release: tuple[ProjectContext, Path],
) -> None:
    """The index shows the interactive figure, the README and models page the SVG."""
    context, path = release
    write(path / BuildPaths.MODELS / "toy_body.svg", "<svg/>")
    write(
        path / BuildPaths.MODELS / "toy_body.html",
        '<div id="pkf-toy-anatomy" class="pkf-figure">\n<svg/>\n</div>\n',
    )
    written = write_docs(context, path)
    assert path / "docs" / "images" / "toy_body.html" not in written
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    assert '<div id="pkf-toy-anatomy" class="pkf-figure">' in index
    assert "images/toy_body.svg" not in index
    # the snippet is one block of HTML: a blank line would end it in markdown
    block = index.split('<div id="pkf-toy-anatomy"', 1)[1].split("</div>", 1)[0]
    assert "\n\n" not in block
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert "![toy_body](models/toy_body.svg)" in readme
    assert "pkf-toy-anatomy" not in readme
    models = (path / "docs" / "models.md").read_text(encoding="utf-8")
    assert '![toy_body](images/toy_body.svg){ style="width: 100%" }' in models
    assert "pkf-toy-anatomy" not in models


def test_an_svg_overview_figure(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    (path / BuildPaths.FIGURES / "toy_model.png").unlink()
    write(path / BuildPaths.FIGURES / "toy_model.svg", "<svg/>")
    write_docs(context, path)
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    assert "![model overview](images/toy_model.svg)" in index
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert "![model overview](figures/toy_model.svg)" in readme


def test_no_model_section_without_figures(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    (path / BuildPaths.FIGURES / "toy_model.png").unlink()
    write_docs(context, path)
    assert "## Model\n" not in (path / "README.md").read_text(encoding="utf-8")


@pytest.mark.slow
def test_zensical_strict(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    # the app of the model, a page of the site with the app in a frame
    write(
        path / BuildPaths.MODELS / f"{context.project.name}_app.html",
        "<!doctype html><title>app</title>",
    )
    write_project_files(context, path)
    write_docs(context, path)
    result = subprocess.run(
        [zensical(), "build", "--clean", "--strict"],
        cwd=path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    site = path / "site"
    assert (site / "index.html").is_file()
    assert (site / f"{context.project.name}_app.html").is_file()
    assert 'id="model-app"' in (site / "app.html").read_text(encoding="utf-8")

    # the docs workflow copies the reports into the site, they must not
    # replace the pages of the docs
    write(path / BuildPaths.FITS / "fit1" / "index.html", "<html/>")
    for folder in (BuildPaths.SIMULATIONS, BuildPaths.FITS):
        shutil.copytree(path / folder, site / folder, dirs_exist_ok=True)
    # the figure of a model is bounded (attr_list), the overview is not
    models = (site / "models.html").read_text(encoding="utf-8")
    assert 'alt="toy model diagram"' in models
    assert "max-height: 420px" in models
    assert "max-height" not in (site / "index.html").read_text(encoding="utf-8")

    texts = [page.read_text(encoding="utf-8") for page in site.rglob("*.html")]
    assert any("Simulation report with the confidence interval" in t for t in texts)
    assert any("Fit report" in t for t in texts)


def _credibility_context(context: ProjectContext) -> ProjectContext:
    project = context.project.replace(credibility="tests.credibility_toy:CREDIBILITY")
    return dataclasses.replace(context, project=project)


def _write(path: Path, assessment: CredibilityAssessment) -> CredibilityAssessment:
    (path / BuildPaths.CREDIBILITY).mkdir(parents=True, exist_ok=True)
    assessment.to_json(path / BuildPaths.CREDIBILITY / "credibility.json")
    return assessment


def _write_credibility(
    path: Path, *, verified: bool = False, battery: Battery | None = None
) -> CredibilityAssessment:
    provenance = Provenance(
        model="credibility",
        title="Toy",
        fits=["DECAY_fit"],
        versions={"sbmlsim": "0.0.0"},
        commit="0123abc",
        dirty=False,
        date="2026-11-03T12:00:00+01:00",
    )
    fits = fit_table()
    verification = (
        verification_of(
            fits,
            factors={CHECKS["integrator"]: 1.02},
            problems=("the variant 'toy.xml' | has 1 issue",),
            battery=battery,
        )
        if verified
        else None
    )
    assessment = assess_table(
        CREDIBILITY, fits, provenance, verification, extensions=[ARMS]
    )
    return _write(path, assessment)


def _page(context: ProjectContext, path: Path) -> str:
    write_project_files(context, path)
    write_docs(context, path)
    return (path / "docs" / "credibility.md").read_text(encoding="utf-8")


def test_the_credibility_page(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    context = _credibility_context(context)
    assessment = _write_credibility(path)
    assert pages(context, path)[-2:] == (
        ("credibility", "Credibility"),
        ("release-notes", "Release notes"),
    )
    page = _page(context, path)
    assert page.startswith("# Credibility\n")
    for result in assessment.contexts:
        assert result.id in page
        assert result.verdict.label in page
        assert result.question in page
    assert f"{SETTINGS.site_url}credibility/index.html" in page
    assert "| Context of use | Title | Level | Risk | Verdict |" in page
    assert "within_2fold" in page
    assert f"{SETTINGS.site_url}credibility.html" in (path / "README.md").read_text(
        encoding="utf-8"
    )
    nav = tomllib.loads((path / "zensical.toml").read_text(encoding="utf-8"))[
        "project"
    ]["nav"]
    assert {"Credibility": "credibility.md"} in nav
    assert (
        nav.index({"Credibility": "credibility.md"}) == nav.index({"Fit": "fit.md"}) + 1
    )
    assert "\n\n\n" not in page


def test_the_credibility_page_shows_the_domain(
    release: tuple[ProjectContext, Path],
) -> None:
    """The claimed coverage, the statement and what decides a verdict."""
    context, path = release
    context = _credibility_context(context)
    assessment = _write_credibility(path)
    page = _page(context, path)
    assert "| Context of use | Title | Level | Risk | Verdict | Decided on |" in page
    assert (
        "| `describe` | Describe the decay | C1 | low | supported | calibration |"
        in page
    )
    dose = page[page.index("## dose") : page.index("## renal")]
    assert "| Field | Value | Coverage | Points |" in dose
    claimed = [e for e in assessment.coverage if e.context == "dose" and e.claimed]
    assert claimed
    for entry in claimed:
        assert entry.coverage is not None
        line = (
            f"| `{entry.field}` | `{entry.value}` | {entry.coverage.value} "
            f"| {entry.n_points} |"
        )
        assert line in dose
    renal = page[page.index("## renal") :]
    assert "| Quantity of interest | Description | Kind | Coverage | Points |" in renal
    assert "| `[A]` | the concentration of A | absolute |" in renal


def test_the_credibility_page_names_the_rules_of_an_extension(
    release: tuple[ProjectContext, Path],
) -> None:
    """A rule of an evidence extension is a row of the acceptance with its name."""
    context, path = release
    context = _credibility_context(context)
    _write_credibility(path)
    record = path / BuildPaths.CREDIBILITY / "credibility.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    rule = {"name": "pairs", "value": 2.0, "limit": ">= 1", "met": True}
    data["contexts"][0]["acceptance"].append({**rule, "extension": "arms"})
    record.write_text(json.dumps(data), encoding="utf-8")
    page = _page(context, path)
    assert "| `pairs` (arms) | 2 | >= 1 | yes |" in page


def test_the_credibility_page_shows_the_verification(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    context = _credibility_context(context)
    _write_credibility(path, verified=True)
    page = _page(context, path)
    dose = page[page.index("## dose") : page.index("## renal")]
    assert "| Verification | Factor | Points | Largest difference | Result |" in dose
    assert "| tolerances | `discretization_error` |" in dose
    assert "| second integration method | `numerical_solver_error` |" in dose
    assert "0.02 | failed |" in dose
    assert (
        "| setup of the simulations | `use_error` | 10 |  | failed: the variant "
        "'toy.xml' \\| has 1 issue |" in dose
    )
    assert "not verified" in page
    assert "## Battery of the variants" not in page


def test_the_credibility_page_shows_the_battery(
    release: tuple[ProjectContext, Path],
) -> None:
    """The battery is a section of its own, not rows of every context."""
    context, path = release
    context = _credibility_context(context)
    _write_credibility(path, verified=True, battery=battery_of(CHECKS["steady_state"]))
    page = _page(context, path)
    contexts, battery = page.split("## Battery of the variants")
    assert "non-negativity" not in contexts
    assert "| Check | Factor | Cases | Largest deviation | Result |" in battery
    assert "| steady state | `numerical_code_verification` | 4 | 1e-09 | " in battery
    assert "failed: broken |" in battery
    assert "not applicable: The check plausibility. |" in battery


def test_the_credibility_page_escapes_a_table_cell(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    context = _credibility_context(context)
    assessment = _write_credibility(path)
    piped = dataclasses.replace(
        assessment,
        contexts=[
            dataclasses.replace(assessment.contexts[0], title="Decay | elimination")
        ],
    )
    _write(path, piped)
    assert "| Decay \\| elimination |" in _page(context, path)


def test_no_credibility_page_without_a_record(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    write_project_files(context, path)
    assert "credibility" not in [page for page, _ in pages(context, path)]
    write_docs(context, path)
    assert not (path / "docs" / "credibility.md").exists()
    assert "credibility" not in (path / "README.md").read_text(encoding="utf-8").lower()
    assert (
        "credibility"
        not in (path / "zensical.toml").read_text(encoding="utf-8").lower()
    )


class Hook(ReleaseHook):
    """A framework: the evidence of its extension, a page and its templates."""

    def __init__(self, templates: Path) -> None:
        self.directory = templates

    def templates(self) -> list[Path]:
        return [self.directory]

    def pages(self, context: ProjectContext) -> list[tuple[str, str]]:
        return [("library", "The library")]

    def values(self, context: ProjectContext, release_path: Path) -> dict[str, Any]:
        return {"library": "the substances of the library"}

    def credibility(
        self, assessment: Assessment, data: dict[str, Any]
    ) -> dict[str, Any]:
        data["studies"] = ["StudyA", "StudyB"]
        for entry, result in zip(data["contexts"], assessment.contexts, strict=True):
            entry["pairs"] = len((result.section("arms") or {}).get("pairs", ()))
        return data


def test_the_release_hook_adds_to_the_site(
    release: tuple[ProjectContext, Path], tmp_path: Path
) -> None:
    """A hook adds pages, values and the parts of the credibility page."""
    context, path = release
    templates = tmp_path / "templates" / "docs"
    templates.mkdir(parents=True)
    (templates / "library.md.j2").write_text(
        "# Library\n\n{{ library }}\n", encoding="utf-8"
    )
    (templates / "credibility-context.md.j2").write_text(
        "{{ context.pairs }} pairs of arms of `{{ context.id }}`.\n\n", encoding="utf-8"
    )
    (templates / "credibility-sections.md.j2").write_text(
        '## Study data\n\n{{ credibility.studies | join(", ") }}\n\n', encoding="utf-8"
    )
    context = dataclasses.replace(
        _credibility_context(context), hook=Hook(tmp_path / "templates")
    )
    _write_credibility(path)
    assert [page for page, _ in pages(context, path)][-3:] == [
        "credibility",
        "library",
        "release-notes",
    ]
    page = _page(context, path)
    assert "pairs of arms of `renal`." in page
    assert "## Study data\n\nStudyA, StudyB\n" in page
    library = (path / "docs" / "library.md").read_text(encoding="utf-8")
    assert library == "# Library\n\nthe substances of the library\n"
    nav = tomllib.loads((path / "zensical.toml").read_text(encoding="utf-8"))[
        "project"
    ]["nav"]
    assert {"The library": "library.md"} in nav


def test_the_credibility_page_shows_the_parameter_uncertainty(
    release: tuple[ProjectContext, Path],
) -> None:
    from tests.credibility.test_assessment_analyses import _propagation

    context, path = release
    context = _credibility_context(context)
    assessment = assess_table(
        CREDIBILITY, fit_table(), PROVENANCE, propagation=_propagation(0.01)
    )
    _write(path, assessment)
    page = _page(context, path)
    dose = page[page.index("## dose") : page.index("## renal")]
    assert "Parameter uncertainty, the adopted fits at 256 draws" in dose
    assert "| `GMFE` | <= 1.5 | 1 | accepted |" in dose
    assert "| `GMFE` (rule) | `DECAY.k` " in dose
    assert "\n\n\n" not in page


def test_the_credibility_page_shows_the_variability(
    release: tuple[ProjectContext, Path],
) -> None:
    from tests.credibility.test_variability import _checks

    context, path = release
    context = _credibility_context(context)
    assessment = assess_table(
        CREDIBILITY, fit_table(), PROVENANCE, variability=_checks(0.5)
    )
    _write(path, assessment)
    page = _page(context, path)
    dose = page[page.index("## dose") : page.index("## renal")]
    assert (
        "Variability, the visual predictive check of the decisive points with the "
        "variability of the subjects (`k` LogNormal(cv=0.2)), 16 subjects at the "
        "adopted parameters:"
    ) in dose
    assert "| narrow |" in dose
    assert "| `[A]` |" in dose
    assert "\n\n\n" not in page


def test_the_hook_adds_after_the_acceptance_of_a_context(
    release: tuple[ProjectContext, Path], tmp_path: Path
) -> None:
    """The part of the acceptance follows the acceptance table of every context."""
    context, path = release
    templates = tmp_path / "templates" / "docs"
    templates.mkdir(parents=True)
    (templates / "library.md.j2").write_text("# Library\n", encoding="utf-8")
    (templates / "credibility-acceptance.md.j2").write_text(
        "| Ratio of `{{ context.id }}` |\n| --- |\n\n", encoding="utf-8"
    )
    context = dataclasses.replace(
        _credibility_context(context), hook=Hook(tmp_path / "templates")
    )
    _write_credibility(path)
    page = _page(context, path)
    dose = page[page.index("## dose") : page.index("## renal")]
    acceptance = dose.index("| Acceptance criterion |")
    ratio = dose.index("| Ratio of `dose` |")
    assert acceptance < ratio
    assert "| yes |\n\n| Ratio of `dose` |" in dose


def test_the_hook_adds_between_the_uncertainty_and_the_variability(
    release: tuple[ProjectContext, Path], tmp_path: Path
) -> None:
    """The part of the uncertainty follows the parameter uncertainty of a context."""
    from tests.credibility.test_assessment_analyses import _propagation
    from tests.credibility.test_variability import _checks

    context, path = release
    templates = tmp_path / "templates" / "docs"
    templates.mkdir(parents=True)
    (templates / "library.md.j2").write_text("# Library\n", encoding="utf-8")
    (templates / "credibility-uncertainty.md.j2").write_text(
        "| Inputs of `{{ context.id }}` |\n| --- |\n\n", encoding="utf-8"
    )
    context = dataclasses.replace(
        _credibility_context(context), hook=Hook(tmp_path / "templates")
    )
    assessment = assess_table(
        CREDIBILITY,
        fit_table(),
        PROVENANCE,
        propagation=_propagation(0.01),
        variability=_checks(0.5),
    )
    _write(path, assessment)
    page = _page(context, path)
    dose = page[page.index("## dose") : page.index("## renal")]
    uncertainty = dose.index("Parameter uncertainty, the adopted fits")
    inputs = dose.index("| Inputs of `dose` |")
    variability = dose.index("Variability, the visual predictive check")
    assert uncertainty < inputs < variability
    assert "\n\n\n" not in page


def test_the_citation_of_a_release_is_the_one_of_its_settings(
    release: tuple[ProjectContext, Path],
) -> None:
    """The README and the docs carry `ReleaseSettings.citation`, which an app shows."""
    context, path = release
    settings = dataclasses.replace(
        context.settings,
        authors=(
            Author("Myshkina, Mariia"),
            Author("Chang, Lin"),
            Author("König, Matthias"),
        ),
    )
    context = dataclasses.replace(context, settings=settings)
    write_project_files(context, path)
    write_docs(context, path)
    expected = settings.citation(context.year)
    assert expected == (
        "Myshkina, M., Chang, L. & König, M. (2026). *Toy model of the decay of a "
        "substance*. Zenodo. https://doi.org/10.5281/zenodo.0000000"
    )
    readme = (path / "README.md").read_text(encoding="utf-8")
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    assert f"> {expected}" in readme
    assert f"> {expected}" in index
    # the plain text of the footer of an app is the same citation
    assert settings.citation(context.year, markdown=False) == expected.replace("*", "")


def test_the_app_of_the_model_is_a_page_of_the_site(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    app = f"{context.project.name}_app.html"
    write(path / BuildPaths.MODELS / app, "<!doctype html><title>app</title>")
    write_project_files(context, path)
    written = write_docs(context, path)
    assert pages(context, path)[:2] == (PAGES[0], ("app", "App"))
    assert (
        (path / "docs" / app).read_text(encoding="utf-8").endswith("<title>app</title>")
    )
    page = (path / "docs" / "app.md").read_text(encoding="utf-8")
    assert f'<iframe id="model-app" src="{app}"' in page
    assert f"[open it in its own window]({app})" in page
    assert path / "docs" / "app.md" in written
    assert path / "docs" / app in written
    nav = tomllib.loads((path / "zensical.toml").read_text(encoding="utf-8"))
    assert {"App": "app.md"} in nav["project"]["nav"]
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert f"{context.settings.site_url}{app}" in readme
    assert "Open the app" in readme
    assert readme.index("Open the app") < readme.index("Documentation: <")


def test_no_app_page_without_an_app(release: tuple[ProjectContext, Path]) -> None:
    context, path = release
    write_docs(context, path)
    assert pages(context, path) == PAGES
    assert not (path / "docs" / "app.md").exists()
    readme = (path / "README.md").read_text(encoding="utf-8")
    assert "Open the app" not in readme
    assert "_app.html" not in readme


def test_the_index_links_the_app(release: tuple[ProjectContext, Path]) -> None:
    """The index links the app and its page, only the page of the app embeds it."""
    context, path = release
    app = f"{context.project.name}_app.html"
    write(path / BuildPaths.MODELS / app, "<!doctype html><title>app</title>")
    write_project_files(context, path)
    write_docs(context, path)
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    assert "iframe" not in index
    assert f"[Open the app of the model]({app})" in index
    assert "(app.md)" in index
    # the description, the link of the app, the figure
    assert (
        index.index(context.settings.description)
        < index.index(f"]({app})")
        < index.index("![model overview]")
    )
    page = (path / "docs" / "app.md").read_text(encoding="utf-8")
    assert page.count('<iframe id="model-app"') == 1


def test_the_index_is_unchanged_without_an_app(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    write_docs(context, path)
    index = (path / "docs" / "index.md").read_text(encoding="utf-8")
    assert "iframe" not in index
    assert "app.md" not in index
    assert "model-app" not in index


def test_the_embed_measures_the_body_of_the_app() -> None:
    root = Path(__file__).parents[2] / "src/sbmlsim/resources/release/docs"
    partial = (root / "app.md.j2").read_text(encoding="utf-8")
    # the document element of a framed page is as high as the frame itself
    assert "contentDocument?.body" in partial
    assert "documentElement" not in partial
    assert "if (page)" in partial


PAPER = FigurePage(action="rates", folder="paper", title="Paper figures")


def with_paper(context: ProjectContext) -> ProjectContext:
    """The release with the page of the figures of a paper."""
    settings = dataclasses.replace(context.settings, figure_pages=(PAPER,))
    project = context.project.replace(release=settings)
    return dataclasses.replace(context, project=project, settings=settings)


def test_a_page_of_figures_follows_the_fit(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    names = [page for page, _ in pages(with_paper(context), path)]
    assert names[names.index("fit") + 1] == "paper"
    assert ("paper", "Paper figures") in pages(with_paper(context), path)


def test_a_page_of_figures_shows_the_figures_of_its_folder(
    release: tuple[ProjectContext, Path],
) -> None:
    """The SVGs of the folder are interactive figures, a page without one a link."""
    context, path = release
    context = with_paper(context)
    paper = path / "paper"
    write(paper / "index.html", "<title>The index</title>")
    write(
        paper / "Fig1_model.html",
        "<title>Figure 1: the model</title><figcaption><p>The body.</p></figcaption>",
    )
    for stem in ("Fig2_dose", "Fig10_last"):
        write(
            paper / f"{stem}.html",
            f"<title>Figure of {stem}</title><figcaption>Caption of {stem}"
            "</figcaption>",
        )
        write(paper / f"{stem}.svg", "<svg/>")
        write(paper / f"{stem}.spec.js", "spec")
    write_docs(context, path)
    page = (path / "docs" / "paper.md").read_text(encoding="utf-8")
    site = SETTINGS.site_url
    assert page.startswith("# Paper figures\n")
    assert f"[Paper figures]({site}paper/index.html)" in page
    assert "## Figure 1: the model\n" in page
    assert f"[Open the page of the figure]({site}paper/Fig1_model.html)" in page
    assert f"[Open the figure]({site}paper/Fig2_dose.html)" in page
    assert 'data-figure-spec-src="paper/Fig2_dose.spec.js"' in page
    assert "<figcaption>Caption of Fig2_dose</figcaption></figure>" in page
    assert "<figcaption><p>The body.</p></figcaption>" in page
    assert '<img src="paper/Fig2_dose.svg" alt="Figure of Fig2_dose"' in page
    assert (
        page.index("Figure 1: the model")
        < page.index("Fig2_dose.svg")
        < page.index("Fig10_last.svg")
    )
    assert "The index" not in page
    assert page.count('<script src="figures.js" defer></script>') == 1
    configuration = tomllib.loads((path / "zensical.toml").read_text(encoding="utf-8"))
    assert {"Paper figures": "paper.md"} in configuration["project"]["nav"]


def test_the_docs_workflow_copies_the_folder_of_a_page_of_figures(
    release: tuple[ProjectContext, Path],
) -> None:
    context, path = release
    write_project_files(with_paper(context), path)
    workflow = (path / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    assert (
        "for folder in simulations simulations_uncertainty fit credibility paper;"
        in (workflow)
    )
