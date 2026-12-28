"""The documentation site and the README of a release repository.

The pages of the Zensical site (`docs/`), its configuration `zensical.toml`
and the thin `README.md` are rendered from the templates in
`sbmlsim/resources/release/docs` and `sbmlsim/resources/release` (and the ones of
the release hook of the project) with the content of the built release
repository: the models, the experiment reports, the records of the adopted fits
and the assessment of the credibility. The reports themselves are copied into
the site by the docs workflow and are linked by the URL of the site.

The pages of the simulations, of the fits and of the figures of an action
(`sbmlsim.release.settings.FigurePage`, e.g. the figures of a manuscript) show
the figures of the reports and of the action as interactive SVGs, see
`FigureEntry`: the page holds the image of a figure and the script of its spec
beside it in the folder of the report, which the script of the figures of the
site (`FIGURE_SCRIPT`, written into `docs`) draws again as an interactive SVG
when it comes near the viewport.
"""

from __future__ import annotations

import html
import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final, cast
from urllib.parse import quote

from sbmlsim.credibility.assessment import CredibilityAssessment
from sbmlsim.credibility.verification import PREDICTION_CHECKS, check_of
from sbmlsim.fit.records import AdoptedRecord
from sbmlsim.licenses import License
from sbmlsim.release.build import BuildPaths, app_name, is_experiment_folder
from sbmlsim.release.notes import NOTES_DIR, fits_prefix, version_key
from sbmlsim.release.project import ProjectContext, render
from sbmlsim.release.settings import FigurePage
from sbmlsim.release.source import ReleaseError
from sbmlsim.report.figures import (
    FIGURE_SCRIPT,
    SPEC_SCRIPT_SUFFIX,
    write_figure_script,
)

__all__ = [
    "DIAGRAM_ORDER",
    "PAGES",
    "Badge",
    "Diagram",
    "ExperimentEntry",
    "FigureEntry",
    "FigurePageEntry",
    "FitEntry",
    "FitRow",
    "ModelEntry",
    "badges",
    "citation",
    "pages",
    "write_docs",
]

PAGES: tuple[tuple[str, str], ...] = (
    ("index", "Home"),
    ("running", "Running the model"),
    ("models", "Models"),
    ("simulations", "Simulations"),
    ("fit", "Fit"),
    ("release-notes", "Release notes"),
)
"""The pages of the site with their titles, the entries of its navigation.

The page `credibility` of a model with an assessment of its contexts of use
and the pages of the release hook come before `release-notes`, see `pages`.
"""
_CREDIBILITY = ("credibility", "Credibility")
#: the page of the app of the model, after the home page
_APP = ("app", "App")

#: the diagrams of a model in the order the README and the index show them, by
#: the suffix of the name of the diagram after the stem of its model: the
#: overview of the body with the bodies first (`<model>_body.svg` of the PBPK
#: library of pkpdsim, `<model>_anatomy.svg` of its machine perfusion
#: library), then the schematic of the compartments (`<model>.svg`); a diagram
#: with another suffix follows them, in the order of its name
DIAGRAM_ORDER: tuple[str, ...] = ("_body", "_anatomy", "")

_IMAGES = "images"
#: the style of the figures of the pages, see the module
_FIGURE_STYLE = "stylesheets/figures.css"
_HEADING = re.compile(r"^(#+ )", re.MULTILINE)
_VERSION = re.compile(r"^\d+(\.\d+)*$")


@dataclass(frozen=True)
class ModelEntry:
    """A model of the release repository as the models page shows it.

    Attributes:
        stem: the name of the model file without extension.
        file: the file name of the SBML model.
        equations: if the model has an equations file.
        figures: the names of its figures in the images of the site: the
            figure `figures/<stem>.png` and its diagrams (`Diagram`).
    """

    stem: str
    file: str
    equations: bool
    figures: tuple[str, ...]


@dataclass(frozen=True)
class Diagram:
    """A diagram of a model, an SVG which the factory writes beside the models.

    The factory of a model can draw its models next to them, e.g. the anatomy
    `<stem>_body.svg` and the schematic `<stem>.svg` of a model of the PBPK
    library of pkpdsim, and beside each the snippet of its interactive figure,
    `<stem>_body.html` and `<stem>.html`. The release copies them into
    `models`, the README shows the SVG from there, the models page of the site
    from its images and the index embeds the snippet where there is one.

    Attributes:
        file: the file name of the diagram in `models` and in the images.
        model: the stem of the model it belongs to, the longest stem of a
            model which is its name or the start of its name followed by `_`;
            None if it belongs to no model.
        snippet: the HTML of the interactive snippet beside it,
            `<stem>.html` of the models; None without one.
    """

    file: str
    model: str | None
    snippet: str | None = None


@dataclass(frozen=True)
class FitRow:
    """A fitted parameter as the fit page shows it."""

    pid: str
    value: str
    unit: str
    interval: str
    identifiability: str


@dataclass(frozen=True)
class FigureEntry:
    """A figure of a report or of an action as a page of the site shows it.

    An SVG of a folder of the release with the script of its spec beside it
    (`<stem>.spec.js`), which the script of the figures of the site draws as
    an interactive SVG; an SVG without its spec is shown as the image, a
    figure without an SVG is the link to its page.

    Attributes:
        title: the heading of the figure.
        src: the SVG, relative to the root of the site; None for a figure
            which is a page only.
        spec_src: the script of its spec, relative to the root of the site;
            None without one.
        caption: the text below the figure, empty without one.
        link: the page of the figure, relative to the root of the site; None
            without one.
    """

    title: str
    src: str | None
    spec_src: str | None = None
    caption: str = ""
    link: str | None = None


@dataclass(frozen=True)
class ExperimentEntry:
    """An experiment of the simulation report as the simulations page shows it."""

    id: str
    figures: tuple[FigureEntry, ...]


@dataclass(frozen=True)
class FigurePageEntry:
    """A page of the figures of an action, see `FigurePage`.

    Attributes:
        folder: the folder of the figures in the release and in the site.
        title: the title of the page.
        figures: the figures of the folder, see `_figure_pages`.
    """

    folder: str
    title: str
    figures: tuple[FigureEntry, ...]


@dataclass(frozen=True)
class FitEntry:
    """An adopted fit as the fit page shows it."""

    id: str
    rows: list[FitRow]
    #: the build wrote the methods report of the fit, `fit/<fit id>/report.pdf`
    pdf: bool = False
    #: the figures of the results of its report, `FIGURES` of the document
    figures: tuple[FigureEntry, ...] = ()


@dataclass(frozen=True)
class Badge:
    """A badge of the README and of the documentation, an image with a link."""

    label: str
    image: str
    link: str


def _shield(label: str, message: str, color: str) -> str:
    """Get the URL of a static badge of shields.io."""

    def escape(text: str) -> str:
        return quote(text.replace("-", "--").replace("_", "__"), safe="")

    return f"https://img.shields.io/badge/{escape(label)}-{escape(message)}-{color}"


def _on_docker_hub(image: str) -> bool:
    """Check whether an image is one of Docker Hub, `owner/name` without a registry."""
    first, _, rest = image.partition("/")
    return bool(rest) and not ("." in first or ":" in first or first == "localhost")


def badges(context: ProjectContext) -> list[Badge]:
    """Get the badges of the release, shown at the top of the README and the docs.

    Args:
        context: the project context.

    Returns:
        The DOI (none without one), the latest release, the documentation (the status of its
        workflow, linked to the site), the tests, the Docker image (an image of
        Docker Hub only), the Python versions and the licenses of the parts
        of the release which have a badge (`ReleaseSettings.licenses`: the
        code, the models and, with a data license, the data).
    """
    settings = context.settings
    repository = f"https://github.com/{settings.repository}"
    workflows = f"{repository}/actions/workflows"
    image = settings.docker_image
    doi = settings.doi_url
    return [
        *(
            [
                Badge(
                    "DOI",
                    f"https://zenodo.org/badge/DOI/{(settings.doi or '').strip()}.svg",
                    doi,
                )
            ]
            if doi is not None
            else []
        ),
        Badge(
            "Release",
            f"https://img.shields.io/github/v/release/{settings.repository}",
            f"{repository}/releases",
        ),
        Badge("Documentation", f"{workflows}/docs.yml/badge.svg", settings.site_url),
        Badge("CI", f"{workflows}/ci.yml/badge.svg", f"{workflows}/ci.yml"),
        *(
            [
                Badge(
                    "Docker",
                    f"https://img.shields.io/docker/v/{image}?sort=semver&label=docker",
                    f"https://hub.docker.com/r/{image}",
                )
            ]
            if _on_docker_hub(image)
            else []
        ),
        Badge(
            "Python",
            _shield("python", " | ".join(context.pythons), "blue"),
            "https://www.python.org",
        ),
        *(
            _license_badge(part.badge, part.license)
            for part in settings.licenses
            if part.badge is not None
        ),
    ]


def _license_badge(what: str, license: License) -> Badge:
    """Get the badge of a license, e.g. `Data license: CC BY 4.0`.

    The license of software (MIT) is blue, a Creative Commons license grey.
    """
    color = "blue" if license is License.MIT else "lightgrey"
    return Badge(
        f"{what} license: {license.label}",
        _shield(f"{what.lower()} license", license.label, color),
        license.url,
    )


def citation(context: ProjectContext) -> str:
    """Get the citation of the release.

    Args:
        context: the project context.

    Returns:
        The authors, the year, the title and the DOI of the Zenodo record, see
        `sbmlsim.release.settings.ReleaseSettings.citation`.
    """
    return context.settings.citation(context.year)


#: what the README and the docs of a release without a DOI say instead, the
#: first release of a repository, whose concept DOI Zenodo assigns with it
DOI_FOLLOWS: Final = "The DOI follows with the Zenodo record of this first release."


def doi_note(context: ProjectContext) -> str | None:
    """Get the note of a release without a DOI, `None` for one with a DOI.

    Only the first release of a repository is made without a DOI (see
    `sbmlsim.release.workflow.check_doi`), so the note says that the DOI
    follows with the Zenodo record of this release (`DOI_FOLLOWS`).
    """
    return None if context.settings.has_doi else DOI_FOLLOWS


def _number(value: float | None) -> str:
    return "open" if value is None else f"{value:.4g}"


def _fit_entries(context: ProjectContext, release_path: Path) -> list[FitEntry]:
    """Read the records of the adopted fits from the exported package."""
    fit_ids = _adopted_ids(context)
    if not fit_ids:
        return []
    directory = release_path / fits_prefix(context.project)
    entries = []
    for fit_id in fit_ids:
        try:
            record = AdoptedRecord.load(directory / fit_id)
        except (FileNotFoundError, ValueError) as err:
            raise ReleaseError(
                f"The adopted fit '{fit_id}' has no readable record: {err}"
            ) from err
        rows = [
            FitRow(
                pid=pid,
                value=_number(p.value),
                unit=p.unit or "-",
                # a fit which did not converge has no interval (#946)
                interval=(
                    "-"
                    if p.not_converged
                    else f"{_number(p.ci_lower)} - {_number(p.ci_upper)}"
                ),
                identifiability=str(p.identifiability or "-"),
            )
            for pid, p in sorted(record.parameters.items())
        ]
        pdf = (release_path / BuildPaths.FITS / fit_id / "report.pdf").is_file()
        figures = _fit_figures(release_path, fit_id)
        entries.append(FitEntry(fit_id, rows, pdf=pdf, figures=figures))
    return entries


_DIGITS = re.compile(r"(\d+)")
#: the figures of the report of a fit of several pages, `profiles`,
#: `profiles_2`, ..., by their key
_PAGED: Final = {
    key: re.compile(rf"^{key}(_\d+)?$") for key in ("profiles", "posterior_samples")
}
_TITLE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_CAPTION = re.compile(r"<figcaption>(.*?)</figcaption>", re.IGNORECASE | re.DOTALL)
#: the headings of the figures of the report of a fit, by their key
_FIT_TITLES: Final = {
    "traces": "Traces of the optimizers",
    "waterfall": "Waterfall",
    "goodness_of_fit": "Goodness of fit",
    "bland_altman": "Bland-Altman",
    "profiles": "Profile likelihood",
    "posterior_samples": "Posterior samples",
}


def _natural(name: str) -> tuple[Any, ...]:
    """Sort names with their numbers by value, `Fig2` before `Fig10`."""
    return tuple(
        int(part) if part.isdigit() else part.lower() for part in _DIGITS.split(name)
    )


def _figure(
    folder: Path,
    site: str,
    stem: str,
    title: str,
    caption: str = "",
    link: str | None = None,
) -> FigureEntry | None:
    """Get the figure `<stem>.svg` of a folder of the release, None without it.

    Args:
        folder: the folder of the release with the figure.
        site: the path of the folder in the site, e.g. `simulations/<exp>`.
        stem: the name of the figure without its suffix.
        title: the heading of the figure.
        caption: the text below the figure.
        link: the page of the figure in the site.
    """
    if not (folder / f"{stem}.svg").is_file():
        return None
    spec = f"{stem}{SPEC_SCRIPT_SUFFIX}"
    return FigureEntry(
        title=title,
        src=f"{site}/{stem}.svg",
        spec_src=f"{site}/{spec}" if (folder / spec).is_file() else None,
        caption=caption,
        link=link,
    )


def _fit_figures(release_path: Path, fit_id: str) -> tuple[FigureEntry, ...]:
    """Get the figures of the results of the report of an adopted fit.

    The figures of `sbmlsim.fit.report_document.FIGURES` and then the marginals
    of the samples of the posterior, whose SVG the report wrote into `plots`,
    the figures of the profiles and of the marginals with all their pages
    (`profiles`, `profiles_2`, ...), with the captions of the report.
    """
    from sbmlsim.fit.report import FitReport
    from sbmlsim.fit.report_document import FIGURES

    plots = release_path / BuildPaths.FITS / fit_id / "plots"
    site = f"{BuildPaths.FITS}/{fit_id}/plots"
    figures: list[FigureEntry] = []
    for key in (*FIGURES, "posterior_samples"):
        paged = _PAGED.get(key)
        stems = (
            sorted(
                (
                    path.stem
                    for path in plots.glob(f"{key}*.svg")
                    if paged.match(path.stem)
                ),
                key=_natural,
            )
            if paged
            else [key]
        )
        caption = FitReport.PLOT_CAPTIONS.get(key, "")
        for page, stem in enumerate(stems, start=1):
            title = _FIT_TITLES.get(key, key.replace("_", " ").capitalize())
            if len(stems) > 1:
                title = f"{title}, page {page} of {len(stems)}"
            figure = _figure(plots, site, stem, title, f"{caption}." if caption else "")
            if figure is not None:
                figures.append(figure)
    return tuple(figures)


def _figure_legends(path: Path) -> dict[str, str]:
    """Get the legends of the figures of a serialized experiment by their keys.

    Empty for an experiment without its file or without figures, a figure
    without a legend has none.
    """
    if not path.is_file():
        return {}
    figures = json.loads(path.read_text(encoding="utf-8")).get("figures") or {}
    return {
        key: figure["caption"]
        for key, figure in figures.items()
        if isinstance(figure, dict) and figure.get("caption")
    }


def _experiment_entries(release_path: Path) -> list[ExperimentEntry]:
    """Get the figures of every experiment of the simulation report.

    The SVGs of the folder of an experiment, `<experiment>_<figure>.svg`, by
    the name of the figure, with the name and the legend of the figure
    (`Figure.caption_text`) from the serialized experiment `<experiment>.json`
    as caption.
    """
    entries = []
    for exp_id in _experiments(release_path):
        folder = release_path / BuildPaths.SIMULATIONS / exp_id
        site = f"{BuildPaths.SIMULATIONS}/{exp_id}"
        legends = _figure_legends(folder / f"{exp_id}.json")
        figures = []
        for path in sorted(folder.glob("*.svg"), key=lambda p: _natural(p.stem)):
            name = path.stem.removeprefix(f"{exp_id}_")
            caption = f"<b>{html.escape(name)}</b>"
            if legends.get(name):
                caption += f": {html.escape(legends[name])}"
            figure = _figure(
                folder,
                site,
                path.stem,
                name,
                caption=caption,
                link=f"{site}/{exp_id}.html",
            )
            if figure is not None:
                figures.append(figure)
        entries.append(ExperimentEntry(exp_id, tuple(figures)))
    return entries


def _page_title(path: Path) -> tuple[str, str]:
    """Get the title and the caption of the figure of a page of HTML.

    Returns:
        The title of the page, its name without one, and the HTML of its
        first `figcaption`, empty without one.
    """
    text = path.read_text(encoding="utf-8")
    title = _TITLE.search(text)
    caption = _CAPTION.search(text)
    return (
        " ".join(title.group(1).split()) if title else path.stem,
        caption.group(1).strip() if caption else "",
    )


def _figure_pages(
    pages: Sequence[FigurePage], release_path: Path
) -> list[FigurePageEntry]:
    """Get the pages of the figures of the actions of a release.

    A figure is an SVG of the folder of the page or a page of the folder
    without an SVG of its own (a figure of HTML snippets), in the order of
    their names, with the title and the caption of the page of the same name
    (`<stem>.html`) where there is one; the index of the folder is no figure.
    """
    entries = []
    for page in pages:
        folder = release_path / page.folder
        if not folder.is_dir():
            continue
        stems = {path.stem for path in folder.glob("*.svg")} | {
            path.stem for path in folder.glob("*.html") if path.name != "index.html"
        }
        figures = []
        for stem in sorted(stems, key=_natural):
            html = folder / f"{stem}.html"
            title, caption = _page_title(html) if html.is_file() else (stem, "")
            link = f"{page.folder}/{html.name}" if html.is_file() else None
            figure = _figure(folder, page.folder, stem, title, caption, link)
            figures.append(
                figure or FigureEntry(title, None, caption=caption, link=link)
            )
        entries.append(FigurePageEntry(page.folder, page.title, tuple(figures)))
    return entries


def _adopted_ids(context: ProjectContext) -> list[str]:
    """Get the ids of the adopted fits of the project of a release."""
    try:
        return list(context.project.adopted_fits().values())
    except ValueError as err:
        raise ReleaseError(str(err)) from err


def pages(context: ProjectContext, release_path: Path) -> tuple[tuple[str, str], ...]:
    """Get the pages of the site of a release with their titles.

    Args:
        context: the project context.
        release_path: the folder of the release repository.

    Returns:
        `PAGES`, with `app` after `index` if the factory wrote the app of
        the model (`app_name`), the pages of the figures of the release
        settings (`ReleaseSettings.figure_pages`) after `fit`, with
        `credibility` if the release has the
        record of the assessment of the contexts of use and then the pages of
        the release hook (`ReleaseHook.pages`) before `release-notes`.
    """
    base = PAGES
    if app_name(context, release_path) is not None:
        base = (PAGES[0], _APP, *PAGES[1:])
    figure_pages = tuple(
        (page.folder, page.title) for page in context.settings.figure_pages
    )
    if figure_pages:
        index = [page for page, _ in base].index("fit") + 1
        base = (*base[:index], *figure_pages, *base[index:])
    added = []
    if _credibility_file(release_path).is_file():
        added.append(_CREDIBILITY)
    added.extend(context.hook.pages(context))
    index = [page for page, _ in base].index("release-notes")
    return (*base[:index], *added, *base[index:])


def _app(context: ProjectContext, release_path: Path, docs: Path) -> str | None:
    """Copy the app of the model into the site, its file name there; None without."""
    name = app_name(context, release_path)
    if name is None:
        return None
    shutil.copy2(release_path / BuildPaths.MODELS / name, docs / name)
    return name


def _credibility_file(release_path: Path) -> Path:
    return release_path / BuildPaths.CREDIBILITY / "credibility.json"


def _credibility(context: ProjectContext, release_path: Path) -> dict[str, Any] | None:
    """Read the assessment of the contexts of use as the page shows it.

    Returns:
        The assessment as plain data with, for every context, the verdict in words
        (`verdict_label`), the role of the evidence which decides it
        (`decided_on`), the coverage of its claimed values (`coverage`), its
        rules of acceptance, those of an evidence extension with the name of
        the extension in `extension`, and its checks of the predictions with
        their names (`label`), and the checks of the battery of the variants
        with their names (`battery`, empty if it did not run), as the release
        hook gives it (`ReleaseHook.credibility`); `None` for a release without
        one.

    Raises:
        ReleaseError: if the record cannot be read.
    """
    file = _credibility_file(release_path)
    if not file.is_file():
        return None
    try:
        assessment = CredibilityAssessment.from_json(file)
    except (ValueError, KeyError, TypeError) as err:
        raise ReleaseError(f"The assessment '{file}' is not readable: {err}") from err
    data = assessment.to_dict()
    prediction_checks = {c.id for c in PREDICTION_CHECKS}
    contexts = cast("list[dict[str, Any]]", data["contexts"])
    for entry, result in zip(contexts, assessment.contexts, strict=True):
        entry["verdict_label"] = result.verdict.label
        entry["decided_on"] = result.decisive_role.value
        entry["coverage"] = [
            coverage.to_dict()
            for coverage in assessment.coverage
            if coverage.context == result.id and coverage.claimed
        ]
        entry["verification"] = [
            {**record, "label": check_of(record["check"], record["factor"]).label}
            for record in cast("list[dict[str, Any]]", entry["verification"])
            if record["check"] in prediction_checks
        ]
    battery = (
        None if assessment.verification is None else assessment.verification.battery
    )
    data["battery"] = [
        {**result.to_dict(), "label": result.check.label, "factor": result.check.factor}
        for result in ([] if battery is None else battery.results)
    ]
    return context.hook.credibility(assessment, data)


def _copy_image(
    release_path: Path, name: str, images: Path, folder: str = BuildPaths.FIGURES
) -> bool:
    """Copy a figure of the release into the images of the site, if it exists."""
    source = release_path / folder / name
    if not source.is_file():
        return False
    images.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, images / name)
    return True


def _overview(release_path: Path, name: str, images: Path) -> str | None:
    """Get the overview figure of the model, `figures/<name>_model.png` or `.svg`."""
    for suffix in (".png", ".svg"):
        figure = f"{name}_model{suffix}"
        if _copy_image(release_path, figure, images):
            return figure
    return None


def _diagram_key(diagram: Diagram) -> tuple[str, int, str]:
    """The sort key of a diagram, the order the README and the index show it in."""
    stem = PurePosixPath(diagram.file).stem
    model = diagram.model if diagram.model is not None else stem
    suffix = stem[len(model) :] if diagram.model is not None else ""
    order = (
        DIAGRAM_ORDER.index(suffix) if suffix in DIAGRAM_ORDER else len(DIAGRAM_ORDER)
    )
    return model, order, diagram.file


def _diagrams(release_path: Path, images: Path) -> list[Diagram]:
    """Get the diagrams of the models and copy them into the images of the site.

    A diagram belongs to the model with the longest stem which is its name or
    the start of its name followed by `_`, and carries the interactive snippet
    `<stem>.html` which the factory wrote beside it, see `Diagram`. The
    diagrams of a model are ordered by `DIAGRAM_ORDER`.
    """
    models = release_path / BuildPaths.MODELS
    stems = sorted((path.stem for path in models.glob("*.xml")), key=len, reverse=True)
    diagrams = []
    for path in sorted(models.glob("*.svg")):
        _copy_image(release_path, path.name, images, BuildPaths.MODELS)
        model = next(
            (s for s in stems if path.stem == s or path.stem.startswith(f"{s}_")),
            None,
        )
        snippet = path.with_suffix(".html")
        diagrams.append(
            Diagram(
                file=path.name,
                model=model,
                snippet=(
                    snippet.read_text(encoding="utf-8") if snippet.is_file() else None
                ),
            )
        )
    return sorted(diagrams, key=_diagram_key)


def _models(
    release_path: Path, images: Path, diagrams: Sequence[Diagram]
) -> list[ModelEntry]:
    entries = []
    for path in sorted((release_path / BuildPaths.MODELS).glob("*.xml")):
        figure = f"{path.stem}.png"
        figures = [figure] if _copy_image(release_path, figure, images) else []
        figures += [d.file for d in diagrams if d.model == path.stem]
        entries.append(
            ModelEntry(
                stem=path.stem,
                file=path.name,
                equations=path.with_suffix(".md").is_file(),
                figures=tuple(figures),
            )
        )
    return entries


def _experiments(release_path: Path) -> list[str]:
    """Get the experiments of the simulation report.

    The report of sbmlsim has a folder per experiment with the page
    `<experiment>/<experiment>.html`; `_figures` holds the static figures of
    every experiment, which the build collects
    (`sbmlsim.project.collect_figure_files`), and is no experiment.
    """
    folder = release_path / BuildPaths.SIMULATIONS
    if not folder.is_dir():
        return []
    return sorted(
        path.name
        for path in folder.iterdir()
        if is_experiment_folder(path.name) and (path / f"{path.name}.html").is_file()
    )


def _release_notes(release_path: Path) -> list[str]:
    """Get the release notes, newest version first, with the headings demoted."""
    files = [
        path
        for path in (release_path / NOTES_DIR).glob("*.md")
        if _VERSION.match(path.stem)
    ]
    return [
        _HEADING.sub(r"#\1", path.read_text(encoding="utf-8").strip())
        for path in sorted(
            files, key=lambda path: version_key(path.stem) or (), reverse=True
        )
    ]


def write_docs(context: ProjectContext, release_path: Path) -> list[Path]:
    """Write the documentation site and the README into the release repository.

    The folder `docs` is replaced and `zensical.toml`, the configuration of the
    site with its navigation (`pages`), is written. The release repository
    must be built, the pages are made from its models, figures, reports, fit
    records, assessment of the credibility and release notes, with the values
    of the release hook (`ReleaseHook.values`).

    Args:
        context: the project context.
        release_path: the folder of the release repository.

    Returns:
        The written files: the pages, the configuration of the site, the README,
        the images of the site and the app of the model.

    Raises:
        ReleaseError: if the record of an adopted fit or the assessment of the
            contexts of use cannot be read.
    """
    docs = release_path / "docs"
    if docs.exists():
        shutil.rmtree(docs)
    docs.mkdir()
    images = docs / _IMAGES

    archive = context.settings.archive
    site_pages = pages(context, release_path)
    diagrams = _diagrams(release_path, images)
    extra = {
        "figure": _overview(release_path, context.project.name, images),
        "diagrams": diagrams,
        "citation": citation(context),
        "doi_note": doi_note(context),
        "badges": badges(context),
        "authors": context.settings.author_names,
        "models": _models(release_path, images, diagrams),
        "omex": PurePosixPath(archive).name if archive is not None else None,
        "experiments": _experiment_entries(release_path),
        "figure_script": FIGURE_SCRIPT,
        "fits": _fit_entries(context, release_path),
        "fit_ids": _adopted_ids(context),
        "notes": _release_notes(release_path),
        "credibility": _credibility(context, release_path),
        "pages": site_pages,
        "app": _app(context, release_path, docs),
    }
    extra.update(context.hook.values(context, release_path))

    figure_pages = {
        entry.folder: entry
        for entry in _figure_pages(context.settings.figure_pages, release_path)
    }
    extra["figure_folders"] = [page.folder for page in context.settings.figure_pages]

    written = []
    for page, _ in site_pages:
        path = docs / f"{page}.md"
        if page in figure_pages:
            text = render(
                "docs/figures.md.j2", context, {**extra, "page": figure_pages[page]}
            )
        else:
            text = render(f"docs/{page}.md.j2", context, extra)
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    # the script which draws the figures of the pages as interactive SVGs and
    # their style, see the module
    written.append(write_figure_script(docs))
    style = docs / _FIGURE_STYLE
    style.parent.mkdir(exist_ok=True)
    style.write_text(render("docs/figures.css.j2", context, extra), encoding="utf-8")
    written.append(style)
    configuration = release_path / "zensical.toml"
    configuration.write_text(
        render("zensical.toml.j2", context, extra), encoding="utf-8", newline="\n"
    )
    written.append(configuration)
    readme = release_path / "README.md"
    readme.write_text(
        render("README.md.j2", context, extra), encoding="utf-8", newline="\n"
    )
    written.append(readme)
    written.extend(sorted(images.glob("*")))
    if extra["app"] is not None:
        written.append(docs / extra["app"])
    return written
