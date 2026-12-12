"""The documentation site and the README of a release repository.

The pages of the Zensical site (`docs/`), its configuration `zensical.toml`
and the thin `README.md` are rendered from the templates in
`sbmlsim/resources/release/docs` and `sbmlsim/resources/release` (and the ones of
the release hook of the project) with the content of the built release
repository: the models, the experiment reports, the records of the adopted fits
and the assessment of the credibility. The reports themselves are copied into
the site by the docs workflow and are linked by the URL of the site.
"""

from __future__ import annotations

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
from sbmlsim.release.source import ReleaseError

__all__ = [
    "DIAGRAM_ORDER",
    "PAGES",
    "Badge",
    "Diagram",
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
class FitEntry:
    """An adopted fit as the fit page shows it."""

    id: str
    rows: list[FitRow]
    #: the build wrote the methods report of the fit, `fit/<fit id>/report.pdf`
    pdf: bool = False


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
        entries.append(FitEntry(fit_id, rows, pdf=pdf))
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
        the model (`app_name`), with `credibility` if the release has the
        record of the assessment of the contexts of use and then the pages of
        the release hook (`ReleaseHook.pages`) before `release-notes`.
    """
    base = PAGES
    if app_name(context, release_path) is not None:
        base = (PAGES[0], _APP, *PAGES[1:])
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
        "experiments": _experiments(release_path),
        "fits": _fit_entries(context, release_path),
        "fit_ids": _adopted_ids(context),
        "notes": _release_notes(release_path),
        "credibility": _credibility(context, release_path),
        "pages": site_pages,
        "app": _app(context, release_path, docs),
    }
    extra.update(context.hook.values(context, release_path))

    written = []
    for page, _ in site_pages:
        path = docs / f"{page}.md"
        path.write_text(
            render(f"docs/{page}.md.j2", context, extra), encoding="utf-8", newline="\n"
        )
        written.append(path)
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
