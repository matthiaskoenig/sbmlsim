"""The release metadata of a model: what its package does not know.

A model package sets `sbmlsim.project.Project.release` to a `ReleaseSettings`.
The module imports the standard library and `sbmlsim.licenses`, which imports
the standard library only, so importing the project of a model package stays
light.
"""

import datetime
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, NamedTuple

from sbmlsim.licenses import License
from sbmlsim.reference import check_reference

if TYPE_CHECKING:
    from sbmlsim.panel import App

__all__ = [
    "DATA_LICENSES",
    "PART_LICENSES",
    "RESERVED_FOLDERS",
    "Author",
    "FigurePage",
    "LicensedPart",
    "ReleaseSettings",
    "app_license_problem",
]

_REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_PACKAGE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
#: the fields a release may leave empty, see `ReleaseSettings.missing`
_OPTIONAL = frozenset(
    {
        "exclude",
        "first_year",
        "archive",
        "hook",
        "core_libraries",
        "data_license",
        "doi",
        "figure_pages",
    }
)
#: the licenses the data of a model package may have: a license of data, not of
#: software, see `ReleaseSettings.data_license`
DATA_LICENSES = (License.CC_BY_4_0, License.CC_BY_SA_4_0)
#: the folders of a release repository and of its site which a page of figures
#: does not take, see `FigurePage.folder`
RESERVED_FOLDERS = frozenset(
    {
        "app",
        "credibility",
        "data",
        "docs",
        "figures",
        "fit",
        "images",
        "index",
        "models",
        "release-notes",
        "results",
        "running",
        "simulations",
        "simulations_uncertainty",
        "site",
        "specs",
    }
)
_FOLDER = re.compile(r"^[a-z][a-z0-9_-]*$")


class LicensedPart(NamedTuple):
    """A part of a release with its license.

    Attributes:
        part: the name of the part, e.g. `Source Code`.
        license: the license of the part.
        badge: the name of the part on its badge, e.g. `Code` of the badge
            `Code license: MIT`; `None` for a part without a badge.
    """

    part: str
    license: License
    badge: str | None


#: the parts every release has and their licenses; the data of a package add
#: the part `Data` (`ReleaseSettings.licenses`)
PART_LICENSES: tuple[LicensedPart, ...] = (
    LicensedPart("Source Code", License.MIT, "Code"),
    LicensedPart("Documentation", License.CC_BY_SA_4_0, None),
    LicensedPart("Models", License.CC_BY_SA_4_0, "Model"),
)


@dataclass(frozen=True)
class Author:
    """An author of the citation of a model.

    Attributes:
        name: the name as `"Family, Given"`, as Zenodo wants it.
        orcid: the ORCID of the author.
        affiliation: the affiliation of the author.
    """

    name: str
    orcid: str | None = None
    affiliation: str | None = None

    @property
    def citation_name(self) -> str:
        """The name with the initials of the first given name, `"Family, G."`.

        A hyphenated given name keeps the initial of every part,
        `"Tautenhahn, Hans-Michael"` is `"Tautenhahn, H.-M."`; of several given
        names only the first is abbreviated, and the family name, its particles
        included, is kept as it is.
        """
        family, _, given = self.name.partition(",")
        first = given.strip().split()
        if not first:
            return family.strip()
        parts = [part for part in first[0].split("-") if part]
        return f"{family.strip()}, {'-'.join(f'{part[0]}.' for part in parts)}"

    @property
    def display_name(self) -> str:
        """The name as `"Given Family"`."""
        family, _, given = self.name.partition(",")
        return f"{given.strip()} {family.strip()}".strip()


@dataclass(frozen=True)
class FigurePage:
    """A page of the site of a release with the figures an action writes.

    An action of the project (`sbmlsim.project.Project.actions`), e.g. the
    figures of a manuscript, writes the folder `folder` into its output, with
    the page `index.html` of all its figures; the build of the release runs
    the action and copies the folder into the release repository, the site has
    the page `folder` with the title `title`, which shows every SVG of the
    folder with the script of its spec beside it (`<stem>.spec.js`) as an
    interactive figure and links the pages of the folder, and the docs
    workflow copies the folder into the site.

    Attributes:
        action: the name of the action of the project.
        folder: the folder the action writes into its output, the folder of
            the release repository and of the site and the name of the page; a
            lower-case name which no other folder or page of a release has
            (`RESERVED_FOLDERS`), e.g. `manuscript`.
        title: the title of the page, its entry in the navigation of the site,
            e.g. `Manuscript figures`.
    """

    action: str
    folder: str
    title: str

    def __post_init__(self) -> None:
        """Check the folder and the title.

        Raises:
            ValueError: for a folder which is no lower-case name or a folder
                of the release (`RESERVED_FOLDERS`), an empty action or title.
        """
        if not _FOLDER.match(self.folder) or self.folder in RESERVED_FOLDERS:
            raise ValueError(
                f"The folder of a page of figures is a lower-case name which is "
                f"no folder of the release ({', '.join(sorted(RESERVED_FOLDERS))}), "
                f"not '{self.folder}'."
            )
        if not self.action.strip() or not self.title.strip():
            raise ValueError("A page of figures has an action and a title.")


@dataclass(frozen=True, kw_only=True)
class ReleaseSettings:
    """The metadata of the release of a model.

    All fields are keyword-only; the sequences are stored as tuples, so a list
    can be passed and the settings are hashable.

    Attributes:
        title: the title of the release: the Zenodo record, the citation, the
            README and the docs site.
        repository: the GitHub repository as `owner/name`.
        doi: the concept DOI of Zenodo, e.g. `"10.5281/zenodo.1"`; `None`, an
            empty or a blank text for a model which has none yet, whose
            citation and docs then leave the DOI out and say that it follows
            with the Zenodo record of the release. Zenodo assigns the concept
            DOI with the first GitHub release of the repository, so only the
            first release is made without one: a release into a repository
            which has a release already refuses settings without a DOI
            (`sbmlsim.release.workflow.check_doi`).
        authors: the authors of the citation, in order.
        keywords: the keywords of the Zenodo record.
        docker_image: the Docker image of the model.
        funding: the funding text.
        description: one paragraph about the model.
        data_license: the license of the data of the model package (its
            `data/`, which the release copies with the package), a `License`
            of `DATA_LICENSES`, e.g. `License.CC_BY_4_0`; the release writes
            its text, lists it with the licenses of the parts (`licenses`) in
            the badges, the README, the docs and the Zenodo record, and
            requires the app of the model to name it in its `licenses`.
            `None` states that the package has no separately licensed data.
            Required, a release states the choice.
        exclude: paths of the model folder which are not released.
        first_year: the year of the first release, the start of the copyright.
        framework: the package the model package is built with, e.g.
            `sbmlsim` or a framework on top of it: the lock of the release must
            contain it, the manifest and the release notes record its version
            and a build may take it from a local checkout instead of the
            registry, which the release cannot publish.
        core_libraries: the libraries whose release notes the release notes
            summarize, in their order; the lock of the release must contain
            them.
        archive: the COMBINE archive the factory writes, a path relative to
            the root of the project; the build copies it into the release, the
            models page links it and the GitHub release attaches it, which a
            release without one is not published with.
        library_owner: the owner of the GitHub repositories of the core
            libraries, named as their package, whose release notes the notes
            of a release summarize.
        hook: what a framework adds to the release, a
            `sbmlsim.release.hooks.ReleaseHook` or a reference
            `module:attribute` to one, see `sbmlsim.project.Project.release_hook`;
            `None` for the release of sbmlsim alone.
        figure_pages: the pages of the site with the figures of an action of
            the project, e.g. the figures of a manuscript, in their order after
            the pages of the simulations and the fits, see `FigurePage`.
    """

    title: str
    repository: str
    doi: str | None = None
    authors: Sequence[Author]
    keywords: Sequence[str]
    docker_image: str
    funding: str
    description: str
    data_license: License | None
    exclude: Sequence[str] = ("TODO.md", "literature", "thesis")
    first_year: int
    framework: str = "sbmlsim"
    core_libraries: Sequence[str] = ("sbmlsim", "sbmlutils")
    archive: str | None = None
    library_owner: str = "matthiaskoenig"
    hook: object = None
    figure_pages: Sequence[FigurePage] = ()

    def __post_init__(self) -> None:
        """Normalize the sequences and check the fields.

        Raises:
            ValueError: for a repository which is not `owner/name`, a data
                license which is neither `None` nor a `License` of
                `DATA_LICENSES` (MIT is a license of software, the value of a
                license is no license), a framework or a core library which is
                no name of a package, a hook given as a string which is no
                reference `module:attribute` and two pages of figures with one
                folder.
        """
        for name in (
            "authors",
            "keywords",
            "exclude",
            "core_libraries",
            "figure_pages",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not _REPOSITORY.match(self.repository):
            raise ValueError(
                f"The repository is 'owner/name', not '{self.repository}'."
            )
        data_license = self.data_license
        if data_license is not None and not (
            isinstance(data_license, License) and data_license in DATA_LICENSES
        ):
            allowed = ", ".join(f"License.{d.name}" for d in DATA_LICENSES)
            reason = (
                ", MIT is a license of software" if data_license is License.MIT else ""
            )
            raise ValueError(
                f"The data license is None or one of {allowed}, not "
                f"{data_license!r}{reason}."
            )
        for package in (self.framework, *self.core_libraries):
            if not _PACKAGE.match(package):
                raise ValueError(f"'{package}' is no name of a package.")
        if isinstance(self.hook, str):
            check_reference(self.hook)
        folders = [page.folder for page in self.figure_pages]
        repeated = sorted({folder for folder in folders if folders.count(folder) > 1})
        if repeated:
            raise ValueError(
                f"Two pages of figures have the folder {', '.join(repeated)}."
            )

    @property
    def licenses(self) -> tuple[LicensedPart, ...]:
        """The parts of the release with their licenses.

        The parts every release has (`PART_LICENSES`) and, with a data license,
        the part `Data`, which the badges, the licenses of the README and of the
        docs and the notes of the Zenodo record list.
        """
        if self.data_license is None:
            return PART_LICENSES
        return (*PART_LICENSES, LicensedPart("Data", self.data_license, "Data"))

    @property
    def app_licenses(self) -> tuple[str, ...]:
        """The licenses of the parts as the footer of an app shows them.

        `"<part>: <license>"` of every part of `licenses`, e.g.
        `("Source Code: MIT", "Documentation: CC BY-SA 4.0",
        "Models: CC BY-SA 4.0", "Data: CC BY 4.0")`, the `licenses` of an
        `sbmlsim.panel.App` of the model which names the license of its data
        (`app_license_problem`).
        """
        return tuple(f"{part.part}: {part.license.label}" for part in self.licenses)

    @property
    def owner(self) -> str:
        """The owner of the repository."""
        return self.repository.split("/")[0]

    @property
    def repo_name(self) -> str:
        """The name of the repository."""
        return self.repository.split("/")[1]

    @property
    def site_url(self) -> str:
        """The URL of the docs site on GitHub pages."""
        return f"https://{self.owner}.github.io/{self.repo_name}/"

    @property
    def author_names(self) -> str:
        """The authors as `"Given Family"`, the last joined with `and`."""
        names = [author.display_name for author in self.authors]
        if len(names) <= 1:
            return "".join(names)
        return ", ".join(names[:-1]) + " and " + names[-1]

    @property
    def has_doi(self) -> bool:
        """Tell whether the release has a DOI, a text which is not blank."""
        return bool((self.doi or "").strip())

    @property
    def doi_url(self) -> str | None:
        """The URL of the DOI, `https://doi.org/<doi>`; `None` without a DOI."""
        doi = (self.doi or "").strip()
        return f"https://doi.org/{doi}" if doi else None

    @property
    def raw_url(self) -> str:
        """The base URL of the raw files of the main branch."""
        return f"https://raw.githubusercontent.com/{self.repository}/main/"

    def citation(self, year: int | None = None, *, markdown: bool = True) -> str:
        """Get the citation of the release, the one formatter of it.

        It is the citation the README and the docs of a release repository
        carry (`sbmlsim.release.docs.citation`) and the one an app of the model
        shows in its provenance footer (`sbmlsim.panel.App.citation`): the
        authors as `"Family, G."`, the last joined with `&`, the year, the
        title, Zenodo and the DOI, which a model without one leaves out.

        Args:
            year: the year of the release; the current year without, which is
                the year a release which is built now carries.
            markdown: the title in the emphasis of markdown, as the README and
                the docs have it; `False` for the plain text of a footer.

        Returns:
            The citation, e.g. `"König, M. (2026). *A model*. Zenodo.
            https://doi.org/10.5281/zenodo.1"`.
        """
        names = [author.citation_name for author in self.authors]
        authors = (
            "".join(names)
            if len(names) <= 1
            else ", ".join(names[:-1]) + " & " + names[-1]
        )
        when = datetime.date.today().year if year is None else year
        title = f"*{self.title}*" if markdown else self.title
        citation = f"{authors} ({when}). {title}. Zenodo."
        url = self.doi_url
        return citation if url is None else f"{citation} {url}"

    def missing(self) -> list[str]:
        """Get the names of the fields a release lacks, sorted.

        A field is missing if it is empty; `exclude` (everything is
        released), `core_libraries`, `archive`, `data_license` (no separately
        licensed data), `hook`, `doi` and `figure_pages` may be empty, `first_year` is missing
        unless it is a positive int. Whether a release may lack the DOI depends
        on its repository, which only the first release may, see
        `sbmlsim.release.workflow.check_doi`.
        """
        names = [
            f.name
            for f in fields(self)
            if f.name not in _OPTIONAL and not getattr(self, f.name)
        ]
        year = self.first_year
        if isinstance(year, bool) or not isinstance(year, int) or year < 1:
            names.append("first_year")
        return sorted(names)


def app_license_problem(app: App, settings: ReleaseSettings) -> str | None:
    """Get what keeps an app from naming the license of the data of a release.

    The provenance footer of an app shows its `licenses`, the licenses of the
    model and its data, as free text. A release with a data license names it
    in its README, its docs and its Zenodo record, so one entry of the
    `licenses` of its app has to contain the label of the data license, e.g.
    `"Data: CC BY 4.0"` for `License.CC_BY_4_0` (`ReleaseSettings.app_licenses`
    are such entries). The release checks the app a project declares before
    its build (`sbmlsim.release.workflow`) and the factory every app it writes,
    also the one of `sbmlsim.project.Project.default_app`
    (`sbmlsim.webapp.assets.write_assets`).

    Args:
        app: the app of the model.
        settings: the release settings of the model.

    Returns:
        The problem, a text which follows the name of the app, e.g. `the app
        of 'model'`, and names the missing entry and where to add it; `None`
        if the app names the data license or the release has none.
    """
    data_license = settings.data_license
    if data_license is None or any(
        data_license.label in entry for entry in app.licenses
    ):
        return None
    return (
        f"does not name the license of the data of the release, "
        f"{data_license.label}: its licenses are {list(app.licenses)}; add an "
        f"entry such as 'Data: {data_license.label}' to `licenses` of the "
        "`App` of the project (`Project.app`, or of the app of "
        "`Project.default_app` for an app the factory builds, e.g. "
        "`licenses=project.default_app_licenses()`)."
    )
