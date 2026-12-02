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

from sbmlsim.licenses import License
from sbmlsim.reference import check_reference

__all__ = ["DATA_LICENSES", "Author", "ReleaseSettings"]

_REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_PACKAGE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
#: the fields a release may leave empty, see `ReleaseSettings.missing`
_OPTIONAL = frozenset(
    {"exclude", "first_year", "archive", "hook", "core_libraries", "data_license"}
)
#: the licenses the data of a model package may have: a license of data, not of
#: software, see `ReleaseSettings.data_license`
DATA_LICENSES = (License.CC_BY_4_0, License.CC_BY_SA_4_0)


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


@dataclass(frozen=True, kw_only=True)
class ReleaseSettings:
    """The metadata of the release of a model.

    All fields are keyword-only; the sequences are stored as tuples, so a list
    can be passed and the settings are hashable.

    Attributes:
        title: the title of the release: the Zenodo record, the citation, the
            README and the docs site.
        repository: the GitHub repository as `owner/name`.
        doi: the concept DOI of Zenodo, e.g. `"10.5281/zenodo.1"`; `None` or
            an empty text for a model which has none yet, whose citation and
            docs then leave the DOI out, while a release lacks it
            (`missing`).
        authors: the authors of the citation, in order.
        keywords: the keywords of the Zenodo record.
        docker_image: the Docker image of the model.
        funding: the funding text.
        description: one paragraph about the model.
        data_license: the license of the data of the model package (its
            `data/`, which the release copies with the package), e.g.
            `License.CC_BY_4_0`, one of `DATA_LICENSES`; the release writes its
            text, names it in the README, the docs and the Zenodo record and
            shows its badge. `None` states that the package has no separately
            licensed data. Required, a release states the choice.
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

    def __post_init__(self) -> None:
        """Normalize the sequences and check the repository, the data license and the hook.

        Raises:
            ValueError: for a repository which is not `owner/name`, a data
                license which is no license of data (MIT, a license of
                software), a framework or a core library which is no name of a
                package and a hook given as a string which is no reference
                `module:attribute`.
        """
        for name in ("authors", "keywords", "exclude", "core_libraries"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not _REPOSITORY.match(self.repository):
            raise ValueError(
                f"The repository is 'owner/name', not '{self.repository}'."
            )
        if self.data_license is not None:
            data_license = License(self.data_license)
            if data_license not in DATA_LICENSES:
                raise ValueError(
                    f"The data license '{data_license.value}' is a license of "
                    "software, the data are licensed under one of "
                    f"{', '.join(repr(d.value) for d in DATA_LICENSES)}."
                )
            object.__setattr__(self, "data_license", data_license)
        for package in (self.framework, *self.core_libraries):
            if not _PACKAGE.match(package):
                raise ValueError(f"'{package}' is no name of a package.")
        if isinstance(self.hook, str):
            check_reference(self.hook)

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

        A field is missing if it is empty, the DOI also when it is blank;
        `exclude` (everything is released), `core_libraries`, `archive`,
        `data_license` (no separately licensed data) and `hook` may be empty, `first_year` is missing unless it is a positive
        int.
        """
        names = [
            f.name
            for f in fields(self)
            if f.name not in _OPTIONAL and not getattr(self, f.name)
        ]
        if self.doi and self.doi_url is None:
            names.append("doi")
        year = self.first_year
        if isinstance(year, bool) or not isinstance(year, int) or year < 1:
            names.append("first_year")
        return sorted(names)
