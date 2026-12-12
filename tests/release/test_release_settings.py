"""Tests of the release metadata of a model."""

import dataclasses
import datetime
import re

import pytest

from sbmlsim.licenses import License
from sbmlsim.release.settings import (
    DATA_LICENSES,
    PART_LICENSES,
    Author,
    FigurePage,
    LicensedPart,
    ReleaseSettings,
)
from tests.project_toy import PROJECT


def make_settings(**changes: object) -> ReleaseSettings:
    values: dict = {
        "title": "A model of hydrochlorothiazide",
        "repository": "matthiaskoenig/hctz-model",
        "doi": "10.5281/zenodo.15427418",
        "authors": [Author("König, Matthias", orcid="0000-0003-1725-179X")],
        "keywords": ["pharmacokinetics", "PBPK"],
        "docker_image": "matthiaskoenig/hctz",
        "funding": "Funded by someone.",
        "description": "A model.",
        "data_license": None,
        "first_year": 2024,
    }
    values.update(changes)
    return ReleaseSettings(**values)


def test_settings_tuples() -> None:
    settings = make_settings()
    assert isinstance(settings.authors, tuple)
    assert isinstance(settings.keywords, tuple)
    assert isinstance(settings.exclude, tuple)
    assert hash(settings) == hash(make_settings())


def test_repository_format() -> None:
    assert make_settings().repository == "matthiaskoenig/hctz-model"
    for bad in ("hctz-model", "https://github.com/x/y"):
        with pytest.raises(ValueError, match="owner/name"):
            make_settings(repository=bad)


def test_urls() -> None:
    settings = make_settings()
    assert settings.owner == "matthiaskoenig"
    assert settings.repo_name == "hctz-model"
    assert settings.site_url == "https://matthiaskoenig.github.io/hctz-model/"
    assert settings.raw_url == (
        "https://raw.githubusercontent.com/matthiaskoenig/hctz-model/main/"
    )


def test_missing() -> None:
    assert make_settings().missing() == []
    assert make_settings(funding="", keywords=()).missing() == ["funding", "keywords"]
    assert make_settings(title="").missing() == ["title"]
    assert make_settings(exclude=()).missing() == []
    assert make_settings(first_year=0).missing() == ["first_year"]
    assert make_settings(first_year=-1).missing() == ["first_year"]
    assert make_settings(first_year=True).missing() == ["first_year"]


def test_default_exclude() -> None:
    assert make_settings().exclude == ("TODO.md", "literature", "thesis")


def test_citation_name() -> None:
    assert Author("König, Matthias").citation_name == "König, M."


def test_citation_name_keeps_every_initial_of_a_hyphenated_name() -> None:
    assert Author("Tautenhahn, Hans-Michael").citation_name == "Tautenhahn, H.-M."
    assert Author("Picard, Jean-Luc Paul").citation_name == "Picard, J.-L."
    # several given names and particles stay as they were: the first initial
    assert Author("König, Matthias Paul").citation_name == "König, M."
    assert Author("van der Berg, Jan").citation_name == "van der Berg, J."
    assert Author("de la Cruz, María").citation_name == "de la Cruz, M."
    assert Author("Consortium").citation_name == "Consortium"


def test_display_names() -> None:
    assert Author("König, Matthias").display_name == "Matthias König"
    assert Author("Consortium").display_name == "Consortium"
    authors = [Author("Schwaiger, Amanda"), Author("König, Matthias")]
    assert make_settings(authors=authors).author_names == (
        "Amanda Schwaiger and Matthias König"
    )
    authors = [Author("A, B"), Author("C, D"), Author("E, F")]
    assert make_settings(authors=authors).author_names == "B A, D C and F E"
    assert make_settings().author_names == "Matthias König"


def test_title_required() -> None:
    values = {
        f: getattr(make_settings(), f)
        for f in ("repository", "doi", "authors", "keywords", "docker_image")
    }
    with pytest.raises(TypeError, match="title"):
        ReleaseSettings(
            **values,
            funding="F.",
            description="D.",
            data_license=None,
            first_year=2024,
        )


def test_the_toy_has_a_complete_release() -> None:
    assert PROJECT.release is not None
    assert PROJECT.release.missing() == []


def test_the_citation_joins_the_authors_and_names_the_year() -> None:
    authors = [Author("A, Bea"), Author("C, Dan"), Author("Consortium")]
    settings = make_settings(authors=authors)
    assert settings.citation(2026) == (
        "A, B., C, D. & Consortium (2026). *A model of hydrochlorothiazide*. "
        "Zenodo. https://doi.org/10.5281/zenodo.15427418"
    )
    assert make_settings().citation(2025, markdown=False) == (
        "König, M. (2025). A model of hydrochlorothiazide. Zenodo. "
        "https://doi.org/10.5281/zenodo.15427418"
    )
    # without a year, the year of a release which is built now
    assert f"({datetime.date.today().year})" in make_settings().citation()


@pytest.mark.parametrize("doi", [None, "", "  "])
def test_the_citation_without_a_doi_leaves_it_out(doi: str | None) -> None:
    settings = make_settings(doi=doi)
    assert settings.citation(2026) == (
        "König, M. (2026). *A model of hydrochlorothiazide*. Zenodo."
    )
    assert "doi.org" not in settings.citation(2026, markdown=False)


def test_the_doi_is_optional() -> None:
    """Only the first release of a repository lacks a DOI, see `check_doi`."""
    values = {
        f.name: getattr(make_settings(), f.name)
        for f in dataclasses.fields(ReleaseSettings)
        if f.name != "doi"
    }
    settings = ReleaseSettings(**values)
    assert settings.doi is None
    assert settings.missing() == []
    assert not settings.has_doi
    assert make_settings(doi="").missing() == []
    assert make_settings(doi=" ").missing() == []
    assert not make_settings(doi=" ").has_doi
    assert make_settings().has_doi
    assert make_settings().doi_url == "https://doi.org/10.5281/zenodo.15427418"


def test_the_data_license_is_required() -> None:
    """No default: every release states whether its data have a license."""
    values = {
        f.name: getattr(make_settings(), f.name)
        for f in dataclasses.fields(ReleaseSettings)
        if f.name != "data_license"
    }
    with pytest.raises(TypeError, match="data_license"):
        ReleaseSettings(**values)


@pytest.mark.parametrize("license", DATA_LICENSES)
def test_a_data_license(license: License) -> None:
    settings = make_settings(data_license=license)
    assert settings.data_license is license
    assert settings.missing() == []
    assert settings.licenses == (
        *PART_LICENSES,
        LicensedPart("Data", license, "Data"),
    )


def test_no_data_license_is_no_missing_field() -> None:
    settings = make_settings(data_license=None)
    assert settings.data_license is None
    assert settings.missing() == []
    assert settings.licenses == PART_LICENSES


def test_the_licenses_of_the_parts() -> None:
    assert (
        LicensedPart("Source Code", License.MIT, "Code"),
        LicensedPart("Documentation", License.CC_BY_SA_4_0, None),
        LicensedPart("Models", License.CC_BY_SA_4_0, "Model"),
    ) == PART_LICENSES


def test_mit_is_no_data_license() -> None:
    """MIT is a license of software, which the code of a release has."""
    assert License.MIT not in DATA_LICENSES
    with pytest.raises(ValueError, match="MIT is a license of software"):
        make_settings(data_license=License.MIT)


@pytest.mark.parametrize("value", ["cc-by-4.0", "CC BY 4.0", "cc0-1.0", 4])
def test_a_data_license_is_a_license(value: object) -> None:
    """The value of a license is no license, the choice is stated one way."""
    allowed = "None or one of License.CC_BY_4_0, License.CC_BY_SA_4_0"
    with pytest.raises(ValueError, match=re.escape(allowed)):
        make_settings(data_license=value)


def test_the_licenses_of_an_app() -> None:
    assert make_settings(data_license=None).app_licenses == (
        "Source Code: MIT",
        "Documentation: CC BY-SA 4.0",
        "Models: CC BY-SA 4.0",
    )
    data = make_settings(data_license=License.CC_BY_4_0).app_licenses
    assert data[-1] == "Data: CC BY 4.0"


def test_the_pages_of_figures_are_a_tuple_and_optional() -> None:
    page = FigurePage(action="manuscript", folder="manuscript", title="Figures")
    settings = make_settings(figure_pages=[page])
    assert settings.figure_pages == (page,)
    assert make_settings().figure_pages == ()
    assert "figure_pages" not in make_settings().missing()


@pytest.mark.parametrize("folder", ["fit", "simulations", "docs", "Paper", "a b", ""])
def test_a_page_of_figures_has_a_folder_of_its_own(folder: str) -> None:
    with pytest.raises(ValueError, match="lower-case name"):
        FigurePage(action="manuscript", folder=folder, title="Figures")


def test_a_page_of_figures_has_an_action_and_a_title() -> None:
    with pytest.raises(ValueError, match="an action and a title"):
        FigurePage(action="manuscript", folder="manuscript", title=" ")


def test_two_pages_of_figures_do_not_share_a_folder() -> None:
    page = FigurePage(action="manuscript", folder="manuscript", title="Figures")
    with pytest.raises(ValueError, match="folder manuscript"):
        make_settings(figure_pages=[page, page])
