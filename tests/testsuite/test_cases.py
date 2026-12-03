"""Tests of reading a case of the SBML Test Suite."""

import io
import json
import re
import urllib.request
from pathlib import Path

import libsbml
import numpy as np
import pytest

from sbmlsim.model import model_sbml
from sbmlsim.result import TimecourseResult
from sbmlsim.testsuite.cases import (
    API_URL,
    SemanticCase,
    SemanticSuite,
    converted_l3v2,
)
from sbmlsim.testsuite.comparison import compare_case
from sbmlsim.testsuite.runner import CaseStatus, run_case

SETTINGS = """start: 0
duration: 2.0
steps: 50
variables: S1, S2
absolute: 0.0001
relative: 0.0001
amount: S1
concentration: S2
"""

MODEL_M = """(*

category:      Test
synopsis:      Basic single forward reaction with two species.
componentTags: Compartment, Species, Reaction, Parameter
testTags:      Amount, NonConstantParameter
testType:      TimeCourse
levels:        2.1, 3.1, 3.2
generatedBy:   Analytic

The model contains one compartment.
*)
"""


def _case(path: Path, cid: str = "00001", settings: str = SETTINGS) -> Path:
    """Write a case directory with its metadata and an l3v2 and an l2v1 model."""
    directory = path / cid
    directory.mkdir(parents=True)
    (directory / f"{cid}-settings.txt").write_text(settings, encoding="utf-8")
    (directory / f"{cid}-model.m").write_text(MODEL_M, encoding="utf-8")
    (directory / f"{cid}-sbml-l3v2.xml").write_text("<sbml/>", encoding="utf-8")
    (directory / f"{cid}-sbml-l2v1.xml").write_text("<sbml/>", encoding="utf-8")
    (directory / f"{cid}-results.csv").write_text(
        "time,S1,S2\n0,1.0,0.0\n1,0.5,0.5\n2,0.25,0.75\n", encoding="utf-8"
    )
    return directory


def test_a_case_is_read_from_its_directory(tmp_path: Path) -> None:
    """The settings and the tags of a case are read."""
    case = SemanticCase.from_directory(_case(tmp_path))
    assert case is not None

    assert case.cid == "00001"
    assert (case.start, case.duration, case.steps) == (0.0, 2.0, 50)
    assert case.variables == ["S1", "S2"]
    assert case.absolute_tolerance == 1e-4
    assert case.relative_tolerance == 1e-4
    assert case.component_tags == {"Compartment", "Species", "Reaction", "Parameter"}
    assert case.test_tags == {"Amount", "NonConstantParameter"}
    assert case.test_type == "TimeCourse"
    assert case.generated_by == "Analytic"
    assert not case.packages


def test_the_newest_encoding_is_simulated(tmp_path: Path) -> None:
    """A case is run once, in the newest encoding it provides."""
    case = SemanticCase.from_directory(_case(tmp_path))
    assert case is not None
    assert case.model_path.name == "00001-sbml-l3v2.xml"
    assert case.encoding == "l3v2"


def test_a_concentration_is_selected_as_a_concentration(tmp_path: Path) -> None:
    """The amount and concentration lists decide the roadrunner selection."""
    case = SemanticCase.from_directory(_case(tmp_path))
    assert case is not None
    assert case.selections == ["time", "S1", "[S2]"]


def test_a_case_without_a_duration_is_not_a_timecourse(tmp_path: Path) -> None:
    """The flux balance cases have no duration and are not run."""
    settings = (
        "start:\nduration:\nsteps:\nvariables: R01\nabsolute: 0.001\nrelative: 0.001\n"
    )
    assert SemanticCase.from_directory(_case(tmp_path, settings=settings)) is None


def test_a_directory_without_settings_is_not_a_case(tmp_path: Path) -> None:
    """A directory which is not a case is skipped rather than raising."""
    (tmp_path / "00002").mkdir()
    assert SemanticCase.from_directory(tmp_path / "00002") is None


def test_the_time_column_is_normalized(tmp_path: Path) -> None:
    """Some cases spell the time column `Time`, which is renamed."""
    directory = _case(tmp_path)
    (directory / "00001-results.csv").write_text(
        "Time,S1,S2\n0,1.0,0.0\n", encoding="utf-8"
    )
    case = SemanticCase.from_directory(directory)
    assert case is not None
    assert "time" in case.expected().columns


def test_the_suite_iterates_its_cases(tmp_path: Path) -> None:
    """A suite yields the timecourse cases of its directory, by identifier."""
    _case(tmp_path, cid="00002")
    _case(tmp_path, cid="00001")
    (tmp_path / "not-a-case").mkdir()
    suite = SemanticSuite(path=tmp_path, commit="abc")

    assert [case.cid for case in suite.cases()] == ["00001", "00002"]
    assert len(suite) == 2
    assert suite.case("00001").cid == "00001"
    with pytest.raises(ValueError, match="no timecourse case"):
        suite.case("00003")


def test_the_cache_is_per_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A commit is cached under its hash, and can be pointed elsewhere."""
    monkeypatch.delenv("SBMLSIM_TEST_SUITE_PATH", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/cache")
    assert SemanticSuite.cache_path("abc") == Path(
        "/tmp/cache/sbmlsim/test-suite/abc/semantic"
    )

    monkeypatch.setenv("SBMLSIM_TEST_SUITE_PATH", "/elsewhere/semantic")
    assert SemanticSuite.cache_path("abc") == Path("/elsewhere/semantic")


def _github(
    monkeypatch: pytest.MonkeyPatch, responses: dict[str, object]
) -> list[urllib.request.Request]:
    """Answer the requests of the API of GitHub by their path."""
    requests: list[urllib.request.Request] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        requests.append(request)
        path = request.full_url.removeprefix(f"{API_URL}/")
        return io.BytesIO(json.dumps(responses[path]).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return requests


@pytest.mark.parametrize(
    ("variable", "authorization"),
    [("GITHUB_TOKEN", "Bearer abc"), ("GH_TOKEN", "Bearer abc"), (None, None)],
)
def test_the_newest_commit_is_requested_with_a_token(
    monkeypatch: pytest.MonkeyPatch, variable: str | None, authorization: str | None
) -> None:
    """A token in the environment authenticates the request of the newest commit.

    The anonymous rate limit of GitHub refused the request on the shared
    addresses of the runners of GitHub Actions, which failed the submission of
    the release of 0.14.1.
    """
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    if variable is not None:
        monkeypatch.setenv(variable, "abc")
    requests = _github(monkeypatch, {"commits/develop": {"sha": "f00"}})

    assert SemanticSuite.latest_commit() == "f00"
    (request,) = requests
    assert request.full_url == f"{API_URL}/commits/develop"
    assert request.get_header("Authorization") == authorization


@pytest.mark.parametrize(
    ("status", "changed"),
    [("identical", False), ("ahead", False), ("behind", True), ("diverged", True)],
)
def test_the_cases_changed_since_the_pinned_commit(
    monkeypatch: pytest.MonkeyPatch, status: str, changed: bool
) -> None:
    """The cases changed when the pinned commit lacks their last change.

    A newer commit which changed only the test runner of the suite has the
    cases of the pinned commit, which is not adopted.
    """
    requests = _github(
        monkeypatch,
        {
            "commits?sha=head&path=cases%2Fsemantic&per_page=1": [{"sha": "last"}],
            "compare/last...pinned": {"status": status},
        },
    )

    assert SemanticSuite.cases_changed("pinned", "head") is changed
    assert len(requests) == 2


def test_no_change_of_the_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """A branch without a commit of the cases has no change."""
    _github(monkeypatch, {"commits?sha=head&path=cases%2Fsemantic&per_page=1": []})

    assert not SemanticSuite.cases_changed("pinned", "head")


# ---------------------------------------------------------------------------
# the comparison
# ---------------------------------------------------------------------------
def _observed(s1: list[float], s2: list[float]) -> TimecourseResult:
    """Build the results of a simulation of the fixture case."""
    return TimecourseResult(
        columns=("time", "S1", "[S2]"),
        values=np.column_stack([[0.0, 1.0, 2.0], s1, s2]),
    )


def test_a_simulation_within_the_tolerances_passes(tmp_path: Path) -> None:
    """The expected results reproduced exactly are within the tolerances."""
    case = SemanticCase.from_directory(_case(tmp_path))
    assert case is not None
    comparison = compare_case(case, _observed([1.0, 0.5, 0.25], [0.0, 0.5, 0.75]))

    assert comparison.valid
    assert comparison.n_violations == 0
    assert comparison.n_points == 6


def test_a_deviation_beyond_the_tolerances_fails(tmp_path: Path) -> None:
    """A point outside `abs_tol + rel_tol * |c|` is a violation and is named."""
    case = SemanticCase.from_directory(_case(tmp_path))
    assert case is not None
    comparison = compare_case(case, _observed([1.0, 0.5, 0.9], [0.0, 0.5, 0.75]))

    assert not comparison.valid
    assert comparison.n_violations == 1
    assert comparison.worst_variable == "S1"
    assert comparison.worst_expected == 0.25
    assert comparison.worst_observed == 0.9
    assert comparison.worst_time == 2.0
    assert "outside the tolerances" in comparison.summary


def test_an_undefined_value_agrees_with_an_undefined_value(tmp_path: Path) -> None:
    """A value which is expected to be undefined may come out undefined."""
    directory = _case(tmp_path)
    (directory / "00001-results.csv").write_text(
        "time,S1,S2\n0,1.0,0.0\n1,nan,0.5\n2,0.25,0.75\n", encoding="utf-8"
    )
    case = SemanticCase.from_directory(directory)
    assert case is not None

    assert compare_case(case, _observed([1.0, np.nan, 0.25], [0.0, 0.5, 0.75])).valid
    # a number where nothing is defined is still wrong
    assert not compare_case(case, _observed([1.0, 7.0, 0.25], [0.0, 0.5, 0.75])).valid


def test_a_variable_which_was_not_simulated_is_reported(tmp_path: Path) -> None:
    """A missing variable is its own outcome, not a tolerance violation."""
    case = SemanticCase.from_directory(_case(tmp_path))
    assert case is not None
    comparison = compare_case(
        case,
        TimecourseResult(
            columns=("time", "S1"),
            values=np.column_stack([[0.0, 1.0, 2.0], [1.0, 0.5, 0.25]]),
        ),
    )

    assert not comparison.valid
    assert comparison.missing == ["S2"]
    assert "not simulated" in comparison.summary


# ---------------------------------------------------------------------------
# a model whose parameters are named like the time column, see #212
# ---------------------------------------------------------------------------
#: the settings of case 01820, whose model has the parameters `time`, `Time`
#: and `TIME`; its results are headed `Time,time,Time,TIME`, i.e. the time and
#: then the three parameters
TIME_SETTINGS = """start: 0
duration: 10
steps: 2
variables: time, Time, TIME
absolute: 0.0001
relative: 0.0001
amount:
concentration:
"""


def _time_case(path: Path) -> Path:
    """Write a case whose variables are named like the time column."""
    directory = _case(path, cid="01820", settings=TIME_SETTINGS)
    (directory / "01820-results.csv").write_text(
        "Time,time,Time,TIME\n0,0,1,2\n5,5,6,7\n10,10,11,12\n", encoding="utf-8"
    )
    return directory


def test_a_variable_named_like_the_time_column_is_its_own_column(
    tmp_path: Path,
) -> None:
    """The columns are named by position and not by the header of the results.

    Case 01820 has the parameters `time`, `Time` and `TIME` and a header of
    `Time,time,Time,TIME`. Renaming every column which spells `time` gave four
    columns of that name, and `read_csv` alone mangles the duplicate into
    `Time.1`, so neither says which column is the simulation time.
    """
    case = SemanticCase.from_directory(_time_case(tmp_path))
    assert case is not None

    expected = case.expected()
    assert list(expected.columns) == ["time", "time", "Time", "TIME"]
    # the first column is the time of the simulation, the rest are the values
    assert list(expected.iloc[-1]) == [10, 10, 11, 12]


def test_a_case_whose_variables_shadow_the_time_is_compared_by_position(
    tmp_path: Path,
) -> None:
    """Comparing such a case by name compared it against every column at once.

    `expected["time"]` is a frame of four columns there, so the comparison saw
    44 expected points against 11 simulated ones and reported the variable as
    not simulated.
    """
    case = SemanticCase.from_directory(_time_case(tmp_path))
    assert case is not None
    # what roadrunner answers for the selections of the case: the model time
    # first, then the three parameters
    observed = TimecourseResult(
        columns=("time", "time", "Time", "TIME"),
        values=np.array(
            [[0.0, 0.0, 1.0, 2.0], [5.0, 5.0, 6.0, 7.0], [10.0, 10.0, 11.0, 12.0]]
        ),
    )

    comparison = compare_case(case, observed)
    assert comparison.valid
    assert comparison.n_violations == 0
    assert comparison.n_points == 9


def test_the_selections_of_such_a_case_name_the_time_first(tmp_path: Path) -> None:
    """roadrunner reads the first `time` as the time and a later one as the id."""
    case = SemanticCase.from_directory(_time_case(tmp_path))
    assert case is not None
    assert case.selections == ["time", "time", "Time", "TIME"]


def test_results_which_do_not_carry_one_column_per_variable_are_refused(
    tmp_path: Path,
) -> None:
    """Naming the columns by position needs the results to have that shape."""
    directory = _time_case(tmp_path)
    (directory / "01820-results.csv").write_text("Time,time\n0,0\n", encoding="utf-8")
    case = SemanticCase.from_directory(directory)
    assert case is not None
    with pytest.raises(ValueError, match="not the time and one column per variable"):
        case.expected()


# the conversion of the cases which ship no level 3 version 2 encoding


def _l2_source(directory: Path) -> Path:
    """Write a level 2 model of a case into its directory."""
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "00001-sbml-l2v4.xml"
    source.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">'
        '<model id="m"><listOfCompartments>'
        '<compartment id="c" size="1"/></listOfCompartments></model></sbml>',
        encoding="utf-8",
    )
    return source


def test_a_case_with_an_l3v2_encoding_is_not_converted(suite: SemanticSuite) -> None:
    """The file of the suite is simulated as it is."""
    case = suite.case("00001")
    assert case.encoding == "l3v2" and case.converted_from == ""
    assert case.model_path.name == "00001-sbml-l3v2.xml"


def test_a_case_without_a_level_3_encoding_is_converted(suite: SemanticSuite) -> None:
    """01743 ships level 2 only, newest l2v5."""
    case = suite.case("01743")
    assert case.encoding == "l3v2"
    assert case.converted_from == "l2v5"
    assert case.model_path.name == "01743-sbml-l3v2-converted.xml"


def test_a_case_whose_newest_is_l3v1_is_not_converted(suite: SemanticSuite) -> None:
    """00059 ships l3v1 as its newest encoding, which is level 3 and run as it is."""
    case = suite.case("00059")
    assert case.converted_from == ""
    assert case.encoding == "l3v1"
    assert case.model_path.name == "00059-sbml-l3v1.xml"


def test_a_conversion_is_cached(tmp_path: Path) -> None:
    """A second call reads the pair and converts nothing."""
    source = _l2_source(tmp_path)
    xml, error = converted_l3v2(tmp_path, "00001", source, "l2v4")
    assert not error
    stamp = xml.stat().st_mtime_ns
    side = (tmp_path / "00001-sbml-l3v2-converted.json").stat().st_mtime_ns
    again, _ = converted_l3v2(tmp_path, "00001", source, "l2v4")
    assert again == xml
    assert xml.stat().st_mtime_ns == stamp
    assert (tmp_path / "00001-sbml-l3v2-converted.json").stat().st_mtime_ns == side


def test_a_conversion_is_not_run_again_when_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The conversion function is called once for two requests."""
    from sbmlsim.testsuite import cases

    calls: list[str] = []
    real = cases.to_level3
    monkeypatch.setattr(
        cases, "to_level3", lambda sbml, label: calls.append(label) or real(sbml, label)
    )
    source = _l2_source(tmp_path)
    converted_l3v2(tmp_path, "00001", source, "l2v4")
    converted_l3v2(tmp_path, "00001", source, "l2v4")
    assert calls == ["00001"]


def test_a_conversion_of_another_libsbml_is_converted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sidecar of another libsbml invalidates the pair: the conversion runs again."""
    from sbmlsim.testsuite import cases

    calls: list[str] = []
    real = cases.to_level3
    monkeypatch.setattr(
        cases, "to_level3", lambda sbml, label: calls.append(label) or real(sbml, label)
    )
    source = _l2_source(tmp_path)
    converted_l3v2(tmp_path, "00001", source, "l2v4")
    sidecar = tmp_path / "00001-sbml-l3v2-converted.json"
    sidecar.write_text(
        json.dumps({"libsbml": "0.0.0", "from": "l2v4"}), encoding="utf-8"
    )
    converted_l3v2(tmp_path, "00001", source, "l2v4")
    assert calls == ["00001", "00001"]
    assert json.loads(sidecar.read_text(encoding="utf-8")) == {
        "libsbml": libsbml.getLibSBMLDottedVersion(),
        "format": cases.CONVERSION_FORMAT,
        "from": "l2v4",
    }


def test_a_conversion_of_another_format_is_converted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sidecar without the format or of another one invalidates the pair."""
    from sbmlsim.testsuite import cases

    calls: list[str] = []
    real = cases.to_level3
    monkeypatch.setattr(
        cases, "to_level3", lambda sbml, label: calls.append(label) or real(sbml, label)
    )
    source = _l2_source(tmp_path)
    converted_l3v2(tmp_path, "00001", source, "l2v4")
    sidecar = tmp_path / "00001-sbml-l3v2-converted.json"
    version = libsbml.getLibSBMLDottedVersion()
    for recorded in (
        {"libsbml": version, "from": "l2v4"},
        {"libsbml": version, "format": cases.CONVERSION_FORMAT + 1, "from": "l2v4"},
    ):
        sidecar.write_text(json.dumps(recorded), encoding="utf-8")
        converted_l3v2(tmp_path, "00001", source, "l2v4")
    assert calls == ["00001"] * 3


def test_a_case_libsbml_refuses_is_not_converted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The message is returned and nothing is written."""
    monkeypatch.setattr(
        libsbml.SBMLDocument, "setLevelAndVersion", lambda *args, **kwargs: False
    )
    # the conversion of the text a test before converted is kept
    monkeypatch.setattr(model_sbml, "_LAST_CONVERTED", None)
    source = _l2_source(tmp_path)
    xml, error = converted_l3v2(tmp_path, "00001", source, "l2v4")
    assert "level 2 version 4" in error
    assert not xml.exists()
    assert not (tmp_path / "00001-sbml-l3v2-converted.json").exists()


def test_a_case_libsbml_refuses_has_the_status_not_converted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_case` answers `not_converted`, not `not_read`."""
    monkeypatch.setattr(
        libsbml.SBMLDocument, "setLevelAndVersion", lambda *args, **kwargs: False
    )
    # the conversion of the text a test before converted is kept
    monkeypatch.setattr(model_sbml, "_LAST_CONVERTED", None)
    directory = _case(tmp_path, "00002")
    (directory / "00002-sbml-l3v2.xml").unlink()
    _l2_source(directory).rename(directory / "00002-sbml-l2v4.xml")
    case = SemanticCase.from_directory(directory)
    assert case is not None and case.conversion_error
    result = run_case(case)
    assert result.status is CaseStatus.NOT_CONVERTED


def test_the_sidecar_is_written_after_its_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader which trusts the sidecar finds the document: it is written first."""
    from sbmlsim.testsuite import cases

    real = cases.write_text_atomic
    seen: list[tuple[str, bool]] = []

    def record(path: Path, text: str) -> None:
        if path.suffix == ".json":
            seen.append(
                (path.name, (tmp_path / "00001-sbml-l3v2-converted.xml").exists())
            )
        real(path, text)

    monkeypatch.setattr(cases, "write_text_atomic", record)
    converted_l3v2(tmp_path, "00001", _l2_source(tmp_path), "l2v4")
    assert seen == [("00001-sbml-l3v2-converted.json", True)]


def test_an_unwritable_case_directory_names_the_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A conversion which cannot be cached fails naming the case and directory."""
    from sbmlsim.testsuite import cases

    def refuse(path: Path, text: str) -> None:
        raise PermissionError("read only")

    monkeypatch.setattr(cases, "write_text_atomic", refuse)
    with pytest.raises(OSError, match=r"'00001'.*" + re.escape(str(tmp_path))):
        converted_l3v2(tmp_path, "00001", _l2_source(tmp_path), "l2v4")
