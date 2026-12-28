"""The fit and the report of a fit of a project: start, fixed adopted fits, adoption.

The fit of the toy project (`tests.project_toy`), whose problem `DECAY` fits
the rate `k` of the decay in about a second, with its profiles, report and
adoption; the adopted fits of a test are given by replacing the project of
the package for the test.
"""

import dataclasses
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, override

import libsbml
import pytest

from sbmlsim import run
from sbmlsim.fit import (
    FitData,
    FitMapping,
    FitMappingCollection,
    FitParameter,
    FitSettings,
)
from sbmlsim.fit.cli import FitDefinition
from sbmlsim.fit.error_model import ErrorModel
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import ObjectiveType
from sbmlsim.fit.result import FIT_ID, OptimizationResult
from sbmlsim.project import Project, write_adopted
from sbmlsim.run import ConfigurationError, PlanMismatch, cli
from sbmlsim.run.context import load_spec
from sbmlsim.run.fit_kinds import FitSpec, IdentifiabilitySpec, ReportSpec
from tests.project_toy import PROJECT, TOY_PATH
from tests.project_toy.experiments import ToyDecay

ROOT = Path(__file__).parents[2]
TOY = "tests.project_toy:PROJECT"

#: one repeat of the fit of the toy project
FIT: dict[str, Any] = {"project": TOY, "subset": "DECAY", "repeats": 1, "seed": 1}

#: the fit adopted with its profiles and its report
ADOPT: dict[str, Any] = {
    **FIT,
    "identifiability": True,
    "profile": {"max_points": 3},
    "posterior": True,
    "sample": {"samples": 100},
    "report": True,
    "mapping_figures": False,
    "adopt": True,
}

#: the id of a hand-made adopted fit of another subset
OTHER = "OTHER_20260101_000000__abcde"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _status() -> str:
    """Get the changes of the toy project in the checkout."""
    return subprocess.run(
        ["git", "status", "--porcelain", "tests/project_toy"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


@pytest.fixture(scope="module")
def adopted_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get the out of the adopted fit of the toy project."""
    out = tmp_path_factory.mktemp("adopt") / "out"
    before = _status()
    run.execute("fit", ADOPT, out, workers=1)
    assert _status() == before
    return out


def _with_project(monkeypatch: pytest.MonkeyPatch, project: Project) -> None:
    """Replace the project of the toy package for a test."""
    monkeypatch.setattr("tests.project_toy.PROJECT", project)


def _adopted_project(out: Path) -> Project:
    """Get the toy project whose adopted fits are the ones a fit adopted in `out`."""
    return PROJECT.replace(fits_dir=out / "fits", adopted=out / "adopted.json")


# ----------------------------------------------------------------------------
# adopt
# ----------------------------------------------------------------------------
def test_the_posterior_of_a_fit_reuses_its_fisher_information(
    adopted_out: Path,
) -> None:
    """A fit of least squares has the posterior of the Fisher covariance."""
    from sbmlsim.fit.cli import load_fit_records
    from sbmlsim.fit.posterior import ParameterPosterior

    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    posterior = ParameterPosterior.read(adopted_out / fit_id)
    fisher = load_fit_records(adopted_out / fit_id).fisher
    assert fisher is not None
    assert posterior.pids == ["k"]
    assert posterior.covariance[0, 0] == pytest.approx(fisher.covariance[0, 0])
    assert _json(adopted_out / "summary.json")["posterior_problems"] == len(
        posterior.problems
    )


def test_a_fit_samples_its_posterior(adopted_out: Path) -> None:
    """The samples of the best run are a record of the fit, with the seed of the fit."""
    from sbmlsim.fit.cli import load_fit_records
    from sbmlsim.fit.records import AdoptedRecord
    from sbmlsim.fit.sampling import PosteriorSample

    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    sample = PosteriorSample.read(adopted_out / fit_id)
    assert sample.pids == ["k"]
    assert sample.method == "ensemble"
    assert sample.chains.shape[1] == 101
    # the plan gave the sampling the seed of the fit
    planned = FitSpec.model_validate(_json(adopted_out / "spec.json"))
    assert planned.sample is not None
    assert planned.sample.seed == planned.seed == 1
    assert sample.settings["seed"] == 1
    summary = _json(adopted_out / "summary.json")
    assert summary["sample_problems"] == len(sample.problems)
    assert summary["sample_rhat"] == pytest.approx(max(sample.rhat))
    assert summary["sample_ess"] == pytest.approx(min(sample.ess))
    # the report of the fit shows them and writes their table
    records = load_fit_records(adopted_out / fit_id)
    assert records.sample is not None
    assert (adopted_out / fit_id / "posterior_sample.tsv").exists()
    html = (adopted_out / fit_id / "index.html").read_text(encoding="utf-8")
    assert '<section id="posterior-samples">' in html
    # the adopted record keeps them next to the Laplace posterior
    record = adopted_out / "fits" / fit_id
    for name in ("posterior_sample.json", "posterior_sample.tsv"):
        assert (record / name).exists(), name
    adopted = AdoptedRecord.load(record)
    assert adopted.sample is not None
    assert adopted.sample.to_dict() == sample.to_dict()
    assert adopted.posterior is not None
    # which stays the source of the correlation of the parameters
    assert adopted.correlation().source == "nothing to correlate"


def test_samples_of_other_values_are_refused(adopted_out: Path, tmp_path: Path) -> None:
    from sbmlsim.fit.records import AdoptedRecord

    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    directory = tmp_path / fit_id
    shutil.copytree(adopted_out / "fits" / fit_id, directory)
    path = directory / "posterior_sample.json"
    content = _json(path)
    content["values"] = [2.0 * v for v in content["values"]]
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match=r"samples of the posterior .* another"):
        AdoptedRecord.load(directory)


def test_a_resumed_fit_keeps_its_samples(
    adopted_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sbmlsim.fit import sampling

    out = tmp_path / "out"
    shutil.copytree(adopted_out, out)
    (fit_id,) = _json(out / "adopted.json")["fits"].values()
    before = (out / fit_id / "posterior_sample.json").read_bytes()

    def sampled(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a resumed fit samples again")

    monkeypatch.setattr(sampling, "posterior_sample", sampled)
    summary = run.execute("fit", ADOPT, out, workers=1, resume=True)
    assert (out / fit_id / "posterior_sample.json").read_bytes() == before
    assert (
        summary["sample_problems"]
        == _json(adopted_out / "summary.json")["sample_problems"]
    )


def test_an_adopted_fit_has_the_id_of_a_fit(adopted_out: Path) -> None:
    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    assert _json(adopted_out / "adopted.json") == {"fits": {"DECAY": fit_id}}
    assert FIT_ID.match(fit_id)
    planned = FitSpec.model_validate(_json(adopted_out / "spec.json"))
    assert planned.opid == fit_id
    summary = _json(adopted_out / "summary.json")
    assert summary["adopted"] == f"fits/{fit_id}"
    assert summary["n_parameters"] == 1


def test_the_adopted_record_is_in_the_out(adopted_out: Path) -> None:
    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    records = adopted_out / fit_id
    for name in ("identifiability.json", "fisher.json", "report.pdf", "index.html"):
        assert (records / name).exists(), name
    record = adopted_out / "fits" / fit_id
    for name in (
        "parameters.json",
        "identifiability.json",
        "fisher.json",
        "posterior.json",
    ):
        assert (record / name).exists(), name
    assert (record / "report.typ").exists()
    assert not (record / "index.html").exists()
    # the project reads the record once it is committed
    project = _adopted_project(adopted_out)
    assert project.adopted_record(fit_id) == record
    assert project.fit_records()["k"].fit_id == fit_id


def test_the_report_of_the_fit_has_the_context_of_the_project(
    adopted_out: Path,
) -> None:
    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    typst = (adopted_out / fit_id / "report.typ").read_text(encoding="utf-8")
    assert "toy: fit DECAY" in typst


def test_an_adopted_fit_of_another_id_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="is a fit of 'PK'"):
        run.plan("fit", {**ADOPT, "opid": "PK_20261106_120000__abcde"})
    with pytest.raises(ConfigurationError, match="id of a fit"):
        run.plan("fit", {**ADOPT, "opid": "DECAY"})
    with pytest.raises(ConfigurationError, match="identifiability"):
        run.plan("fit", {**FIT, "adopt": True})
    with pytest.raises(ConfigurationError, match="profile"):
        run.plan("fit", {**FIT, "identifiability": True, "profile": {"x": 1}})
    with pytest.raises(ConfigurationError, match="profile settings"):
        run.plan("fit", {**FIT, "identifiability": True, "profile": {"max_points": 0}})


def test_the_fit_profiles_the_given_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sbmlsim.fit import identifiability

    with pytest.raises(ConfigurationError, match="not distinct parameters"):
        run.plan("fit", {**FIT, "identifiability": True, "profile": {"pids": ["x"]}})
    given: list[object] = []
    profile = identifiability.profile_likelihood

    def recording(*args: Any, **kwargs: Any) -> Any:
        given.append(kwargs.get("pids"))
        return profile(*args, **kwargs)

    monkeypatch.setattr(identifiability, "profile_likelihood", recording)
    spec = {
        **FIT,
        "identifiability": True,
        "fisher": False,
        "profile": {"max_points": 3, "pids": ["k"]},
    }
    run.execute("fit", spec, tmp_path / "out", workers=1)
    assert given == [["k"]]
    result = _json(tmp_path / "out" / "DECAY" / "identifiability.json")
    assert list(result["profiles"]) == ["k"]


def test_an_adopted_fit_is_reported_by_default() -> None:
    adopt = {**FIT, "identifiability": True, "adopt": True}
    assert FitSpec.model_validate(adopt).report
    assert not FitSpec.model_validate({**adopt, "report": False}).report
    assert not FitSpec.model_validate(FIT).report


def test_a_fit_without_adopt_keeps_the_subset_as_its_id() -> None:
    planned = run.plan("fit", FIT)
    assert isinstance(planned, FitSpec)
    assert planned.opid == "DECAY"


# ----------------------------------------------------------------------------
# report of the adopted fits
# ----------------------------------------------------------------------------
def test_the_report_of_every_adopted_fit(
    adopted_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_project(monkeypatch, _adopted_project(adopted_out))
    out = tmp_path / "out"
    summary = run.execute(
        "report",
        {"project": TOY, "subset": "all", "adopted": True, "mapping_figures": False},
        out,
    )
    (fit_id,) = _adopted_project(adopted_out).adopted_fits().values()
    assert summary == {"reports": {"DECAY": fit_id}}
    typst = (out / fit_id / "report.typ").read_text(encoding="utf-8")
    assert "toy: fit DECAY" in typst
    assert (out / fit_id / "report.pdf").read_bytes().startswith(b"%PDF")
    # the report of the subset alone
    single = tmp_path / "single"
    run.execute(
        "report",
        {"project": TOY, "subset": "DECAY", "adopted": True, "mapping_figures": False},
        single,
    )
    assert (single / fit_id / "index.html").exists()


def test_the_report_of_an_adopted_fit_is_the_report_of_its_record(
    adopted_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The adopted fit is reported as its record with the input `fit` is."""
    project = _adopted_project(adopted_out)
    _with_project(monkeypatch, project)
    (fit_id,) = project.adopted_fits().values()
    adopted = tmp_path / "adopted"
    run.execute(
        "report",
        {"project": TOY, "subset": "all", "adopted": True, "mapping_figures": False},
        adopted,
    )
    single = tmp_path / "single"
    run.execute(
        "report",
        {"project": TOY, "subset": "DECAY", "mapping_figures": False},
        single,
        inputs={"fit": project.adopted_record(fit_id)},
    )
    assert (adopted / fit_id / "report.typ").read_text(encoding="utf-8") == (
        single / "report" / "report.typ"
    ).read_text(encoding="utf-8")


def test_the_report_of_a_project_without_adopted_fits(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="no adopted fit"):
        run.execute(
            "report", {"project": TOY, "subset": "all", "adopted": True}, tmp_path
        )
    with pytest.raises(ValueError, match="input 'fit'"):
        ReportSpec(project=TOY, subset="all", adopted=True, fit=tmp_path)


def test_an_adopted_fit_without_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = tmp_path / "fits"
    fits.mkdir()
    write_adopted(fits / "adopted.json", {"DECAY": "DECAY_20260101_000000__abcde"})
    _with_project(monkeypatch, PROJECT.replace(fits_dir=fits))
    with pytest.raises(ConfigurationError, match=r"no .*parameters\.json"):
        run.execute(
            "report",
            {"project": TOY, "subset": "all", "adopted": True},
            tmp_path / "out",
        )


# ----------------------------------------------------------------------------
# the fixed adopted fits
# ----------------------------------------------------------------------------
def test_a_fit_records_the_fixed_adopted_fits(
    adopted_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The adopted fit of another subset is fixed and named in the report."""
    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    fits = tmp_path / "fits"
    shutil.copytree(adopted_out / "fits" / fit_id, fits / OTHER)
    write_adopted(fits / "adopted.json", {"OTHER": OTHER})
    _with_project(monkeypatch, PROJECT.replace(fits_dir=fits))

    out = tmp_path / "out"
    run.execute(
        "fit",
        {**FIT, "report": True, "mapping_figures": False},
        out,
        workers=1,
    )
    provenance = _json(out / "DECAY" / "optimization_result.json")["provenance"]
    assert provenance["arguments"]["fixed_fits"] == [OTHER]
    # the fit optimizes `k` itself, the value of the adopted fit is not fixed
    assert provenance["fixed_values"] == {}
    typst = (out / "DECAY" / "report.typ").read_text(encoding="utf-8")
    assert "were fixed at their fitted values" in typst
    planned = FitSpec.model_validate(_json(out / "spec.json"))
    assert (planned.fixed_fits, planned.fixed_values) == ([OTHER], {})

    # a repeat run again records the fixed fits of the plan, although the
    # adopted fits of the project changed
    _with_project(monkeypatch, PROJECT.replace(fits_dir=tmp_path / "empty"))
    (out / "DECAY" / "runs" / "DECAY_run_0.json").unlink()
    run.execute(
        "fit",
        {**FIT, "report": True, "mapping_figures": False},
        out,
        workers=1,
        resume=True,
    )
    provenance = _json(out / "DECAY" / "optimization_result.json")["provenance"]
    assert provenance["arguments"]["fixed_fits"] == [OTHER]

    # without record_adopted nothing is recorded
    plain = tmp_path / "plain"
    run.execute("fit", {**FIT, "record_adopted": False}, plain, workers=1)
    provenance = _json(plain / "DECAY" / "optimization_result.json")["provenance"]
    assert "fixed_fits" not in provenance["arguments"]
    assert provenance["fixed_values"] == {}


def test_a_project_without_adopted_fits_records_no_fixed_fits(tmp_path: Path) -> None:
    """The default `record_adopted` changes nothing for a project without adopted fits."""
    out = tmp_path / "out"
    run.execute(
        "fit", {**FIT, "report": True, "mapping_figures": False}, out, workers=1
    )
    provenance = _json(out / "DECAY" / "optimization_result.json")["provenance"]
    assert provenance["arguments"]["fixed_fits"] == []
    assert provenance["fixed_values"] == {}
    typst = (out / "DECAY" / "report.typ").read_text(encoding="utf-8")
    assert "were fixed" not in typst


# ----------------------------------------------------------------------------
# start
# ----------------------------------------------------------------------------
def test_a_fit_starts_from_a_point(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run.execute("fit", {**FIT, "start": {"k": 0.3}}, out, workers=1)
    planned = FitSpec.model_validate(_json(out / "spec.json"))
    assert (planned.start, planned.start_from) == ({"k": 0.3}, None)
    result = _json(out / "DECAY" / "optimization_result.json")
    assert result["provenance"]["start_values"] == {"k": 0.3}
    (repeat,) = result["fits"]
    assert repeat["x0"] == [0.3]
    assert result["provenance"]["arguments"]["start"] == {"k": 0.3}
    # the definition of the project keeps its own start value
    (parameter,) = PROJECT.fit("DECAY").parameters
    assert parameter.start_value == 0.5


def test_a_fit_starts_from_another_fit(adopted_out: Path, tmp_path: Path) -> None:
    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    best = _json(adopted_out / fit_id / "parameters.json")["sets"][0]["values"]["k"]
    out = tmp_path / "out"
    start = str(adopted_out / fit_id)
    run.execute("fit", {**FIT, "start": start}, out, workers=1)
    planned = FitSpec.model_validate(_json(out / "spec.json"))
    assert planned.start == {"k": pytest.approx(best, rel=1e-12)}
    # the provenance names the records of the fit by their name, no path
    assert planned.start_from == fit_id
    result = OptimizationResult.from_json(out / "DECAY" / "optimization_result.json")
    assert result.provenance is not None
    assert result.provenance.start_values == {"k": pytest.approx(best, rel=1e-12)}
    assert result.provenance.arguments["start"] == fit_id


def test_a_relative_start_of_a_spec_file_is_relative_to_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "start.json").write_text(json.dumps({"k": 0.3}), encoding="utf-8")
    spec = specs / "fit.json"
    spec.write_text(json.dumps({**FIT, "start": "start.json"}), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    out = tmp_path / "out"
    run.execute("fit", spec, out, workers=1)
    planned = FitSpec.model_validate(_json(out / "spec.json"))
    assert planned.start == {"k": 0.3}
    assert planned.start_from == "start.json"

    # a resume after the start file was deleted is a resume of the same spec,
    # which starts from the planned point
    (specs / "start.json").unlink()
    (out / "DECAY" / "runs" / "DECAY_run_0.json").unlink()
    run.execute("fit", spec, out, workers=1, resume=True)
    result = _json(out / "DECAY" / "optimization_result.json")
    assert result["provenance"]["start_values"] == {"k": 0.3}


def test_a_fit_id_of_a_spec_file_stays_an_id(
    adopted_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start of the form of a fit id is found in the fits of the project."""
    project = _adopted_project(adopted_out)
    (fit_id,) = project.adopted_fits().values()
    _with_project(monkeypatch, project)
    spec = tmp_path / "fit.json"
    spec.write_text(json.dumps({**FIT, "start": fit_id}), encoding="utf-8")
    # a file of that name next to the spec does not make it a path
    (tmp_path / fit_id).mkdir()
    loaded = load_spec(run.get_kind("fit"), spec)
    assert isinstance(loaded, FitSpec)
    assert loaded.start == fit_id
    # another name is a path relative to the spec file
    spec.write_text(json.dumps({**FIT, "start": "point.json"}), encoding="utf-8")
    relative = load_spec(run.get_kind("fit"), spec)
    assert isinstance(relative, FitSpec)
    assert relative.start == str(tmp_path / "point.json")


def test_a_resume_starts_from_the_planned_point(
    adopted_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start an adopted fit gave is kept although the adopted fits changed."""
    project = _adopted_project(adopted_out)
    (fit_id,) = project.adopted_fits().values()
    _with_project(monkeypatch, project)
    out = tmp_path / "out"
    run.execute("fit", {**FIT, "start": fit_id}, out, workers=1)
    planned = FitSpec.model_validate(_json(out / "spec.json"))
    assert planned.start_from == fit_id
    # the adopted fit is gone, the lost repeat runs again from the planned point
    _with_project(monkeypatch, PROJECT.replace(fits_dir=tmp_path / "empty"))
    (out / "DECAY" / "runs" / "DECAY_run_0.json").unlink()
    run.execute("fit", {**FIT, "start": fit_id}, out, workers=1, resume=True)
    result = OptimizationResult.from_json(out / "DECAY" / "optimization_result.json")
    assert result.provenance is not None
    assert result.provenance.start_values == planned.start


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"start": {"x": 0.3}}, "not fitted"),
        ({"start": {"k": 2.0}}, "outside of its bounds"),
        ({"start": "DECAY_nofit"}, "neither a json file nor a fit"),
        ({"start": {"k": 0.3}, "repeats": 2}, "identical"),
        ({"start": {"k": 0.3}, "algorithm": "DE"}, "least squares"),
        ({"start": {"k": 0.3}, "optimizer": {"sampling": "UNIFORM"}}, "sampling"),
    ],
)
def test_a_start_which_cannot_be_used_is_refused(
    changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        run.plan("fit", {**FIT, **changes})


# ----------------------------------------------------------------------------
# remainders
# ----------------------------------------------------------------------------
def _remainder_project(directory: Path) -> Project:
    """Get a project whose model has the remainder `f_c = 1 - f_a - f_b`."""
    doc = libsbml.SBMLDocument(3, 2)
    model = doc.createModel()
    for pid, value in (("f_a", 0.2), ("f_b", 0.3), ("f_c", 0.5)):
        parameter = model.createParameter()
        parameter.setId(pid)
        parameter.setValue(value)
        parameter.setConstant(True)
    assignment = model.createInitialAssignment()
    assignment.setSymbol("f_c")
    assignment.setMath(libsbml.parseL3Formula("1 - f_a - f_b"))
    libsbml.writeSBMLToFile(doc, str(directory / "model.xml"))
    return Project(
        name="remainder",
        root=directory,
        variants={"default": Path("model.xml")},
        fits={
            "F": FitDefinition(
                mapping_collections=dict,
                parameters=[
                    FitParameter(
                        pid="f_a", start_value=0.1, lower_bound=0.01, upper_bound=0.8
                    )
                ],
                base_path=TOY_PATH,
                data_path=TOY_PATH,
            )
        },
    )


def test_the_plan_refuses_a_remainder_which_can_become_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_project(monkeypatch, _remainder_project(tmp_path))
    with pytest.raises(ConfigurationError, match="remainder 'f_c'"):
        run.plan("fit", {"project": TOY, "subset": "F"})


def test_the_report_of_a_record_without_provenance(
    adopted_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report states that the provenance was not recorded and names no fixed fits."""
    (fit_id,) = _json(adopted_out / "adopted.json")["fits"].values()
    fits = tmp_path / "fits"
    shutil.copytree(adopted_out / "fits" / fit_id, fits / fit_id)
    path = fits / fit_id / "optimization_result.json"
    data = _json(path)
    assert data["provenance"] is not None
    data["provenance"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    write_adopted(fits / "adopted.json", {"DECAY": fit_id})
    _with_project(monkeypatch, PROJECT.replace(fits_dir=fits))
    out = tmp_path / "out"
    run.execute(
        "report",
        {"project": TOY, "subset": "all", "adopted": True, "mapping_figures": False},
        out,
    )
    typst = (out / fit_id / "report.typ").read_text(encoding="utf-8")
    assert "not recorded" in typst
    assert "were fixed" not in typst


# ----------------------------------------------------------------------------
# the adopt kind
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def finished_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get the out of a finished fit with its profiles, not adopted."""
    out = tmp_path_factory.mktemp("finished") / "out"
    run.execute(
        "fit",
        {
            **FIT,
            "opid": "DECAY_20261106_120000__abcde",
            "identifiability": True,
            "profile": {"max_points": 3},
            "report": True,
            "mapping_figures": False,
        },
        out,
        workers=1,
    )
    return out


def test_the_adopt_kind_adopts_a_finished_fit(
    finished_out: Path, tmp_path: Path
) -> None:
    fit_id = "DECAY_20261106_120000__abcde"
    out = tmp_path / "out"
    before = _status()
    summary = run.execute("adopt", {"project": TOY}, out, inputs={"fit": finished_out})
    assert _status() == before
    assert summary == {"subset": "DECAY", "opid": fit_id, "adopted": f"fits/{fit_id}"}
    assert _json(out / "adopted.json") == {"fits": {"DECAY": fit_id}}
    record = out / "fits" / fit_id
    for name in ("parameters.json", "identifiability.json", "report.typ"):
        assert (record / name).exists(), name
    # nothing temporary is left next to the record
    assert [p.name for p in (out / "fits").iterdir()] == [fit_id]
    # the records directory itself is an input as well
    direct = tmp_path / "direct"
    run.execute(
        "adopt", {"project": TOY}, direct, inputs={"fit": finished_out / fit_id}
    )
    assert (direct / "fits" / fit_id / "parameters.json").exists()


def test_the_adopt_kind_refuses_an_adopted_fit_unless_forced(
    finished_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit_id = "DECAY_20261106_120000__abcde"
    first = tmp_path / "first"
    run.execute("adopt", {"project": TOY}, first, inputs={"fit": finished_out})
    _with_project(monkeypatch, _adopted_project(first))
    with pytest.raises(ConfigurationError, match="adopted already"):
        run.execute(
            "adopt", {"project": TOY}, tmp_path / "again", inputs={"fit": finished_out}
        )
    run.execute(
        "adopt",
        {"project": TOY, "force": True},
        tmp_path / "forced",
        inputs={"fit": finished_out},
    )
    assert (tmp_path / "forced" / "fits" / fit_id / "parameters.json").exists()


def test_the_adopt_kind_needs_a_fit_with_uncertainty(tmp_path: Path) -> None:
    out = tmp_path / "fit"
    run.execute("fit", {**FIT, "opid": "DECAY_20261106_120000__abcde"}, out, workers=1)
    with pytest.raises(ConfigurationError, match="neither a profile"):
        run.execute("adopt", {"project": TOY}, tmp_path / "out", inputs={"fit": out})
    with pytest.raises(ConfigurationError, match="needs the records"):
        run.execute("adopt", {"project": TOY}, tmp_path / "none")


def test_the_adopt_kind_needs_the_id_of_a_fit(tmp_path: Path) -> None:
    out = tmp_path / "fit"
    run.execute("fit", FIT, out, workers=1)
    with pytest.raises(ConfigurationError, match="not the id of a fit"):
        run.execute("adopt", {"project": TOY}, tmp_path / "out", inputs={"fit": out})


# ----------------------------------------------------------------------------
# a fit which did not converge (#946)
# ----------------------------------------------------------------------------
#: the fit of the toy project stopped after its first evaluation far from the
#: optimum, with profiles at 10 % confidence: a profile finds a cost lower than
#: the cost of the fit by more than the threshold
UNCONVERGED: dict[str, Any] = {
    **FIT,
    "opid": "DECAY_20261212_120000__abcde",
    "start": {"k": 0.9},
    "optimizer": {"max_nfev": 1},
    "identifiability": True,
    "profile": {"max_points": 10, "alpha": 0.1},
    "fisher": False,
}


@pytest.fixture(scope="module")
def unconverged_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get the out of a fit which stopped early, with its profiles, not adopted."""
    out = tmp_path_factory.mktemp("unconverged") / "out"
    summary = run.execute("fit", UNCONVERGED, out, workers=1)
    assert summary["not_converged"] is True
    assert summary["n_identifiable"] == 0
    return out


def test_the_profiles_of_a_fit_which_did_not_converge(unconverged_out: Path) -> None:
    """Every profile is `not_converged` and has no interval, none `identifiable`."""
    record = _json(unconverged_out / UNCONVERGED["opid"] / "identifiability.json")
    (profile,) = record["profiles"].values()
    assert profile["identifiability"] == "not_converged"
    assert profile["ci_lower"] is None and profile["ci_upper"] is None
    assert min(profile["costs"]) < record["cost"] - 1.0e-3


def test_the_adopt_kind_refuses_a_fit_which_did_not_converge(
    unconverged_out: Path, tmp_path: Path
) -> None:
    with pytest.raises(ConfigurationError, match="did not converge") as info:
        run.execute(
            "adopt", {"project": TOY}, tmp_path / "out", inputs={"fit": unconverged_out}
        )
    message = str(info.value)
    # the message names the better optimum: the profile, its value and cost
    assert "the profile of 'k'" in message
    assert "threshold" in message
    assert not (tmp_path / "out" / "fits").exists()


def test_a_fit_which_did_not_converge_is_not_adopted(tmp_path: Path) -> None:
    """The fit with `adopt` writes its records and refuses the adoption."""
    out = tmp_path / "out"
    spec = {**UNCONVERGED, "adopt": True, "report": False}
    del spec["opid"]
    with pytest.raises(ConfigurationError, match="did not converge"):
        run.execute("fit", spec, out, workers=1)
    assert not (out / "adopted.json").exists()
    assert not (out / "fits").exists()


# ----------------------------------------------------------------------------
# the subset all, a project without variants
# ----------------------------------------------------------------------------
def test_a_subset_named_all_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = PROJECT.replace(fits={"all": PROJECT.fit("DECAY")})
    with pytest.raises(ValueError, match="rename the subset"):
        project.load_fit_definitions()
    _with_project(monkeypatch, project)
    with pytest.raises(ConfigurationError, match="rename the subset"):
        run.plan("fit", {"project": TOY, "subset": "all"})


def test_the_adopt_kind_reports_a_project_whose_fits_are_not_read(
    finished_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _with_project(monkeypatch, PROJECT.replace(fits={"all": PROJECT.fit("DECAY")}))
    with pytest.raises(ConfigurationError, match="rename the subset"):
        run.execute(
            "adopt", {"project": TOY}, tmp_path / "out", inputs={"fit": finished_out}
        )


def test_a_project_without_variants_checks_no_remainders(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _with_project(monkeypatch, PROJECT.replace(variants={}))
    with caplog.at_level("INFO", logger="sbmlsim.run.fit_kinds"):
        run.plan("fit", FIT)
    assert "remainders of its models are not checked" in caplog.text


# ----------------------------------------------------------------------------
# the noise parameters of a fit of the likelihood (#934)
# ----------------------------------------------------------------------------
#: the profiles of a stored fit of the toy project, of a few points each
PROFILES: dict[str, Any] = {
    "project": TOY,
    "subset": "DECAY",
    "max_points": 3,
    "fisher": False,
}

#: the settings of a fit of the likelihood of a log error model
LIKELIHOOD = FitSettings(
    objective=ObjectiveType.LIKELIHOOD, error_model=ErrorModel(kind="log")
)


class ToyDecayB(ToyDecay):
    """The decay of A, whose noise is the one of the error group `B`."""

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        return {
            "fm_decay_B": FitMapping(
                self,
                reference=FitData(self, dataset="data_decay", xid="time", yid="A"),
                observable=FitData(self, task="task_decay", xid="time", yid="[A]"),
                error_group="B",
            )
        }


def _collections_two_studies() -> dict[str, list[FitMappingCollection]]:
    """Get the study of the decay and a study of the error group `B`."""
    return {
        "decay": [FitMappingCollection(ToyDecay, mappings=["fm_decay_A"])],
        "other": [FitMappingCollection(ToyDecayB)],
    }


def _likelihood_project(two_studies: bool = False) -> Project:
    """Get the toy project whose fit is one of the likelihood of a log error model.

    Its noise parameter `sigma_s__A` exists once the problem is initialized;
    with `two_studies` a second study adds `sigma_s__B`.
    """
    definition = dataclasses.replace(PROJECT.fit("DECAY"), settings=LIKELIHOOD)
    if two_studies:
        definition = dataclasses.replace(
            definition, mapping_collections=_collections_two_studies
        )
    return PROJECT.replace(fits={"DECAY": definition})


@pytest.fixture
def likelihood(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the fit of the toy project one of the likelihood, see `_likelihood_project`."""
    _with_project(monkeypatch, _likelihood_project())


def _planned(spec: dict[str, Any], **inputs: Path) -> IdentifiabilitySpec:
    planned = run.plan("identifiability", spec, inputs=inputs or None)
    assert isinstance(planned, IdentifiabilitySpec)
    return planned


@pytest.mark.usefixtures("likelihood")
def test_the_profiles_of_a_stored_fit_have_its_noise_parameters(
    tmp_path: Path,
) -> None:
    """The profiles of a stored fit are the ones of the fit: also of the noise."""
    fit = {
        **FIT,
        "identifiability": True,
        "fisher": False,
        "profile": {"max_points": 3},
    }
    run.execute("fit", fit, tmp_path / "fit", workers=1)
    fitted = _json(tmp_path / "fit" / "DECAY" / "identifiability.json")
    assert list(fitted["profiles"]) == ["k", "sigma_s__A"]

    # the plan of a workflow runs before the fit, without its records
    planned = _planned(PROFILES)
    assert (planned.pids, planned.units) == (["k", "sigma_s__A"], 2)
    assert planned.noise_parameters == ["sigma_s__A"]
    assert _planned(PROFILES, fit=tmp_path / "fit").pids == ["k", "sigma_s__A"]
    out = tmp_path / "profiles"
    run.execute(
        "identifiability", PROFILES, out, workers=1, inputs={"fit": tmp_path / "fit"}
    )
    assert _json(out / "spec.json")["pids"] == ["k", "sigma_s__A"]
    stored = _json(out / "identifiability.json")
    assert list(stored["profiles"]) == ["k", "sigma_s__A"]
    assert (out / "profiles" / "sigma_s__A.json").exists()


@pytest.mark.usefixtures("likelihood")
def test_a_noise_parameter_is_profiled_by_name() -> None:
    planned = _planned({**PROFILES, "pids": ["sigma_s__A"]})
    assert planned.pids == ["sigma_s__A"]
    run.plan(
        "fit",
        {**FIT, "identifiability": True, "profile": {"pids": ["k", "sigma_s__A"]}},
    )
    with pytest.raises(ConfigurationError, match=r"which has \['k', 'sigma_s__A'\]"):
        run.plan("identifiability", {**PROFILES, "pids": ["sigma_a__A"]})
    with pytest.raises(ConfigurationError, match=r"which has \['k', 'sigma_s__A'\]"):
        run.plan(
            "fit", {**FIT, "identifiability": True, "profile": {"pids": ["sigma_a__A"]}}
        )


@pytest.mark.usefixtures("likelihood")
def test_the_plan_resolves_the_noise_once_without_the_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plan reads the fit mappings alone, once: no model is loaded."""
    resolved: list[object] = []
    noise_pids = OptimizationProblem.noise_pids

    def counted(self: OptimizationProblem, settings: FitSettings) -> list[str]:
        resolved.append(settings)
        return noise_pids(self, settings)

    def refused(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the plan loaded a model")

    monkeypatch.setattr(OptimizationProblem, "noise_pids", counted)
    monkeypatch.setattr(OptimizationProblem, "initialize", refused)
    monkeypatch.setattr("sbmlsim.experiment.runner.load_model", refused)
    assert _planned(PROFILES).pids == ["k", "sigma_s__A"]
    assert len(resolved) == 1
    assert _planned({**PROFILES, "pids": ["k"]}).noise_parameters == ["sigma_s__A"]
    _with_project(monkeypatch, PROJECT)
    planned = _planned(PROFILES)
    assert (planned.pids, planned.noise_parameters) == (["k"], [])


def test_the_plan_resolves_the_noise_of_the_studies_of_the_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fit limited to studies has the noise parameters of these studies alone.

    The plan of a workflow, without the records, takes the studies of the
    spec; with the records the ones the fit recorded. A unit of a plan of
    other noise parameters than the stored fit has is refused, naming them.
    """
    _with_project(monkeypatch, _likelihood_project(two_studies=True))
    decay = {**PROFILES, "studies": ["decay"]}
    assert _planned(PROFILES).pids == ["k", "sigma_s__A", "sigma_s__B"]
    assert _planned(decay).pids == ["k", "sigma_s__A"]
    with pytest.raises(ConfigurationError, match="studies of the profiles"):
        run.plan("identifiability", {**PROFILES, "studies": ["x"]})
    with pytest.raises(ConfigurationError, match="not distinct parameters"):
        run.plan(
            "fit",
            {
                **FIT,
                "studies": ["decay"],
                "identifiability": True,
                "profile": {"pids": ["sigma_s__B"]},
            },
        )

    fit_out = tmp_path / "fit"
    run.execute("fit", {**FIT, "studies": ["decay"]}, fit_out, workers=1)
    # with the records the plan takes the studies of the fit
    assert _planned(PROFILES, fit=fit_out).pids == ["k", "sigma_s__A"]
    spec_file = tmp_path / "profiles.json"
    spec_file.write_text(json.dumps(PROFILES), encoding="utf-8")
    planned_file = tmp_path / "planned.json"
    assert (
        cli.main(
            [
                "plan",
                "identifiability",
                str(spec_file),
                "-o",
                str(planned_file),
                "--input",
                f"fit={fit_out}",
            ]
        )
        == 0
    )
    assert _json(planned_file)["pids"] == ["k", "sigma_s__A"]

    # the plan of all studies has the noise of B, which the fit has not
    planned = _planned(PROFILES)
    inputs = {"fit": fit_out}
    with pytest.raises(PlanMismatch, match=r"has \['sigma_s__B'\] which the fit"):
        run.compute_unit("identifiability", planned, 0, tmp_path / "all", inputs=inputs)
    with pytest.raises(PlanMismatch, match="sigma_s__B"):
        run.merge("identifiability", planned, tmp_path / "all", inputs=inputs)
    run.compute_unit(
        "identifiability", _planned(decay), 0, tmp_path / "decay", inputs=inputs
    )


def test_a_plan_of_other_settings_than_the_fit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan of least squares misses the noise of a stored fit of the likelihood."""
    _with_project(monkeypatch, _likelihood_project())
    fit_out = tmp_path / "fit"
    run.execute("fit", FIT, fit_out, workers=1)
    _with_project(monkeypatch, PROJECT)
    planned = _planned(PROFILES)
    assert (planned.pids, planned.noise_parameters) == (["k"], [])
    with pytest.raises(PlanMismatch, match=r"misses \['sigma_s__A'\]"):
        run.compute_unit(
            "identifiability", planned, 0, tmp_path / "out", inputs={"fit": fit_out}
        )
