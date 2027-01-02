"""The kinds of a fit, run whole and split into units on the iv problem of HCTZ.

The fit, its profiles, its Fisher information, its report and its PEtab problem.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim import run
from sbmlsim.engine import import_core
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import RUN_IN_THE_ENGINE
from sbmlsim.fit.result import OptimizationResult
from sbmlsim.run import ConfigurationError, PlanMismatch
from sbmlsim.run.fit_kinds import (
    FisherSpec,
    FitSpec,
    IdentifiabilitySpec,
    ProfileSpec,
)
from sbmlsim.run.units import MissingUnits

PROJECT = "examples.hctz_fitting.project:PROJECT"
ROOT = Path(__file__).parents[2]

#: a fit of three repeats which stop after a few steps
FIT: dict[str, Any] = {
    "project": PROJECT,
    "subset": "IV",
    "repeats": 3,
    "seed": 1,
    "optimizer": {"max_nfev": 3},
}

#: the profiles of two parameters of a few points each
IDENTIFIABILITY: dict[str, Any] = {
    "project": PROJECT,
    "subset": "IV",
    "pids": ["GU__HCTZABS_k", "KI__HCTZEX_k"],
    "max_points": 2,
    "optimizer": {"max_nfev": 2},
}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _no_simrun_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run of the tests is no task of simrun, whatever the environment."""
    for name in list(os.environ):
        if name.startswith("SIMRUN_"):
            monkeypatch.delenv(name)


@pytest.fixture(scope="module")
def fit_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get the out of a whole fit, which the other kinds start from."""
    out = tmp_path_factory.mktemp("fit") / "out"
    run.execute("fit", FIT, out, workers=1)
    return out


@pytest.fixture(scope="module")
def identifiability_out(
    fit_out: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Get the out of a whole identifiability analysis of the fit."""
    out = tmp_path_factory.mktemp("identifiability") / "out"
    run.execute(
        "identifiability", IDENTIFIABILITY, out, workers=1, inputs={"fit": fit_out}
    )
    return out


def _result(out: Path) -> OptimizationResult:
    return OptimizationResult.from_json(out / "IV" / "optimization_result.json")


def _assert_same_fits(a: OptimizationResult, b: OptimizationResult) -> None:
    np.testing.assert_array_equal(a.df_fits.cost.to_numpy(), b.df_fits.cost.to_numpy())
    np.testing.assert_array_equal(np.stack(a.df_fits.x), np.stack(b.df_fits.x))


def test_fit_writes_the_records(fit_out: Path) -> None:
    records = fit_out / "IV"
    assert sorted(p.name for p in (records / "runs").glob("*.json")) == [
        f"IV_run_{k}.json" for k in range(3)
    ]
    for name in ("optimization_result.json", "parameters.json", "fits.tsv"):
        assert (records / name).exists()
    assert not (fit_out / "adopted.json").exists()
    planned = FitSpec.model_validate(_json(fit_out / "spec.json"))
    assert (planned.opid, planned.seed, planned.units) == ("IV", 1, 3)
    summary = _json(fit_out / "summary.json")
    assert summary["opid"] == "IV"
    assert summary["repeats"] == 3
    assert 0 <= summary["converged"] <= 3
    assert summary["best_cost"] == pytest.approx(_result(fit_out).df_fits.cost.min())
    assert len(_json(records / "parameters.json")["sets"]) == 1


def test_the_records_of_a_fit_say_where_its_optimizer_ran(fit_out: Path) -> None:
    """A fit runs in sbmlsim-core, which its records say."""
    records = fit_out / "IV"
    assert _json(fit_out / "summary.json")["optimizer_of"] == RUN_IN_THE_ENGINE
    assert (
        _json(records / "optimization_result.json")["optimizer_of"] == RUN_IN_THE_ENGINE
    )
    assert (
        _json(records / "runs" / "IV_run_0.json")["optimizer_of"] == RUN_IN_THE_ENGINE
    )
    assert _result(fit_out).optimizer_of == RUN_IN_THE_ENGINE


def test_a_fit_in_python_is_refused_by_the_plan(tmp_path: Path) -> None:
    """`engine_fit` of a spec of sbmlsim 0.61 is no field any more."""
    with pytest.raises(ConfigurationError, match="engine_fit"):
        run.plan("fit", {**FIT, "repeats": 1, "engine_fit": True})


def test_an_argument_the_engine_does_not_run_is_refused_by_the_plan() -> None:
    """An argument of scipy which sbmlsim-core does not run is named by the plan."""
    with pytest.raises(ConfigurationError, match="'method'"):
        run.plan("fit", {**FIT, "optimizer": {"method": "lm"}})


def test_fit_plan_draws_a_seed() -> None:
    planned = run.plan("fit", {"project": PROJECT, "subset": "IV", "repeats": 130})
    assert isinstance(planned, FitSpec)
    assert planned.seed is not None
    assert planned.opid == "IV"
    assert planned.units == 44
    assert run.count_units("fit", planned) == 44


def test_fit_plan_refuses_an_unknown_subset() -> None:
    with pytest.raises(ConfigurationError, match="NONE"):
        run.plan("fit", {"project": PROJECT, "subset": "NONE"})


def test_fit_split_equals_fit(fit_out: Path, tmp_path: Path) -> None:
    planned = run.plan("fit", FIT)
    out = tmp_path / "split"
    for index in range(run.count_units("fit", planned)):
        run.compute_unit("fit", planned, index, out)
    summary = run.merge("fit", planned, out)

    _assert_same_fits(_result(out), _result(fit_out))
    whole = _json(fit_out / "summary.json")
    assert summary == whole


def test_fit_merge_names_the_missing_units(tmp_path: Path) -> None:
    planned = run.plan("fit", FIT)
    out = tmp_path / "split"
    run.compute_unit("fit", planned, 1, out)
    with pytest.raises(MissingUnits) as info:
        run.merge("fit", planned, out)
    assert info.value.missing == (0, 2)


def test_local_fit_shares_the_prepared_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local fit, profiles, Fisher matrix and report need one runtime."""
    prepared: list[str] = []
    initialize = OptimizationProblem._initialize_inplace

    def counted(self: OptimizationProblem, *args: Any, **kwargs: Any) -> None:
        prepared.append(self.opid)
        initialize(self, *args, **kwargs)

    monkeypatch.setattr(OptimizationProblem, "_initialize_inplace", counted)
    out = tmp_path / "out"
    run.execute(
        "fit",
        {
            **FIT,
            "identifiability": True,
            "profile": {"max_points": 1, "reoptimize": False},
            "report": True,
            "mapping_figures": False,
        },
        out,
        workers=1,
    )
    for name in ("identifiability.json", "fisher.json", "index.html"):
        assert (out / "IV" / name).is_file()
    assert prepared == ["IV"]


def test_fit_resume_runs_the_missing_repeats(
    fit_out: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    shutil.copytree(fit_out, out)
    (out / "IV" / "runs" / "IV_run_2.json").unlink()
    calls: list[list[int]] = []
    optimize = OptimizationProblem.optimize

    def counted(self: OptimizationProblem, *args: Any, **kwargs: Any) -> Any:
        calls.append(list(kwargs.get("indices") or []))
        return optimize(self, *args, **kwargs)

    monkeypatch.setattr(OptimizationProblem, "optimize", counted)
    run.execute("fit", FIT, out, workers=1, resume=True)

    assert calls == [[2]]
    _assert_same_fits(_result(out), _result(fit_out))


def test_a_resume_of_runs_of_0_59_is_refused(fit_out: Path, tmp_path: Path) -> None:
    """The stored repeats of a fit of 0.59 name no count weighting: not resumable.

    A run of the run layer started under an older version is run again; its
    records are migrated with `sbmlsim.fit.records.migrate` first if they are kept.
    """
    out = tmp_path / "out"
    shutil.copytree(fit_out, out)
    runs = out / "IV" / "runs"
    (runs / "IV_run_2.json").unlink()
    for path in runs.glob("IV_run_*.json"):
        stored = _json(path)
        del stored["settings"]["count_weighting"]
        path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="count_weighting"):
        run.execute("fit", FIT, out, workers=1, resume=True)


def test_a_fit_with_a_failing_repeat_completes_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeat which fails is a repeat of the fit: written, merged and kept on resume.

    The first repeat the engine reports is failed as sbmlsim-core fails a run
    with an error of its own (the status `Failed` and its message).
    """
    fit_of = OptimizationProblem._fit_of
    reported: list[int] = []

    def failing(
        self: OptimizationProblem, run: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        reported.append(1)
        if len(reported) == 1:
            run = {
                **run,
                "status": import_core().FIT_FAILED_RUN,
                "message": "the repeat explodes",
                "values": run["start"],
                "cost": float("inf"),
            }
        return fit_of(self, run, *args, **kwargs)

    monkeypatch.setattr(OptimizationProblem, "_fit_of", failing)
    out = tmp_path / "out"
    run.execute("fit", FIT, out, workers=1)
    runs = out / "IV" / "runs"
    assert len(list(runs.glob("*.json"))) == 3
    result = _result(out)
    assert result.size == 3
    failed = [fit for fit in result.fits if not fit.success]
    assert any("the repeat explodes" in fit.message for fit in failed)
    assert _json(out / "run.json")["status"] == "done"

    # a resume runs the repeat whose file is missing and keeps the failed one
    monkeypatch.setattr(OptimizationProblem, "_fit_of", fit_of)
    good = next(
        path
        for path in sorted(runs.glob("*.json"))
        if "the repeat explodes" not in path.read_text(encoding="utf-8")
    )
    good.unlink()
    run.execute("fit", FIT, out, workers=1, resume=True)
    resumed = _result(out)
    assert resumed.size == 3
    assert any("the repeat explodes" in fit.message for fit in resumed.fits)


def test_fit_adopt_needs_the_identifiability() -> None:
    """An adopted fit carries the uncertainty of its parameters.

    The adoption itself is tested on the toy project, `test_fit_kinds_project`.
    """
    with pytest.raises(ConfigurationError, match="identifiability"):
        run.plan("fit", {**FIT, "repeats": 1, "adopt": True})


def test_fit_records_the_provenance_argument(tmp_path: Path) -> None:
    """`--provenance FILE` reaches the records of the fit, without the variable."""
    sources = [{"name": "model", "sha": "abc", "dirty": False}]
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps(sources), encoding="utf-8")
    out = tmp_path / "out"
    run.execute("fit", {**FIT, "repeats": 1}, out, workers=1, provenance=provenance)

    for path in (
        out / "IV" / "optimization_result.json",
        out / "IV" / "runs" / "IV_run_0.json",
    ):
        recorded = _json(path)["provenance"]
        assert recorded["sources"] == sources
        assert recorded["git"] is None


def test_unit_with_another_plan_is_refused(tmp_path: Path) -> None:
    planned = run.plan("fit", FIT)
    assert isinstance(planned, FitSpec)
    other = planned.model_copy(update={"units": 99})
    with pytest.raises(PlanMismatch):
        run.compute_unit("fit", other, 0, tmp_path / "out")
    with pytest.raises(PlanMismatch):
        run.merge("fit", other, tmp_path / "merge")


def _profiles(out: Path) -> dict[str, Any]:
    d = _json(out / "identifiability.json")
    del d["duration"]
    return d


def test_identifiability_split_equals_whole(
    fit_out: Path, identifiability_out: Path, tmp_path: Path
) -> None:
    planned = run.plan("identifiability", IDENTIFIABILITY)
    assert isinstance(planned, IdentifiabilitySpec)
    assert planned.units == 2
    out = tmp_path / "split"
    inputs = {"fit": fit_out}
    for index in range(run.count_units("identifiability", planned)):
        run.compute_unit("identifiability", planned, index, out, inputs=inputs)
    summary = run.merge("identifiability", planned, out, inputs=inputs)

    assert _profiles(out) == _profiles(identifiability_out)
    assert _json(out / "fisher.json") == _json(identifiability_out / "fisher.json")
    assert sorted(p.name for p in (out / "profiles").glob("*.json")) == [
        "GU__HCTZABS_k.json",
        "KI__HCTZEX_k.json",
    ]
    assert summary == _json(identifiability_out / "summary.json")
    assert summary["n_parameters"] == 2
    for name in ("optimization_result.json", "parameters.json"):
        assert (out / name).read_bytes() == (fit_out / "IV" / name).read_bytes()


def test_the_records_of_an_analysis_say_where_it_was_walked(
    identifiability_out: Path,
) -> None:
    """sbmlsim-core walks the profiles, also of an argument `max_nfev`."""
    assert _json(identifiability_out / "summary.json")["profiles_of"] == (
        RUN_IN_THE_ENGINE
    )
    assert _json(identifiability_out / "identifiability.json")["profiles_of"] == (
        RUN_IN_THE_ENGINE
    )
    # the Fisher information of the merge says where its jacobian comes from
    summary = _json(identifiability_out / "summary.json")
    assert (
        summary["jacobian_of"]
        == _json(identifiability_out / "fisher.json")["jacobian_of"]
    )


@pytest.mark.parametrize(
    "setting", [{"engine_profiles": False}, {"scan_timeout": 60.0}]
)
def test_what_sbmlsim_core_does_not_walk_is_refused_by_the_plan(
    setting: dict[str, Any],
) -> None:
    """The fields of the scans of python of an analysis and a fit are no fields."""
    (name,) = setting
    with pytest.raises(ConfigurationError, match=name):
        run.plan("identifiability", {**IDENTIFIABILITY, **setting})
    with pytest.raises(ConfigurationError, match=name):
        run.plan(
            "fit",
            {**FIT, "repeats": 1, "identifiability": True, "profile": setting},
        )


def test_the_switch_of_the_jacobian_is_a_bool(tmp_path: Path) -> None:
    """`require_sensitivities` of a fit, an analysis and a Fisher information is a bool."""
    for kind, spec in [
        ("fit", {**FIT, "repeats": 1, "fisher": True}),
        ("identifiability", IDENTIFIABILITY),
        ("fisher", {"project": PROJECT, "subset": "IV"}),
    ]:
        planned = run.plan(kind, {**spec, "require_sensitivities": False})
        assert getattr(planned, "require_sensitivities") is False  # noqa: B009
        with pytest.raises(ConfigurationError, match="require_sensitivities"):
            run.plan(kind, {**spec, "require_sensitivities": "python"})
        # the tri-state switch of sbmlsim 0.62 is no field
        with pytest.raises(ConfigurationError, match="engine_jacobian"):
            run.plan(kind, {**spec, "engine_jacobian": True})


def test_identifiability_plan_profiles_every_parameter() -> None:
    planned = run.plan("identifiability", {"project": PROJECT, "subset": "IV"})
    assert isinstance(planned, IdentifiabilitySpec)
    assert planned.pids == ["Ka_dis_hctz", "GU__HCTZABS_k", "KI__HCTZEX_k"]
    assert planned.units == 3


def test_identifiability_needs_the_fit(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="fit"):
        run.execute("identifiability", IDENTIFIABILITY, tmp_path / "out", workers=1)


def test_report_from_identifiability_out(
    identifiability_out: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    summary = run.execute(
        "report",
        {"project": PROJECT, "subset": "IV", "mapping_figures": False},
        out,
        inputs={"fit": identifiability_out},
    )
    assert (out / "report" / "index.html").exists()
    assert summary["report"] == "report"


def test_fisher_writes_fisher_json(fit_out: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    summary = run.execute(
        "fisher",
        {"project": PROJECT, "subset": "IV"},
        out,
        workers=1,
        inputs={"fit": fit_out},
    )
    fisher = _json(out / "fisher.json")
    assert fisher["pids"] == ["Ka_dis_hctz", "GU__HCTZABS_k", "KI__HCTZEX_k"]
    assert summary["rank"] == fisher_rank(out)
    for name in ("optimization_result.json", "parameters.json"):
        assert (out / name).exists()


def test_fisher_refuses_the_posterior_of_an_unconstrained_fit(
    fit_out: Path, tmp_path: Path
) -> None:
    """The intravenous data does not constrain the absorption, the posterior raises."""
    with pytest.raises(ValueError, match="do not constrain"):
        run.execute(
            "fisher",
            {"project": PROJECT, "subset": "IV", "posterior": True},
            tmp_path / "out",
            workers=1,
            inputs={"fit": fit_out},
        )


def test_fisher_samples_the_posterior(fit_out: Path, tmp_path: Path) -> None:
    """The kind samples from the best runs of the fit, with a seed of its plan."""
    from sbmlsim.fit.sampling import PosteriorSample

    spec = {
        "project": PROJECT,
        "subset": "IV",
        "sample": {"method": "adaptive_metropolis", "samples": 30, "starts": 2},
    }
    planned = run.plan("fisher", spec)
    assert isinstance(planned, FisherSpec)
    assert planned.sample is not None
    assert planned.sample.seed is not None
    # a planned spec is planned as it is
    assert run.plan("fisher", planned) == planned

    out = tmp_path / "out"
    summary = run.execute("fisher", planned, out, workers=1, inputs={"fit": fit_out})
    sample = PosteriorSample.read(out)
    assert sample.pids == ["Ka_dis_hctz", "GU__HCTZABS_k", "KI__HCTZEX_k"]
    # a chain per start, the two best runs of the fit
    assert sample.chains.shape == (2, 31, 3)
    assert sample.settings["seed"] == planned.sample.seed
    assert {"sample_problems", "sample_rhat", "sample_ess", "rank"} <= set(summary)
    assert summary["sample_problems"] == len(sample.problems)
    assert (out / "fisher.json").exists()
    # the same plan samples the same chains
    again = tmp_path / "again"
    run.execute("fisher", planned, again, workers=1, inputs={"fit": fit_out})
    assert np.array_equal(PosteriorSample.read(again).chains, sample.chains)


def test_the_options_of_a_sampling_are_checked() -> None:
    with pytest.raises(ConfigurationError, match="options of a sampling"):
        run.plan(
            "fisher",
            {"project": PROJECT, "subset": "IV", "sample": {"options": {"x": 1}}},
        )


def fisher_rank(out: Path) -> int:
    from sbmlsim.fit.cli import load_fit_records

    fisher = load_fit_records(out).fisher
    assert fisher is not None
    return fisher.rank


def test_petab_writes_a_problem(fit_out: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    summary = run.execute(
        "petab",
        {"project": PROJECT, "subset": "IV"},
        out,
        inputs={"fit": fit_out},
    )
    # the training problem with its README; the subset IV has no validation
    # data, so there is no validation problem
    assert summary["problems"] == {"training": "petab/training/problem.yaml"}
    assert summary["readmes"] == {"training": "petab/training/README.md"}
    assert summary["skipped"] == {"training": {}}
    assert not (out / "petab" / "validation").exists()
    readme = (out / "petab" / "training" / "README.md").read_text(encoding="utf-8")
    assert "| parameter values | the best parameters of the fit `IV" in readme


def test_petab_without_split_writes_the_problem_of_every_kind(
    fit_out: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    summary = run.execute(
        "petab",
        {"project": PROJECT, "subset": "IV", "split": False},
        out,
        inputs={"fit": fit_out},
    )
    assert summary["problems"] == {"fit": "petab/problem.yaml"}
    assert (out / "petab" / "README.md").exists()


def test_the_kinds_of_a_fit_are_registered() -> None:
    for name in ("fit", "identifiability", "fisher", "report", "petab"):
        assert run.get_kind(name).name == name
    assert run.get_kind("fit").cost_setting == "subset"
    assert not run.get_kind("report").uses_cores
    assert not run.get_kind("petab").uses_cores
    assert run.get_kind("identifiability").inputs == ("fit",)


def test_petab_without_a_fit_starts_from_the_start_values(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run.execute("petab", {"project": PROJECT, "subset": "IV"}, out)
    readme = (out / "petab" / "training" / "README.md").read_text(encoding="utf-8")
    assert "the start values of the fit problem `IV`, no fit" in readme


def test_identifiability_defaults_are_the_profile_settings() -> None:
    from sbmlsim.fit.identifiability import ProfileSettings

    defaults = ProfileSettings().to_dict()
    spec = IdentifiabilitySpec(project=PROJECT, subset="IV")
    profile = ProfileSpec()
    # every setting of the profiles is a field of the spec
    names = set(defaults) - {"optimizer_kwargs"}
    assert names <= set(ProfileSpec.model_fields)
    for name in names:
        assert getattr(spec, name) == defaults[name], name
        assert getattr(profile, name) == defaults[name], name
    assert spec.optimizer == defaults["optimizer_kwargs"]
    assert profile.optimizer == defaults["optimizer_kwargs"]


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {
        name: value
        for name, value in os.environ.items()
        if name != "OMP_NUM_THREADS" and not name.startswith("SIMRUN_")
    }
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "sbmlsim.run", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def test_cli_fisher_with_the_input_of_a_fit(fit_out: Path, tmp_path: Path) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text(f"project: {PROJECT}\nsubset: IV\n", encoding="utf-8")
    out = tmp_path / "out"
    result = _cli("fisher", str(spec), "--out", str(out), f"--input=fit={fit_out}")
    assert result.returncode == 0, result.stderr
    assert (out / "fisher.json").exists()

    missing = _cli("fisher", str(spec), "--out", str(tmp_path / "missing"))
    assert missing.returncode == 4, missing.stderr
    assert "input 'fit'" in missing.stderr


@pytest.mark.parametrize(
    "opid", ["../../escape", "/absolute", "a/b", "a\\b", ".", "..", "", "C:x"]
)
def test_an_opid_outside_of_the_out_is_refused(opid: str, tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="directory"):
        run.plan("fit", {**FIT, "opid": opid})
    planned = run.plan("fit", FIT)
    with pytest.raises(ConfigurationError, match="directory"):
        run.compute_unit(
            "fit", planned.model_copy(update={"opid": opid}), 0, tmp_path / "out"
        )
    assert list(tmp_path.parent.glob("escape")) == []


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"studies": ["NoStudy"]}, "NoStudy"),
        ({"optimizer": {"no_such_argument": 1}}, "no_such_argument"),
        ({"optimizer": {"seed": 2}}, "seed"),
        ({"optimizer": {"loss": "soft_l1"}}, "loss"),
    ],
)
def test_fit_plan_checks_the_studies_and_the_optimizer(
    settings: dict[str, Any], match: str
) -> None:
    with pytest.raises(ConfigurationError, match=match):
        run.plan("fit", {**FIT, **settings})


def test_fit_plan_accepts_the_arguments_of_the_runner() -> None:
    planned = run.plan("fit", {**FIT, "optimizer": {"xtol": 1e-6, "serial": True}})
    assert isinstance(planned, FitSpec)


@pytest.mark.parametrize(
    ("sampling", "name"),
    [("logUniform_lhs", "LOGUNIFORM_LHS"), ("START", "START"), (2, "UNIFORM")],
)
def test_fit_sampling_of_a_yaml_spec(
    sampling: str | int, name: str, tmp_path: Path
) -> None:
    """A sampling given by its name or value, as YAML gives it, runs in a unit."""
    planned = run.plan(
        "fit", {**FIT, "repeats": 1, "optimizer": {"sampling": sampling}}
    )
    assert isinstance(planned, FitSpec)
    assert planned.optimizer["sampling"] == name
    out = tmp_path / "out"
    run.compute_unit("fit", planned, 0, out)
    assert (out / "IV" / "runs" / "IV_run_0.json").exists()


@pytest.mark.parametrize("sampling", ["NOPE", 99, 1.5])
def test_fit_plan_refuses_an_unknown_sampling(sampling: Any) -> None:
    with pytest.raises(ConfigurationError, match="sampling"):
        run.plan("fit", {**FIT, "optimizer": {"sampling": sampling}})


def test_an_interrupted_fit_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C after some repeats finished keeps them and ends the run.

    The engine reports the repeats of a fit of one thread in their order, and
    the second one is interrupted when it is reported.
    """
    fit_of = OptimizationProblem._fit_of
    reported: list[int] = []

    def interrupted(self: OptimizationProblem, *args: Any, **kwargs: Any) -> Any:
        reported.append(1)
        if len(reported) == 2:
            raise KeyboardInterrupt
        return fit_of(self, *args, **kwargs)

    monkeypatch.setattr(OptimizationProblem, "_fit_of", interrupted)
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        run.execute("fit", FIT, out, workers=1)
    assert sorted(p.name for p in (out / "IV" / "runs").glob("*.json")) == [
        "IV_run_0.json"
    ]
    assert _json(out / "run.json")["status"] == "failed"


def test_lost_repeats_are_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from sbmlsim.fit import cli as fit_cli

    def run_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"IV": SimpleNamespace(result=SimpleNamespace(interrupted=False))}

    monkeypatch.setattr(fit_cli, "run_fit", run_fit)
    with pytest.raises(RuntimeError, match=r"\[0, 1, 2\].*--resume"):
        run.execute("fit", FIT, tmp_path / "out", workers=1)


def test_identifiability_merge_names_the_missing_profiles(
    fit_out: Path, tmp_path: Path
) -> None:
    planned = run.plan("identifiability", IDENTIFIABILITY)
    out = tmp_path / "split"
    inputs = {"fit": fit_out}
    run.compute_unit("identifiability", planned, 1, out, inputs=inputs)
    with pytest.raises(MissingUnits) as info:
        run.merge("identifiability", planned, out, inputs=inputs)
    assert info.value.missing == (0,)


def test_identifiability_of_a_fit_of_some_studies(tmp_path: Path) -> None:
    """The analyses of a fit of one study evaluate the problem of that study."""
    fit = tmp_path / "fit"
    run.execute(
        "fit",
        {
            "project": PROJECT,
            "subset": "PK",
            "repeats": 1,
            "seed": 1,
            "studies": ["Beermann1976"],
            "optimizer": {"max_nfev": 2},
        },
        fit,
        workers=1,
    )
    out = tmp_path / "out"
    run.execute(
        "identifiability",
        {
            "project": PROJECT,
            "subset": "PK",
            "pids": ["KI__HCTZEX_k"],
            "max_points": 1,
            "reoptimize": False,
            "fisher": False,
        },
        out,
        workers=1,
        inputs={"fit": fit},
    )
    best = OptimizationResult.from_json(fit / "PK" / "optimization_result.json")
    profiles = _json(out / "identifiability.json")
    assert profiles["cost"] == pytest.approx(best.df_fits.cost.iloc[0], rel=1e-9)
