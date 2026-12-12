"""Test the profile likelihood analysis of the parameters of a fit."""

import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from sbmlsim.fit import FitSettings, ParameterSet, ParameterSets, records
from sbmlsim.fit.cli import FitDefinition, identifiability_cli
from sbmlsim.fit.fisher import fisher_information
from sbmlsim.fit.identifiability import (
    PROFILE_COLUMNS,
    PROFILE_ROWS,
    Identifiability,
    IdentifiabilityResult,
    ParameterProfile,
    ProfileSettings,
    cost_threshold,
    plot_all,
    plot_profile,
    plot_profiles,
    profile_likelihood,
    profile_pages,
)
from sbmlsim.fit.objects import FitParameter
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import (
    RUN_IN_PYTHON,
    RUN_IN_THE_ENGINE,
    RUN_MIXED,
    ParameterScaleType,
)
from sbmlsim.fit.report import FitReport
from sbmlsim.plot import Chart
from sbmlsim.report.figures import MAX_PNG_PIXELS

#: settings of a fast analysis of the reference problem, plain scans with a
#: few large steps
SCAN_SETTINGS = ProfileSettings(
    reoptimize=False, initial_step=0.5, min_step=0.1, max_step=2.0, max_points=6
)


def _profile(
    values: list[float], costs: list[float], index_optimum: int
) -> ParameterProfile:
    """Create a profile of a single parameter from values and costs."""
    return ParameterProfile(
        pid="p",
        values=np.array(values),
        costs=np.array(costs),
        paths=np.array(values).reshape(-1, 1),
        converged=np.ones(len(values), dtype=bool),
        index_optimum=index_optimum,
    )


# ---------------------------------------------------------------------------
# threshold
# ---------------------------------------------------------------------------
def test_cost_threshold() -> None:
    """The threshold is half the chi-square quantile above the minimal cost."""
    # 3.84 on -2 log L, i.e., 1.92 on the cost 0.5 * sum(r**2)
    assert cost_threshold(cost=1.0) == pytest.approx(1.0 + 3.841459 / 2, rel=1e-5)
    assert cost_threshold(cost=0.0, alpha=0.95, df=3) == pytest.approx(
        chi2.ppf(0.95, df=3) / 2
    )


def test_profile_settings_threshold() -> None:
    """The settings give the same threshold."""
    settings = ProfileSettings(alpha=0.9, degrees_of_freedom=2)
    assert settings.delta == pytest.approx(chi2.ppf(0.9, df=2))
    assert settings.threshold(2.0) == pytest.approx(2.0 + chi2.ppf(0.9, df=2) / 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 1.0},
        {"degrees_of_freedom": 0},
        {"min_step": 0.5, "initial_step": 0.1},
        {"initial_step": 2.0, "max_step": 1.0},
        {"step_factor": 1.0},
        {"max_cost_fraction": 0.0},
        {"max_points": 0},
        {"flatness": 1.0},
        {"timeout": 0.0},
        {"timeout": -1.0},
    ],
)
def test_profile_settings_invalid(kwargs: dict) -> None:
    """Settings out of their range are reported."""
    with pytest.raises(ValueError):
        ProfileSettings(**kwargs)


def test_profile_settings_round_trip() -> None:
    """The settings survive the round trip through a dictionary."""
    settings = ProfileSettings(alpha=0.9, max_points=7, reoptimize=False, timeout=600.0)
    assert ProfileSettings.from_dict(settings.to_dict()) == settings


def test_settings_of_an_earlier_release_are_refused() -> None:
    """Settings without the limit of #522 or with the `scan_timeout` of 0.57."""
    stored = ProfileSettings().to_dict()
    legacy = {k: v for k, v in stored.items() if k != "timeout"}
    with pytest.raises(ValueError, match=r"lack \['timeout'\].*migrate"):
        ProfileSettings.from_dict(legacy)
    with pytest.raises(ValueError, match=r"have \['scan_timeout'\]"):
        ProfileSettings.from_dict({**stored, "scan_timeout": None})
    with pytest.raises(TypeError, match="scan_timeout"):
        ProfileSettings(scan_timeout=7.0)  # ty: ignore[unknown-argument]


# ---------------------------------------------------------------------------
# classification of synthetic profiles
# ---------------------------------------------------------------------------
def test_profile_identifiable() -> None:
    """A profile which crosses the threshold on both sides is identifiable."""
    profile = _profile(
        values=[0.1, 1.0 / 3.0, 1.0, 3.0, 10.0],
        costs=[5.0, 2.0, 1.0, 2.0, 5.0],
        index_optimum=2,
    )
    profile.evaluate(threshold=3.0, flatness_cost=0.1, scale=ParameterScaleType.LOG10)
    assert profile.identifiability is Identifiability.IDENTIFIABLE
    assert profile.ci_lower is not None and 0.1 < profile.ci_lower < 1.0 / 3.0
    assert profile.ci_upper is not None and 3.0 < profile.ci_upper < 10.0
    # the crossing is interpolated in logarithmic space, symmetric here
    assert profile.ci_lower * profile.ci_upper == pytest.approx(1.0)


@pytest.mark.parametrize(
    "cost,converged", [(np.inf, False), (np.nan, True), (5.0, False)]
)
def test_failed_profiles_do_not_report_confidence_or_identifiability(
    tmp_path: Path, cost: float, converged: bool
) -> None:
    """Failed scan points remain unclassified after report serialization."""
    result = _linear_result()
    profile = result.profiles["k"]
    profile.costs[[0, 2]] = cost
    profile.converged[[0, 2]] = converged
    result.evaluate()
    result.to_json(tmp_path / "profile.json")
    restored = IdentifiabilityResult.from_json(tmp_path / "profile.json")
    row = restored.summary_df().set_index("parameter").loc["k"]
    assert pd.isna(row.ci_lower) and pd.isna(row.ci_upper)
    assert pd.isna(row.identifiability)
    assert restored.profiles["k"].identifiability is None
    assert not row.converged
    assert restored.profiles["k"].cost_min == 1.0


def test_failed_profile_does_not_bridge_across_failed_points() -> None:
    """Interpolation requires adjacent valid points from the optimum outward."""
    profile = _profile([0.1, 0.5, 1.0, 2.0, 3.0], [5.0, 1.1, 1.0, 1.1, 5.0], 2)
    profile.converged[3] = False
    profile.evaluate(3.0, 0.05, ParameterScaleType.LINEAR)
    assert profile.ci_lower is not None
    assert profile.ci_upper is None
    assert profile.identifiability is None


def test_profile_crossing_interpolation() -> None:
    """The crossing is interpolated linearly in the logarithm of the parameter."""
    profile = _profile(values=[1.0, 100.0], costs=[1.0, 3.0], index_optimum=0)
    # halfway in the cost is halfway in log10, i.e., at 10
    assert profile.crossing(
        threshold=2.0, direction=+1, scale=ParameterScaleType.LOG10
    ) == pytest.approx(10.0)
    assert (
        profile.crossing(threshold=2.0, direction=-1, scale=ParameterScaleType.LOG10)
        is None
    )


def test_profile_crossing_on_the_linear_scale() -> None:
    """A parameter on the linear scale is interpolated linearly."""
    profile = _profile(values=[1.0, 100.0], costs=[1.0, 3.0], index_optimum=0)
    crossing = profile.crossing(
        threshold=2.0, direction=+1, scale=ParameterScaleType.LINEAR
    )
    assert crossing == pytest.approx(50.5)


def _linear_result() -> IdentifiabilityResult:
    """Get a result with an element of a network and a parameter of the model.

    The element `w` is on the linear scale with infinite bounds and a negative
    optimum, the parameter `k` is on the logarithmic scale of the settings.
    """
    w = np.array([-4.0, -3.0, -2.0, -1.0, 0.5])
    k = np.array([0.5, 1.0, 2.0])
    return IdentifiabilityResult(
        opid="hybrid",
        parameter_set=ParameterSet(sid="fit", values={"w": -2.0, "k": 1.0}),
        parameters=[
            FitParameter(
                "w", -2.0, unit="dimensionless", scale=ParameterScaleType.LINEAR
            ),
            FitParameter("k", 1.0, 0.1, 10.0, unit="1/min"),
        ],
        settings=ProfileSettings(),
        fit_settings=FitSettings(),
        cost=1.0,
        profiles={
            "w": ParameterProfile(
                pid="w",
                values=w,
                costs=np.array([5.0, 2.0, 1.0, 2.0, 5.0]),
                paths=np.column_stack([w, np.array([0.8, 0.9, 1.0, 1.1, 1.3])]),
                converged=np.ones(5, dtype=bool),
                index_optimum=2,
            ),
            "k": ParameterProfile(
                pid="k",
                values=k,
                costs=np.array([4.0, 1.0, 4.0]),
                paths=np.column_stack([np.array([-2.5, -2.0, -1.0]), k]),
                converged=np.ones(3, dtype=bool),
                index_optimum=1,
            ),
        },
    )


def test_the_profiles_of_a_parameter_on_the_linear_scale(tmp_path: Path) -> None:
    """The axis of a profile is the scale of its parameter, with finite limits.

    An element of a network has infinite bounds and may be negative.
    """
    result = _linear_result()
    assert result.scale("w") is ParameterScaleType.LINEAR
    assert result.scale("k") is ParameterScaleType.LOG10
    threshold = result.threshold
    profile = result.profiles["w"]
    # the crossing is linear between -3 (cost 2) and -4 (cost 5)
    assert profile.ci_lower == pytest.approx(-3.0 - (threshold - 2.0) / 3.0)

    spec = plot_profiles(result).spec()
    plot_w, plot_k = spec["plots"][:2]
    assert plot_w["x"]["scale"] == "linear"
    assert plot_k["x"]["scale"] == "log"
    lower, upper = plot_w["x"]["min"], plot_w["x"]["max"]
    assert np.isfinite(lower) and np.isfinite(upper)
    assert lower < -4.0 and upper > 0.5
    assert (plot_k["x"]["min"], plot_k["x"]["max"]) == pytest.approx(
        (0.1 / 1.5, 10.0 * 1.5)
    )
    # the threshold of the profile is a dashed line across every panel
    rules = [e for e in plot_w["elements"] if e["kind"] == "rule"]
    threshold = [e for e in rules if e.get("label") == "threshold"]
    assert threshold and threshold[0]["value"] == pytest.approx(result.threshold)
    assert threshold[0]["style"]["line"]["type"] == "dashed"

    plot_profiles(result, path=tmp_path / "profiles.svg")
    plot_profile(result, pid="w", path=tmp_path / "profile_w.svg")
    for name in ("profiles", "profile_w"):
        assert (
            (tmp_path / f"{name}.svg").read_text(encoding="utf-8").startswith("<svg")
        ), name
        assert (tmp_path / f"{name}.json").exists(), name

    # the paths are differences for linear and ratios for logarithmic ones
    def first_path(pid: str) -> list[float]:
        paths = plot_profile(result, pid=pid).spec()["plots"][1]
        (curve, *_) = [e for e in paths["elements"] if e["kind"] == "curve"]
        return curve["y"]

    np.testing.assert_allclose(first_path("k"), [-0.5, 0.0, 1.0])
    np.testing.assert_allclose(first_path("w"), np.log10([0.8, 0.9, 1.0, 1.1, 1.3]))


def test_profile_non_identifiable_lower() -> None:
    """A profile which stays below the threshold towards small values is open."""
    profile = _profile(
        values=[0.01, 0.1, 1.0, 10.0], costs=[1.2, 1.1, 1.0, 5.0], index_optimum=2
    )
    profile.evaluate(threshold=3.0, flatness_cost=0.05, scale=ParameterScaleType.LOG10)
    assert profile.identifiability is Identifiability.NON_IDENTIFIABLE_LOWER
    assert profile.ci_lower is None
    assert profile.ci_upper is not None


def test_profile_non_identifiable_upper() -> None:
    """A profile which stays below the threshold towards large values is open."""
    profile = _profile(
        values=[0.01, 1.0, 10.0, 100.0], costs=[5.0, 1.0, 1.5, 1.6], index_optimum=1
    )
    profile.evaluate(threshold=3.0, flatness_cost=0.05, scale=ParameterScaleType.LOG10)
    assert profile.identifiability is Identifiability.NON_IDENTIFIABLE_UPPER
    assert profile.ci_lower is not None
    assert profile.ci_upper is None


def test_profile_non_identifiable_both() -> None:
    """A profile with a minimum which stays below the threshold on both sides."""
    profile = _profile(
        values=[0.01, 0.1, 1.0, 10.0, 100.0],
        costs=[2.0, 1.5, 1.0, 1.5, 2.0],
        index_optimum=2,
    )
    profile.evaluate(threshold=3.0, flatness_cost=0.05, scale=ParameterScaleType.LOG10)
    assert profile.identifiability is Identifiability.NON_IDENTIFIABLE
    assert profile.ci_lower is None and profile.ci_upper is None


def test_profile_structural() -> None:
    """A flat profile is structurally non-identifiable."""
    profile = _profile(
        values=[0.01, 0.1, 1.0, 10.0, 100.0],
        costs=[1.0, 1.001, 1.0, 1.0, 1.002],
        index_optimum=2,
    )
    profile.evaluate(threshold=3.0, flatness_cost=0.05, scale=ParameterScaleType.LOG10)
    assert profile.identifiability is Identifiability.STRUCTURAL
    assert profile.identifiability.label == "structurally non-identifiable"
    assert not profile.identifiability.is_identifiable


def test_profile_inconsistent_points() -> None:
    """Inconsistent points are reported."""
    with pytest.raises(ValueError, match="inconsistent"):
        ParameterProfile(
            pid="p",
            values=np.array([1.0, 2.0]),
            costs=np.array([1.0]),
            paths=np.array([[1.0], [2.0]]),
            converged=np.array([True, True]),
            index_optimum=0,
        )
    with pytest.raises(ValueError, match="ascending"):
        _profile(values=[2.0, 1.0], costs=[1.0, 1.0], index_optimum=0)


# ---------------------------------------------------------------------------
# the analysis of the reference problem
# ---------------------------------------------------------------------------
def _result_of_scan(
    problem: OptimizationProblem, settings: FitSettings
) -> IdentifiabilityResult:
    """Run the fast scan of the model parameters of the problem."""
    problem.initialize(settings)
    return profile_likelihood(
        problem=problem,
        settings=settings,
        parameter_set=problem.parameter_set_model(),
        profile_settings=SCAN_SETTINGS,
        serial=True,
        show_progress=False,
    )


def test_scan_of_reference_problem(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The scans profile every parameter and classify it."""
    result = _result_of_scan(op_hctz_iv, fit_settings)

    assert set(result.profiles) == set(op_hctz_iv.pids)
    assert result.threshold == pytest.approx(result.cost_min + 1.9207, abs=1e-3)
    for pid, profile in result.profiles.items():
        assert profile.pid == pid
        assert profile.identifiability is not None
        # the optimum is a point of the profile
        assert profile.value_optimum == pytest.approx(result.parameter_set.values[pid])
        assert profile.cost_optimum == pytest.approx(result.cost)
        assert profile.paths.shape == (len(profile), len(op_hctz_iv.pids))
        # the scan stops at a bound, at the threshold or after max_points
        assert len(profile) <= 2 * SCAN_SETTINGS.max_points + 1
        # without re-optimization the other parameters stay at the optimum
        others = [k for k, p in enumerate(op_hctz_iv.pids) if p != pid]
        x_others = result.parameter_set.x(op_hctz_iv.pids)[others]
        assert np.allclose(profile.paths[:, others], x_others)

    # the absorption parameters are not observed by iv data, their profiles
    # are flat
    assert result.profiles["Ka_dis_hctz"].identifiability is Identifiability.STRUCTURAL
    assert result.n_identifiable <= len(result.profiles)

    df = result.summary_df()
    assert list(df.parameter) == op_hctz_iv.pids
    assert {"ci_lower", "ci_upper", "identifiability"} <= set(df.columns)
    assert "Identifiability" in result.report()


def test_scan_subset_of_parameters(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """Only the given parameters are profiled."""
    op_hctz_pk.initialize(fit_settings)
    result = profile_likelihood(
        problem=op_hctz_pk,
        settings=fit_settings,
        parameter_set=op_hctz_pk.parameter_set_model(),
        profile_settings=SCAN_SETTINGS,
        pids=["KI__HCTZEX_k"],
        serial=True,
        show_progress=False,
    )
    assert list(result.profiles) == ["KI__HCTZEX_k"]
    assert result.pids == op_hctz_pk.pids


def test_unknown_parameter(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A parameter which is not a parameter of the problem is reported."""
    op_hctz_pk.initialize(fit_settings)
    with pytest.raises(KeyError, match="not parameters of the problem"):
        profile_likelihood(
            problem=op_hctz_pk,
            settings=fit_settings,
            parameter_set=op_hctz_pk.parameter_set_model(),
            pids=["unknown"],
            serial=True,
            show_progress=False,
        )


def test_parameter_set_outside_bounds(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A parameter set outside of the bounds of the problem is reported."""
    op_hctz_pk.initialize(fit_settings)
    pset = op_hctz_pk.parameter_set_model()
    pset.values["Ka_dis_hctz"] = 1000.0
    with pytest.raises(ValueError, match="outside of the bounds"):
        profile_likelihood(
            problem=op_hctz_pk,
            settings=fit_settings,
            parameter_set=pset,
            serial=True,
            show_progress=False,
        )


def test_profile_with_reoptimization(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The other parameters are optimized at every point of the profile."""
    op_hctz_pk.initialize(fit_settings)
    result = profile_likelihood(
        problem=op_hctz_pk,
        settings=fit_settings,
        parameter_set=op_hctz_pk.parameter_set_model(),
        profile_settings=ProfileSettings(
            initial_step=0.5,
            min_step=0.1,
            max_step=2.0,
            max_points=2,
            optimizer_kwargs={"diff_step": 0.05, "max_nfev": 10},
        ),
        pids=["KI__HCTZEX_k"],
        serial=True,
        show_progress=False,
    )
    profile = result.profiles["KI__HCTZEX_k"]
    assert 1 < len(profile) <= 5
    # A short optimization may stop at its evaluation budget. Those points
    # cannot establish a confidence interval or identifiability classification.
    assert (profile.identifiability is not None) == bool(np.all(profile.converged))
    # the profile is never above the plain scan at the same points, the other
    # parameters can only lower the cost
    assert profile.cost_min <= result.cost + 1e-9


def test_the_arguments_of_the_optimizer_of_a_profile_reach_sbmlsim_core(
    op_hctz_pk: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The arguments of the re-optimizations are the ones the core walks the profile with.

    The request of the analyses carries them, and a budget of evaluations changes the walk:
    a setting dropped on the way would change the profiles without an error.
    """
    from sbmlsim.fit import identifiability

    requests: list[dict[str, Any]] = []
    analyses = identifiability.analyses

    def recording(problem: Any, request: Any, threads: Any = None) -> Any:
        requests.append(json.loads(json.dumps(request)))
        return analyses(problem, request, threads)

    monkeypatch.setattr(identifiability, "analyses", recording)
    op_hctz_pk.initialize(fit_settings)

    def walked(kwargs: dict[str, Any]) -> Any:
        return profile_likelihood(
            problem=op_hctz_pk,
            settings=fit_settings,
            parameter_set=op_hctz_pk.parameter_set_model(),
            profile_settings=ProfileSettings(
                initial_step=0.5,
                min_step=0.1,
                max_step=2.0,
                max_points=2,
                optimizer_kwargs=kwargs,
            ),
            pids=["KI__HCTZEX_k"],
            serial=True,
            show_progress=False,
        ).profiles["KI__HCTZEX_k"]

    budget = {"diff_step": 0.05, "max_nfev": 2}
    short = walked(budget)
    assert requests[-1]["profile"]["settings"]["optimizer_kwargs"] == budget
    default = walked({})
    assert requests[-1]["profile"]["settings"]["optimizer_kwargs"] == {}
    assert not np.array_equal(short.costs, default.costs)


def test_the_profiles_do_not_depend_on_the_threads(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """An analysis on the threads of the engine is the one of a single thread."""
    serial = _result_of_scan(op_hctz_pk, fit_settings)
    threaded = profile_likelihood(
        problem=op_hctz_pk,
        settings=fit_settings,
        parameter_set=op_hctz_pk.parameter_set_model(),
        profile_settings=SCAN_SETTINGS,
        n_cores=2,
        show_progress=False,
    )
    assert threaded.to_dict() | {"duration": 0.0} == serial.to_dict() | {
        "duration": 0.0
    }


def test_the_profile_of_a_parameter_alone_is_its_profile_in_an_analysis(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A unit of the run layer, one parameter, walks the profile of a whole run.

    The first step of a parameter is its own, from the Fisher information of
    the optimum, so the scans of a parameter do not depend on the others.
    """
    op_hctz_iv.initialize(fit_settings)
    settings = ProfileSettings(max_points=3)
    whole = profile_likelihood(
        problem=op_hctz_iv,
        settings=fit_settings,
        parameter_set=op_hctz_iv.parameter_set_model(),
        profile_settings=settings,
        show_progress=False,
    )
    pid = op_hctz_iv.pids[-1]
    alone = profile_likelihood(
        problem=op_hctz_iv,
        settings=fit_settings,
        parameter_set=op_hctz_iv.parameter_set_model(),
        profile_settings=settings,
        pids=[pid],
        show_progress=False,
    )
    assert (
        alone.profiles[pid].to_dict()["paths"]
        == (whole.profiles[pid].to_dict()["paths"])
    )
    assert (
        alone.profiles[pid].to_dict()["costs"]
        == (whole.profiles[pid].to_dict()["costs"])
    )


def test_the_switch_of_the_profiles_is_no_argument(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The profiles are walked by sbmlsim-core, `engine_profiles` is gone."""
    op_hctz_iv.initialize(fit_settings)
    with pytest.raises(TypeError, match="engine_profiles"):
        profile_likelihood(
            problem=op_hctz_iv,
            settings=fit_settings,
            parameter_set=op_hctz_iv.parameter_set_model(),
            show_progress=False,
            engine_profiles=False,  # ty: ignore[unknown-argument]
        )


def test_result_json_round_trip(
    tmp_path: Path, op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The result survives the round trip through JSON."""
    result = _result_of_scan(op_hctz_pk, fit_settings)
    path = result.to_json(tmp_path / "identifiability.json")
    loaded = IdentifiabilityResult.from_json(path)

    assert loaded.opid == result.opid
    assert loaded.settings == result.settings
    assert loaded.fit_settings == result.fit_settings
    assert loaded.cost == result.cost
    assert loaded.threshold == pytest.approx(result.threshold)
    assert [p.pid for p in loaded.parameters] == result.pids
    for pid, profile in result.profiles.items():
        other = loaded.profiles[pid]
        assert np.allclose(other.values, profile.values)
        assert np.allclose(other.costs, profile.costs)
        assert np.allclose(other.paths, profile.paths)
        assert other.index_optimum == profile.index_optimum
        assert other.identifiability is profile.identifiability
        assert other.ci_lower == profile.ci_lower
        assert other.ci_upper == profile.ci_upper
    pd.testing.assert_frame_equal(loaded.summary_df(), result.summary_df())


def test_plots(
    tmp_path: Path, op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The overview and the profile of a parameter are written."""
    result = _result_of_scan(op_hctz_pk, fit_settings)
    plot_profiles(result, path=tmp_path / "profiles.svg")
    plot_profile(result, pid="KI__HCTZEX_k", path=tmp_path / "profile.svg")
    assert (tmp_path / "profiles.svg").exists()
    assert (tmp_path / "profile.svg").exists()


# ---------------------------------------------------------------------------
# report and command line
# ---------------------------------------------------------------------------
def test_report_with_identifiability(
    tmp_path: Path, op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A report with an analysis has the identifiability section and files."""
    result = _result_of_scan(op_hctz_pk, fit_settings)
    report = FitReport(
        problem=op_hctz_pk,
        settings=fit_settings,
        parameter_sets=ParameterSets([result.parameter_set]),
        identifiability=result,
        fisher=fisher_information(op_hctz_pk, fit_settings, result.parameter_set),
        mapping_figures=False,
    )
    results_dir = report.create(output_dir=tmp_path, name="report")

    assert (results_dir / "identifiability.json").exists()
    assert (results_dir / "identifiability.tsv").exists()
    assert (results_dir / "plots" / "profiles.svg").exists()
    for pid in op_hctz_pk.pids:
        assert (results_dir / "plots" / f"profile_{pid}.svg").exists()
    html = (results_dir / "index.html").read_text(encoding="utf-8")
    assert 'id="identifiability"' in html
    assert "structurally non-identifiable" in html
    # the cards of the analysis and of the table of seven columns take the
    # width of the page, a narrow card is too small for the table
    section = html[html.index('id="identifiability"') :]
    cards = re.findall(
        r'<div class="(card[^"]*)">\s*<h3>(Analysis|Parameters)</h3>', section
    )
    assert [name for _, name in cards] == ["Analysis", "Parameters"] * 2
    assert {css for css, _ in cards} == {"card wide"}
    # the Fisher information and the profiles are one section with one heading
    assert html.count("<section") == html.count("</section>")
    assert html.count("<h2>Identifiability</h2>") == 1
    heading = section.index("<h2>Identifiability</h2>")
    assert heading < section.index("<h3>Fisher information</h3>")
    assert section.index("<h3>Fisher information</h3>") < section.index(
        "<h3>Profile likelihood</h3>"
    )
    assert section.index("<h3>Profile likelihood</h3>") < section.index("</section>")
    assert "Identifiability" in (results_dir / "report.txt").read_text(encoding="utf-8")


def test_report_without_identifiability(
    tmp_path: Path, op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A report without an analysis has no identifiability section."""
    op_hctz_pk.initialize(fit_settings)
    report = FitReport(
        problem=op_hctz_pk,
        settings=fit_settings,
        parameter_sets=op_hctz_pk.parameter_set_model(),
        mapping_figures=False,
    )
    results_dir = report.create(output_dir=tmp_path, name="report")
    assert not (results_dir / "identifiability.json").exists()
    html = (results_dir / "index.html").read_text(encoding="utf-8")
    assert 'id="identifiability"' not in html


def test_identifiability_cli(tmp_path: Path, definition_hctz_pk: FitDefinition) -> None:
    """The command line tool profiles stored parameters and reports them."""
    problem = definition_hctz_pk.problem(opid="PK")
    problem.initialize(definition_hctz_pk.settings)
    parameters_path = tmp_path / "parameters.json"
    ParameterSets([problem.parameter_set_model()]).to_json(path=parameters_path)

    results_dir = identifiability_cli(
        {"PK": definition_hctz_pk},
        args=[
            "--no-mapping-figures",
            str(parameters_path),
            "--subset=PK",
            "--name=identifiability",
            "--no-reoptimize",
            "--max-points=3",
            "--initial-step=1.0",
            "--min-step=0.5",
            "--max-step=2.0",
            f"--output_dir={tmp_path}",
        ],
    )
    assert results_dir == tmp_path / "identifiability"
    assert (results_dir / "identifiability.json").exists()
    assert (results_dir / "index.html").exists()
    result = IdentifiabilityResult.from_json(results_dir / "identifiability.json")
    assert set(result.profiles) == set(problem.pids)
    assert not result.settings.reoptimize

    # the Fisher information comes with the profiles
    assert (results_dir / "fisher.json").exists()
    assert (results_dir / "fisher.tsv").exists()
    html = (results_dir / "index.html").read_text(encoding="utf-8")
    assert "Fisher information" in html


def test_identifiability_cli_reads_the_records_of_the_fit(
    tmp_path: Path, report_dir: Path
) -> None:
    """The identifiability report of a fit has its methods and provenance.

    The result of the optimization next to the `parameters.json` gives the
    report the optimizer, the settings and the provenance of the fit.
    """
    from examples.hctz_fitting.fitting.fitting import FIT_DEFINITIONS

    records = tmp_path / "records"
    records.mkdir()
    for name in ["parameters.json", "optimization_result.json"]:
        shutil.copy(report_dir / name, records)

    results_dir = identifiability_cli(
        FIT_DEFINITIONS,
        args=[
            "--no-mapping-figures",
            str(records / "parameters.json"),
            "--subset=PK",
            "--name=identifiability",
            "--no-reoptimize",
            "--no-fisher",
            "--max-points=2",
            "--initial-step=1.0",
            "--min-step=0.5",
            "--max-step=2.0",
            f"--output_dir={tmp_path}",
        ],
    )
    assert (results_dir / "optimization_result.json").exists()
    html = (results_dir / "index.html").read_text(encoding="utf-8")
    # the provenance of the fit with its seed
    assert "1234" in html
    assert "not recorded" not in html


def test_identifiability_cli_without_fisher(
    tmp_path: Path, definition_hctz_pk: FitDefinition
) -> None:
    """`--no-fisher` reports the profiles alone."""
    problem = definition_hctz_pk.problem(opid="PK")
    problem.initialize(definition_hctz_pk.settings)
    parameters_path = tmp_path / "parameters.json"
    ParameterSets([problem.parameter_set_model()]).to_json(path=parameters_path)

    results_dir = identifiability_cli(
        {"PK": definition_hctz_pk},
        args=[
            "--no-mapping-figures",
            str(parameters_path),
            "--subset=PK",
            "--name=identifiability",
            "--no-reoptimize",
            "--no-fisher",
            "--max-points=3",
            "--initial-step=1.0",
            "--min-step=0.5",
            "--max-step=2.0",
            f"--output_dir={tmp_path}",
        ],
    )
    assert (results_dir / "identifiability.json").exists()
    assert not (results_dir / "fisher.json").exists()
    html = (results_dir / "index.html").read_text(encoding="utf-8")
    # the methods compare the profiles with the Fisher information, but the
    # document and the page have no Fisher information of the fit
    assert "Gauss-Newton" not in html
    assert "Fisher information" not in html[html.index('<section id="overview">') :]


def test_parameter_set_of_result() -> None:
    """A result is created by hand from profiles."""
    parameters = [FitParameter("p", 1.0, 0.01, 100.0, "1/min")]
    profile = _profile(values=[0.1, 1.0, 10.0], costs=[3.0, 1.0, 3.0], index_optimum=1)
    result = IdentifiabilityResult(
        opid="test",
        parameter_set=ParameterSet(sid="fit", values={"p": 1.0}),
        parameters=parameters,
        settings=ProfileSettings(),
        fit_settings=FitSettings(),
        cost=1.0,
        profiles={"p": profile},
    )
    assert result.n_identifiable == 1
    assert not result.better_optimum
    assert not result.not_converged
    assert result.summary_df().loc[0, "identifiability"] == "identifiable"


def _result_of_a_better_optimum(cost_below: float) -> IdentifiabilityResult:
    """Get a result whose profiles found a cost below the cost of the fit.

    The fit is at `p = q = 1` with the cost 1, the profile of `p` reaches
    `1 - cost_below` at `p = 2`, the profile of `q` is identifiable around the
    fit.
    """
    p = np.array([0.5, 1.0, 2.0, 4.0])
    q = np.array([0.1, 1.0, 10.0])
    return IdentifiabilityResult(
        opid="better",
        parameter_set=ParameterSet(sid="fit", values={"p": 1.0, "q": 1.0}),
        parameters=[
            FitParameter("p", 1.0, 0.01, 100.0, "1/min"),
            FitParameter("q", 1.0, 0.01, 100.0, "1/min"),
        ],
        settings=ProfileSettings(),
        fit_settings=FitSettings(),
        cost=1.0,
        profiles={
            "p": ParameterProfile(
                pid="p",
                values=p,
                costs=np.array([8.0, 1.0, 1.0 - cost_below, 12.0]),
                paths=np.column_stack([p, np.array([1.0, 1.0, 1.5, 2.0])]),
                converged=np.ones(4, dtype=bool),
                index_optimum=1,
            ),
            "q": ParameterProfile(
                pid="q",
                values=q,
                costs=np.array([9.0, 1.0, 9.0]),
                paths=np.column_stack([np.ones(3), q]),
                converged=np.ones(3, dtype=bool),
                index_optimum=1,
            ),
        },
    )


def test_a_better_optimum_beyond_the_threshold_gives_no_intervals(
    tmp_path: Path,
) -> None:
    """A fit above the threshold of a better optimum did not converge (#946).

    The threshold is relative to the lowest cost, so the fitted point lies
    above it and every profile would cross it at the fitted value: the
    intervals collapsed onto the value, and every parameter was classified
    identifiable.
    """
    result = _result_of_a_better_optimum(cost_below=3.0)
    assert result.better_optimum
    assert result.not_converged
    assert result.cost > result.threshold
    for profile in result.profiles.values():
        assert profile.identifiability is Identifiability.NOT_CONVERGED
        assert profile.ci_lower is None
        assert profile.ci_upper is None
    assert result.n_identifiable == 0
    assert not Identifiability.NOT_CONVERGED.is_identifiable
    df = result.summary_df()
    assert list(df["identifiability"]) == ["not_converged", "not_converged"]
    assert df["ci_lower"].isna().all() and df["ci_upper"].isna().all()
    assert result.better_point() == ("p", 2.0, pytest.approx(-2.0))
    text = result.report()
    assert "did not converge" in text
    assert "no confidence intervals" in text
    # the record keeps the classification, and a record which says otherwise
    # is classified again when it is read
    loaded = IdentifiabilityResult.from_json(result.to_json())
    assert loaded.profiles["p"].identifiability is Identifiability.NOT_CONVERGED
    d = result.to_dict()
    assert d["profiles"]["q"]["identifiability"] == "not_converged"
    assert d["profiles"]["q"]["ci_lower"] is None
    d["profiles"]["q"].update(
        ci_lower=1.0, ci_upper=1.0, identifiability="identifiable"
    )
    stale = IdentifiabilityResult.from_dict(d)
    assert stale.profiles["q"].identifiability is Identifiability.NOT_CONVERGED
    assert stale.profiles["q"].ci_lower is None


def test_a_better_optimum_within_the_threshold_keeps_the_intervals() -> None:
    """A lower cost within the threshold leaves the fitted point in the intervals."""
    result = _result_of_a_better_optimum(cost_below=0.5)
    assert result.better_optimum
    assert not result.not_converged
    q = result.profiles["q"]
    assert q.identifiability is Identifiability.IDENTIFIABLE
    assert q.ci_lower is not None and q.ci_upper is not None
    assert q.ci_lower < 1.0 < q.ci_upper
    assert "no confidence intervals" not in result.report()


def test_the_profile_figures_are_charts(tmp_path: Path) -> None:
    """The figures of the profiles are charts of the renderer, PNG as well."""
    result = _linear_result()
    plot_profiles(result, path=tmp_path / "profiles.png")
    plot_profile(result, pid="k", path=tmp_path / "profile_k.png")
    assert isinstance(plot_profiles(result), Chart)
    for name in ("profiles", "profile_k"):
        assert (tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    written = plot_all(result, tmp_path / "all", png_dpi=100.0)
    assert [path.name for path in written] == [
        "profiles.svg",
        *[f"profile_{pid}.svg" for pid in result.profiles],
    ]
    assert (tmp_path / "all" / "profiles.png").exists()
    assert (tmp_path / "all" / "profiles.json").exists()


def _many_profiles(
    pids: list[str],
    parameters: list[FitParameter] | None = None,
    optimum: dict[str, float] | None = None,
) -> IdentifiabilityResult:
    """Get a result of identifiable profiles of many parameters.

    The parameters of a fit with the noise parameters of its error models,
    e.g. the 39 profiles of the acetaminophen PK fit of pkdb_models (#944);
    without parameters they are `1/min` parameters at 1 between 0.01 and 100.
    """
    if parameters is None:
        parameters = [FitParameter(pid, 1.0, 0.01, 100.0, unit="1/min") for pid in pids]
    if optimum is None:
        optimum = dict.fromkeys(pids, 1.0)
    factors = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    profiles = {}
    for k, pid in enumerate(pids):
        values = optimum[pid] * factors
        paths = np.tile([optimum[other] for other in pids], (factors.size, 1))
        paths[:, k] = values
        profiles[pid] = ParameterProfile(
            pid=pid,
            values=values,
            costs=np.array([60.0, 20.0, 10.0, 20.0, 60.0]),
            paths=paths,
            converged=np.ones(factors.size, dtype=bool),
            index_optimum=2,
        )
    return IdentifiabilityResult(
        opid="many",
        parameter_set=ParameterSet(sid="fit", values=optimum),
        parameters=parameters,
        settings=ProfileSettings(),
        fit_settings=FitSettings(),
        cost=10.0,
        profiles=profiles,
    )


def _png_size(path: Path) -> tuple[int, int]:
    """Get the width and the height of a PNG from its header."""
    header = path.read_bytes()[:24]
    assert header.startswith(b"\x89PNG")
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def test_the_profiles_of_many_parameters_are_drawn_on_pages(tmp_path: Path) -> None:
    """The figure of all profiles is pages of a few rows (#944).

    The figure of the 39 profiles of a fit with error models was one PNG of
    4614 by 14625 pixels at the 300 dpi of a report, more than the 64 Mpx of
    an image, and the report failed after the fit and its profiles had run.
    """
    pids = [f"p{k:02d}" for k in range(42)]
    result = _many_profiles(pids)
    per_page = PROFILE_ROWS * PROFILE_COLUMNS
    assert profile_pages(result) == [
        pids[:per_page],
        pids[per_page : 2 * per_page],
        pids[2 * per_page :],
    ]

    written = plot_all(result, tmp_path, "svg", png_dpi=300.0)

    pages = ["profiles", "profiles_2", "profiles_3"]
    assert [path.stem for path in written] == [
        *pages,
        *[f"profile_{pid}" for pid in pids],
    ]
    shown = []
    for number, name in enumerate(pages, start=1):
        spec = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
        assert spec["title"].endswith(f", page {number} of 3")
        assert len(spec["plots"]) <= per_page
        shown.extend(plot["title"].split(":")[0] for plot in spec["plots"])
        assert (tmp_path / f"{name}.svg").exists()
        width, height = _png_size(tmp_path / f"{name}.png")
        # the full resolution of the report: three columns of 330 px at 300 dpi
        assert width > 3 * 330 * 300 / 72
        assert width * height <= MAX_PNG_PIXELS
    assert shown == pids
    # a page has the rows of its profiles, the last one fewer
    assert (
        _png_size(tmp_path / "profiles_3.png")[1]
        < _png_size(tmp_path / "profiles.png")[1]
    )


def test_the_profiles_of_a_page_have_no_page_in_their_title() -> None:
    result = _many_profiles(["a", "b"])
    assert profile_pages(result) == [["a", "b"]]
    title = plot_profiles(result, page=1).spec()["title"]
    assert title == plot_profiles(result).spec()["title"]
    assert "page" not in title
    with pytest.raises(ValueError, match="have 1 pages, not a page 2"):
        plot_profiles(result, page=2)


def test_the_report_of_many_profiles_shows_every_page(
    tmp_path: Path, op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The report shows the pages of the figure of all profiles, the record keeps them.

    The pages are figures of the HTML, of the Typst and the LaTeX source of
    the report document and its PDF, and the record of an adopted fit copies
    the figures its Typst source shows.
    """
    op_hctz_pk.initialize(fit_settings)
    model = op_hctz_pk.parameter_set_model()
    noise = [f"sigma_{k:02d}" for k in range(39 - len(op_hctz_pk.pids))]
    parameters = [
        *op_hctz_pk.parameters,
        *[FitParameter(pid, 1.0, 0.01, 100.0, unit="dimensionless") for pid in noise],
    ]
    pids = [p.pid for p in parameters]
    result = _many_profiles(
        pids, parameters, {**model.values, **dict.fromkeys(noise, 1.0)}
    )
    report = FitReport(
        problem=op_hctz_pk,
        settings=fit_settings,
        parameter_sets=ParameterSets([model]),
        identifiability=result,
        mapping_figures=False,
    )
    results_dir = report.create(output_dir=tmp_path, name="report")

    pages = ["profiles", "profiles_2", "profiles_3"]
    plots = results_dir / "plots"
    assert sorted(p.stem for p in plots.glob("profiles*.svg")) == pages
    for name in pages:
        for suffix in ("svg", "png", "json"):
            assert (plots / f"{name}.{suffix}").exists(), (name, suffix)
    html = (results_dir / "index.html").read_text(encoding="utf-8")
    typst = (results_dir / "report.typ").read_text(encoding="utf-8")
    latex = (results_dir / "report.tex").read_text(encoding="utf-8")
    for number, name in enumerate(pages, start=1):
        assert f'src="plots/{name}.svg"' in html, name
        assert f"page {number} of 3" in html
        assert f"plots/{name}.svg" in typst, name
        assert f"plots/{name}.png" in latex, name
    assert f"page 3 of 3: {pids[30]} to {pids[-1]}" in html
    # the hint how to read the profiles is below the first page only, of the
    # results and of the report document, the two tabs of the page
    assert typst.count("One profile per parameter.") == 1
    assert html.count("One profile per parameter.") == 2
    assert (results_dir / "report.pdf").exists()
    assert {f"plots/{name}.svg" for name in pages} <= set(
        records._report_figures(results_dir)
    )


def test_a_timeout_gives_up_the_scans_and_keeps_the_profiles_it_has(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """A serial analysis past its timeout gives the scans up instead of running on.

    A scan which does not return stopped a whole analysis with no message and
    no result (#522). With a timeout the scans which did not start are given
    up, their parameters are named in `incomplete` and the analysis returns
    the profiles it has.
    """
    op_hctz_pk.initialize(fit_settings)
    pids = op_hctz_pk.pids[:2]
    # a timeout which the first scan passes, so the rest is given up
    settings = replace(SCAN_SETTINGS, timeout=1e-6)
    result = profile_likelihood(
        problem=op_hctz_pk,
        settings=fit_settings,
        parameter_set=op_hctz_pk.parameter_set_model(),
        profile_settings=settings,
        pids=pids,
        serial=True,
        show_progress=False,
    )
    assert result.profiles == {}
    assert sorted(result.incomplete) == sorted(pids)
    for reason in result.incomplete.values():
        assert "timeout" in reason
    # the record keeps them, so the report can name them
    assert IdentifiabilityResult.from_dict(result.to_dict()).incomplete == (
        result.incomplete
    )


def test_an_analysis_without_a_timeout_profiles_every_parameter(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The default is no limit, so nothing is given up and `incomplete` is empty."""
    op_hctz_pk.initialize(fit_settings)
    result = _result_of_scan(op_hctz_pk, fit_settings)
    assert result.incomplete == {}
    assert result.profiles


def test_combining_parts_keeps_the_parameters_which_have_no_profile() -> None:
    """A part which gave a scan up is a part of the analysis like any other (#522).

    `incomplete` is no part of what makes two results parts of one analysis,
    and a parameter which one part gave up and another profiled has its
    profile.
    """
    base = _linear_result()
    first = replace(
        base,
        profiles={"w": base.profiles["w"]},
        incomplete={"k": "the scan above the optimum: timed out"},
    )
    second = replace(base, profiles={"k": base.profiles["k"]}, incomplete={})
    combined = IdentifiabilityResult.combine([first, second])
    assert sorted(combined.profiles) == ["k", "w"]
    assert combined.incomplete == {}

    given_up = replace(base, profiles={}, incomplete={"k": "timed out"})
    only_w = replace(base, profiles={"w": base.profiles["w"]}, incomplete={})
    assert IdentifiabilityResult.combine([given_up, only_w]).incomplete == {
        "k": "timed out"
    }


def test_combining_parts_keeps_where_they_were_walked() -> None:
    """The parts which were not all walked in one place are `RUN_MIXED`."""
    base = _linear_result()
    first = replace(
        base, profiles={"w": base.profiles["w"]}, profiles_of=RUN_IN_THE_ENGINE
    )
    second = replace(
        base, profiles={"k": base.profiles["k"]}, profiles_of=RUN_IN_THE_ENGINE
    )

    assert IdentifiabilityResult.combine([first, second]).profiles_of == (
        RUN_IN_THE_ENGINE
    )
    # the walk of the engine is the walk of python, so a part of either is a
    # part of the same analysis, and the combined result says both
    in_python = replace(second, profiles_of=RUN_IN_PYTHON)
    assert IdentifiabilityResult.combine([first, in_python]).profiles_of == RUN_MIXED
    # a part written by an older sbmlsim does not say where it was walked
    older = replace(second, profiles_of=None)
    assert IdentifiabilityResult.combine([first, older]).profiles_of == (
        RUN_IN_THE_ENGINE
    )
    assert (
        IdentifiabilityResult.combine(
            [replace(first, profiles_of=None), older]
        ).profiles_of
        is None
    )


def test_where_an_analysis_was_walked_survives_the_round_trip() -> None:
    """`profiles_of` is stored with a result, a record without it is refused."""
    result = replace(_linear_result(), profiles_of=RUN_IN_PYTHON)
    d = result.to_dict()

    assert IdentifiabilityResult.from_dict(d).profiles_of == RUN_IN_PYTHON
    del d["profiles_of"]
    with pytest.raises(KeyError, match="profiles_of"):
        IdentifiabilityResult.from_dict(d)


# ---------------------------------------------------------------------------
# the first step of a scan and the correction of a step (#647)
# ---------------------------------------------------------------------------
def test_a_scan_starts_at_the_scale_of_its_parameter(
    op_hctz_pk: OptimizationProblem, fit_settings: FitSettings
) -> None:
    """The first step of a parameter is `sqrt(2 max_rise)` of its error.

    It is the step of the first point of a scan which holds the other
    parameters, unless the rise of that step corrects it, which only makes it
    shorter. The parameters of the reference problem have different scales, so
    the one step of the settings is not the first step of any of them.
    """
    op_hctz_pk.initialize(fit_settings)
    parameter_set = op_hctz_pk.parameter_set_model()
    settings = ProfileSettings(reoptimize=False, max_points=1)
    information = fisher_information(op_hctz_pk, fit_settings, parameter_set)
    max_rise = settings.max_cost_fraction * settings.delta / 2.0
    result = profile_likelihood(
        problem=op_hctz_pk,
        settings=fit_settings,
        parameter_set=parameter_set,
        profile_settings=settings,
        show_progress=False,
    )
    taken = 0
    for k, pid in enumerate(op_hctz_pk.pids):
        expected = min(
            max(
                np.sqrt(2.0 * max_rise) * information.standard_errors[k],
                settings.min_step,
            ),
            settings.max_step,
        )
        assert expected != settings.initial_step, pid
        profile = result.profiles[pid]
        k_opt = profile.index_optimum
        at, first = (
            op_hctz_pk.to_scale(profile.paths[i])[k] for i in (k_opt, k_opt + 1)
        )
        step = abs(float(first - at))
        assert step <= expected * (1 + 1e-12), pid
        taken += step == pytest.approx(expected, rel=1e-9)
    assert taken > 0
