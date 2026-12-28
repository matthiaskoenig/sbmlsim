"""The samples of the posterior of a fit by Markov chain Monte Carlo (#374).

The tests fit data of `A -> B` of the model `ab.xml` of `test_posterior.py`,
whose posterior the Laplace approximation of sbmlsim describes: the samples of
every sampler are held to it and to each other, by their statistics.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sbmlsim.fit import cli
from sbmlsim.fit import report as report_module
from sbmlsim.fit.cli import FitRecords, FitRun, load_fit_records
from sbmlsim.fit.methods import SAMPLERS as SAMPLER_TEXTS
from sbmlsim.fit.methods import ReportContext, methods_section
from sbmlsim.fit.objects import Prior, PriorDistribution
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import FitSettings, ObjectiveType, ParameterScaleType
from sbmlsim.fit.posterior import posterior_laplace
from sbmlsim.fit.report import FitReport
from sbmlsim.fit.sampling import METHODS, SAMPLE_FILE, PosteriorSample, posterior_sample
from sbmlsim.report.document import Document
from sbmlsim.report.references import bibliography
from sbmlsim.report.render import HTMLRenderer, TypstRenderer
from sbmlsim.run.fit_kinds import SampleSpec
from sbmlsim.simulation.sampling import Empirical, sample_parameters
from tests.fit.test_posterior import NORMAL_2, _parameter, _problem, _pset


def _fit(tmp_path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """Get the problem of `p1` (log10) and `p2` (linear) with priors."""
    p1 = _parameter("p1", Prior(PriorDistribution.LOG_NORMAL, (math.log(1.2), 0.3)))
    p2 = _parameter("p2", NORMAL_2)
    p2.scale = ParameterScaleType.LINEAR
    return _problem(tmp_path, [p1, p2], ["q"], scale=ParameterScaleType.LOG10)


#: the samples of every chain and the settings of the samplers of the tests
SAMPLERS: dict[str, tuple[int, dict[str, Any]]] = {
    "ensemble": (1500, {}),
    "adaptive_metropolis": (6000, {}),
    "adaptive_parallel_tempering": (4000, {}),
    "nuts": (500, {"nuts": {"tune": 300}}),
}


@pytest.fixture(scope="module")
def fit(tmp_path_factory: pytest.TempPathFactory) -> dict[str, PosteriorSample]:
    """Get the samples of every sampler of one posterior."""
    problem, settings = _fit(tmp_path_factory.mktemp("sampling"))
    pset = _pset(problem, [1.2, 2.0])
    return {
        method: posterior_sample(
            problem, settings, pset, method=method, samples=samples, seed=3, **options
        )
        for method, (samples, options) in SAMPLERS.items()
    }


@pytest.mark.parametrize("method", SAMPLERS)
def test_the_samples_are_the_posterior_of_the_laplace_approximation(
    tmp_path: Path, fit: dict[str, PosteriorSample], method: str
) -> None:
    problem, settings = _fit(tmp_path)
    laplace = posterior_laplace(problem, settings, _pset(problem, [1.2, 2.0]))
    sample = fit[method]
    assert sample.method == method
    assert sample.pids == laplace.pids == ["p1", "p2"]
    assert sample.scales == laplace.scales
    assert sample.objective is ObjectiveType.POSTERIOR
    assert sample.sigma2 == 1.0
    assert sample.n == laplace.n
    # the chains start at the parameter set, in the space of the optimizer
    np.testing.assert_allclose(sample.chains[0, 0], laplace.mean)
    # near normal: the standard deviations of the curvature
    np.testing.assert_allclose(
        sample.standard_deviations, laplace.standard_deviations, rtol=0.3
    )
    assert sample.correlation.loc["p1", "p2"] == pytest.approx(
        laplace.correlation_matrix[0, 1], abs=0.2
    )
    assert all(rhat < 1.1 for rhat in sample.rhat)
    assert all(ess > 100 for ess in sample.ess)
    # every sampler samples one posterior
    np.testing.assert_allclose(
        sample.mean, fit["ensemble"].mean, atol=laplace.standard_deviations.max() / 3
    )
    lower, upper = sample.intervals(0.95)
    assert np.all(lower < sample.values) and np.all(sample.values < upper)
    assert np.all(lower >= sample.lower_bounds) and np.all(upper <= sample.upper_bounds)


def test_the_sampler_of_the_gradient_reports_its_adaptation(
    fit: dict[str, PosteriorSample],
) -> None:
    nuts = fit["nuts"].nuts
    assert nuts is not None
    assert nuts["tuned"] == 300
    assert len(nuts["divergences"]) == fit["nuts"].n_chains == 4
    assert fit["ensemble"].nuts is None
    # the chains of the temperatures above 1 are no samples of the posterior
    assert fit["adaptive_parallel_tempering"].n_chains == 1


@pytest.mark.parametrize(
    ("method", "options"),
    [("ensemble", {}), ("nuts", {"nuts": {"tune": 60, "mass_matrix": "dense"}})],
)
def test_a_seed_gives_the_same_samples_on_any_number_of_threads(
    tmp_path: Path, method: str, options: dict[str, Any]
) -> None:
    problem, settings = _fit(tmp_path)
    pset = _pset(problem, [1.2, 2.0])
    samples = [
        posterior_sample(
            problem,
            settings,
            pset,
            method=method,
            samples=40,
            seed=7,
            n_cores=n,
            **options,
        )
        for n in (1, 2, 4)
    ]
    for sample in samples[1:]:
        np.testing.assert_array_equal(samples[0].chains, sample.chains)
    assert samples[0].settings["seed"] == 7
    other = posterior_sample(
        problem, settings, pset, method=method, samples=40, **options
    )
    assert not np.array_equal(other.chains, samples[0].chains)


def test_the_samples_are_stored_as_json(
    tmp_path: Path, fit: dict[str, PosteriorSample]
) -> None:
    sample = fit["nuts"]
    path = sample.write(tmp_path)
    assert path.name == SAMPLE_FILE == "posterior_sample.json"
    restored = PosteriorSample.read(tmp_path)
    np.testing.assert_array_equal(restored.chains, sample.chains)
    np.testing.assert_array_equal(restored.log_posterior, sample.log_posterior)
    assert restored.to_dict() == sample.to_dict()
    table = sample.summary_df
    assert list(table["parameter"]) == ["p1", "p2"]
    assert {"median", "q0.025", "q0.975", "ess", "rhat"} <= set(table.columns)


def test_the_points_of_a_design_are_the_samples(
    fit: dict[str, PosteriorSample],
) -> None:
    sample = fit["ensemble"]
    dimension = sample_parameters(sample)
    assert dimension.design is not None
    assert dimension.design.method == "sample_parameters"
    frame = sample.draws_df
    assert len(frame) == sample.n_samples
    np.testing.assert_allclose(dimension.values["p1"].m, frame["p1"], rtol=1e-12)
    np.testing.assert_array_equal(dimension.values["p2"].m, frame["p2"])
    # fewer points thin the samples evenly, from every chain alike
    thinned = sample_parameters(sample, 200, targets={"p1": "k1"})
    assert set(thinned.values) == {"k1", "p2"}
    index = (2 * np.arange(200) + 1) * sample.n_samples // 400
    np.testing.assert_array_equal(thinned.values["p2"].m, frame["p2"].to_numpy()[index])
    assert np.std(np.log10(thinned.values["k1"].m)) == pytest.approx(
        sample.standard_deviations[0], rel=0.25
    )
    with pytest.raises(ValueError, match="fewer than the"):
        sample_parameters(sample, sample.n_samples + 1)


def test_the_samples_are_the_source_of_a_propagation(
    fit: dict[str, PosteriorSample],
) -> None:
    from sbmlsim.uncertainty.draws import draw
    from sbmlsim.units import Quantity

    sample = fit["ensemble"]
    distributions = sample.distributions()
    assert all(isinstance(d, Empirical) for d in distributions.values())
    model = sample.uncertainty_model()
    correlation = model.covariance[0]
    assert correlation.kind == "correlation"
    values = draw(model.variables({}), model.covariance, 2**12, design="random", seed=2)
    magnitudes = {
        key: value.m if isinstance(value, Quantity) else value
        for key, value in values.items()
    }
    draws = np.column_stack([np.log10(magnitudes["p1"]), magnitudes["p2"]])
    np.testing.assert_allclose(draws.mean(axis=0), sample.mean, atol=0.02)
    np.testing.assert_allclose(
        np.corrcoef(draws.T)[0, 1], sample.correlation.loc["p1", "p2"], atol=0.08
    )


def test_what_makes_the_samples_questionable_is_listed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    problem, settings = _fit(tmp_path)
    pset = _pset(problem, [1.2, 2.0])
    with caplog.at_level(logging.WARNING):
        short = posterior_sample(problem, settings, pset, samples=20, seed=1)
    assert any("effective sample size" in text for text in short.problems)
    assert "effective sample size" in caplog.text
    stopped = dataclasses.replace(short, stopped=True, nuts={"divergences": [2, 1]})
    assert "was stopped after 20 samples" in stopped.problems[0]
    assert "3 samples of the No-U-Turn sampler diverged" in stopped.problems[-1]


def test_a_sampling_which_cannot_run_is_refused(tmp_path: Path) -> None:
    problem, settings = _fit(tmp_path)
    pset = _pset(problem, [1.2, 2.0])
    with pytest.raises(ValueError, match=f"one of {', '.join(METHODS)}, not 'hmc'"):
        posterior_sample(problem, settings, pset, method="hmc")
    with pytest.raises(ValueError, match="a value per parameter"):
        posterior_sample(problem, settings, pset, starts=[[1.0]])
    # a start outside of the bounds of the fit
    with pytest.raises(ValueError, match="bounds"):
        posterior_sample(problem, settings, pset, starts=[[1e6, 2.0]])
    # the settings of another sampler
    with pytest.raises(ValueError, match="nuts"):
        posterior_sample(problem, settings, pset, nuts={"chains": 2})


def test_least_squares_is_sampled_with_the_variance_of_the_fisher_information(
    tmp_path: Path,
) -> None:
    problem, settings = _problem(
        tmp_path,
        [_parameter("p1"), _parameter("p2")],
        ["y", "q"],
        objective=ObjectiveType.LEAST_SQUARES,
    )
    pset = _pset(problem, [1.2, 2.0])
    laplace = posterior_laplace(problem, settings, pset)
    sample = posterior_sample(problem, settings, pset, samples=1500, seed=5)
    assert sample.sigma2 == pytest.approx(laplace.sigma2)
    assert sample.log_posterior[0, 0] == pytest.approx(-(sample.n - sample.k) / 2)


# ----------------------------------------------------------------------------
# the samples in the report, its document and its methods
# ----------------------------------------------------------------------------
def test_the_report_shows_the_samples(tmp_path: Path) -> None:
    problem, settings = _fit(tmp_path)
    pset = _pset(problem, [1.2, 2.0])
    sample = posterior_sample(problem, settings, pset, samples=120, seed=2)
    report = FitReport(
        problem=problem,
        settings=settings,
        parameter_sets=[pset],
        sample=sample,
        mapping_figures=False,
    )
    results_dir = report.create(tmp_path / "report", name="sampling")

    # the files of the samples, which the records of the fit read back
    assert PosteriorSample.read(results_dir).to_dict() == sample.to_dict()
    table = pd.read_csv(results_dir / "posterior_sample.tsv", sep="\t")
    assert list(table["parameter"]) == ["p1", "p2"]
    assert {"median", "sd", "q0.025", "q0.975", "ess", "rhat"} <= set(table.columns)
    records = load_fit_records(results_dir)
    assert records.sample is not None
    assert records.sample.to_dict() == sample.to_dict()
    assert records.posterior is None
    assert SAMPLE_FILE in records.names

    # the section of the page, after the one of a posterior, which it has not
    html = (results_dir / "index.html").read_text(encoding="utf-8")
    assert "could not be created" not in html
    assert '<section id="posterior">' not in html
    section = html[html.index('<section id="posterior-samples">') :]
    section = section[: section.index("</section>")]
    assert "Markov chain Monte Carlo" in section
    for pid in ("p1", "p2"):
        assert f"<td>{pid}</td>" in section
    for key in ("sampler", "chains", "samples per chain", "burn-in", "seed"):
        assert f"<dt>{key}</dt>" in section, key
    assert "<dt>divergences</dt>" not in section
    # 120 samples are too few, which the page says
    assert sample.problems
    assert section.count('<p class="warn">') == len(sample.problems)
    assert "effective sample size" in section
    assert 'href="posterior_sample.json"' in html
    assert 'href="posterior_sample.tsv"' in html
    # the marginals are drawn without the figures of the mappings
    assert (results_dir / "plots" / "posterior_samples.svg").exists()
    assert (results_dir / "plots" / "posterior_samples.json").exists()
    assert 'data-figure="posterior_samples"' in section

    # the methods and the results of the document
    for text in [
        "Posterior samples",
        "affine invariant ensemble sampler",
        "Goodman",
        "Foreman-Mackey",
        "Vehtari",
        "Geweke",
        "Median [95% CrI]",
    ]:
        assert text in html, text
    typst = (results_dir / "report.typ").read_text(encoding="utf-8")
    assert "<tab:sampling:observables>" in typst
    # the marginals are a figure of the document, after the table of the samples
    assert (results_dir / "plots" / "posterior_samples.png").exists()
    assert 'image("plots/posterior_samples.svg"' in typst
    assert "<fig:posterior_samples:observables>" in typst
    assert (
        typst.index("<tab:sampling:observables>")
        < typst.index("<fig:posterior_samples:observables>")
        < typst.index("<tab:data:observables>")
    )
    caption = FitReport.PLOT_CAPTIONS["posterior_samples"]
    assert f"{caption}, fit observables." in typst
    latex = (results_dir / "report.tex").read_text(encoding="utf-8")
    assert "{plots/posterior_samples.png}" in latex
    assert "\\label{fig:posterior_samples:observables}" in latex
    document = html[html.index('id="tab:sampling:observables"') :]
    assert 'src="plots/posterior_samples.svg"' in document
    assert (results_dir / "report.pdf").stat().st_size > 0


def test_every_page_of_the_marginals_is_a_figure_of_the_document(
    tmp_path: Path, fit: dict[str, PosteriorSample], monkeypatch: pytest.MonkeyPatch
) -> None:
    # a page of one marginal, so two parameters are two pages
    monkeypatch.setattr(report_module, "MARGINAL_ROWS", 1)
    monkeypatch.setattr(report_module, "MARGINAL_COLUMNS", 1)
    problem, settings = _fit(tmp_path)
    report = FitReport(
        problem=problem,
        settings=settings,
        parameter_sets=[_pset(problem, [1.2, 2.0])],
        sample=fit["nuts"],
        mapping_figures=False,
    )
    names = [name for name, _ in report.marginal_figures()]
    assert names == ["posterior_samples", "posterior_samples_2"]
    results_dir = report.create(tmp_path / "report", name="pages")
    typst = (results_dir / "report.typ").read_text(encoding="utf-8")
    latex = (results_dir / "report.tex").read_text(encoding="utf-8")
    labels = [f"<fig:{name}:observables>" for name in names]
    assert (
        typst.index("<tab:sampling:observables>")
        < typst.index(labels[0])
        < typst.index(labels[1])
        < typst.index("<tab:data:observables>")
    )
    for name in names:
        assert (results_dir / "plots" / f"{name}.svg").exists()
        assert (results_dir / "plots" / f"{name}.png").exists()
        assert f'image("plots/{name}.svg"' in typst
        assert f"{{plots/{name}.png}}" in latex
    assert "page 1 of 2: p1 to p1" in typst
    assert "page 2 of 2: p2 to p2" in typst
    # the hint how to read the marginals is below the first page only
    hint = "piles up at an end of its axis"
    assert typst.count(hint) == 1
    assert typst.index(hint) < typst.index(labels[0])
    assert (results_dir / "report.pdf").stat().st_size > 0
    # a document without the files of the figure has the table alone
    document = report.document(tmp_path / "no_plots")
    assert "fig:posterior_samples" not in TypstRenderer().render(document)


def test_the_marginals_of_many_parameters_are_pages(
    tmp_path: Path, fit: dict[str, PosteriorSample]
) -> None:
    problem, settings = _fit(tmp_path)
    report = FitReport(
        problem=problem,
        settings=settings,
        parameter_sets=[_pset(problem, [1.2, 2.0])],
        sample=fit["nuts"],
        mapping_figures=False,
    )
    assert report.marginal_pages() == [["p1", "p2"]]
    assert [name for name, _ in report.marginal_figures()] == ["posterior_samples"]
    spec = report.plot_marginals().spec()
    assert len(spec["plots"]) == 2
    # the axis of a parameter is the one of the space it was sampled in
    assert [plot["x"]["scale"] for plot in spec["plots"]] == ["log", "linear"]
    with pytest.raises(ValueError, match="not a page 2"):
        report.plot_marginals(page=2)
    # the info of the sampler of the gradient
    context = report._sample_context(tmp_path)
    assert context is not None
    assert context["info"]["sampler"] == "nuts"
    assert context["info"]["tuned iterations"] == "300"
    assert "divergences" in context["info"]
    # a report without samples has no marginals
    report.sample = None
    assert report.marginal_figures() == []
    with pytest.raises(ValueError, match="no samples"):
        report.plot_marginals()


@pytest.mark.parametrize("method", SAMPLERS)
def test_the_methods_describe_the_sampler(
    tmp_path: Path, fit: dict[str, PosteriorSample], method: str
) -> None:
    problem, settings = _fit(tmp_path)
    sample = fit[method]
    section = methods_section(
        problem=problem,
        settings=settings,
        result=None,
        identifiability=None,
        fisher=None,
        context=ReportContext(),
        sample=sample,
    )
    keys = [block.key for block in section.blocks]
    assert "methods:sampling" in keys
    assert "methods:posterior" not in keys
    document = Document("t", (section,))
    cited = {reference.key for reference in bibliography(document)}
    assert set(SAMPLER_TEXTS[method][1]) <= cited
    assert "Vehtari2021" in cited
    html = HTMLRenderer().render(document)
    assert "Markov chain Monte Carlo" in html
    assert "sbmlsim-core" in html
    # the fit minimized the posterior
    assert "times the priors" in html
    assert f"{sample.n_chains} chain{'' if sample.n_chains == 1 else 's'} of" in html
    assert ("forward sensitivities" in html) == (method == "nuts")


def test_every_sampler_has_its_methods() -> None:
    assert set(SAMPLER_TEXTS) == set(METHODS)


def test_the_methods_of_samples_of_least_squares(tmp_path: Path) -> None:
    problem, settings = _problem(
        tmp_path,
        [_parameter("p1"), _parameter("p2")],
        ["y", "q"],
        objective=ObjectiveType.LEAST_SQUARES,
    )
    pset = _pset(problem, [1.2, 2.0])
    sample = posterior_sample(problem, settings, pset, samples=60, seed=5)
    section = methods_section(
        problem=problem,
        settings=settings,
        result=None,
        identifiability=None,
        fisher=None,
        context=ReportContext(),
        sample=sample,
    )
    html = HTMLRenderer().render(Document("t", (section,)))
    assert "variance of the weighted residuals" in html
    assert f"{sample.sigma2:.4g}" in html
    assert "The samples are questionable" in html


# ----------------------------------------------------------------------------
# the samples of a finished fit and the spec of the run layer
# ----------------------------------------------------------------------------
def test_a_finished_fit_samples_from_its_best_run(
    fitted: tuple[OptimizationProblem, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    problem, result = fitted
    calls: list[dict[str, Any]] = []

    def sampled(**kwargs: Any) -> str:
        calls.append(kwargs)
        return "sample"

    monkeypatch.setattr(cli, "posterior_sample", sampled)
    assert FitRun(problem, result).sample(samples=10, seed=3) == "sample"
    (call,) = calls
    assert call["problem"] is problem
    assert call["parameter_set"].sid == result.parameter_set().sid
    assert (call["samples"], call["seed"]) == (10, 3)


def test_the_records_name_the_samples(fit: dict[str, PosteriorSample]) -> None:
    assert FitRecords(sample=fit["ensemble"]).names == [SAMPLE_FILE]
    assert FitRecords().names == []


def test_the_spec_of_a_sampling() -> None:
    spec = SampleSpec.model_validate({"method": "nuts", "options": {"nuts": {}}})
    assert (spec.samples, spec.starts, spec.seed) == (1000, 1, None)
    with pytest.raises(ValueError, match="options of a sampling"):
        SampleSpec.model_validate({"options": {"walkers": 8}})
    with pytest.raises(ValueError):
        SampleSpec.model_validate({"method": "hmc"})
    with pytest.raises(ValueError):
        SampleSpec.model_validate({"samples": 0})
