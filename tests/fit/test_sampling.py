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

import numpy as np
import pytest

from sbmlsim.fit.objects import Prior, PriorDistribution
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import FitSettings, ObjectiveType, ParameterScaleType
from sbmlsim.fit.posterior import posterior_laplace
from sbmlsim.fit.sampling import METHODS, SAMPLE_FILE, PosteriorSample, posterior_sample
from sbmlsim.simulation.sampling import Empirical, sample_parameters
from tests.fit.test_posterior import NORMAL_2, _parameter, _problem, _pset


def _fit(tmp_path: Path) -> tuple[OptimizationProblem, FitSettings]:
    """Get the problem of `p1` (log10) and `p2` (linear) with priors."""
    p1 = _parameter("p1", Prior(PriorDistribution.LOG_NORMAL, (math.log(1.2), 0.3)))
    p2 = _parameter("p2", NORMAL_2)
    p2.scale = ParameterScaleType.LINEAR
    return _problem(tmp_path, [p1, p2], ["q"], scale=ParameterScaleType.LOG10)


#: the samples of every chain and the settings of the samplers of the tests
SAMPLERS = {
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


def test_a_seed_gives_the_same_samples_on_any_number_of_threads(
    tmp_path: Path,
) -> None:
    problem, settings = _fit(tmp_path)
    pset = _pset(problem, [1.2, 2.0])
    samples = [
        posterior_sample(problem, settings, pset, samples=40, seed=7, n_cores=n)
        for n in (1, 2)
    ]
    np.testing.assert_array_equal(samples[0].chains, samples[1].chains)
    assert samples[0].settings["seed"] == 7
    other = posterior_sample(problem, settings, pset, samples=40)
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
