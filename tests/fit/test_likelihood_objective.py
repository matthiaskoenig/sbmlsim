"""The likelihood and the posterior as the objective of a fit (#428)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sbmlsim.fit import FitSettings, ParameterSet
from sbmlsim.fit.core_problem import CoreProblemError
from sbmlsim.fit.migration import migrate_settings
from sbmlsim.fit.objects import NoiseDistribution
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import ObjectiveType, ParameterScaleType, ResidualType
from sbmlsim.fit.petab_v2 import gaps_of_problem
from sbmlsim.fit.petab_v2.likelihood import (
    likelihood_offsets,
    likelihood_residuals,
    log_density,
    log_likelihood,
    log_prior,
)
from sbmlsim.fit.petab_v2.reader import PetabReader
from sbmlsim.fit.runner import run_optimization
from tests.fit.test_petab_v2_reader import SETTINGS, write_problem

LIKELIHOOD = replace(SETTINGS, objective=ObjectiveType.LIKELIHOOD)


def _reader(
    tmp_path: Path,
    noise_formula: str = "0.05",
    distribution: str = "normal",
    sigma: bool = False,
    prior: str = "",
) -> PetabReader:
    """Read the problem of the prey with a noise model of its own.

    Args:
        tmp_path: directory of the problem.
        noise_formula: the noise formula of the observable.
        distribution: the noise distribution of the observable.
        sigma: whether the parameter `sigma` is estimated, and only it, so the
            parameters of the model are their nominal values.
        prior: the prior distribution and its parameters of `alpha`, e.g.
            `normal;1.3;0.1`.
    """
    path = write_problem(tmp_path, {"prey_o": "prey"}, {"e1": None})
    observables = pd.read_csv(tmp_path / "observables.tsv", sep="\t")
    observables["noiseFormula"] = noise_formula
    observables["noiseDistribution"] = distribution
    observables.to_csv(tmp_path / "observables.tsv", sep="\t", index=False)
    parameters = pd.read_csv(tmp_path / "parameters.tsv", sep="\t")
    parameters["lowerBound"] = 0.1
    if prior:
        name, *values = prior.split(";")
        parameters["priorDistribution"] = ""
        parameters["priorParameters"] = ""
        parameters.loc[parameters["parameterId"] == "alpha", "priorDistribution"] = name
        parameters.loc[parameters["parameterId"] == "alpha", "priorParameters"] = (
            ";".join(values)
        )
    if sigma:
        parameters["estimate"] = False
        parameters = pd.concat(
            [
                parameters,
                pd.DataFrame(
                    [
                        {
                            "parameterId": "sigma",
                            "lowerBound": 1e-6,
                            "upperBound": 10.0,
                            "nominalValue": 1.0,
                            "estimate": True,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    parameters.to_csv(tmp_path / "parameters.tsv", sep="\t", index=False)
    return PetabReader.from_yaml(path)


def _scattered(tmp_path: Path, distribution: str = "normal") -> PetabReader:
    """Read the problem whose only estimated parameter is the scale of its noise.

    The measurements scatter around the simulation by about 0.1, so the
    maximum likelihood estimate of `sigma` is a point of its own, see
    `test_the_scale_of_the_noise_is_estimated`.
    """
    # the tables of the problem, which the reader below reads once they are
    # perturbed
    _reader(tmp_path, "sigma", distribution, sigma=True)
    measurements = pd.read_csv(tmp_path / "measurements.tsv", sep="\t")
    measurements["measurement"] += 0.1 * np.array(
        [(-1) ** k * (1 + k / 10) for k in range(10)]
    )
    measurements.to_csv(tmp_path / "measurements.tsv", sep="\t", index=False)
    return PetabReader.from_yaml(tmp_path / "problem.yaml")


@pytest.mark.parametrize(
    ("distribution", "noise_formula"),
    [
        ("normal", "0.05"),
        ("log-normal", "0.1"),
        ("laplace", "0.05"),
        ("log-laplace", "0.1"),
        ("normal", "0.01 + 0.1 * prey_o"),
    ],
)
def test_the_cost_is_the_negative_log_likelihood(
    tmp_path: Path, distribution: str, noise_formula: str
) -> None:
    """The half sum of squares of the residuals is the likelihood, up to its offsets."""
    reader = _reader(tmp_path, noise_formula, distribution)
    problem = reader.to_optimization_problem()
    problem.initialize(LIKELIHOOD)
    for factor in (1.0, 1.1):
        pset = reader.nominal_parameters(problem)
        x = np.asarray(pset.x(problem.pids)) * factor
        cost = problem.cost_least_square(problem.to_scale(x))
        pset = ParameterSet(sid="x", values=dict(zip(problem.pids, x, strict=True)))
        assert cost == pytest.approx(-log_likelihood(problem, pset), rel=1e-12)


def test_the_cost_of_the_posterior_holds_the_priors(tmp_path: Path) -> None:
    """The prior of a parameter enters, a parameter without one is uniform."""
    reader = _reader(tmp_path, prior="normal;1.3;0.1")
    problem = reader.to_optimization_problem()
    problem.initialize(replace(SETTINGS, objective=ObjectiveType.POSTERIOR))
    pset = reader.nominal_parameters(problem)
    x = np.asarray(pset.x(problem.pids)) * 1.05
    pset = ParameterSet(sid="x", values=dict(zip(problem.pids, x, strict=True)))
    priors = log_prior(problem, pset)
    expected = -(log_likelihood(problem, pset) + priors["alpha"])
    assert problem.cost_least_square(problem.to_scale(x)) == pytest.approx(
        expected, rel=1e-12
    )


@pytest.mark.parametrize(
    ("distribution", "estimate"),
    [
        # the maximum likelihood estimates of the scale of the noise
        ("normal", lambda r: np.sqrt(np.mean(np.square(r)))),
        ("laplace", lambda r: np.mean(np.abs(r))),
    ],
)
def test_the_scale_of_the_noise_is_estimated(
    tmp_path: Path, distribution: str, estimate
) -> None:
    """An estimated parameter of the noise reaches its maximum likelihood estimate.

    The parameters of the model are fixed, so the estimate of `sigma` is the
    root mean square (normal) or the mean absolute value (Laplace) of the
    residuals, which least squares cannot estimate, its cost does not depend
    on `sigma`.
    """
    reader = _reader(tmp_path, "sigma", distribution, sigma=True)
    # the measurements scatter around the simulation by about 0.1
    measurements = pd.read_csv(tmp_path / "measurements.tsv", sep="\t")
    scatter = 0.1 * np.array([(-1) ** k * (1 + k / 10) for k in range(10)])
    measurements["measurement"] += scatter
    measurements.to_csv(tmp_path / "measurements.tsv", sep="\t", index=False)
    reader = PetabReader.from_yaml(tmp_path / "problem.yaml")
    problem = reader.to_optimization_problem()
    problem.initialize(replace(LIKELIHOOD, parameter_scale=ParameterScaleType.LOG10))
    assert problem.pids == ["sigma"]
    (prediction,) = problem.predictions(np.array([1.0])).values()
    residuals = np.asarray(problem.y_references[0]) - prediction
    fits, _ = problem.optimize(size=1, seed=1)
    sigma = float(fits[0].x[0])
    # within the tolerances of the optimizer, far below the uncertainty of the
    # estimate of 10 measurements
    assert sigma == pytest.approx(estimate(residuals), rel=1e-3)
    pset = ParameterSet(sid="fit", values={"sigma": sigma})
    assert fits[0].cost == pytest.approx(-log_likelihood(problem, pset), rel=1e-12)


def test_the_residuals_of_a_likelihood() -> None:
    """The residuals of the data and of the scale give the negative log density."""
    m = np.array([1.0, 2.0, 0.5])
    y = np.array([1.1, 1.8, 0.4])
    s = np.array([0.2, 0.5, 0.1])
    for distribution in NoiseDistribution:
        data, scale = likelihood_residuals(m, y, s, distribution)
        offsets = likelihood_offsets(m, distribution)
        cost = 0.5 * (np.square(data) + np.square(scale)) - 0.5 * offsets
        np.testing.assert_allclose(cost, -log_density(m, y, s, distribution))
        assert np.all(np.sign(data) == np.sign(y - m))


def test_the_objective_of_the_settings() -> None:
    """The objective is stored with the settings, a string is converted."""
    settings = FitSettings(objective="likelihood")  # ty: ignore[invalid-argument-type]
    assert settings.objective is ObjectiveType.LIKELIHOOD
    assert FitSettings.from_dict(settings.to_dict()) == settings
    # settings stored without an objective are refused, and migrated to least squares
    stored = FitSettings().to_dict()
    del stored["objective"]
    with pytest.raises(ValueError, match=r"lack \['objective'\]"):
        FitSettings.from_dict(stored)
    migrated = FitSettings.from_dict(migrate_settings(stored))
    assert migrated.objective is ObjectiveType.LEAST_SQUARES
    with pytest.raises(ValueError, match="'objective' is one of"):
        FitSettings(objective="maximum")  # ty: ignore[invalid-argument-type]


def test_a_likelihood_of_data_shifted_to_its_baseline_raises(tmp_path: Path) -> None:
    problem = _reader(tmp_path).to_optimization_problem()
    with pytest.raises(ValueError, match="ABSOLUTE_TO_BASELINE"):
        problem.initialize(
            replace(LIKELIHOOD, residual=ResidualType.ABSOLUTE_TO_BASELINE)
        )


def test_a_problem_read_without_the_extension_fits_the_likelihood(
    tmp_path: Path,
) -> None:
    """PEtab defines the objective as the likelihood, which has no noise gaps."""
    reader = _reader(tmp_path, "sigma", sigma=True)
    assert reader.settings.objective is ObjectiveType.LIKELIHOOD
    problem = reader.to_optimization_problem()
    problem.initialize(LIKELIHOOD)
    ids = {gap.id for gap in gaps_of_problem(problem)}
    assert not ids & {"noise-model", "noise-parameters"}
    problem.initialize(SETTINGS)
    ids = {gap.id for gap in gaps_of_problem(problem)}
    assert {"noise-model", "noise-parameters"} <= ids


@pytest.mark.parametrize("distribution", ["normal", "laplace"])
def test_a_fit_of_a_moved_noise_in_the_engine_reports_the_log_likelihood(
    tmp_path: Path, distribution: str
) -> None:
    """The cost of a run of a moved noise is the negative log-likelihood.

    The engine carries the scale rows of such a curve itself, so
    `likelihood_constant` takes only the offsets of those rows off its cost,
    where a curve which sends no `likelihood` has the residuals of its scales
    added as well; the rows of the request say nothing about either, see
    `_check_rows_and_cost`.
    """
    reader = _scattered(tmp_path, distribution)
    problem = reader.to_optimization_problem()
    settings = replace(LIKELIHOOD, parameter_scale=ParameterScaleType.LOG10)
    problem.initialize(settings)
    assert problem.pids == ["sigma"]

    result = run_optimization(problem, settings, size=2, seed=1234, show_progress=False)

    best = min(result.fits, key=lambda fit: fit.cost)
    x = np.asarray(best.x, dtype=float)
    assert best.cost == pytest.approx(
        problem.cost_least_square(problem.to_scale(x)), rel=1e-9
    )
    pset = ParameterSet(sid="fit", values=dict(zip(problem.pids, x, strict=True)))
    assert best.cost == pytest.approx(-log_likelihood(problem, pset), rel=1e-9)


def test_a_measurement_which_is_not_positive_under_a_log_noise_is_a_gap(
    tmp_path: Path,
) -> None:
    """A log kind whose measurement is not positive has no log-likelihood.

    sbmlsim-core refuses such a problem when it is initialized, naming the
    measurement, rather than fitting another objective.
    """
    _reader(tmp_path, "0.1", "log-normal")
    measurements = pd.read_csv(tmp_path / "measurements.tsv", sep="\t")
    measurements.loc[0, "measurement"] = 0.0
    measurements.to_csv(tmp_path / "measurements.tsv", sep="\t", index=False)
    problem = PetabReader.from_yaml(tmp_path / "problem.yaml").to_optimization_problem()

    with pytest.raises(CoreProblemError) as raised:
        problem.initialize(LIKELIHOOD)

    gaps = raised.value.gaps
    assert {code for code, _ in gaps} == {"objective"}
    assert "log-normal" in gaps[0][1]
    assert "0.0" in gaps[0][1]
    assert not problem.is_initialized


@pytest.mark.parametrize("distribution", ["normal", "log-normal"])
def test_a_fit_of_a_likelihood_in_the_engine_reports_the_log_likelihood(
    tmp_path: Path, distribution: str
) -> None:
    """The cost of a run of the engine is the negative log-likelihood (#613).

    The engine minimizes the half sum of the squares of the residuals of the
    data; `likelihood_constant` is the term of the scales of the noise and
    the offsets, which the run is shifted by, so the cost of a run is the one
    a fit in python reports at the same parameters.
    """
    pytest.importorskip("sbmlsim_core")
    reader = _reader(tmp_path, noise_formula="0.05", distribution=distribution)
    problem = reader.to_optimization_problem()
    problem.initialize(LIKELIHOOD)

    result = run_optimization(
        problem, LIKELIHOOD, size=4, seed=1234, show_progress=False
    )

    best = min(result.fits, key=lambda fit: fit.cost)
    x = np.asarray(best.x, dtype=float)
    assert best.cost == pytest.approx(
        problem.cost_least_square(problem.to_scale(x)), abs=1e-9, rel=1e-12
    )
    pset = ParameterSet(sid="fit", values=dict(zip(problem.pids, x, strict=True)))
    assert best.cost == pytest.approx(-log_likelihood(problem, pset), rel=1e-9)


def test_a_jacobian_of_a_likelihood_whose_noise_the_fit_moves_comes_from_the_engine(
    tmp_path: Path,
) -> None:
    """The scale of a noise which follows the parameters has a derivative of its own.

    The curve of such a noise names the noise column of the model of the fit,
    whose forward sensitivities the engine carries into both rows of a
    measurement: the row of the data is `(dcolumn - r dsigma) / sigma` and the
    row of the scale `(dsigma / sigma) / scale`, neither of which is zero, so
    the jacobian of the engine is the one of the problem and no row of it is
    left behind.
    """
    reader = _reader(tmp_path, "sigma", "normal", sigma=True)
    problem = reader.to_optimization_problem()
    problem.initialize(LIKELIHOOD)
    assert problem.pids == ["sigma"]
    assert problem.refused_jacobian is None
    size = len(problem.y_references[0])
    x = np.asarray(problem.to_scale(problem.xmodel), dtype=float)

    rows, of, _ = problem.jacobian(x)

    assert of == "sensitivities"
    assert rows.shape == (2 * size, 1)
    assert np.all(np.abs(rows) > 0.0)
    differences, _, _ = problem.jacobian(x, step=1e-6, of="central_differences")
    np.testing.assert_allclose(rows, differences, rtol=1e-6, atol=0.0)


def test_a_jacobian_of_a_fixed_laplace_likelihood_is_the_chain_rule_of_the_engine(
    tmp_path: Path,
) -> None:
    """The data row of a fixed Laplace noise is the chain rule of its normal one.

    The curve of a fixed Laplace noise carries a `likelihood`, so the engine
    answers both rows of every measurement, where the curve of a fixed normal
    noise carries none and the row of its scale stays zero. The residual of the data of a Laplace measurement is
    `sign(u) sqrt(2 |u|)` of the normalized residual `u` of the same
    simulation under the same scale, whose derivative is
    `(du/dp) / sqrt(2 |u|)`: the data rows of the Laplace problem are the data
    rows of the normal problem of the same measurements over that factor,
    which is the analytic value of the rows and no difference quotient of the
    cusp of the square root at `u = 0`. The row of a scale is zero either way,
    the scale being a constant of the data.
    """
    problems: dict[str, OptimizationProblem] = {}
    for distribution in ("normal", "laplace"):
        directory = tmp_path / distribution
        directory.mkdir()
        reader = _reader(directory, noise_formula="0.05", distribution=distribution)
        problem = reader.to_optimization_problem()
        problem.initialize(LIKELIHOOD)
        assert problem.refused_jacobian is None
        problems[distribution] = problem
    normal, laplace = problems["normal"], problems["laplace"]
    size = len(laplace.y_references[0])
    x = np.asarray(laplace.to_scale(laplace.xmodel), dtype=float)

    rows_normal, _, _ = normal.jacobian(x, of="sensitivities")
    rows_laplace, _, _ = laplace.jacobian(x, of="sensitivities")

    assert rows_laplace.shape == (2 * size, len(laplace.pids))
    assert rows_normal.shape == rows_laplace.shape
    # the scale of a noise the fit does not move is a constant of the data
    np.testing.assert_array_equal(rows_laplace[size:], 0.0)
    np.testing.assert_array_equal(rows_normal[size:], 0.0)
    u = np.asarray(normal.residuals(x), dtype=float)[:size]
    assert np.all(np.abs(rows_normal[:size]) > 0.0)
    # the factor of a row is the one of every parameter: the same forward
    # sensitivities of the engine through the arithmetic of the chain rule,
    # measured at 2e-16 relative
    factors = rows_normal[:size] / rows_laplace[:size]
    np.testing.assert_allclose(
        factors,
        np.repeat(factors[:, :1], factors.shape[1], axis=1),
        rtol=1e-14,
        atol=0.0,
    )
    # and it is `sqrt(2 |u|)` of the residuals of the plain run, whose states
    # are the ones of other steps than the run with the sensitivities (they
    # take part in the error test of a step, sbmlsim-core 0.83.1): `u` of the
    # two runs differs within the tolerances, 2.4e-4 of the factor at most
    np.testing.assert_allclose(
        factors[:, 0], np.sqrt(2.0 * np.abs(u)), rtol=1e-3, atol=0.0
    )
