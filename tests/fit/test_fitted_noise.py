"""The fitted noise of the observations of an error group and its prediction band.

The prediction band of a curve over the draws of the fitted parameters is the
quantiles of the mixture of the fitted noise over the draws, the kernel of
sbmlsim-core: the known answers of a single draw per kind, the mixture of
several and the coverage of observations drawn from the error model.
"""

import logging
from typing import Any

import numpy as np
import pytest
from scipy.stats import norm

from sbmlsim import Q
from sbmlsim.fit.error_model import ErrorGroup, FittedNoise, ObservationNoise

#: the quantiles of a band of the level 0.9
QUANTILES = (0.05, 0.95)
Z = float(norm.ppf(0.95))

KINDS: dict[str, dict[str, Any]] = {
    "additive": {"a": 0.5},
    "proportional": {"b": 0.2},
    "combined": {"a": 0.5, "b": 0.2},
    "log": {"s": 0.3},
}


def sd(kind: str, f: np.ndarray) -> np.ndarray:
    """The SD of the observations of the values `f` of a kind, see the module."""
    p = KINDS[kind]
    return np.sqrt(p.get("a", 0.0) ** 2 + (p.get("b", 0.0) * f) ** 2)


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_band_of_one_draw_is_the_one_of_its_noise(kind: str) -> None:
    noise = ObservationNoise(kind=kind, **KINDS[kind])
    f = np.array([[0.5], [3.0], [10.0]])
    low, high = noise.prediction_band(f, QUANTILES)
    if kind == "log":
        expected = (f[:, 0] * np.exp(-Z * 0.3), f[:, 0] * np.exp(Z * 0.3))
    else:
        spread = Z * sd(kind, f[:, 0])
        expected = (f[:, 0] - spread, f[:, 0] + spread)
    np.testing.assert_allclose(low, expected[0], rtol=1e-12)
    np.testing.assert_allclose(high, expected[1], rtol=1e-12)


def test_the_band_of_equal_draws_is_the_one_of_one_draw() -> None:
    noise = ObservationNoise(kind="combined", a=0.5, b=0.2)
    one = noise.prediction_band(np.array([[2.0]]), QUANTILES)
    many = noise.prediction_band(np.full((1, 7), 2.0), QUANTILES)
    np.testing.assert_allclose(many, one, rtol=1e-13)


@pytest.mark.parametrize("kind", list(KINDS))
def test_observations_are_drawn_on_the_source_scale_at_each_point(kind: str) -> None:
    noise = ObservationNoise(kind=kind, **KINDS[kind])
    source = np.array([[0.8, 0.8], [1.0, 1.0], [-1.0, 0.0], [np.nan, 1.2]])
    errors = np.random.default_rng(17).standard_normal(source.shape)
    if kind == "log":
        expected = np.where(source > 0, source, np.nan) * np.exp(0.3 * errors)
    else:
        expected = source + sd(kind, source) * errors
    observed = noise.sample(source, np.random.default_rng(17))
    np.testing.assert_allclose(observed, expected)


def test_change_from_a_fixed_baseline_has_observation_noise_at_zero_change() -> None:
    rng = np.random.default_rng(23)
    noise = ObservationNoise(kind="log", s=0.3)
    ratios = np.ones(100_000)
    change = 100 * (noise.sample(ratios, rng) - 1)
    expected = 100 * (np.exp(0.3 * norm.ppf(QUANTILES)) - 1)
    np.testing.assert_allclose(np.quantile(change, QUANTILES), expected, atol=1.0)


def test_the_band_of_draws_is_the_quantile_of_their_mixture() -> None:
    """The mixture of the members at the ends is the quantile, and wider than the draws."""
    noise = ObservationNoise(kind="additive", a=0.4)
    f = np.array([1.0, 2.0, 2.5, 4.0])
    low, high = noise.prediction_band(f[np.newaxis, :], QUANTILES)
    assert np.mean(norm.cdf((low[0] - f) / 0.4)) == pytest.approx(0.05, abs=1e-12)
    assert np.mean(norm.cdf((high[0] - f) / 0.4)) == pytest.approx(0.95, abs=1e-12)
    assert low[0] < f.min() and high[0] > f.max()


def test_the_dimensions_before_the_draws_are_kept() -> None:
    noise = ObservationNoise(kind="log", s=0.3)
    f = np.arange(1.0, 25.0).reshape(2, 3, 4)
    low, high = noise.prediction_band(f, QUANTILES)
    assert low.shape == high.shape == (2, 3)
    flat = noise.prediction_band(f.reshape(6, 4), QUANTILES)
    np.testing.assert_array_equal(low.ravel(), flat[0])


def test_a_draw_which_failed_and_a_log_of_no_positive_value_are_no_member() -> None:
    noise = ObservationNoise(kind="log", s=0.3)
    f = np.array([[2.0, np.nan, 0.0, -1.0], [np.nan, 0.0, np.nan, 0.0]])
    low, high = noise.prediction_band(f, QUANTILES)
    np.testing.assert_allclose(
        [low[0], high[0]], [2.0 * np.exp(-Z * 0.3), 2.0 * np.exp(Z * 0.3)]
    )
    # a time without a member has no band
    assert np.isnan(low[1]) and np.isnan(high[1])


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_band_covers_the_observations_of_its_level(kind: str) -> None:
    """Observations of a random draw with the noise of the kind fall in the band at 90 %."""
    noise = ObservationNoise(kind=kind, **KINDS[kind])
    rng = np.random.default_rng(7)
    f = rng.lognormal(mean=1.0, sigma=0.4, size=40)
    low, high = noise.prediction_band(f[np.newaxis, :], QUANTILES)
    n = 200_000
    drawn = f[rng.integers(0, f.size, size=n)]
    if kind == "log":
        observed = drawn * np.exp(0.3 * rng.standard_normal(n))
    else:
        observed = drawn + sd(kind, drawn) * rng.standard_normal(n)
    assert np.mean(observed < low[0]) == pytest.approx(0.05, abs=0.003)
    assert np.mean(observed > high[0]) == pytest.approx(0.05, abs=0.003)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"kind": "poisson"}, "'kind' is one of"),
        ({"kind": "additive", "a": -0.1}, "'a'.*not negative"),
        ({"kind": "log", "s": float("nan")}, "'s'.*finite"),
    ],
)
def test_a_wrong_noise_is_refused(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ObservationNoise(**kwargs)


def test_the_additive_noise_converts_to_the_unit_of_the_values() -> None:
    noise = ObservationNoise(kind="combined", a=0.1, b=0.2, unit="mM", group="A")
    converted = noise.in_unit("µM", Q)
    assert (converted.a, converted.b) == pytest.approx((100.0, 0.2))
    assert (converted.unit, converted.group) == ("µM", "A")
    assert noise.in_unit("mM", Q) is noise
    assert noise.in_unit(None, Q) is noise
    # a kind without `a` has no unit
    log = ObservationNoise(kind="log", s=0.3)
    assert log.in_unit("mg", Q) is log
    with pytest.raises(
        ValueError, match="'mM', which is no unit of the values in 'mg'"
    ):
        noise.in_unit("mg", Q)


def test_the_noise_of_a_bundle_and_an_answer() -> None:
    noise = ObservationNoise(kind="log", s=0.3, group="A", fit="fit_1")
    assert noise.to_dict() == {
        "kind": "log",
        "a": 0.0,
        "b": 0.0,
        "s": 0.3,
        "group": "A",
        "fit": "fit_1",
    }


def test_an_error_group_is_written_and_read() -> None:
    group = ErrorGroup(
        group="A", name="A", kind="log", observables=(("E1", "[A]"), ("E2", "[A]"))
    )
    assert ErrorGroup.from_dict(group.to_dict()) == group


def test_the_noise_of_an_observable_is_the_one_of_its_group(
    caplog: pytest.LogCaptureFixture,
) -> None:
    a = ObservationNoise(kind="log", s=0.3, group="A", fit="f1")
    b = ObservationNoise(kind="log", s=0.5, group="B", fit="f1")
    c = ObservationNoise(kind="additive", a=1.0, group="C", fit="f2")
    noise = FittedNoise(
        entries=(("E1", "[A]", a), ("E2", "[A]", b), ("E1", "[C]", c), ("E2", "[C]", c))
    )
    assert noise and not FittedNoise()
    # the group of the experiment, else the one group of the quantity
    assert noise.of("[A]", "E1") is a
    assert noise.of("[A]", "E2") is b
    assert noise.of("[C]") is c
    assert noise.of("[C]", "E3") is c
    assert noise.of("[D]", "E1") is None
    # a quantity of two groups in no experiment of its own has none
    with caplog.at_level(logging.WARNING):
        assert noise.of("[A]", "E3") is None
        assert noise.of("[A]") is None
    assert "'[A]' of 'E3' is in the error groups ['f1/A', 'f1/B']" in caplog.text
    # once per observable: every figure and request asks for it again
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert noise.of("[A]", "E3") is None
            assert noise.of("[A]") is None
    assert caplog.text.count("is in the error groups") == 2
    # the warning names the project of the fits
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert FittedNoise(entries=noise.entries, project="hctz").of("[A]") is None
    assert "'[A]' of the project 'hctz' is in the error groups" in caplog.text
