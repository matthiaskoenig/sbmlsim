"""Decisions and power of simulated two-arm studies."""

import numpy as np
import pytest
import xarray as xr

from sbmlsim import Q
from sbmlsim.result.scan import ScanResult
from sbmlsim.simulation.sampling import Normal
from sbmlsim.simulator import Simulator
from sbmlsim.uncertainty import (
    Uncertain,
    UncertaintyModel,
    UncertaintyResult,
    Variable,
    propagate,
    trial_power,
)
from tests.simulator.models import sbml_pk
from tests.uncertainty.test_propagation import OBSERVABLES, _simulation


def _result(
    x: np.ndarray, y: np.ndarray, kind: str = "variability"
) -> UncertaintyResult:
    arms = {
        name: ScanResult(
            xr.Dataset(
                {"dose": ("draw", values)},
                coords={"draw": np.arange(values.size)},
                attrs={"units": {"dose": "mg"}},
            )
        )
        for name, values in (("A", x), ("B", y))
    }
    subject = Variable("dose", ("dose",), Normal(mean=1, sd=1), kind, "input")
    return UncertaintyResult(arms, [subject], {"design": "random", "history": []})


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("margin", [0.0, -1.2])
def test_decisions_against_scipy(paired: bool, margin: float) -> None:
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(731)
    n, trials = 5, 256
    width = n if paired else 2 * n
    control = rng.normal(size=(trials, width))
    treatment = 1.5 + 3 * control + rng.normal(size=control.shape)
    if paired:
        reference = stats.ttest_rel(
            treatment - margin, control, axis=1, alternative="greater"
        )
    else:
        reference = stats.ttest_ind(
            treatment[:, :n] - margin,
            control[:, n:],
            axis=1,
            equal_var=False,
            alternative="greater",
        )
    decisions = reference.pvalue < 0.05
    result = _result(treatment.ravel(), control.ravel())
    power = trial_power(
        result,
        "dose",
        treatment="A",
        control="B",
        subjects_per_arm=n,
        paired=paired,
        greater=Q(margin * 1000, "ug"),
    )
    assert 0 < power.rejected == decisions.sum() < trials
    assert power.trials == trials and power.subjects_per_arm == n
    assert power.power == decisions.mean()
    assert power.mc_se == pytest.approx(
        np.sqrt(power.power * (1 - power.power) / trials)
    )
    # Check the individual studies closest to the rejection threshold.
    for i in np.argsort(abs(reference.pvalue - 0.05))[:8]:
        study = trial_power(
            _result(treatment[i], control[i]),
            "dose",
            treatment="A",
            control="B",
            subjects_per_arm=n,
            paired=paired,
            greater=margin,
        )
        assert study.rejected == decisions[i]


@pytest.mark.parametrize("paired", [False, True])
def test_constant_effect_at_boundary(paired: bool) -> None:
    result = _result(np.ones(16), np.zeros(16))
    for boundary, expected in ((1.0, 0.0), (0.9, 1.0)):
        power = trial_power(
            result,
            "dose",
            treatment="A",
            control="B",
            subjects_per_arm=4,
            paired=paired,
            greater=boundary,
        )
        assert power.power == expected and power.mc_se == 0


@pytest.mark.parametrize(
    ("design", "history", "kind", "error"),
    [
        ("lhs", [], "variability", "random"),
        ("sobol", [], "variability", "random"),
        ("random", [{"n": 8}], "variability", "fixed"),
        ("random", [], "uncertainty", "variability"),
    ],
)
def test_subject_sampling(design: str, history: list, kind: str, error: str) -> None:
    result = _result(np.ones(8), np.zeros(8), kind)
    result.record.update(design=design, history=history)
    with pytest.raises(ValueError, match=error):
        trial_power(
            result, "dose", treatment="A", control="B", subjects_per_arm=4, paired=True
        )


def test_incomplete_and_failed_trials() -> None:
    result = _result(np.array([1.0, 2.0, 4.0, np.nan]), np.zeros(4))
    with pytest.raises(ValueError, match="complete trial"):
        trial_power(
            result, "dose", treatment="A", control="B", subjects_per_arm=3, paired=False
        )
    with pytest.raises(ValueError, match="nonfinite"):
        trial_power(
            result, "dose", treatment="A", control="B", subjects_per_arm=2, paired=True
        )
    # The missing potential outcome belongs to a subject assigned to control.
    assert (
        trial_power(
            result, "dose", treatment="A", control="B", subjects_per_arm=2, paired=False
        ).trials
        == 1
    )
    result.results["B"] = ScanResult(
        result.results["B"].ds.assign_coords(draw=[3, 2, 1, 0])
    )
    with pytest.raises(ValueError, match="draw labels"):
        trial_power(
            result, "dose", treatment="A", control="B", subjects_per_arm=2, paired=True
        )


def test_paired_power_by_sample_size() -> None:
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(380)
    control = rng.normal(size=16_000)
    result = _result(control + rng.normal(0.5, 1, size=control.size), control)
    previous = 0.0
    for n in (4, 8, 16):
        estimate = trial_power(
            result, "dose", treatment="A", control="B", subjects_per_arm=n, paired=True
        )
        cutoff = stats.t.isf(0.05, n - 1)
        expected = stats.nct.sf(cutoff, n - 1, 0.5 * np.sqrt(n))
        assert abs(estimate.power - expected) < 4 * estimate.mc_se
        assert estimate.power > previous
        previous = estimate.power


def test_power_from_propagated_subjects() -> None:
    dose = Uncertain(Q(100, "mg"), cv=0.2, kind="variability")
    result = propagate(
        sbml_pk(),
        {"A": _simulation(dose), "B": _simulation(dose, 20.0)},
        UncertaintyModel(),
        OBSERVABLES,
        outputs=["pk.cmax"],
        n=32,
        seed=5,
        design="random",
        simulator=Simulator(n_workers=1),
    )
    power = trial_power(
        result, "pk.cmax", treatment="A", control="B", subjects_per_arm=8, paired=True
    )
    assert power.rejected == power.trials == 4
