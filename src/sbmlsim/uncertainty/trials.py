"""Power of repeated two-arm studies simulated at fixed model parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from sbmlsim.engine import core_module
from sbmlsim.uncertainty.propagation import DRAW, _per_draw
from sbmlsim.uncertainty.statistics import mean_se
from sbmlsim.uncertainty.testing import bound_in_unit
from sbmlsim.units import Quantity

if TYPE_CHECKING:
    from sbmlsim.uncertainty.propagation import UncertaintyResult


@dataclass(frozen=True)
class TrialPower:
    """Counts of independent simulated trials and their rejections."""

    subjects_per_arm: int
    trials: int
    rejected: int

    @property
    def power(self) -> float:
        """Fraction of trials rejecting the null hypothesis."""
        return self.rejected / self.trials

    @property
    def mc_se(self) -> float:
        """Plug-in binomial standard error of the estimated power."""
        return math.sqrt(self.power * (1 - self.power) / self.trials)


def trial_power(
    result: UncertaintyResult,
    output: str,
    *,
    treatment: str,
    control: str,
    subjects_per_arm: int,
    paired: bool,
    greater: float | Quantity = 0.0,
    alpha: float = 0.05,
) -> TrialPower:
    """Test whether the mean treatment minus control effect exceeds a threshold.

    Args:
        result: fixed-size random propagation of between-subject variability.
        output: scalar endpoint measured in both scenarios.
        treatment: name of the treatment scenario.
        control: name of the control scenario.
        subjects_per_arm: number of subjects in each arm of one trial.
        paired: use both scenarios of each subject for a paired t-test. For
            independent arms, use disjoint draws and Welch's t-test.
        greater: null boundary in endpoint units, zero for superiority and
            minus the tolerated loss for non-inferiority when larger is better.
        alpha: one-sided significance level.

    Returns:
        Rejection count, estimated power and its Monte Carlo standard error.

    Raises:
        ValueError: for an invalid design, incompatible or incomplete arms,
            or a nonfinite endpoint in a subject used by the test.
    """
    if (
        isinstance(subjects_per_arm, bool)
        or not isinstance(subjects_per_arm, Integral)
        or subjects_per_arm < 2
    ):
        raise ValueError("Each arm needs an integer number of at least two subjects.")
    if not isinstance(paired, bool):
        raise ValueError("Specify paired=True or paired=False for the trial design.")
    if not 0 < alpha < 1:
        raise ValueError("The significance level alpha must be between 0 and 1.")
    if result.record.get("design") != "random" or result.record.get("history") != []:
        raise ValueError(
            "Use a fixed number of draws with design='random' for virtual trials."
        )
    if not result.variables or any(v.kind != "variability" for v in result.variables):
        raise ValueError(
            "Virtual subjects require variability inputs only. Hold uncertain parameters fixed."
        )
    if treatment == control:
        raise ValueError("Treatment and control must name different scenarios.")
    x, y = result.values(output, treatment), result.values(output, control)
    treated, controls = _per_draw(x), _per_draw(y)
    if (
        not x.get_index(DRAW).equals(y.get_index(DRAW))
        or not x.get_index(DRAW).is_unique
    ):
        raise ValueError(
            "The scenarios must share the same unique subject draw labels in order."
        )
    if x.attrs["units"] != y.attrs["units"]:
        raise ValueError("The endpoint must have the same unit in both scenarios.")
    boundary = bound_in_unit(greater, x.attrs["units"])
    if not math.isfinite(boundary):
        raise ValueError("The null boundary must be finite.")

    n = int(subjects_per_arm)
    width = n if paired else 2 * n
    trials, remainder = divmod(treated.size, width)
    if remainder or not trials:
        raise ValueError(
            f"Each complete trial uses {width} draws, but the result has {treated.size}."
        )
    # Propagation simulates both scenarios on each draw. In independent arms
    # a subject contributes exactly one of those two potential outcomes.
    treatment_arms = treated.reshape(trials, width)[:, :n]
    control_arms = controls.reshape(trials, width)[:, -n:]
    if not (np.isfinite(treatment_arms).all() and np.isfinite(control_arms).all()):
        raise ValueError(
            "A virtual trial has a nonfinite endpoint; inspect the failed draws."
        )

    stats = core_module("stats")
    rejected = 0
    for a, b in zip(treatment_arms, control_arms, strict=True):
        if paired:
            effect, se, _ = mean_se(a - b)
            df = n - 1.0
        else:
            mean_a, se_a, _ = mean_se(a)
            mean_b, se_b, _ = mean_se(b)
            effect = mean_a - mean_b
            se = math.hypot(se_a, se_b)
            df = n - 1.0
            if se:
                df /= (se_a / se) ** 4 + (se_b / se) ** 4
        if se == 0:
            rejected += int(effect > boundary)
        else:
            rejected += int(stats.t_cdf((boundary - effect) / se, df) < alpha)
    return TrialPower(n, trials, rejected)
