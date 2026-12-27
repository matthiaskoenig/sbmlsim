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
    _validate_design(result, treatment, control, subjects_per_arm, paired, alpha)
    treated, controls, unit = _trial_arms(
        result, output, treatment, control, subjects_per_arm, paired
    )
    boundary = bound_in_unit(greater, unit)
    if not math.isfinite(boundary):
        raise ValueError("The null boundary must be finite.")
    rejected = 0
    for a, b in zip(treated, controls, strict=True):
        effect, se, df = _effect_se(a, b, paired)
        rejected += _reject(effect - boundary, se, df, alpha)
    return TrialPower(subjects_per_arm, len(treated), rejected)


def bioequivalence_power(
    result: UncertaintyResult,
    *,
    auc: str,
    cmax: str,
    treatment: str,
    control: str,
    subjects_per_arm: int,
    paired: bool,
    limits: tuple[float, float] = (0.80, 1.25),
    alpha: float = 0.05,
) -> TrialPower:
    """Estimate the fraction of virtual trials demonstrating equivalence on both endpoints.

    Args:
        result: fixed-size random propagation of between-subject variability.
        auc: name of the positive, scalar AUC endpoint.
        cmax: name of the positive, scalar peak concentration endpoint.
        treatment: name of the test scenario.
        control: name of the reference scenario.
        subjects_per_arm: number of subjects in each arm of one trial.
        paired: use matched subjects or allocate independent arms as in `trial_power`.
        limits: lower and upper bounds for each treatment/reference geometric mean ratio.
        alpha: significance level of each of the two one-sided tests.

    Returns:
        Counts, power and Monte Carlo standard error for the joint decision.

    Raises:
        ValueError: for invalid trial inputs, nonpositive endpoints or invalid limits.
    """
    _validate_design(result, treatment, control, subjects_per_arm, paired, alpha)
    lower, upper = limits
    if not 0 < lower < upper < math.inf:
        raise ValueError("Ratio limits must be positive, finite and increasing.")
    if auc == cmax:
        raise ValueError("Specify distinct AUC and Cmax outputs.")
    log_lower, log_upper = math.log(lower), math.log(upper)
    decisions = []
    for output in (auc, cmax):
        treated, controls, _ = _trial_arms(
            result, output, treatment, control, subjects_per_arm, paired
        )
        if np.any(treated <= 0) or np.any(controls <= 0):
            raise ValueError(f"Bioequivalence requires positive values of '{output}'.")
        passes = []
        for a, b in zip(treated, controls, strict=True):
            effect, se, df = _effect_se(a, b, paired, log_scale=True)
            # The closer limit gives the larger of the two one-sided p-values.
            margin = min(effect - log_lower, log_upper - effect)
            passes.append(_reject(margin, se, df, alpha))
        decisions.append(passes)
    joint = np.all(decisions, axis=0)
    return TrialPower(subjects_per_arm, joint.size, int(np.count_nonzero(joint)))


def _log_ratio(values: np.ndarray, reference: np.ndarray | float) -> np.ndarray:
    """Take a log ratio without overflowing or underflowing at extreme scales."""
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        ratios = np.log(values / reference)
    return np.where(np.isfinite(ratios), ratios, np.log(values) - np.log(reference))


def _validate_design(
    result: UncertaintyResult,
    treatment: str,
    control: str,
    subjects_per_arm: int,
    paired: bool,
    alpha: float,
) -> None:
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


def _trial_arms(
    result: UncertaintyResult,
    output: str,
    treatment: str,
    control: str,
    subjects_per_arm: int,
    paired: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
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

    return treatment_arms, control_arms, x.attrs["units"]


def _effect_se(
    a: np.ndarray, b: np.ndarray, paired: bool, *, log_scale: bool = False
) -> tuple[float, float, float]:
    df = a.size - 1.0
    if paired:
        effect, se, _ = mean_se(_log_ratio(a, b) if log_scale else a - b)
        return effect, se, df
    if log_scale:
        # The same reference cancels in the difference of the two log means.
        reference = float(b[0])
        a, b = _log_ratio(a, reference), _log_ratio(b, reference)
    mean_a, se_a, _ = mean_se(a)
    mean_b, se_b, _ = mean_se(b)
    se = math.hypot(se_a, se_b)
    if se:
        df /= (se_a / se) ** 4 + (se_b / se) ** 4
    return mean_a - mean_b, se, df


def _reject(distance: float, se: float, df: float, alpha: float) -> bool:
    if se == 0:
        return distance > 0
    return core_module("stats").t_cdf(-distance / se, df) < alpha
