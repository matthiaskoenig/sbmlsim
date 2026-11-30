"""The variability between the subjects of a fit problem and its predictive check.

A fit predicts the data of a mapping with one subject per simulation, the
typical subject of its study group. The subjects of a study differ from it:
`Variability` declares how, as relative distributions of targets of the model,
e.g. `LogNormal(cv=0.3)` of a clearance, whose factor has the median 1 and a
coefficient of variation of 30 %. A subject has every target at its factor
times the value its simulation gives the target (the value the experiment
sets for the study group, the value of a fitted parameter or the value of the
model), so the inputs of the study groups stay what they are and the subjects
vary around them. The factors are correlated by
`Covariance`s of the targets: a correlation of their normal scores, or the
covariance of the logarithms of log-normal factors (`scale="log"`, the omega
matrix of a population analysis), see `sbmlsim.uncertainty.draws`. The
studies differ as well, in their populations, assays and protocols:
`Variability(between=Variability(...))` is the variability between the
studies, the factors of a study, which all its subjects share and multiply
with their own.

`predictive_check` nests the subjects in the parameter vectors it is given,
e.g. draws of the uncertainty of the fitted parameters (uncertainty outside,
variability inside), and compares every observation with the distribution its
prediction has over the subjects: with a variability between the studies the
subjects of a vector are `studies` studies of `n_subjects` subjects each.
sbmlsim-core runs the check from the document of the problem, the subjects of
every vector one batch of the simulations of the chosen mappings. A data point
of a group of `N` subjects (the count of the data
point) is a mean of `N` subjects, so it is compared with the distribution of
the mean of virtual groups of `N` subjects drawn from the subjects of a
study (the geometric mean for a mapping of geometric standard
deviations); a data point without a count is one subject. The distributions
of all parameter vectors are pooled, the predictive distribution of the
observation, and its quantiles are the band of a visual predictive check
(Holford 2005; Bergstrand et al. 2011). The share of the observations inside
the outer quantiles is the coverage, about the probability between them for
a model whose variability is that of the data.

Holford N (2005). The visual predictive check: superiority to standard
diagnostic (Rorschach) plots. PAGE 14, Abstr 738. Bergstrand M, Hooker AC,
Wallin JE, Karlsson MO (2011). Prediction-corrected visual predictive checks
for diagnosing nonlinear mixed-effects models. AAPS J 13:143-151.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from sbmlsim.fit.core_problem import analyses, table_frame
from sbmlsim.simulation.sampling.distributions import (
    Distribution,
    LogNormal,
    Normal,
)
from sbmlsim.uncertainty.covariance import Covariance
from sbmlsim.uncertainty.draws import normal_score_correlation
from sbmlsim.uncertainty.sources import Variable

if TYPE_CHECKING:
    from sbmlsim.fit.optimization import OptimizationProblem

__all__ = [
    "PredictiveCheck",
    "Variability",
    "predictive_check",
    "quantile_column",
]

logger = logging.getLogger(__name__)


def _located(distribution: Distribution) -> Distribution:
    """Get a relative normal or log-normal distribution of a factor with its location 1.

    A covariance of the factors needs the moments of their marginals, which
    a relative distribution has only with a reference.
    """
    if isinstance(distribution, LogNormal):
        return LogNormal(median=1.0, cv=distribution.cv)
    if isinstance(distribution, Normal):
        return Normal(mean=1.0, sd=distribution.sd, cv=distribution.cv)
    return distribution


@dataclass(frozen=True)
class Variability:
    """The variability between the subjects of a fit problem, see the module.

    Attributes:
        factors: target -> the relative distribution of its factor, e.g.
            `LogNormal(cv=0.3)`; a distribution with a location is refused,
            since a subject varies around the value of its simulation.
        covariance: the correlations or covariances of the factors, by
            their targets.
        between: the variability between the studies, whose factors the
            subjects of a study share; `None` for studies which differ in the
            inputs of their simulations only.

    Raises:
        ValueError: for a distribution which is not relative, a covariance of
            targets which are no factors, or a variability between the studies
            which has one between its studies.
    """

    factors: Mapping[str, Distribution]
    covariance: Sequence[Covariance] = field(default_factory=tuple)
    between: Variability | None = None

    def __post_init__(self) -> None:
        """Check the distributions and the covariances."""
        located = [t for t, d in self.factors.items() if not d.is_relative]
        if located:
            raise ValueError(
                f"The factors of {located} have distributions with a location; a "
                f"subject varies relative to the value of its simulation, give a "
                f"relative distribution, e.g. LogNormal(cv=0.3)."
            )
        if self.covariance and not self.factors:
            raise ValueError("A variability without factors has no covariance.")
        if self.between is not None and self.between.between is not None:
            raise ValueError(
                "The variability between the studies has no variability between "
                "studies of its own."
            )
        if self.factors:
            # the correlation is checked once, named by the targets
            normal_score_correlation(self._variables(), self.covariance)

    @property
    def targets(self) -> tuple[str, ...]:
        """Get the targets of the factors, in their order."""
        return tuple(self.factors)

    @property
    def all_targets(self) -> tuple[str, ...]:
        """Get the targets of the factors and of the factors between the studies."""
        between = () if self.between is None else self.between.targets
        return tuple(dict.fromkeys([*self.targets, *between]))

    def _variables(self) -> list[Variable]:
        """Get the factors as the variables of a draw."""
        return [
            Variable(
                key=target,
                targets=(target,),
                distribution=_located(distribution),
                kind="variability",
                source="parameter",
            )
            for target, distribution in self.factors.items()
        ]

    def to_dict(self) -> dict[str, Any]:
        """Get the variability as sbmlsim-core reads it.

        The relative distribution of every factor (`Distribution.to_dict`)
        and one correlation of the normal scores of all factors
        (`sbmlsim.uncertainty.draws.normal_score_correlation`), which a
        covariance of the logarithms of log-normal factors is as well, and
        the variability between the studies.
        """
        covariance: list[dict[str, Any]] = []
        if self.covariance:
            r = normal_score_correlation(self._variables(), self.covariance)
            covariance.append(
                {
                    "targets": list(self.targets),
                    "matrix": np.asarray(r, dtype=float).tolist(),
                    "kind": "correlation",
                    "scale": "linear",
                    "units": None,
                }
            )
        return {
            "factors": {
                target: distribution.to_dict()
                for target, distribution in self.factors.items()
            },
            "covariance": covariance,
            "between": None if self.between is None else self.between.to_dict(),
        }


@dataclass(frozen=True)
class PredictiveCheck:
    """The predictive check of the mappings of a problem, see the module.

    Attributes:
        quantiles: the quantiles of the bands, ascending.
        n_subjects: the subjects of every study of a parameter vector.
        n_vectors: the parameter vectors.
        n_studies: the studies of every parameter vector, 1 without a
            variability between the studies.
        groups: the virtual groups of a data point of a group per study.
        seed: the seed of the subjects and the groups.
        targets: the targets of the variability.
        failed: the failed subjects over all parameter vectors.
        points: one row per data point of the checked mappings: `index` of the
            mapping, `experiment`, `mapping`, `kind`, `x`, `DV`, `N` (the
            subjects of the data point, 1 without a count), `statistic`
            (`individual`, `mean` or `gmean`), `PRED` (the prediction of the
            typical subject at the first parameter vector), `n` (the finite
            values of its distribution), a column per quantile (`q<percent>`,
            e.g. `q5`, `q50`, `q95`) and `inside` (the observation between
            the outer quantiles, `None` without a band).
    """

    quantiles: tuple[float, ...]
    n_subjects: int
    n_vectors: int
    n_studies: int
    groups: int
    seed: int
    targets: tuple[str, ...]
    failed: int
    points: pd.DataFrame

    @property
    def coverage(self) -> float | None:
        """Get the share of the data points inside their band, `None` without one."""
        inside = self.points["inside"].dropna()
        return float(inside.astype(bool).mean()) if len(inside) else None

    def coverage_by_mapping(self) -> pd.DataFrame:
        """Get the coverage of every mapping.

        Returns:
            One row per mapping with the columns `experiment`, `mapping`,
            `n` (the data points with a band) and `coverage`.
        """
        banded = self.points.dropna(subset=["inside"])
        inside = banded["inside"].astype(bool)
        summary = (
            banded.assign(inside=inside)
            .groupby(["experiment", "mapping"], sort=False)["inside"]
            .agg(n="size", coverage="mean")
            .reset_index()
        )
        return summary.astype({"n": int, "coverage": float})


def quantile_column(q: float) -> str:
    """Get the column of a quantile, e.g. `q5` of 0.05 and `q2.5` of 0.025."""
    return f"q{100 * q:g}"


def predictive_check(
    problem: OptimizationProblem,
    parameters: Sequence[np.ndarray] | np.ndarray,
    variability: Variability,
    n_subjects: int,
    *,
    indices: Sequence[int] | None = None,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
    groups: int = 1000,
    seed: int | None = None,
    design: Literal["sobol", "lhs", "random"] = "sobol",
    studies: int = 16,
    workers: int | None = None,
) -> PredictiveCheck:
    """Get the predictive check of the mappings of a problem, see the module.

    sbmlsim-core runs the check from the document of the problem
    (`sbmlsim.fit.core_problem.analyses`): it draws the factors of the
    subjects and of the studies, simulates the subjects of every parameter
    vector as one batch of the conditions of the chosen mappings, draws the
    virtual groups and gives the bands. A subject whose simulation fails is
    counted (`failed`) and has no prediction, and a typical subject which
    fails is refused.

    Args:
        problem: the initialized problem.
        parameters: the parameter vectors in the units of the parameters, one
            row per vector, e.g. draws of the uncertainty of the fitted
            parameters; one vector for the variability alone.
        variability: the variability of the subjects.
        n_subjects: the subjects of every parameter vector, of every study
            with a variability between the studies.
        indices: the indices of the mappings, every evaluated mapping by
            default; only the simulations of these mappings run.
        quantiles: the quantiles of the bands, at least two, in `(0, 1)`.
        groups: the virtual groups of a data point of a group per study.
        seed: the seed, `None` draws one, which the result keeps.
        design: the design of the factors, `sobol`, `lhs` or `random`; the
            subjects of the vectors (and of their studies) are consecutive
            points of one sequence.
        studies: the studies of every parameter vector with a variability
            between the studies (`Variability.between`), one without.
        workers: the threads of sbmlsim-core the subjects are simulated on,
            every CPU of the process without; the check does not depend on
            them.

    Returns:
        The bands and the coverage of the data points.

    Raises:
        ValueError: for no parameter vector, quantiles which are not in
            `(0, 1)` or fewer than two, a number of groups or of studies
            which is not positive, a target of the variability which a
            simulation of the mappings cannot scale, or a typical subject
            which fails, naming it.
    """
    vectors = np.atleast_2d(np.asarray(parameters, dtype=float))
    if vectors.shape[0] == 0 or vectors.size == 0:
        raise ValueError("A predictive check needs at least one parameter vector.")
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    options: dict[str, Any] = {
        "n_subjects": int(n_subjects),
        "seed": int(seed),
        "quantiles": [float(q) for q in quantiles],
        "groups": int(groups),
        "design": str(design),
        "studies": int(studies),
    }
    if indices is not None:
        options["indices"] = [int(k) for k in indices]
    first = dict(zip(problem.pids, map(float, vectors[0]), strict=True))
    answer = analyses(
        problem,
        {
            "parameter_set": {"sid": "parameter_set", "values": first},
            "predictive_check": {
                "parameters": vectors.tolist(),
                "variability": variability.to_dict(),
                "options": options,
            },
        },
        workers,
    )["predictive_check"]
    if answer["failed"]:
        logger.warning(
            "%s of the subjects of the predictive check of '%s' failed: their "
            "simulations failed.",
            answer["failed"],
            problem.opid,
        )
    return PredictiveCheck(
        quantiles=tuple(float(q) for q in answer["quantiles"]),
        n_subjects=int(answer["n_subjects"]),
        n_vectors=int(answer["n_vectors"]),
        n_studies=int(answer["n_studies"]),
        groups=int(answer["groups"]),
        seed=int(answer["seed"]),
        targets=tuple(str(t) for t in answer["targets"]),
        failed=int(answer["failed"]),
        points=table_frame(answer["points"]),
    )
