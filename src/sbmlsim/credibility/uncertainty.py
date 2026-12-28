"""The parameter uncertainty of the decisive predictions (VV&UQ step 4).

The adopted fits estimate their parameters with an uncertainty, the profile
likelihood interval or the standard error of the Fisher information of their
record (`sbmlsim.fit.records.AdoptedRecord`). A context of use whose acceptance is
met at the adopted parameters only may fail for parameters which the data fit
equally well; the propagation of the parameter uncertainty to the decisive
predictions shows how robust the acceptance is and how precise the
predictions of the quantities of interest are.

The draws of a fit (`parameter_draws`) have the marginals the releases draw
(`ParameterUncertainty.distribution`) and the correlation of the record of the
fit (`AdoptedRecord.correlation`: of its Laplace posterior, else of its Fisher
information of full rank), in the space of the fit, as the correlation of the
normal scores of a Gaussian copula (`sbmlsim.uncertainty.draws.draw`): for a
normal or log-normal marginal in the scale of the fit this is the multivariate
normal of the posterior or of the Fisher covariance, with the widths of the
profile. A record with neither gives independent draws. The fits are drawn
independently, and the parameters a fit fixes from another adopted fit stay
at their adopted values.

`propagate_fits` evaluates every adopted fit at its draws with the report of
the fresh evaluation (`FitTable.reports`); the assessment reads the predictions
per draw (`FitPropagation`) and records per context of use the prediction bands
of the decisive points, their coverage of the observations and the
probability that every acceptance rule is met, decided with the anytime-valid
statements of `sbmlsim.uncertainty.testing` (`UncertaintyRecord`,
`uncertainty_record_from_dict` reads the one of a record).

The names differ from the ones of pkpdsim, which clashed with the propagation
of `sbmlsim.uncertainty` and the settings of the draws of the experiments
(`sbmlsim.experiment.draws.UncertaintySettings`): `propagate_fits` was
`propagate`, `FitPropagation` was `Propagation` and `PropagationSettings` was
`UncertaintySettings`.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import pandas as pd

from sbmlsim.fit.result import fit_subset

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sbmlsim.credibility.records import FitTable
    from sbmlsim.fit.optimization import OptimizationProblem
    from sbmlsim.fit.records import ParameterCorrelation, ParameterUncertainty
    from sbmlsim.fit.report import FitReport
    from sbmlsim.project import Project

logger = logging.getLogger(__name__)

__all__ = [
    "FitDraws",
    "FitPropagation",
    "FitUncertainty",
    "PropagationSettings",
    "QuantityBand",
    "RuleProbability",
    "SensitivityIndex",
    "UncertaintyRecord",
    "parameter_draws",
    "propagate_fits",
    "rule_probability",
    "sensitivity_indices",
    "uncertainty_record_from_dict",
]


@dataclass(frozen=True, kw_only=True)
class PropagationSettings:
    """The settings of the propagation of the parameter uncertainty.

    Attributes:
        draws: the number of draws of every fit, a power of two keeps the
            balance of the Sobol points; 128 decide a rule met on every draw
            at the threshold 0.9 for up to about ten rules of a context.
        seed: the seed of the draws.
        quantiles: the quantiles of the prediction bands.
        threshold: the probability of the statement that a rule is met.
        level: the level of the decisions of the rules of a context of use,
            together (Bonferroni over its rules).
    """

    draws: int = 128
    seed: int = 1234
    quantiles: tuple[float, float] = (0.05, 0.95)
    threshold: float = 0.9
    level: float = 0.95

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: for fewer than two draws, quantiles which are not
                increasing in (0, 1), a threshold or a level outside (0, 1).
        """
        low, high = self.quantiles
        problems = [
            *(["fewer than two draws"] if self.draws < 2 else []),
            *(
                []
                if 0.0 < low < high < 1.0
                else [f"the quantiles {self.quantiles} are not increasing in (0, 1)"]
            ),
            *(
                []
                if 0.0 < self.threshold < 1.0
                else [f"the threshold {self.threshold} is outside (0, 1)"]
            ),
            *(
                []
                if 0.0 < self.level < 1.0
                else [f"the level {self.level} is outside (0, 1)"]
            ),
        ]
        if problems:
            raise ValueError(
                f"The settings of the uncertainty are not valid: {'; '.join(problems)}."
            )


@dataclass(frozen=True)
class FitDraws:
    """The draws of the fitted parameters of an adopted fit.

    Attributes:
        fit_id: the id of the fit.
        pids: the fitted parameters, in the order of the columns of `values`.
        values: one row per draw, in the units of the model.
        units: the unit of every parameter of the model, `None` if unknown.
        correlated: whether the draws have the correlation of the posterior
            or of the Fisher information of the fit.
        note: where the dependence comes from, or why there is none.
        fixed: the parameters of the fit which are not drawn, at their fitted
            value: the noise parameters of its error models, which are no
            parameter of the model and have no distribution, and a parameter
            whose profile did not converge. The cost of a draw is evaluated on
            the whole parameter vector of the problem, so a draw carries them.
    """

    fit_id: str
    pids: tuple[str, ...]
    values: np.ndarray = field(repr=False)
    units: Mapping[str, str | None]
    correlated: bool
    note: str
    fixed: Mapping[str, float] = field(default_factory=dict, repr=False)

    @property
    def subset(self) -> str:
        """The subset of the fit."""
        return fit_subset(self.fit_id)


def parameter_draws(
    fit_id: str,
    parameters: Sequence[ParameterUncertainty],
    correlation: ParameterCorrelation,
    settings: PropagationSettings,
) -> FitDraws:
    """Draw the fitted parameters of an adopted fit, see the module.

    Args:
        fit_id: the id of the fit.
        parameters: the uncertainty of every fitted parameter.
        correlation: the correlation of the normal scores of the parameters,
            see `sbmlsim.fit.records.AdoptedRecord.correlation`.
        settings: the number of draws and the seed.

    Returns:
        The draws.

    Raises:
        ValueError: if the correlation is not one of the parameters.
    """
    from sbmlsim.simulation.sampling import Fixed, distribution_from_formula
    from sbmlsim.uncertainty import Covariance
    from sbmlsim.uncertainty.draws import draw
    from sbmlsim.uncertainty.sources import Variable

    pids = tuple(p.pid for p in parameters)
    if correlation.pids != pids:
        raise ValueError(
            f"The correlation of {list(correlation.pids)} is not the one of the "
            f"parameters {list(pids)}."
        )
    variables = [
        Variable(
            key=p.pid,
            targets=(p.pid,),
            # a parameter without a distribution, e.g. of a fit which did not
            # converge, is not drawn and keeps its value
            distribution=(
                Fixed(p.value)
                if (formula := p.distribution()) is None
                else distribution_from_formula(formula)
            ),
            kind="uncertainty",
            source="parameter",
        )
        for p in parameters
    ]
    covariance: list[Covariance] = []
    if correlation.matrix is not None:
        covariance.append(
            Covariance.correlation(
                matrix=correlation.matrix, targets=pids, nearest=True
            )
        )
    note = correlation.source
    values = draw(variables, covariance, settings.draws, seed=settings.seed)
    matrix = np.column_stack(
        [
            np.asarray(getattr(values[pid], "magnitude", values[pid]), dtype=float)
            for pid in pids
        ]
    )
    return FitDraws(
        fit_id=fit_id,
        pids=pids,
        values=matrix,
        units={p.pid: p.unit for p in parameters},
        correlated=bool(covariance),
        note=note,
    )


@dataclass(frozen=True)
class FitPropagation:
    """The decisive predictions at the draws of the parameters of the fits.

    Attributes:
        settings: the settings of the propagation.
        draws: the draws of every fit, by its subset.
        predictions: one column per draw, the rows of the table of the fits;
            `NaN` for a draw which failed and for a fit without draws.
        failed: the failed draws of every fit, by its subset.
    """

    settings: PropagationSettings
    draws: Mapping[str, FitDraws]
    predictions: pd.DataFrame = field(repr=False)
    failed: Mapping[str, int]


def _same_points(points: pd.DataFrame, reference: pd.DataFrame) -> bool:
    """Get whether the points of an evaluation are the reference points in order."""
    return len(points) == len(reference) and bool(
        (
            (points["experiment"].to_numpy() == reference["experiment"].to_numpy())
            & (points["mapping"].to_numpy() == reference["mapping"].to_numpy())
            & (
                points["x"].to_numpy(dtype=float)
                == reference["x"].to_numpy(dtype=float)
            )
        ).all()
    )


def _evaluate(
    report: FitReport, draws: FitDraws, reference: pd.DataFrame
) -> tuple[np.ndarray, int]:
    """Evaluate a fit at its draws.

    The draws are evaluated in this process: an evaluation of the problem
    runs its simulations on the threads of sbmlsim-core, and a worker of a
    pool would initialize the problem again, which costs more than the draws
    of a fit gain from processes over threads. A draw is a function of its
    values alone, so the predictions do not depend on the threads.

    Returns:
        The predictions, one column per draw, and the number of failed draws.

    Raises:
        ValueError: if the points of a draw are not the reference points.
    """
    problem = report.problem
    batch = getattr(problem.core, "draw_predictions", None)
    if batch is not None and len(draws.values):
        # The document fixes the measurement order for all draws. Check a
        # complete metrics table against the reference once, then ask only
        # for IPRED. Keep the per-draw route for conversions and failed runs.
        units = problem.parameter_units
        source = {p.pid: p.unit for p in problem.parameters}
        if (
            list(problem.core.parameters) == list(problem.pids)
            and set(problem.pids) == set(draws.pids) | set(draws.fixed)
            and all(draws.units.get(k) in (units[k], source.get(k)) for k in units)
        ):
            matrix = np.empty((len(draws.values), len(problem.pids)))
            columns = {pid: j for j, pid in enumerate(draws.pids)}
            for j, pid in enumerate(problem.pids):
                matrix[:, j] = (
                    draws.values[:, columns[pid]]
                    if pid in columns
                    else draws.fixed[pid]
                )
            _, first = _evaluate_draws(problem, (draws, reference), range(1))[0]
            if first is not None:
                try:
                    values, failures = batch(matrix)
                except RuntimeError, ValueError:
                    # An unsupported batch must not lose the successful draws.
                    pass
                else:
                    if (
                        values.shape == (len(matrix), len(reference))
                        and not any(failures)
                        and np.array_equal(first, values[0], equal_nan=True)
                    ):
                        return values.T, 0
    predictions = np.full((len(reference), len(draws.values)), np.nan)
    failed = 0
    evaluated = _evaluate_draws(
        report.problem, (draws, reference), range(len(draws.values))
    )
    for k, values in evaluated:
        if values is None:
            failed += 1
        else:
            predictions[:, k] = values
    return predictions, failed


def _evaluate_draws(
    problem: OptimizationProblem, state: tuple[FitDraws, pd.DataFrame], task: range
) -> list[tuple[int, np.ndarray | None]]:
    """Evaluate some draws of a fit, see `_evaluate`.

    Returns:
        The index of every draw and its predictions, `None` for a draw which
        failed.

    Raises:
        ValueError: if the points of a draw are not the reference points.
    """
    from sbmlsim.fit.parameters import ParameterSet
    from sbmlsim.fit.report import evaluate_metrics

    draws, reference = state
    out: list[tuple[int, np.ndarray | None]] = []
    for k in task:
        row = draws.values[k]
        pset = ParameterSet(
            sid=f"draw_{k}",
            values={
                **draws.fixed,
                **dict(zip(draws.pids, row.tolist(), strict=True)),
            },
            units=dict(draws.units),
            provenance=f"draw {k} of the uncertainty of {draws.fit_id}",
        )
        try:
            points = evaluate_metrics(problem, pset).datapoints_df()
        except (RuntimeError, ValueError) as err:
            # sbmlsim raises a `ValueError` for the data of a failed simulation
            logger.warning(
                "The draw %s of the fit '%s' failed: %s", k, draws.subset, err
            )
            out.append((k, None))
            continue
        if not _same_points(points, reference):
            raise ValueError(
                f"The points of the draw {k} of the fit '{draws.subset}' are not the "
                f"points of its reference."
            )
        out.append((k, points["IPRED"].to_numpy(dtype=float)))
    return out


def propagate_fits(
    project: Project,
    fits: FitTable,
    settings: PropagationSettings,
) -> FitPropagation:
    """Evaluate the adopted fits of a project at the draws of their parameters.

    Args:
        project: the project with its adopted fits.
        fits: the fresh evaluation of the fits with their reports, see
            `sbmlsim.credibility.records.evaluate_fits`.
        settings: the settings of the propagation.

    Returns:
        The predictions per draw.

    Raises:
        ValueError: if the points of a draw are not the reference points.
    """
    from sbmlsim.credibility.records import adopted_ids
    from sbmlsim.fit.records import AdoptedRecord

    table = fits.table
    columns = list(range(settings.draws))
    predictions = pd.DataFrame(np.nan, index=table.index, columns=columns)
    found: dict[str, FitDraws] = {}
    failed: dict[str, int] = {}
    for fit_id in adopted_ids(project):
        subset = fit_subset(fit_id)
        report = fits.reports.get(subset)
        if report is None:
            continue
        record = AdoptedRecord.load(project.adopted_record(fit_id))
        draws = parameter_draws(
            fit_id, list(record.parameters.values()), record.correlation(), settings
        )
        # the parameters of the fit which are not drawn stay at their fitted
        # value: the noise parameters of the error models, which are no
        # parameter of the model, and a parameter without a distribution
        fixed = {
            pid: value for pid, value in record.values.items() if pid not in draws.pids
        }
        draws = replace(
            draws,
            fixed=fixed,
            units={**draws.units, **{pid: record.units.get(pid) for pid in fixed}},
        )
        rows = table.index[table["fit"] == subset]
        start = time.perf_counter()
        values, failed[subset] = _evaluate(report, draws, table.loc[rows])
        logger.info(
            "Evaluate the fit '%s' at %s draws in %.1f s",
            subset,
            settings.draws,
            time.perf_counter() - start,
        )
        predictions.loc[rows, columns] = values
        found[subset] = draws
    return FitPropagation(
        settings=settings, draws=found, predictions=predictions, failed=failed
    )


class FitUncertainty(TypedDict):
    """The draws of a fit of the decisive points of a context of use.

    Attributes:
        fit: the subset of the fit.
        fit_id: the id of the fit.
        n_parameters: the fitted parameters which are drawn.
        correlated: whether the draws have the correlation of the posterior
            or of the Fisher information of the fit.
        note: where the dependence comes from, or why there is none.
        n_failed: the draws whose evaluation failed.
    """

    fit: str
    fit_id: str
    n_parameters: int
    correlated: bool
    note: str
    n_failed: int


class RuleProbability(TypedDict):
    """The probability that an acceptance rule is met over the parameter draws.

    Attributes:
        name: the rule.
        limit: its limit.
        estimate: the fraction of the draws on which it is met, `None` if it
            is evaluable on none.
        low: the lower end of the anytime-valid confidence sequence.
        high: the upper end.
        n: the draws on which the rule is evaluable.
        n_failed: the draws on which it is not (a failed evaluation).
        decision: `accepted`, `rejected`, `equivalent`, `undecided` of the
            statement `P(met) >= threshold`, or `not_evaluable`.
        n_needed: the draws an undecided statement needs at its estimate.
    """

    name: str
    limit: str
    estimate: float | None
    low: float | None
    high: float | None
    n: int
    n_failed: int
    decision: str
    n_needed: int | None


class QuantityBand(TypedDict):
    """The prediction band of a quantity of interest over the parameter draws.

    Attributes:
        quantity: the quantity of interest.
        n_points: its evaluable decisive points with a band.
        band_fold: the median of `upper / lower` of the bands of its points,
            the precision of its predictions; `None` without a point.
        coverage: the share of its points whose observation is inside the band.
    """

    quantity: str
    n_points: int
    band_fold: float | None
    coverage: float | None


class SensitivityIndex(TypedDict):
    """The first-order sensitivity index of a target to a fitted parameter.

    Attributes:
        target: a quantity of interest or an acceptance rule.
        kind: `quantity` or `rule`.
        fit: the subset of the fit of the parameter.
        parameter: the fitted parameter.
        index: the share of the variance of the target over the draws which
            the parameter explains alone, given data (Plischke 2013), `None`
            without variance or with fewer than 8 draws.
    """

    target: str
    kind: str
    fit: str
    parameter: str
    index: float | None


def sensitivity_indices(
    target: str,
    kind: str,
    y: np.ndarray,
    draws: Mapping[str, FitDraws],
) -> list[SensitivityIndex]:
    """Get the first-order indices of a target over the draws of the parameters.

    The indices are estimated from the draws of the propagation, without
    further simulations (`sbmlsim.uncertainty.statistics.first_order_given_data`);
    the index of a parameter correlated with another includes the effect of
    the other, so the indices of correlated parameters do not add up.

    Args:
        target: the quantity or the rule.
        kind: `quantity` or `rule`.
        y: the value of the target on every draw, `NaN` for a failed draw.
        draws: the draws of the fits of the target, by subset; the draw `k` of
            every fit belongs to the value `k`.

    Returns:
        One index per parameter of the fits, in their order.
    """
    from sbmlsim.uncertainty.statistics import first_order_given_data

    indices: list[SensitivityIndex] = []
    for fit, fit_draws in draws.items():
        for i, pid in enumerate(fit_draws.pids):
            # the estimate bins by the ranks of the input, any scale is one
            value = first_order_given_data(fit_draws.values[:, i], y)
            indices.append(
                SensitivityIndex(
                    target=target,
                    kind=kind,
                    fit=fit,
                    parameter=pid,
                    index=None if math.isnan(value) else value,
                )
            )
    return indices


class UncertaintyRecord(TypedDict):
    """The parameter uncertainty of the decisive predictions of a context of use.

    Attributes:
        n_draws: the draws of every fit.
        seed: the seed.
        quantiles: the quantiles of the bands.
        threshold: the probability of the statements of the rules.
        level: the level of the decisions of the rules together.
        fits: the draws of the fits of the decisive points.
        n_points: the evaluable decisive points with a band.
        coverage: the share of them whose observation is inside the band.
        quantities: the bands of the quantities which are no ratio.
        rules: the probability of every acceptance rule, the ratio rule last.
        sensitivity: the first-order indices of every quantity (the mean log
            ratio of its predictions to the reference predictions) and of the
            value of every rule to every fitted parameter of the draws.
    """

    n_draws: int
    seed: int
    quantiles: list[float]
    threshold: float
    level: float
    fits: list[FitUncertainty]
    n_points: int
    coverage: float | None
    quantities: list[QuantityBand]
    rules: list[RuleProbability]
    sensitivity: list[SensitivityIndex]


def rule_probability(
    name: str,
    limit: str,
    met: Sequence[bool | None],
    settings: PropagationSettings,
    m: int,
) -> RuleProbability:
    """Get the probability that a rule is met from its results on the draws.

    Args:
        name: the rule.
        limit: its limit.
        met: whether the rule is met on every draw, `None` where it is not
            evaluable.
        settings: the threshold and the level.
        m: the number of rules decided together, for the level of Bonferroni.

    Returns:
        The probability with the decision of `P(met) >= threshold`.
    """
    import xarray as xr

    from sbmlsim.uncertainty.testing import probability

    values = np.array([np.nan if v is None else float(v) for v in met], dtype=float)
    n_failed = int(np.isnan(values).sum())
    if n_failed == len(values):
        return RuleProbability(
            name=name,
            limit=limit,
            estimate=None,
            low=None,
            high=None,
            n=0,
            n_failed=n_failed,
            decision="not_evaluable",
            n_needed=None,
        )
    result = probability(
        xr.DataArray(values, dims=("draw",), name=name),
        between=(1.0, 1.0),
        at_least=settings.threshold,
        level=1.0 - (1.0 - settings.level) / max(m, 1),
    )
    return RuleProbability(
        name=name,
        limit=limit,
        estimate=float(result.estimate),
        low=float(result.low),
        high=float(result.high),
        n=int(result.n),
        n_failed=n_failed,
        decision=str(result.decision),
        n_needed=None if result.n_needed is None else int(result.n_needed),
    )


def uncertainty_record_from_dict(
    data: Mapping[str, Any] | None,
) -> UncertaintyRecord | None:
    """Get the uncertainty record of a context of use from plain data.

    Args:
        data: the record, `None` for none.

    Returns:
        The record, `None` without.
    """
    if data is None:
        return None
    return UncertaintyRecord(
        n_draws=int(data["n_draws"]),
        seed=int(data["seed"]),
        quantiles=[float(q) for q in data["quantiles"]],
        threshold=float(data["threshold"]),
        level=float(data["level"]),
        fits=[FitUncertainty(**f) for f in data["fits"]],
        n_points=int(data["n_points"]),
        coverage=data["coverage"],
        quantities=[QuantityBand(**q) for q in data["quantities"]],
        rules=[RuleProbability(**r) for r in data["rules"]],
        sensitivity=[SensitivityIndex(**i) for i in data["sensitivity"]],
    )
