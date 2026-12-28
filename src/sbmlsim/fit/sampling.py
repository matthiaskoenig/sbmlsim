"""The posterior of the parameters of a fit: samples by Markov chain Monte Carlo.

The samplers of sbmlsim-core draw from the posterior of a fit itself, where the
Laplace approximation of `sbmlsim.fit.posterior` replaces it by the normal of
its curvature at the estimate. The samples follow what a normal does not
describe: a parameter at a bound, a skewed or a banana shaped posterior, a
direction which only the bounds constrain, more than one mode (#374).

The target is the density the fit minimized, in the space its optimizer
searches (the `parameter_scale` of the fit, between the bounds of the
parameters), `exp(-cost / σ²)`, so the samples and the Laplace approximation
describe one posterior:

- `posterior`: the likelihood of the noise models times the priors, `σ² = 1`;
- `likelihood`: the likelihood, a parameter uniform between its bounds on its
  scale, `σ² = 1`;
- `least_squares`: the normal likelihood of the weighted residuals with the
  variance `σ² = 2 cost / (n - k)` at the estimate, the one of the Fisher
  information, held while the chains move.

The samplers (`method`):

- `ensemble`: the affine invariant ensemble sampler of emcee (Goodman & Weare
  2010; Foreman-Mackey et al. 2013), walkers which need no tuning and no
  gradient, the default;
- `adaptive_metropolis`: the adaptive Metropolis algorithm (Haario et al.
  2001), one chain per start;
- `parallel_tempering` and `adaptive_parallel_tempering`: chains at
  temperatures which swap (Vousden et al. 2016), for a posterior of several
  modes; only the chain of the temperature 1 samples the posterior;
- `nuts`: the No-U-Turn sampler (Hoffman & Gelman 2014) of sbmlsim-core on
  the gradient of the forward sensitivities of the engine, which follows a
  posterior of many or correlated parameters where a random walk does not, at
  the price of the sensitivities of every point. It needs a problem whose
  curves have sensitivities. A batch of it is the next step of every chain,
  so its chains are simulated next to each other on the threads of the
  engine, and its mass matrix starts at the covariance of the Laplace
  approximation of the parameter set.

The chains are diagnosed by sbmlsim-core: the burn-in of the Geweke test, the
effective sample size from the integrated autocorrelation time and the
rank-normalized split R-hat (Vehtari et al. 2021), which is near 1 for chains
which sample one distribution. `PosteriorSample.problems` lists what makes the
samples questionable (an R-hat above `RHAT_LIMIT`, an effective sample size
below `ESS_LIMIT`, chains which did not pass the burn-in test, divergences of
the No-U-Turn sampler, a sampling which was stopped).

A `PosteriorSample` is stored as JSON (`posterior_sample.json` next to the
records of a fit), so an analysis of the posterior does not sample again, and
is a source of the parameters of a propagation: the design
`sample_parameters` of `sbmlsim.simulation.sampling` takes the samples
themselves, the joint posterior as it was sampled, and
`PosteriorSample.uncertainty_model` their empirical marginals with the
correlation of their normal scores.

Goodman J, Weare J (2010). Ensemble samplers with affine invariance. Commun
Appl Math Comput Sci 5:65-80. Foreman-Mackey D, Hogg DW, Lang D, Goodman J
(2013). emcee: the MCMC hammer. Publ Astron Soc Pac 125:306-312. Haario H,
Saksman E, Tamminen J (2001). An adaptive Metropolis algorithm. Bernoulli
7:223-242. Vousden WD, Farr WM, Mandel I (2016). Dynamic temperature selection
for parallel tempering in Markov chain Monte Carlo simulations. Mon Not R
Astron Soc 455:1919-1937. Hoffman MD, Gelman A (2014). The No-U-Turn sampler.
J Mach Learn Res 15:1593-1623. Vehtari A, Gelman A, Simpson D, Carpenter B,
Bürkner PC (2021). Rank-normalization, folding, and localization: an improved
R-hat for assessing convergence of MCMC. Bayesian Anal 16:667-718.
"""

from __future__ import annotations

import json
import logging
import math
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from sbmlsim.atomic import write_text_atomic
from sbmlsim.fit.core_problem import analyses, analysis_set
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import FitSettings, ObjectiveType, ParameterScaleType
from sbmlsim.fit.parameters import ParameterSet

if TYPE_CHECKING:
    from sbmlsim.simulation.sampling.distributions import Distribution
    from sbmlsim.uncertainty.covariance import Covariance
    from sbmlsim.uncertainty.sources import UncertaintyModel

logger = logging.getLogger(__name__)

#: the file of the samples of a posterior next to the records of a fit
SAMPLE_FILE = "posterior_sample.json"

#: the samplers of sbmlsim-core, see the module
METHODS = (
    "ensemble",
    "adaptive_metropolis",
    "parallel_tempering",
    "adaptive_parallel_tempering",
    "nuts",
)

#: the sampler of a sampling given none
DEFAULT_METHOD = "ensemble"

#: the rank-normalized split R-hat above which the chains of a parameter are
#: reported as not mixed (Vehtari et al. 2021)
RHAT_LIMIT = 1.01

#: the effective sample size of a parameter below which its posterior is
#: reported as sampled too little, 100 per chain of four (Vehtari et al. 2021)
ESS_LIMIT = 400.0


@dataclass
class PosteriorSample:
    """The samples of the posterior of the parameters of a fit.

    Attributes:
        opid: id of the optimization problem.
        sid: id of the parameter set the variance of a fit of least squares
            was taken at, and the chains started at given no starts.
        pids: the parameters, in the order of the last axis of `chains`.
        values: the values of the parameters of the parameter set, in the
            units of the model.
        scales: the space of every parameter, in which it was sampled.
        chains: the samples of the chains of the posterior, of the shape
            `(chain, sample, parameter)`, in the space of the parameters; the
            first sample of a chain is its start.
        log_posterior: the unnormalized log density of every sample,
            `(chain, sample)`.
        units: the unit of every parameter, a unit of pint with the unit ids
            of the model resolved, `None` for the unit of the model.
        targets: the target of the model of every parameter
            (`FitParameter.target_id`).
        lower_bounds: the lower bounds of the fit.
        upper_bounds: the upper bounds of the fit.
        objective: what the fit minimized, see the module.
        method: the sampler.
        n: the number of data points.
        sigma2: the variance of the residuals the cost was divided by, 1 for
            a likelihood.
        burn_in: the samples at the start of every chain which are no samples
            of the posterior, of the Geweke test.
        converged: whether every chain passed the Geweke test from its
            burn-in on.
        ess: the effective sample size of every parameter.
        rhat: the rank-normalized split R-hat of every parameter.
        acceptance: the rate of the accepted steps of every chain.
        evaluations: the densities the sampler evaluated.
        stopped: whether the sampling was stopped before its samples were
            complete.
        seconds: the wall clock time of the sampling.
        settings: the settings of the sampler with the defaults it filled in.
        nuts: what the No-U-Turn sampler reports (`tuned`, and per chain
            `divergences`, `step_size` and `gradients`), `None` of another
            sampler.
        noise: the estimated noise parameters of the error models among
            `pids` (`NoiseFitParameter`), which are no targets of a model, see
            `marginal`.
    """

    opid: str
    sid: str
    pids: list[str]
    values: np.ndarray
    scales: list[ParameterScaleType]
    chains: np.ndarray
    log_posterior: np.ndarray
    units: list[str | None]
    targets: list[str]
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    objective: ObjectiveType
    method: str
    n: int = 0
    sigma2: float = 1.0
    burn_in: int = 0
    converged: bool = True
    ess: list[float] = field(default_factory=list)
    rhat: list[float] = field(default_factory=list)
    acceptance: list[float] = field(default_factory=list)
    evaluations: int = 0
    stopped: bool = False
    seconds: float = 0.0
    settings: dict[str, Any] = field(default_factory=dict)
    nuts: dict[str, Any] | None = None
    noise: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Coerce the arrays and check their sizes.

        Raises:
            ValueError: if a field has not one entry per parameter or the
                samples are not chains of samples of the parameters.
        """
        self.values = np.asarray(self.values, dtype=float)
        self.chains = np.asarray(self.chains, dtype=float)
        self.log_posterior = np.asarray(self.log_posterior, dtype=float)
        self.lower_bounds = np.asarray(self.lower_bounds, dtype=float)
        self.upper_bounds = np.asarray(self.upper_bounds, dtype=float)
        self.objective = ObjectiveType(self.objective)
        k = len(self.pids)
        sizes = {
            "values": self.values.size,
            "scales": len(self.scales),
            "units": len(self.units),
            "targets": len(self.targets),
            "lower_bounds": self.lower_bounds.size,
            "upper_bounds": self.upper_bounds.size,
            "ess": len(self.ess),
            "rhat": len(self.rhat),
        }
        wrong = {name: size for name, size in sizes.items() if size != k}
        if wrong:
            raise ValueError(
                f"'{self.opid}': the samples of the posterior of the {k} "
                f"parameters {self.pids} have the sizes {wrong}."
            )
        if (
            self.chains.ndim != 3
            or self.chains.shape[2] != k
            or 0 in self.chains.shape
            or self.log_posterior.shape != self.chains.shape[:2]
        ):
            raise ValueError(
                f"'{self.opid}': the samples of the posterior are chains of "
                f"samples of the {k} parameters with a density each, not of the "
                f"shapes {self.chains.shape} and {self.log_posterior.shape}."
            )

    @property
    def k(self) -> int:
        """Get the number of parameters."""
        return len(self.pids)

    @property
    def n_chains(self) -> int:
        """Get the number of the chains of the posterior."""
        return int(self.chains.shape[0])

    @property
    def n_samples(self) -> int:
        """Get the number of the samples of the posterior, after the burn-in."""
        return self.n_chains * (int(self.chains.shape[1]) - self._from)

    @property
    def _from(self) -> int:
        """Get the first sample of every chain which is kept.

        Chains which did not pass the test of the burn-in are kept whole, as
        their diagnostics are the ones of the whole chains.
        """
        return self.burn_in if self.burn_in < self.chains.shape[1] else 0

    @property
    def draws(self) -> np.ndarray:
        """Get the samples after the burn-in in the space of the parameters.

        Returns:
            The samples of the shape `(sample, parameter)`, the chains
            interleaved (the first kept sample of every chain, then the
            second), so a part of the rows at even distances draws from every
            chain alike.
        """
        kept = self.chains[:, self._from :, :]
        return kept.transpose(1, 0, 2).reshape(-1, self.k)

    @property
    def draws_df(self) -> pd.DataFrame:
        """Get the samples after the burn-in in the units of the model."""
        draws = self.draws
        return pd.DataFrame(
            {
                pid: scale.from_scale(draws[:, j])
                for j, (pid, scale) in enumerate(
                    zip(self.pids, self.scales, strict=True)
                )
            }
        )

    @property
    def mean(self) -> np.ndarray:
        """Get the mean of the samples in the space of the parameters."""
        return self.draws.mean(axis=0)

    @property
    def standard_deviations(self) -> np.ndarray:
        """Get the standard deviation of every parameter in its space."""
        draws = self.draws
        return draws.std(axis=0, ddof=1) if len(draws) > 1 else np.zeros(self.k)

    @property
    def covariance(self) -> np.ndarray:
        """Get the covariance of the samples in the space of the parameters."""
        draws = self.draws
        if len(draws) < 2:
            return np.zeros((self.k, self.k))
        return np.atleast_2d(np.cov(draws, rowvar=False))

    @property
    def correlation(self) -> pd.DataFrame:
        """Get the correlation of the parameters as a table.

        The correlation of a parameter no chain moved is `NaN`.
        """
        sd = self.standard_deviations
        with np.errstate(divide="ignore", invalid="ignore"):
            matrix = self.covariance / np.outer(sd, sd)
        return pd.DataFrame(matrix, index=self.pids, columns=self.pids)

    def quantiles(self, q: Sequence[float]) -> np.ndarray:
        """Get quantiles of every parameter in the units of the model.

        Args:
            q: the probabilities.

        Returns:
            The quantiles of the shape `(probability, parameter)`; a scale is
            monotone, so they are the quantiles of the space of the parameters.
        """
        quantiles = np.quantile(self.draws, np.asarray(q, dtype=float), axis=0)
        return np.column_stack(
            [scale.from_scale(quantiles[:, j]) for j, scale in enumerate(self.scales)]
        )

    def intervals(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """Get the central credible interval of every parameter.

        Args:
            level: the probability of the interval.

        Returns:
            The lower and the upper ends in the units of the model, the
            quantiles of the samples.

        Raises:
            ValueError: for a level outside of (0, 1).
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"The level of an interval is in (0, 1), not {level}.")
        lower, upper = self.quantiles([(1.0 - level) / 2.0, (1.0 + level) / 2.0])
        return lower, upper

    @property
    def summary_df(self) -> pd.DataFrame:
        """Get the parameters with their medians, 95 % intervals and diagnostics."""
        lower, median, upper = self.quantiles([0.025, 0.5, 0.975])
        return pd.DataFrame(
            {
                "parameter": self.pids,
                "target": self.targets,
                "value": self.values,
                "scale": [s.name for s in self.scales],
                "median": median,
                "sd": self.standard_deviations,
                "q0.025": lower,
                "q0.975": upper,
                "ess": self.ess,
                "rhat": self.rhat,
                "unit": self.units,
            }
        )

    @property
    def problems(self) -> list[str]:
        """Get what makes the samples questionable, see the module."""
        problems = []
        if self.stopped:
            problems.append(
                f"the sampling was stopped after {self.chains.shape[1] - 1} "
                f"samples per chain, before the ones of its settings"
            )
        if not self.converged:
            problems.append(
                "a chain did not pass the Geweke test of its burn-in, the "
                "samples are the whole chains; sample longer"
            )
        mixed = [
            f"{pid} ({rhat:.3f})"
            for pid, rhat in zip(self.pids, self.rhat, strict=True)
            if not rhat <= RHAT_LIMIT
        ]
        if mixed:
            problems.append(
                f"the split R-hat of {', '.join(mixed)} is not below "
                f"{RHAT_LIMIT}, the chains did not mix; sample longer"
            )
        few = [
            f"{pid} ({ess:.0f})"
            for pid, ess in zip(self.pids, self.ess, strict=True)
            if not ess >= ESS_LIMIT
        ]
        if few:
            problems.append(
                f"the effective sample size of {', '.join(few)} is below "
                f"{ESS_LIMIT:.0f}; sample longer"
            )
        divergences = sum((self.nuts or {}).get("divergences", ()))
        if divergences:
            problems.append(
                f"{divergences} samples of the No-U-Turn sampler diverged, it "
                f"does not follow the posterior there; raise target_accept"
            )
        return problems

    def _names(self, targets: Mapping[str, str] | None) -> list[str]:
        """Get the target of every parameter, see `sample_parameters`."""
        from sbmlsim.simulation.sampling.fit import _targets

        return _targets(self.pids, self.targets, targets)

    def distributions(
        self, targets: Mapping[str, str] | None = None
    ) -> dict[str, Distribution]:
        """Get the marginals of the samples as distributions of their targets.

        Args:
            targets: pid -> the target of the model, overrides `targets`.

        Returns:
            target -> its marginal, the empirical distribution of its samples
            in the unit of the parameter.

        Raises:
            ValueError: for two parameters of one target.
        """
        from sbmlsim.simulation.sampling.distributions import Empirical
        from sbmlsim.units import ureg

        frame = self.draws_df
        distributions: dict[str, Distribution] = {}
        for name, pid, unit in zip(
            self._names(targets), self.pids, self.units, strict=True
        ):
            values = frame[pid].to_numpy()
            distributions[name] = Empirical(
                ureg.Quantity(values, unit) if unit else values.tolist()
            )
        return distributions

    def normal_correlation(
        self, targets: Mapping[str, str] | None = None
    ) -> Covariance:
        """Get the correlation of the normal scores of the samples, by the targets.

        The Gaussian copula of the samples: the correlation of the normal
        scores of their ranks, which with the marginals of `distributions`
        approximates the joint posterior. The samples themselves, with every
        dependence they have, are the design `sample_parameters`.

        Args:
            targets: pid -> the target of the model, overrides `targets`.

        Returns:
            The correlation, see `sbmlsim.uncertainty.Covariance`.

        Raises:
            ValueError: for a parameter no chain moved, whose samples have no
                correlation.
        """
        from scipy.special import ndtri
        from scipy.stats import rankdata

        from sbmlsim.uncertainty.covariance import Covariance

        draws = self.draws
        fixed = [
            pid
            for j, pid in enumerate(self.pids)
            if np.ptp(draws[:, j]) == 0.0 or len(draws) < 2
        ]
        if fixed:
            raise ValueError(
                f"'{self.opid}': no chain moved the parameters {fixed}, their "
                f"samples have no correlation."
            )
        scores = ndtri((rankdata(draws, axis=0) - 0.375) / (len(draws) + 0.25))
        matrix = np.atleast_2d(np.corrcoef(scores, rowvar=False))
        return Covariance(self._names(targets), matrix, kind="correlation")

    def uncertainty_model(
        self, targets: Mapping[str, str] | None = None, **kwargs: Any
    ) -> UncertaintyModel:
        """Get the samples as the uncertainty of the parameters of a propagation.

        Args:
            targets: pid -> the target of the model, overrides `targets`.
            kwargs: the other fields of the `UncertaintyModel`, e.g. `inputs`;
                a `covariance` is added to the correlation of the samples.

        Returns:
            The model with the marginals of `distributions` and the correlation
            of `normal_correlation`, a Gaussian copula of the samples.
        """
        from sbmlsim.uncertainty.sources import UncertaintyModel

        sample = self.marginal()
        covariance = [
            *([sample.normal_correlation(targets)] if sample.k > 1 else []),
            *kwargs.pop("covariance", ()),
        ]
        return UncertaintyModel(
            parameters=sample.distributions(targets), covariance=covariance, **kwargs
        )

    def marginal(self) -> PosteriorSample:
        """Get the samples of the parameters of the model, without the noise.

        The marginal of samples is their columns. The noise parameters are
        parts of the fit which no model has, the points of a design are the
        ones of the parameters of the model, see
        `sbmlsim.simulation.sampling.fit.sample_parameters`. Samples without
        noise parameters are themselves.

        Returns:
            The samples of the parameters which are not `noise`.
        """
        if not self.noise:
            return self
        keep = [j for j, pid in enumerate(self.pids) if pid not in self.noise]
        return replace(
            self,
            pids=[self.pids[j] for j in keep],
            values=self.values[keep],
            scales=[self.scales[j] for j in keep],
            chains=self.chains[:, :, keep],
            units=[self.units[j] for j in keep],
            targets=[self.targets[j] for j in keep],
            lower_bounds=self.lower_bounds[keep],
            upper_bounds=self.upper_bounds[keep],
            ess=[self.ess[j] for j in keep],
            rhat=[self.rhat[j] for j in keep],
            noise=[],
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON serializable values.

        An R-hat or an effective sample size which is not a number (a
        parameter no chain moved) is `None`.
        """

        def numbers(values: Sequence[float]) -> list[float | None]:
            return [float(v) if math.isfinite(v) else None for v in values]

        return {
            "opid": self.opid,
            "sid": self.sid,
            "method": self.method,
            "objective": self.objective.value,
            "pids": list(self.pids),
            "targets": list(self.targets),
            "values": [float(v) for v in self.values],
            "units": list(self.units),
            "scales": [s.name for s in self.scales],
            "lower_bounds": [float(v) for v in self.lower_bounds],
            "upper_bounds": [float(v) for v in self.upper_bounds],
            "n": self.n,
            "sigma2": self.sigma2,
            "burn_in": self.burn_in,
            "converged": self.converged,
            "ess": numbers(self.ess),
            "rhat": numbers(self.rhat),
            "acceptance": [float(v) for v in self.acceptance],
            "evaluations": self.evaluations,
            "stopped": self.stopped,
            "seconds": self.seconds,
            "settings": dict(self.settings),
            "nuts": None if self.nuts is None else dict(self.nuts),
            "noise": list(self.noise),
            "chains": self.chains.tolist(),
            "log_posterior": self.log_posterior.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PosteriorSample:
        """Create from a dictionary, the inverse of `to_dict`.

        Raises:
            KeyError: for a field the dictionary lacks.
        """

        def numbers(values: Sequence[float | None]) -> list[float]:
            return [math.nan if v is None else float(v) for v in values]

        return cls(
            opid=d["opid"],
            sid=d["sid"],
            method=d["method"],
            objective=ObjectiveType(d["objective"]),
            pids=list(d["pids"]),
            targets=list(d["targets"]),
            values=np.asarray(d["values"], dtype=float),
            units=list(d["units"]),
            scales=[ParameterScaleType[name] for name in d["scales"]],
            lower_bounds=np.asarray(d["lower_bounds"], dtype=float),
            upper_bounds=np.asarray(d["upper_bounds"], dtype=float),
            n=int(d["n"]),
            sigma2=float(d["sigma2"]),
            burn_in=int(d["burn_in"]),
            converged=bool(d["converged"]),
            ess=numbers(d["ess"]),
            rhat=numbers(d["rhat"]),
            acceptance=[float(v) for v in d["acceptance"]],
            evaluations=int(d["evaluations"]),
            stopped=bool(d["stopped"]),
            seconds=float(d["seconds"]),
            settings=dict(d["settings"]),
            nuts=None if d["nuts"] is None else dict(d["nuts"]),
            noise=list(d["noise"]),
            chains=np.asarray(d["chains"], dtype=float),
            log_posterior=np.asarray(d["log_posterior"], dtype=float),
        )

    def write(self, path: Path) -> Path:
        """Write the samples as JSON, atomically.

        Args:
            path: the file, or a directory for its `SAMPLE_FILE`.

        Returns:
            The file.
        """
        path = Path(path)
        if path.is_dir():
            path = path / SAMPLE_FILE
        write_text_atomic(path, json.dumps(self.to_dict()) + "\n")
        return path

    @classmethod
    def read(cls, path: Path) -> PosteriorSample:
        """Read samples written by `write`.

        Args:
            path: the file, or a directory with its `SAMPLE_FILE`, e.g. the
                record of a fit.

        Returns:
            The samples.
        """
        path = Path(path)
        if path.is_dir():
            path = path / SAMPLE_FILE
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _start_values(
    problem: OptimizationProblem,
    starts: Sequence[ParameterSet | Sequence[float]] | np.ndarray | None,
) -> list[list[float]]:
    """Get the starts of the chains as rows of the parameters of the problem.

    Raises:
        ValueError: for a start which has not a value per parameter.
    """
    rows: list[list[float]] = []
    for start in [] if starts is None else starts:
        if isinstance(start, ParameterSet):
            values = problem.bind_parameter_set(start).x(problem.pids)
        else:
            values = start
        row = [float(value) for value in values]
        if len(row) != len(problem.pids):
            raise ValueError(
                f"'{problem.opid}': a start of a chain has a value per parameter, "
                f"{len(problem.pids)} of {problem.pids}, not {len(row)}."
            )
        rows.append(row)
    return rows


def posterior_sample(
    problem: OptimizationProblem,
    settings: FitSettings,
    parameter_set: ParameterSet,
    *,
    method: str = DEFAULT_METHOD,
    samples: int = 1000,
    seed: int | None = None,
    starts: Sequence[ParameterSet | Sequence[float]] | np.ndarray | None = None,
    max_seconds: float | None = None,
    n_cores: int | None = None,
    **options: Any,
) -> PosteriorSample:
    """Sample the posterior of the parameters of a fit by Markov chain Monte Carlo.

    sbmlsim-core samples it from the document of the problem
    (`sbmlsim.fit.core_problem.analyses`), see the module for the density and
    the samplers. Every batch of a sampler is one batch of the engine on its
    threads, and the samples do not depend on their number. An interrupt
    (Ctrl-C) stops the sampling after its batch and is raised.

    Args:
        problem: optimization problem, initialized with the settings.
        settings: settings the parameters were fitted with, whose objective
            decides what is sampled, see the module.
        parameter_set: the estimate of the fit: the start of the chains given
            no `starts`, and where the variance of a fit of least squares is
            taken.
        method: the sampler, one of `METHODS`.
        samples: the samples of every chain (of every walker of an ensemble)
            after its start; the adaptation of the No-U-Turn sampler comes
            before them.
        seed: the seed of the streams of the chains; `None` draws one, which
            the settings of the result keep.
        starts: the points the chains start at, parameter sets (e.g. the best
            runs of a fit, `OptimizationResult.parameter_sets`) or rows of the
            values of the parameters of the problem in their units: one per
            chain of `adaptive_metropolis` and of `nuts` (or one for all of
            them), the center of the ball the walkers of an ensemble are drawn
            in.
        max_seconds: the time the sampling may take, after which it stops with
            the samples it has.
        n_cores: the threads of sbmlsim-core, every CPU of the process
            without.
        options: the block of the settings of the method of sbmlsim-core:
            `ensemble` (`walkers`, `stretch`, `ball`), `proposal` (the
            adaptive proposal of the Metropolis chains), `tempering` (the
            temperatures) or `nuts` (`chains`, `tune`, `max_depth`,
            `target_accept`, `mass_matrix`), and `zscore`, the threshold of
            the Geweke test of the burn-in.

    Returns:
        The samples with their diagnostics.

    Raises:
        ValueError: for an unknown method or setting, a start outside of the
            bounds or of no finite density, a parameter of equal bounds, a fit
            of least squares without degrees of freedom, a failed evaluation
            at the parameter set, or the sampler `nuts` on a problem without
            forward sensitivities.
    """
    if method not in METHODS:
        raise ValueError(
            f"The sampler of a posterior is one of {', '.join(METHODS)}, not "
            f"'{method}'."
        )
    problem.initialize(settings)
    sampler: dict[str, Any] = {
        "method": method,
        "samples": int(samples),
        "seed": secrets.randbits(64) if seed is None else int(seed),
        **options,
    }
    if max_seconds is not None:
        sampler["max_seconds"] = float(max_seconds)
    with_priors = [p.pid for p in problem.parameters if p.prior is not None]
    if with_priors and problem.objective is not ObjectiveType.POSTERIOR:
        logger.info(
            "'%s': the priors of %s are no part of the objective '%s', the "
            "samples are the ones of the uniform priors of the bounds; fit with "
            "the objective 'posterior' for a posterior with the priors.",
            problem.opid,
            with_priors,
            problem.objective.value,
        )
    answer = analyses(
        problem,
        {
            "parameter_set": analysis_set(problem, parameter_set),
            "sample": {
                "starts": _start_values(problem, starts),
                "settings": sampler,
            },
        },
        n_cores,
    )["sample"]
    # the chains of the posterior: every chain but those of a temperature above 1
    chains = [chain for chain in answer["chains"] if chain["beta"] == 1.0]
    diagnostics = answer["diagnostics"]

    def numbers(values: Sequence[float | None]) -> list[float]:
        return [math.nan if v is None else float(v) for v in values]

    sample = PosteriorSample(
        opid=answer["opid"],
        sid=answer["sid"],
        method=answer["method"],
        objective=answer["objective"],
        pids=answer["pids"],
        targets=answer["targets"],
        values=answer["values"],
        units=list(problem.parameter_units.values()),
        scales=[ParameterScaleType[name] for name in answer["scales"]],
        lower_bounds=answer["lower_bounds"],
        upper_bounds=answer["upper_bounds"],
        n=answer["n"],
        sigma2=answer["sigma2"],
        chains=np.array([chain["x"] for chain in chains], dtype=float),
        log_posterior=np.array(
            [numbers(chain["log_posterior"]) for chain in chains], dtype=float
        ),
        burn_in=diagnostics["burn_in"],
        converged=diagnostics["converged"],
        ess=numbers(diagnostics["ess"]),
        rhat=numbers(diagnostics["rhat"]),
        acceptance=[chain["acceptance"] for chain in chains],
        evaluations=answer["evaluations"],
        stopped=answer["stopped"],
        seconds=answer["seconds"],
        settings=answer["settings"],
        nuts=answer.get("nuts"),
        noise=[p.pid for p in problem.noise_parameters],
    )
    for problem_text in sample.problems:
        logger.warning("'%s': %s.", problem.opid, problem_text)
    return sample
