"""The designs of a fit: draws of what a fit knows about its parameters.

- `fit_parameters`: the multivariate normal of the Fisher covariance around
  the fitted values, in the space of the `parameter_scale` (correlated, a
  local approximation);
- `profile_parameters`: every parameter from its profile likelihood (follows
  asymmetric and open profiles, independent across parameters, since the
  profiles carry no joint information);
- `fit_repeats`: the best parameter sets of the repeats of a fit;
- `posterior_parameters`: the multivariate normal of the Laplace
  approximation of the posterior of a fit, `sbmlsim.fit.posterior`, in the
  space of the `parameter_scale` (correlated, with the priors of a fit of the
  posterior);
- `sample_parameters`: samples of the posterior of a fit by Markov chain
  Monte Carlo, `sbmlsim.fit.sampling` (the joint posterior as it was sampled,
  with no distribution fitted to it).

A fitted parameter is written to its `pid` unless `targets` maps it to another
target; two parameters of one target (the versions of a parameter) raise,
since a scan sets a target once per point.

The host reads the numbers of the records of a fit (the information, its
variance and its rank, the profiles, the posterior, the parameter sets) and
sbmlsim-core draws the designs from its streams (`sbmlsim_core.sampling.design`,
the contract `design/1`): the eigen decomposition, the directions, the
densities of the profiles and their inversion. The values cross as floats in
the units of the model, which the dimension gives back. The draws of
`fit_parameters`, `profile_parameters` and `posterior_parameters` give other
values for a seed than sbmlsim 0.56, which drew them with numpy.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from sbmlsim.fit.fisher import FisherInformation
from sbmlsim.fit.identifiability import IdentifiabilityResult, ParameterProfile
from sbmlsim.fit.objects import FitParameter, NoiseFitParameter
from sbmlsim.fit.options import ParameterScaleType
from sbmlsim.fit.parameters import ParameterSet
from sbmlsim.fit.posterior import ParameterPosterior
from sbmlsim.fit.sampling import PosteriorSample
from sbmlsim.simulation.sampling.designs import designed
from sbmlsim.simulation.scan import Dimension

logger = logging.getLogger(__name__)


class _Repeats(Protocol):
    """What `fit_repeats` reads of a result of a fit."""

    parameters: list[FitParameter]

    def parameter_sets(self, size: int = 1) -> Iterable[ParameterSet]:
        """Get the best parameter sets."""
        ...


def _targets(
    pids: Sequence[str],
    defaults: Sequence[str] | None,
    targets: Mapping[str, str] | None,
) -> list[str]:
    """Get the target of every parameter.

    Args:
        pids: the parameters.
        defaults: the target of every parameter (`FitParameter.target_id`), the
            pids if `None`.
        targets: pid -> target, overrides the defaults.

    Raises:
        ValueError: if a key of `targets` is no parameter or two parameters
            have one target.
    """
    unknown = sorted(set(targets or {}) - set(pids))
    if unknown:
        raise ValueError(
            f"The targets {unknown} are no fitted parameters, the parameters are "
            f"{list(pids)}."
        )
    names = [
        (targets or {}).get(pid, default)
        for pid, default in zip(pids, defaults or pids, strict=True)
    ]
    twice = sorted({t for t in names if names.count(t) > 1})
    if twice:
        raise ValueError(
            f"The fitted parameters set the targets {twice} more than once (the "
            f"versions of a parameter); a scan sets a target once per point, "
            f"map them to different targets with targets=."
        )
    return names


def fit_parameters(
    fisher: FisherInformation,
    n: int,
    *,
    seed: int | None = None,
    targets: Mapping[str, str] | None = None,
    id: str = "fit",
) -> Dimension:
    """Draw the fitted parameters from the normal of their Fisher covariance.

    The draws are normal around the fitted values in the space of the
    `parameter_scale` with the covariance of the Fisher information, drawn in
    the directions the information constrains only (the eigenvalues of
    `J'J` above the rank tolerance, with the variance `sigma2 / eigenvalue`),
    so a direction the data does not constrain has no spread, and transformed
    back into the units of the model. An information which is rank deficient
    warns once, see `FisherInformation.covariance`. The target of a parameter
    is the one of the information (`FitParameter.target_id`) unless `targets`
    maps it.

    Args:
        fisher: the Fisher information of the fitted parameters.
        n: the number of points.
        seed: the seed; `None` draws one, which the record keeps.
        targets: pid -> the target of the model, overrides `FitParameter.target_id`.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        ValueError: if `n` is no positive integer, the information has no
            degrees of freedom or constrains no direction, the draws are not
            finite in the units of the model, a key of `targets` is no
            parameter or two parameters have one target.
    """
    # the noise parameters of the error models are no targets of a model
    fisher = fisher.marginal()
    options: dict[str, Any] = {
        "n": n,
        "opid": fisher.opid,
        "sid": fisher.sid,
        "alpha": fisher.alpha,
        "pids": list(fisher.pids),
        "scales": [s.name for s in fisher.parameter_scales],
        "values": np.asarray(fisher.values, dtype=float),
        "units": list(fisher.units) or [None] * fisher.k,
        "defaults": list(fisher.targets),
        "information": np.asarray(fisher.matrix, dtype=float),
        "sigma2": fisher.sigma2,
        "rank": fisher.rank,
        "n_data": fisher.n,
        "scaled": fisher.scaled,
    }
    if targets is not None:
        options["targets"] = dict(targets)
    return designed(
        {"method": "fit_parameters", "options": options, "seed": seed}, id, logger
    )


def posterior_parameters(
    posterior: ParameterPosterior,
    n: int,
    *,
    seed: int | None = None,
    targets: Mapping[str, str] | None = None,
    id: str = "posterior",
) -> Dimension:
    """Draw the fitted parameters from the Laplace approximation of their posterior.

    The draws are the multivariate normal of the posterior in the space of
    every parameter (`ParameterPosterior.scales`), transformed back into the
    units of the model, so a parameter on a logarithmic scale is log-normal.
    The target of a parameter is the one of the posterior
    (`FitParameter.target_id`) unless `targets` maps it.

    Args:
        posterior: the posterior of the fitted parameters.
        n: the number of points.
        seed: the seed; `None` draws one, which the record keeps.
        targets: pid -> the target of the model, overrides the targets of the
            posterior.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        ValueError: if `n` is no positive integer, the draws are not finite in
            the units of the model, a key of `targets` is no parameter or two
            parameters have one target.
    """
    # the noise parameters of the error models are no targets of a model
    posterior = posterior.marginal()
    options: dict[str, Any] = {
        "n": n,
        "opid": posterior.opid,
        "sid": posterior.sid,
        "method": posterior.method,
        "objective": posterior.objective.value,
        "pids": list(posterior.pids),
        "scales": [s.name for s in posterior.scales],
        "values": np.asarray(posterior.values, dtype=float),
        "units": list(posterior.units),
        "defaults": list(posterior.targets),
        "covariance": np.asarray(posterior.covariance, dtype=float),
    }
    if targets is not None:
        options["targets"] = dict(targets)
    return designed(
        {"method": "posterior_parameters", "options": options, "seed": seed}, id, logger
    )


def sample_parameters(
    sample: PosteriorSample,
    n: int | None = None,
    *,
    targets: Mapping[str, str] | None = None,
    id: str = "sample",
) -> Dimension:
    """Take samples of the posterior of a fit by Markov chain Monte Carlo.

    The points are the samples of the chains after their burn-in
    (`PosteriorSample.draws`), transformed back into the units of the model,
    thinned evenly to `n` of them: the joint posterior as the chains sampled
    it, with its bounds, its skew and every dependence of its parameters,
    where `posterior_parameters` draws from the normal of the Laplace
    approximation. The design draws nothing and takes no seed. The target of
    a parameter is the one of the samples (`FitParameter.target_id`) unless
    `targets` maps it.

    Args:
        sample: the samples of the posterior of the fitted parameters.
        n: the number of points, at most the samples after the burn-in
            (`PosteriorSample.n_samples`); `None` takes every one of them.
        targets: pid -> the target of the model, overrides the targets of the
            samples.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        ValueError: if `n` is no positive integer or more than the samples,
            the samples are not finite in the units of the model, a key of
            `targets` is no parameter or two parameters have one target.
    """
    # the noise parameters of the error models are no targets of a model
    sample = sample.marginal()
    options: dict[str, Any] = {
        "n": sample.n_samples if n is None else n,
        "opid": sample.opid,
        "sid": sample.sid,
        "method": sample.method,
        "objective": sample.objective.value,
        "pids": list(sample.pids),
        "scales": [s.name for s in sample.scales],
        "values": np.asarray(sample.values, dtype=float),
        "units": list(sample.units),
        "defaults": list(sample.targets),
        "draws": sample.draws,
    }
    if targets is not None:
        options["targets"] = dict(targets)
    return designed({"method": "sample_parameters", "options": options}, id, logger)


def profile_entry(
    profile: ParameterProfile,
    parameter: FitParameter | None,
    scale: ParameterScaleType,
    *,
    unit: str | None = None,
    value: float | None = None,
    target: str | None = None,
) -> dict[str, Any]:
    """Get the entry of a profile of the design `profile_parameters` of sbmlsim-core.

    Args:
        profile: the profile of a parameter.
        parameter: the fitted parameter, whose bounds end the open sides of
            its profile, `None` without one.
        scale: the scale of the parameter, the space of the density.
        unit: the unit of the values of the parameter.
        value: the fitted value of the parameter.
        target: the target of the parameter, its pid without one.

    Returns:
        The entry, see `sbmlsim_core.sampling.profile_density`.
    """
    return {
        "pid": profile.pid,
        "values": np.asarray(profile.values, dtype=float).tolist(),
        "costs": np.asarray(profile.costs, dtype=float).tolist(),
        "converged": [bool(c) for c in profile.converged],
        "index_optimum": int(profile.index_optimum),
        "ci_lower": profile.ci_lower,
        "ci_upper": profile.ci_upper,
        "bounds": None
        if parameter is None
        else [float(parameter.lower_bound), float(parameter.upper_bound)],
        "scale": scale.name,
        "unit": unit,
        "value": value,
        "target": target,
    }


def profile_parameters(
    identifiability: IdentifiabilityResult,
    n: int,
    *,
    seed: int | None = None,
    targets: Mapping[str, str] | None = None,
    id: str = "profile",
) -> Dimension:
    """Draw every parameter from the likelihood of its profile.

    The density of a parameter is `exp(-(cost - cost_min))` along its profile,
    with the smallest cost of the profile, linear between its points in the
    space of the `parameter_scale`, so asymmetric and open profiles are
    followed. A side which stays below the threshold reaches the bound of the
    parameter, a closed side (the profile stops at the threshold) is continued
    by its quadratic tail, out to a rise of the cost of
    `sbmlsim_core.sampling.TAIL_RISE`. The points which did not converge are
    dropped. The parameters are independent, since the profiles carry no joint
    information.

    Args:
        identifiability: the profile likelihood of a fit.
        n: the number of points.
        seed: the seed; `None` draws one, which the record keeps.
        targets: pid -> the target of the model, overrides `FitParameter.target_id`.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        ValueError: if `n` is no positive integer, two parameters have one
            target or a profile has no converged optimum.
    """
    pids = list(identifiability.profiles)
    parameters = {p.pid: p for p in identifiability.parameters}
    values = identifiability.parameter_set.values
    profiles = []
    for pid in pids:
        parameter = parameters.get(pid)
        scale = (
            parameter.scale
            if parameter is not None and parameter.scale is not None
            else identifiability.fit_settings.parameter_scale
        )
        # the units of pint of the problem, a unit of a parameter may be a unit
        # id of its model, which a design does not know
        unit = identifiability.parameter_set.units.get(pid) or (
            parameter.unit if parameter is not None else None
        )
        profiles.append(
            profile_entry(
                identifiability.profiles[pid],
                parameter,
                scale,
                unit=unit,
                value=float(values[pid]) if pid in values else None,
                target=parameter.target_id if parameter is not None else pid,
            )
        )
    options: dict[str, Any] = {
        "n": n,
        "opid": identifiability.opid,
        "alpha": identifiability.settings.alpha,
        "sid": identifiability.parameter_set.sid,
        "profiles": profiles,
    }
    if targets is not None:
        options["targets"] = dict(targets)
    return designed(
        {"method": "profile_parameters", "options": options, "seed": seed}, id, logger
    )


def fit_repeats(
    result: _Repeats,
    size: int,
    *,
    targets: Mapping[str, str] | None = None,
    id: str = "repeats",
) -> Dimension:
    """Take the best parameter sets of the repeats of a fit.

    Args:
        result: the result of a fit.
        size: the number of parameter sets.
        targets: pid -> the target of the model, overrides `FitParameter.target_id`.
        id: the id of the dimension.

    Returns:
        The dimension, its points labelled with the ids of the sets.

    Raises:
        ValueError: if `size` is no positive integer, the fit has no parameter
            set, a key of `targets` is no parameter or two parameters have one
            target.
    """
    sets = (
        list(result.parameter_sets(size=size))
        if isinstance(size, int) and not isinstance(size, bool) and size > 0
        else []
    )
    # the noise parameters of the error models are no targets of a model,
    # the sets without them are the marginal of the ones of the model
    noise = {p.pid for p in result.parameters if isinstance(p, NoiseFitParameter)}
    units = {k: u for k, u in (sets[0].units if sets else {}).items() if k not in noise}
    pids = [pid for pid in (sets[0].values if sets else []) if pid not in noise]
    fitted = {p.pid: p.target_id for p in result.parameters}
    options: dict[str, Any] = {
        "size": size,
        "sets": [
            {
                "sid": s.sid,
                "cost": s.cost,
                "values": dict(zip(pids, s.x(pids, units), strict=True)),
            }
            for s in sets
        ],
        "units": units,
        "defaults": {pid: fitted.get(pid, pid) for pid in pids},
    }
    if targets is not None:
        options["targets"] = dict(targets)
    return designed({"method": "fit_repeats", "options": options}, id, logger)
