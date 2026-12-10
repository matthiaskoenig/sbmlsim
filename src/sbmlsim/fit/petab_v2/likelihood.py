"""The log-likelihood of an optimization problem.

A fit of `sbmlsim` is a weighted least squares fit, PEtab defines the
objective of a problem as the likelihood of its measurements under a noise
model. This module calculates that log-likelihood for the evaluation of a
problem, the optimizer does not use it.

The noise model of a fit mapping is its `sbmlsim.fit.objects.NoiseModel`, i.e.
the noise formula and the distribution of the observable it was read from. The
simulation `y` is the median of the distribution of the measurement `m` and
the noise formula gives its scale `s`, which are the definitions of PEtab v2:

    normal        log p = -0.5 log(2 pi s^2)       - 0.5 ((m - y) / s)^2
    log-normal    log p = -0.5 log(2 pi s^2 m^2)   - 0.5 ((log m - log y) / s)^2
    laplace       log p = -log(2 s)                - |m - y| / s
    log-laplace   log p = -log(2 s m)              - |log m - log y| / s

`chi2` is the sum of the squares of the `normalized_residuals`, and
`log_prior` the log density of the prior of every parameter, which
`unnorm_log_posterior` adds to the log-likelihood.

The four functions take an `OptimizationProblem`, whose likelihood
sbmlsim-core evaluates from the document of the problem (`_twin`), or the
YAML file of a problem of PEtab, which is read, simulated and evaluated in
sbmlsim-core, see `sbmlsim.fit.petab_v2.core`. The problem of a file is the problem PEtab
defines, with what the extension `sbmlsim` says of its simulation, the one of
`from_petab` is a problem of `sbmlsim`, which is evaluated as it is
initialized.

The functions of arrays (`log_density`, `normalized_residuals`,
`noise_values`) know nothing of a problem, `log_likelihood`, `chi2` and
`gradient` simulate one.
"""

from __future__ import annotations

import copy
import logging
import os
import weakref
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TypeIs

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from sbmlsim.fit.objects import NoiseDistribution, NoiseModel
from sbmlsim.fit.options import LossFunctionType, ObjectiveType, ResidualType
from sbmlsim.fit.parameters import ParameterSet
from sbmlsim.log import some_ids
from sbmlsim.units import UndefinedUnitError, ureg

if TYPE_CHECKING:
    from sbmlsim.fit.optimization import OptimizationProblem
    from sbmlsim.fit.petab_v2.core import PetabEvaluation

logger = logging.getLogger(__name__)

#: the placeholder of the noise of a measurement, i.e. the standard deviation
#: of its data. PEtab v2 declares the placeholders of an observable in
#: `noisePlaceholders`; the `noiseParameter${n}_${observableId}` names of v1
#: are gone, but the identifiers of a PEtab problem are unique, so the export
#: writes this name with the id of its observable where more than one
#: observable declares it (`sbmlsim.fit.petab_v2.export.placeholder_id`)
NOISE_PLACEHOLDER = "sd"

#: relative step of the finite differences of the gradient, the rule of
#: `sbmlsim.fit.fisher`
DEFAULT_STEP = 1e-6


# --- THE FUNCTIONS OF ARRAYS ---


def log_density(
    measurement: ArrayLike,
    simulation: ArrayLike,
    sigma: ArrayLike,
    distribution: NoiseDistribution = NoiseDistribution.NORMAL,
) -> np.ndarray:
    """Get the log density of every measurement under its noise model.

    Args:
        measurement: the measured values.
        simulation: the simulated values at the measurements, the median of
            the distribution.
        sigma: scale of the noise, one value or one value per measurement.
        distribution: distribution of the noise.

    Returns:
        The log density of every measurement, see the module for the
        definitions.

    Raises:
        ValueError: if the arrays do not have one shape, if a scale is not a
            positive finite number, if a measurement or a simulation is not
            finite, or if a measurement or a simulation of a logarithmic
            distribution is not positive.
    """
    m, y, s, distribution = _checked(measurement, simulation, sigma, distribution)
    residual = _residual(m, y, s, distribution)
    # the density of the measurement and not of its logarithm, i.e. the
    # jacobian `1 / m` of the transformation is part of it
    log_scale = np.log(s)
    if distribution.is_log:
        log_scale = log_scale + np.log(m)
    if distribution in {NoiseDistribution.NORMAL, NoiseDistribution.LOG_NORMAL}:
        return -0.5 * np.log(2.0 * np.pi) - log_scale - 0.5 * np.square(residual)
    return -np.log(2.0) - log_scale - np.abs(residual)


def normalized_residuals(
    measurement: ArrayLike,
    simulation: ArrayLike,
    sigma: ArrayLike,
    distribution: NoiseDistribution = NoiseDistribution.NORMAL,
) -> np.ndarray:
    """Get the residual of every measurement in units of the scale of its noise.

    The residual is `(m - y) / s`, and `(log m - log y) / s` for a
    logarithmic distribution, whose square summed over the measurements is
    the `chi2` of PEtab.

    Args:
        measurement: the measured values.
        simulation: the simulated values at the measurements.
        sigma: scale of the noise, one value or one value per measurement.
        distribution: distribution of the noise.

    Returns:
        The normalized residual of every measurement.

    Raises:
        ValueError: see `log_density`.
    """
    return _residual(*_checked(measurement, simulation, sigma, distribution))


#: the offset which keeps the square of a residual of the scale of the noise
#: positive, see `likelihood_residuals`: a scale down to `exp(-50)` is written
LIKELIHOOD_OFFSET = 100.0


def likelihood_offsets(
    measurement: ArrayLike, distribution: NoiseDistribution = NoiseDistribution.NORMAL
) -> np.ndarray:
    """Get the offsets of the residuals of the scale of the noise, see `likelihood_residuals`.

    The offset of a measurement depends on the measurement only, so the sum
    of the offsets of a problem is the same for every evaluation.

    Args:
        measurement: the measured values.
        distribution: distribution of the noise.

    Returns:
        The offset of every measurement, `LIKELIHOOD_OFFSET` and, for a
        logarithmic distribution, twice the logarithm of a measurement below
        `1`, whose density holds the jacobian `1 / m`.
    """
    m = np.asarray(measurement, dtype=float)
    offsets = np.full(m.shape, LIKELIHOOD_OFFSET)
    if NoiseDistribution(distribution).is_log:
        with np.errstate(divide="ignore", invalid="ignore"):
            log_m = np.log(m)
        offsets += np.where(np.isfinite(log_m), np.maximum(0.0, -2.0 * log_m), 0.0)
    return offsets


def likelihood_residuals(
    measurement: ArrayLike,
    simulation: ArrayLike,
    sigma: ArrayLike,
    distribution: NoiseDistribution = NoiseDistribution.NORMAL,
) -> tuple[np.ndarray, np.ndarray]:
    """Get the residuals whose half sum of squares is the negative log-likelihood.

    A least squares optimizer minimizes `0.5 * sum(r**2)`. The negative log
    density of a measurement, see `log_density`, is a term of its residual and
    a term of the scale of its noise, which depends on the parameters when
    the scale is a parameter of the fit, e.g. `sd_obs`:

        normal, log-normal     -log p = 0.5 res**2 + 0.5 log(2 pi s**2) [+ log m]
        laplace, log-laplace   -log p = |res|      + log(2 s)          [+ log m]

    with `res` the `normalized_residuals`. Every measurement has two
    residuals: the one of the data, `res` for the normal distributions and
    `sign(res) sqrt(2 |res|)` for the Laplace distributions, and the one of the
    scale, `sqrt(2 t + c)` with `t` the term of the scale and `c` its offset
    of `likelihood_offsets`, which keeps the square positive. So
    `0.5 * sum(data**2 + scale**2) - 0.5 * sum(c)` is the negative
    log-likelihood. A scale whose term is below `-c / 2` (a standard deviation
    below `exp(-50)`) has the residual 0.

    Args:
        measurement: the measured values.
        simulation: the simulated values at the measurements.
        sigma: scale of the noise, one value or one value per measurement.
        distribution: distribution of the noise.

    Returns:
        The residuals of the data and of the scale, one of each per
        measurement, with the sign of `simulation - measurement`.

    Raises:
        ValueError: see `log_density`.
    """
    m, y, s, distribution = _checked(measurement, simulation, sigma, distribution)
    residual = -_residual(m, y, s, distribution)
    term = np.log(s)
    if distribution.is_log:
        term = term + np.log(m)
    if distribution in {NoiseDistribution.NORMAL, NoiseDistribution.LOG_NORMAL}:
        data = residual
        term = term + 0.5 * np.log(2.0 * np.pi)
    else:
        data = np.sign(residual) * np.sqrt(2.0 * np.abs(residual))
        term = term + np.log(2.0)
    scale = np.sqrt(np.maximum(2.0 * term + likelihood_offsets(m, distribution), 0.0))
    return data, scale


def _residual(
    m: np.ndarray, y: np.ndarray, s: np.ndarray, distribution: NoiseDistribution
) -> np.ndarray:
    """Get the normalized residual of checked arrays, see `normalized_residuals`."""
    if distribution.is_log:
        return (np.log(m) - np.log(y)) / s
    return (m - y) / s


def _checked(
    measurement: ArrayLike,
    simulation: ArrayLike,
    sigma: ArrayLike,
    distribution: NoiseDistribution,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, NoiseDistribution]:
    """Check the arrays of a log density, see `log_density`.

    Returns:
        The measurements, the simulations, the scale of every measurement and
        the distribution.
    """
    m = np.asarray(measurement, dtype=float)
    y = np.asarray(simulation, dtype=float)
    if m.shape != y.shape:
        raise ValueError(
            f"The log density requires a simulation for every measurement, but "
            f"the measurements have the shape '{m.shape}' and the simulations "
            f"'{y.shape}'."
        )
    try:
        s = np.broadcast_to(np.asarray(sigma, dtype=float), m.shape)
    except ValueError as err:
        raise ValueError(
            f"The log density requires one scale of the noise or one per "
            f"measurement, but the measurements have the shape '{m.shape}' and "
            f"the scales '{np.shape(sigma)}'."
        ) from err
    if np.any(~np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError(
            f"The scale of the noise must be a positive finite number, but is "
            f"'{s[~np.isfinite(s) | (s <= 0.0)]}'."
        )
    for name, values in (("measurement", m), ("simulation", y)):
        if np.any(~np.isfinite(values)):
            raise ValueError(
                f"The log density requires finite values, but "
                f"'{int(np.sum(~np.isfinite(values)))}' of the '{name}' values "
                f"are not: '{values[~np.isfinite(values)]}'."
            )

    distribution = NoiseDistribution(distribution)
    if distribution.is_log:
        for name, values in (("measurement", m), ("simulation", y)):
            if np.any(values <= 0.0):
                raise ValueError(
                    f"The distribution '{distribution.value}' requires positive "
                    f"values, but '{int(np.sum(values <= 0.0))}' of the "
                    f"'{name}' values are not: '{values[values <= 0.0]}'."
                )
    return m, y, s, distribution


def noise_values(
    noise: NoiseModel,
    size: int,
    values: Mapping[str, float] | None = None,
    simulation: ArrayLike | None = None,
    selections: Mapping[str, ArrayLike] | None = None,
) -> np.ndarray:
    """Get the scale of the noise of every measurement of a fit mapping.

    The symbols of the noise formula are resolved in this order: a placeholder
    is the value of the measurement, the symbol of the observable is the
    simulation, a selection of the simulation is its value at the
    measurement, which is what a condition or the fit gave it, a parameter is
    the value of `values` and, without one, the nominal value of the noise
    model.

    Args:
        noise: noise model of the fit mapping.
        size: number of measurements.
        values: values of parameters by their id, e.g. the values of a
            parameter set.
        simulation: the simulated values at the measurements, for a noise
            formula which holds the observable.
        selections: values of the selections of the simulation at the
            measurements, see `NoiseModel.symbols`.

    Returns:
        The scale of the noise, one value per measurement.

    Raises:
        ValueError: if the noise model has placeholders and not one value of
            them per measurement, if the formula holds the observable and no
            simulation is given, if a symbol has no value, or if a scale is
            not a positive finite number.
    """
    context = f"noise formula '{noise.formula}'"
    if noise.placeholders and len(noise.placeholder_values) != size:
        raise ValueError(
            f"{context}: '{len(noise.placeholder_values)}' values of the "
            f"placeholders '{list(noise.placeholders)}' for '{size}' "
            f"measurements."
        )
    try:
        formula = noise.formula_model
    except ValueError as err:
        raise ValueError(f"{context}: {err}") from err
    parameters: dict[str, float] = {p.pid: p.value for p in noise.parameters}
    parameters.update(values or {})
    selections = selections or {}

    variables: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for symbol in formula.symbols:
        if symbol == noise.observable:
            if simulation is None:
                raise ValueError(
                    f"{context}: the formula holds the observable "
                    f"'{noise.observable}', so it requires the simulation."
                )
            variables[symbol] = np.asarray(simulation, dtype=float)
        elif symbol in selections:
            variables[symbol] = np.asarray(selections[symbol], dtype=float)
        elif symbol in parameters:
            variables[symbol] = np.full(size, float(parameters[symbol]))
        else:
            missing.append(symbol)
    if missing:
        raise ValueError(
            f"{context}: the formula uses '{missing}', which are neither "
            f"placeholders nor selections of the simulation nor parameters with "
            f"a value. A noise formula is a number, a parameter or a formula of "
            f"them."
        )

    sigma = formula.evaluate(variables, size=size)
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise ValueError(
            f"{context}: the scale of the noise must be a positive finite "
            f"number, but is '{sigma[~np.isfinite(sigma) | (sigma <= 0.0)]}'."
        )
    return sigma


def default_sigma(values: ArrayLike) -> float:
    """Get the scale of the noise of data without errors.

    The scale of the data, so that data without errors weighs as much as data
    with standard deviations of its size, whatever its unit: the mean of the
    absolute values, the largest absolute value where the mean is not a
    positive finite number (it overflows), and `1.0` for data whose values
    are all zero.

    Args:
        values: the reference data of a fit mapping, i.e.
            `OptimizationProblem.y_references[k]`; values which are not finite
            are left out.

    Returns:
        The standard deviation of the noise of every value.
    """
    magnitudes = np.abs(np.asarray(values, dtype=float).ravel())
    magnitudes = magnitudes[np.isfinite(magnitudes)]
    if magnitudes.size:
        with np.errstate(over="ignore"):
            mean = float(np.mean(magnitudes))
        if np.isfinite(mean) and mean > 0.0:
            return mean
        largest = float(np.max(magnitudes))
        if largest > 0.0:
            return largest
    return 1.0


def default_noise_model(
    values: ArrayLike,
    errors: ArrayLike | None = None,
    log_errors: ArrayLike | None = None,
) -> NoiseModel:
    """Get the noise model of a fit mapping which does not define one.

    The noise is normal and its standard deviation is the error of the
    reference data as the problem resolves it, through the placeholder
    `NOISE_PLACEHOLDER`: the error is a standard deviation, a standard error
    is converted into one with the count of its row, `SE * sqrt(count)`, and
    a point without an error has the largest error of its curve. Data without
    errors has the scale of its values as the error of every point,
    `default_sigma`, so its weight does not depend on its unit (#920).
    Geometric means with geometric standard deviations have the log-normal
    noise of the standard deviations of their logarithms, `log(gsd)` (#403).
    This is what the export writes for such a mapping, so the log-likelihood
    of a problem and of its PEtab problem agree.

    Args:
        values: the reference data of the mapping, i.e.
            `OptimizationProblem.y_references[k]`.
        errors: the errors of the reference data of the mapping as standard
            deviations, i.e. `OptimizationProblem.y_errors[k]`, `None` if it
            has none.
        log_errors: the standard deviations of the logarithms of the
            reference data, i.e. `OptimizationProblem.y_errors_log[k]`, `None`
            for data without geometric standard deviations.

    Returns:
        The noise model.
    """
    if log_errors is not None:
        return NoiseModel(
            formula=NOISE_PLACEHOLDER,
            distribution=NoiseDistribution.LOG_NORMAL,
            placeholders=(NOISE_PLACEHOLDER,),
            placeholder_values=tuple(
                (float(error),) for error in np.asarray(log_errors, dtype=float)
            ),
        )
    if errors is None:
        size = np.asarray(values, dtype=float).size
        errors = np.full(size, default_sigma(values))
    return NoiseModel(
        formula=NOISE_PLACEHOLDER,
        placeholders=(NOISE_PLACEHOLDER,),
        placeholder_values=tuple(
            (float(error),) for error in np.asarray(errors, dtype=float)
        ),
    )


# --- THE FUNCTIONS OF A PROBLEM ---


def noise_model_of(problem: OptimizationProblem, k: int) -> NoiseModel:
    """Get the noise model of a fit mapping of an initialized problem.

    Args:
        problem: initialized optimization problem.
        k: index of the fit mapping.

    Returns:
        The noise model of the mapping, `default_noise_model` if it has none.
    """
    noise = problem.noise_models[k]
    if noise is not None:
        return noise
    return default_noise_model(
        problem.y_references[k], problem.y_errors[k], problem.y_errors_log[k]
    )


def nominal_parameters(problem: OptimizationProblem) -> ParameterSet:
    """Get the nominal values of the parameters of a problem.

    The nominal value of a parameter is its start value, which is the
    `nominalValue` of the parameter table for a problem which was read, and
    the value of the model for a parameter without a start value.

    Args:
        problem: initialized optimization problem.

    Returns:
        The parameter set `nominal`.
    """
    x = [
        float(problem.xmodel[k]) if p.start_value is None else float(p.start_value)
        for k, p in enumerate(problem.parameters)
    ]
    return ParameterSet.from_fit_parameters(
        parameters=problem.parameters,
        x=x,
        sid="nominal",
        provenance="nominal values of the problem",
        units=problem.parameter_units,
    )


def _check_problem(problem: OptimizationProblem) -> None:
    """Check that the log-likelihood of a problem is defined.

    Raises:
        ValueError: if the problem is not initialized, or if its residuals are
            relative to the baseline of a curve.
    """
    if not problem.is_initialized:
        raise ValueError(
            f"'{problem.opid}': the log-likelihood requires the resolved "
            f"mappings, call `initialize(settings)` first."
        )
    if problem.residual in {
        ResidualType.ABSOLUTE_TO_BASELINE,
        ResidualType.NORMALIZED_TO_BASELINE,
    }:
        raise ValueError(
            f"'{problem.opid}': the residual '{problem.residual.name}' shifts "
            f"the data to the baseline of its curve, so the problem does not "
            f"hold the measurements the noise model describes. Initialize the "
            f"problem with the residual 'ABSOLUTE' or 'NORMALIZED' for its "
            f"log-likelihood."
        )


def _twin(problem: OptimizationProblem, pset: ParameterSet) -> tuple[Any, np.ndarray]:
    """Get the problem of sbmlsim-core of the likelihood of a problem, and a point.

    The document of the problem (`OptimizationProblem.document`)
    with the objective `likelihood` and no loss function, so its cost is the
    negative log-likelihood of the training data under the noise models of
    the mappings, whatever the settings of the fit: its residual, its weights
    and its loss function do not enter. A parameter of a noise formula which
    is no parameter of the fit takes its value from the parameter set, else
    its nominal value. It is built once per problem of the engine
    (`OptimizationProblem.core`) and such values, and kept.

    Args:
        problem: the initialized problem.
        pset: the parameters the likelihood is evaluated at.

    Returns:
        The `sbmlsim_core.fitproblem.DocumentProblem` of the likelihood and the
        point of the parameters in the space the optimizer searches.

    Raises:
        CoreProblemError: if sbmlsim-core refuses the likelihood, e.g. a
            measurement which is not positive under a logarithmic noise.
    """
    from sbmlsim.fit.core_problem import build
    from sbmlsim.fit.problem_contract import document_settings

    pset = problem.bind_parameter_set(pset)
    x = np.asarray(
        problem.to_scale(pset.x(problem.pids, problem.parameter_units)), dtype=float
    )
    fitted = set(problem.pids)
    noise = {
        parameter.pid: float(pset.values[parameter.pid])
        for k in problem.training_indices
        for parameter in noise_model_of(problem, k).parameters
        if parameter.pid in pset.values and parameter.pid not in fitted
    }
    key = (problem.core, tuple(sorted(noise.items())))
    kept = _TWINS.get(problem)
    if kept is not None and kept[0] == key:
        return kept[1], x
    settings = replace(
        problem.settings_initialized,
        objective=ObjectiveType.LIKELIHOOD,
        loss_function=LossFunctionType.LINEAR,
    )
    # the document of the problem, of which the twin changes a copy
    document = copy.deepcopy(problem.document)
    document["settings"] = document_settings(settings)
    for mapping in document["mappings"]:
        for parameter in mapping["noise"]["parameters"]:
            if parameter["id"] in noise:
                parameter["value"] = noise[parameter["id"]]
    twin = build(problem, document)
    _TWINS[problem] = (key, twin)
    return twin, x


#: the problem of the likelihood of a problem, kept per problem with the
#: problem of the engine and the values of the noise it was built for, see
#: `_twin`
_TWINS: weakref.WeakKeyDictionary[OptimizationProblem, tuple[Any, Any]] = (
    weakref.WeakKeyDictionary()
)


def normalized_of_data(data: np.ndarray, distribution: NoiseDistribution) -> np.ndarray:
    """Get the normalized residuals of the residuals of the data of a likelihood.

    The inverse of the residual of the data of `likelihood_residuals`: the
    normalized residual for the normal distributions and `sign(r) sqrt(2 |r|)`
    of it for the Laplace distributions, with the sign of
    `simulation - measurement`.

    Args:
        data: the residuals of the data.
        distribution: distribution of the noise.

    Returns:
        The normalized residuals with the sign of `simulation - measurement`.
    """
    data = np.asarray(data, dtype=float)
    if distribution in {NoiseDistribution.NORMAL, NoiseDistribution.LOG_NORMAL}:
        return data
    return np.sign(data) * np.square(data) / 2.0


def _is_problem_file(
    problem: OptimizationProblem | str | os.PathLike[str],
) -> TypeIs[str | os.PathLike[str]]:
    """Check whether a problem is the YAML file of a problem of PEtab."""
    return isinstance(problem, (str, os.PathLike))


def _evaluation_of_file(
    problem: str | os.PathLike[str], parameters: ParameterSet | None
) -> PetabEvaluation:
    """Evaluate the problem of a file in sbmlsim-core.

    Raises:
        ValueError: if a simulation failed.
    """
    from sbmlsim.fit.petab_v2 import core

    evaluation = core.evaluate(problem, parameters)
    if evaluation.failures:
        raise ValueError(f"'{problem}': " + "; ".join(evaluation.failures))
    return evaluation


def log_likelihood(
    problem: OptimizationProblem | str | os.PathLike[str],
    parameters: ParameterSet | None = None,
) -> float:
    """Get the log-likelihood of the training data of a problem.

    The log density of every measurement of the training data summed, see
    `log_density`, under the noise model of its fit mapping
    (`noise_model_of`): the negative cost of the likelihood of the problem,
    which sbmlsim-core evaluates (`_twin`). The settings of the fit, i.e. the
    residual, the weights and the loss function, do not enter.

    The YAML file of a problem of PEtab is read, simulated and evaluated in
    sbmlsim-core, see `sbmlsim.fit.petab_v2.core.evaluate`: at the nominal
    values of its parameter table, or at the values of the estimated
    parameters of `parameters` by their ids, in the units of the parameter
    table, which the sets of a fit of the problem of `from_petab` are.

    Args:
        problem: initialized optimization problem, or the YAML file of a
            problem of PEtab.
        parameters: parameters to evaluate the log-likelihood at, with the
            values of the parameters of the fit and, optionally, of parameters
            of the noise formulas. `nominal_parameters` by default.

    Returns:
        The log-likelihood.

    Raises:
        ValueError: if the problem is not initialized, if its residuals are
            relative to the baseline, if a simulation failed or if
            sbmlsim-core refuses the likelihood.
        KeyError: if the parameters lack a parameter of the fit, or name a
            parameter a problem of PEtab does not estimate.
    """
    if _is_problem_file(problem):
        return _evaluation_of_file(problem, parameters).llh
    _check_problem(problem)
    pset = parameters if parameters is not None else nominal_parameters(problem)
    twin, x = _twin(problem, pset)
    from sbmlsim.fit.core_problem import core_call

    cost = float(core_call(problem.opid, lambda: twin.cost(x), twin))
    if not np.isfinite(cost):
        mappings = [problem.mapping_keys[k] for k in problem.training_indices]
        raise ValueError(
            f"'{problem.opid}': the simulation of the training data {mappings} "
            f"failed for the parameters '{pset.values}', so it has no "
            f"log-likelihood."
        )
    return -cost


def chi2(
    problem: OptimizationProblem | str | os.PathLike[str],
    parameters: ParameterSet | None = None,
) -> float:
    """Get the chi2 of the training data of a problem.

    The sum of the squares of the `normalized_residuals` of the training
    data, which is the `chi2` of PEtab, of the residuals of the data of the
    likelihood of the problem which sbmlsim-core evaluates (`_twin`,
    `normalized_of_data`).

    Args:
        problem: initialized optimization problem, or the YAML file of a
            problem of PEtab, see `log_likelihood`.
        parameters: parameters to evaluate chi2 at, see `log_likelihood`.

    Returns:
        The chi2.

    Raises:
        ValueError: see `log_likelihood`.
        KeyError: see `log_likelihood`.
    """
    if _is_problem_file(problem):
        return _evaluation_of_file(problem, parameters).chi2
    _check_problem(problem)
    pset = parameters if parameters is not None else nominal_parameters(problem)
    twin, x = _twin(problem, pset)
    from sbmlsim.fit.core_problem import core_call

    evaluated = core_call(problem.opid, lambda: twin.evaluate(x), twin)
    training = set(problem.training_indices)
    total = 0.0
    for evaluation in evaluated:
        k = int(evaluation["mapping"])
        if k not in training:
            continue
        residuals = normalized_of_data(
            np.asarray(evaluation["weighted"], dtype=float),
            noise_model_of(problem, k).distribution,
        )
        total += float(np.sum(np.square(residuals)))
    return total


def _bind_to_definition(
    problem: OptimizationProblem, pset: ParameterSet
) -> ParameterSet:
    """Convert a set into the units of the parameters of an uninitialized problem.

    The units are the ones of the definition, `FitParameter.unit`. A unit
    with a unit id of the model of its target, e.g. `per_min`, is resolved by
    the models in `initialize`, see `OptimizationProblem.parameter_units`:
    before, a set in a unit of pint is taken in the resolved unit of such a
    parameter, which is the unit the sets of a fit carry and has the values
    of the unit of the parameter.

    Args:
        problem: uninitialized optimization problem.
        pset: parameter set.

    Returns:
        The set in the units of the parameters.

    Raises:
        ValueError: if a value cannot be converted into the unit of its
            parameter.
    """
    units = dict(pset.units)
    for parameter in problem.parameters:
        unit = units.get(parameter.pid)
        if parameter.unit is None or unit is None or unit == parameter.unit:
            continue
        if _is_unit_of_pint(unit) and not _is_unit_of_pint(parameter.unit):
            units[parameter.pid] = parameter.unit
    return ParameterSet(
        pset.sid, dict(pset.values), units, pset.cost, pset.provenance
    ).to_units({p.pid: p.unit for p in problem.parameters})


def _is_unit_of_pint(unit: str) -> bool:
    """Check whether pint defines every name of a unit, unlike a unit id of a model."""
    try:
        ureg.parse_expression(unit)
    except UndefinedUnitError:
        return False
    return True


def log_prior(
    problem: OptimizationProblem | str | os.PathLike[str],
    parameters: ParameterSet | None = None,
) -> dict[str, float]:
    """Get the log density of the prior of every parameter of a problem.

    The prior of a parameter is its `Prior`, truncated at its bounds, and the
    uniform distribution over its bounds without one, which is `0` for a
    parameter with an infinite bound, i.e. the improper flat prior.

    Args:
        problem: optimization problem. An uninitialized problem takes the
            values in the units of its definition, see
            `_bind_to_definition`. The YAML file of a problem of PEtab is
            evaluated in sbmlsim-core, see `log_likelihood`.
        parameters: parameters to evaluate the priors at,
            `nominal_parameters` by default, which require an initialized
            problem.

    Returns:
        The log prior by the id of the parameter.

    Raises:
        ValueError: if the problem is not initialized, or if the parameters
            of a prior do not fit its distribution.
        KeyError: see `log_likelihood`.
    """
    if _is_problem_file(problem):
        return _evaluation_of_file(problem, parameters).log_priors
    if parameters is None and not problem.is_initialized:
        raise ValueError(
            f"'{problem.opid}': the nominal parameters require the resolved "
            f"problem, call `initialize(settings)` first."
        )
    pset = parameters if parameters is not None else nominal_parameters(problem)
    pset = (
        problem.bind_parameter_set(pset)
        if problem.is_initialized
        else _bind_to_definition(problem, pset)
    )
    priors: dict[str, float] = {}
    for parameter in problem.parameters:
        value = float(pset.values[parameter.pid])
        lower, upper = parameter.lower_bound, parameter.upper_bound
        if parameter.prior is not None:
            try:
                priors[parameter.pid] = parameter.prior.log_density(value, lower, upper)
            except ValueError as err:
                raise ValueError(
                    f"'{problem.opid}', parameter '{parameter.pid}': {err}"
                ) from err
        elif not lower <= value <= upper:
            priors[parameter.pid] = -np.inf
        elif np.isfinite(lower) and np.isfinite(upper):
            priors[parameter.pid] = -float(np.log(upper - lower))
        else:
            priors[parameter.pid] = 0.0
    return priors


def unnorm_log_posterior(
    problem: OptimizationProblem | str | os.PathLike[str],
    parameters: ParameterSet | None = None,
) -> float:
    """Get the unnormalized log posterior of a problem.

    The sum of the `log_likelihood` and the `log_prior` of the parameters,
    which is the `unnorm_log_posterior` of PEtab.

    Args:
        problem: initialized optimization problem, or the YAML file of a
            problem of PEtab, see `log_likelihood`.
        parameters: parameters to evaluate it at, `nominal_parameters` by
            default.

    Returns:
        The unnormalized log posterior.

    Raises:
        ValueError: see `log_likelihood` and `log_prior`.
        KeyError: see `log_likelihood`.
    """
    if _is_problem_file(problem):
        return _evaluation_of_file(problem, parameters).unnorm_log_posterior
    pset = parameters if parameters is not None else nominal_parameters(problem)
    return log_likelihood(problem, pset) + float(sum(log_prior(problem, pset).values()))


#: the orders of the differences of the gradient
GRADIENT_ORDERS: tuple[int, ...] = (2, 4)


#: the fall back of a difference which is logged: fewer points than the
#: order needs, or the secant of the bounds
FALL_BACK_THREE_POINTS = "three points"
FALL_BACK_SECANT = "secant"


def stencil(
    value: float,
    h: float,
    lower_bound: float,
    upper_bound: float,
    order: int = 2,
    name: str = "?",
) -> list[tuple[float, float]]:
    """Get the points and the weights of the difference of a derivative.

    The derivative is the sum of the weights times the values of the function
    at the points. The points stay inside the bounds and keep the step. The
    first difference which has all its points inside the bounds is taken:

    | order | difference | points | error |
    | --- | --- | --- | --- |
    | 4 | central | `x -2h ... x +2h`, four | `h^4` |
    | 4 | forward | `x ... x +4h`, five | `h^4` |
    | 4 | backward | `x -4h ... x`, five | `h^4` |
    | 2 or 4 | central | `x -h`, `x +h` | `h^2` |
    | 2 or 4 | forward | `x ... x +2h`, three | `h^2` |
    | 2 or 4 | backward | `x -2h ... x`, three | `h^2` |
    | any | secant of the bounds | the bounds | the distance of the bounds |

    A step which is shrunk to the distance to a bound, which is what a
    central difference next to a bound needs, divides the error of the
    function by a vanishing step, so the difference is one sided with the
    full step instead. The points are tested, not the distances to the
    bounds: a point which is one ulp outside a bound is not simulated.

    The fall back to a lower order and the secant are logged as a warning,
    the derivative of a network next to a bound is then less exact than the
    order says.

    Args:
        value: the value of the parameter.
        h: the step.
        lower_bound: lower bound of the parameter.
        upper_bound: upper bound of the parameter.
        order: order of the central difference, `2` or `4`.
        name: id of the parameter in the warnings.

    Returns:
        The points with their weights.

    Raises:
        ValueError: if the order is not `2` or `4`, if the step is not
            positive, or if the value is outside the bounds or the bounds are
            equal.
    """
    points, fall_back = _stencil(value, h, lower_bound, upper_bound, order)
    if fall_back is not None:
        _warn_fall_back(fall_back, [name], order)
    return points


def _warn_fall_back(fall_back: str, names: list[str], order: int) -> None:
    """Log the fall back of the differences of parameters, once for all of them.

    Args:
        fall_back: `FALL_BACK_THREE_POINTS` or `FALL_BACK_SECANT`.
        names: ids of the parameters.
        order: order of the difference which was asked for.
    """
    listed = some_ids(names, n=20)
    if fall_back == FALL_BACK_SECANT:
        logger.warning(
            "The bounds of the parameters %s are closer than the steps of the "
            "difference, their derivatives are the secants of the bounds.",
            listed,
        )
    else:
        logger.warning(
            "The bounds of the parameters %s leave less than four steps of "
            "room on both sides for the difference of five points (order %s), "
            "their derivatives are differences of three points.",
            listed,
            order,
        )


def _stencil(
    value: float, h: float, lower_bound: float, upper_bound: float, order: int
) -> tuple[list[tuple[float, float]], str | None]:
    """Get the points and the weights of a difference and its fall back.

    Args:
        value: the value of the parameter.
        h: the step.
        lower_bound: lower bound of the parameter.
        upper_bound: upper bound of the parameter.
        order: order of the central difference, `2` or `4`.

    Returns:
        The points with their weights, see `stencil`, and the fall back,
        `None` for the difference of the order.

    Raises:
        ValueError: see `stencil`.
    """
    if order not in GRADIENT_ORDERS:
        raise ValueError(
            f"The order of the difference is one of {GRADIENT_ORDERS}, not '{order}'."
        )
    if not h > 0.0:
        raise ValueError(f"The step of the difference must be positive, not '{h}'.")
    below = value - lower_bound
    above = upper_bound - value
    if not (below >= 0.0 and above >= 0.0) or (below == 0.0 and above == 0.0):
        raise ValueError(
            f"the difference requires the value inside the bounds "
            f"[{lower_bound} - {upper_bound}] with room for a step, but it is "
            f"'{value}'"
        )

    def inside(*points: float) -> bool:
        """Test that the points are inside the bounds."""
        return all(lower_bound <= point <= upper_bound for point in points)

    if order == 4:
        if inside(value - 2.0 * h, value + 2.0 * h):
            return [
                (value - 2.0 * h, 1.0 / (12.0 * h)),
                (value - h, -8.0 / (12.0 * h)),
                (value + h, 8.0 / (12.0 * h)),
                (value + 2.0 * h, -1.0 / (12.0 * h)),
            ], None
        if inside(value + 4.0 * h):
            return [
                (value, -25.0 / (12.0 * h)),
                (value + h, 48.0 / (12.0 * h)),
                (value + 2.0 * h, -36.0 / (12.0 * h)),
                (value + 3.0 * h, 16.0 / (12.0 * h)),
                (value + 4.0 * h, -3.0 / (12.0 * h)),
            ], None
        if inside(value - 4.0 * h):
            return [
                (value, 25.0 / (12.0 * h)),
                (value - h, -48.0 / (12.0 * h)),
                (value - 2.0 * h, 36.0 / (12.0 * h)),
                (value - 3.0 * h, -16.0 / (12.0 * h)),
                (value - 4.0 * h, 3.0 / (12.0 * h)),
            ], None
    if inside(value - h, value + h):
        points = [(value - h, -0.5 / h), (value + h, 0.5 / h)]
    elif inside(value + 2.0 * h):
        points = [
            (value, -1.5 / h),
            (value + h, 2.0 / h),
            (value + 2.0 * h, -0.5 / h),
        ]
    elif inside(value - 2.0 * h):
        points = [
            (value, 1.5 / h),
            (value - h, -2.0 / h),
            (value - 2.0 * h, 0.5 / h),
        ]
    else:
        # the bounds are closer than the steps of a difference
        distance = upper_bound - lower_bound
        return [
            (lower_bound, -1.0 / distance),
            (upper_bound, 1.0 / distance),
        ], FALL_BACK_SECANT
    return points, FALL_BACK_THREE_POINTS if order == 4 else None


def gradient(
    problem: OptimizationProblem,
    parameters: ParameterSet | None = None,
    step: float = DEFAULT_STEP,
    order: int = 2,
) -> pd.Series:
    """Get the gradient of the log-likelihood by finite differences.

    The differences are taken on the linear scale, i.e. in the units of the
    model, with the step `step * max(|x|, 1)` for a parameter of the value
    `x`, and are central differences, see `stencil`. The model is not
    simulated outside the bounds of a parameter: next to a bound the
    difference is one sided with the full step. A parameter without bounds
    has the central difference. The parameters whose difference falls back
    to fewer points or to the secant of the bounds are logged in one warning
    per fall back and call.

    A difference divides the error of a simulation by the step, so the
    problem is initialized with `FitSettings` of tight tolerances. A group
    which keeps the output of its simulation reads the data on the steps of
    the integrator, which differ between two simulations, so its simulations
    differ by the tolerance of the integrator however small the step is.

    The error of the central difference of three points grows with the
    square of the step and the third derivative. The log-likelihood of a
    model which oscillates is strongly curved in the parameters of a network:
    the difference of five points, `order=4`, has an error which grows with
    the fourth power of the step, for four simulations per parameter instead
    of two.

    The gradient is defined inside the bounds only: a parameter outside its
    bounds raises, while `log_likelihood` evaluates the same parameters.

    Args:
        problem: initialized optimization problem.
        parameters: parameters to evaluate the gradient at,
            `nominal_parameters` by default.
        step: relative step of the differences.
        order: order of the central difference, `2` or `4`.

    Returns:
        The derivative of the log-likelihood by every parameter of the fit,
        indexed by the ids of the parameters.

    Raises:
        ValueError: if the step is not positive, if the order is not `2` or
            `4`, if a parameter is outside its bounds or its bounds are
            equal, or if the log-likelihood cannot be calculated, see
            `log_likelihood`.
    """
    if not step > 0.0:
        raise ValueError(f"The step of the gradient must be positive, not '{step}'.")
    _check_problem(problem)
    pset = parameters if parameters is not None else nominal_parameters(problem)
    pset = problem.bind_parameter_set(pset)
    x = pset.x(problem.pids)

    def shifted(pid: str, value: float) -> ParameterSet:
        """Get the parameter set with one value replaced."""
        return ParameterSet(
            sid=pset.sid, values={**pset.values, pid: value}, units=dict(pset.units)
        )

    derivatives: dict[str, float] = {}
    # the parameters whose difference fell back, logged once per gradient
    fall_backs: dict[str, list[str]] = {}
    # the log-likelihood at the parameters, which a one sided difference uses
    at_parameters: float | None = None
    for k, parameter in enumerate(problem.parameters):
        pid = parameter.pid
        value = float(x[k])
        try:
            points, fall_back = _stencil(
                value=value,
                h=step * max(abs(value), 1.0),
                lower_bound=float(parameter.lower_bound),
                upper_bound=float(parameter.upper_bound),
                order=order,
            )
        except ValueError as err:
            raise ValueError(
                f"'{problem.opid}': the gradient of the parameter '{pid}': {err}."
            ) from err
        if fall_back is not None:
            fall_backs.setdefault(fall_back, []).append(pid)
        derivative = 0.0
        for point, weight in points:
            if point == value:
                if at_parameters is None:
                    at_parameters = log_likelihood(problem, pset)
                derivative += weight * at_parameters
            else:
                derivative += weight * log_likelihood(problem, shifted(pid, point))
        derivatives[pid] = derivative
    for fall_back in (FALL_BACK_THREE_POINTS, FALL_BACK_SECANT):
        if fall_back in fall_backs:
            _warn_fall_back(fall_back, fall_backs[fall_back], order)
    return pd.Series(derivatives, name="gradient", dtype=float)
