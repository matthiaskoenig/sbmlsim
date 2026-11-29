"""Virtual populations: covariates drawn and mapped to the values of targets.

The covariates (e.g. the body weight, the age) are drawn as by `random` or
`lhs`, by sbmlsim-core (the design `population` of `design/1`), and a function of a module maps them to the values of targets of the
model, `function(covariates) -> {target: values}`, vectorized over the points.
The covariates are coordinates of the dimension, which the result carries and
no model sees, so an observable can be plotted against them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.observables import _check_function
from sbmlsim.simulation.sampling.designs import (
    _check,
    _distributions,
    _resolve,
    design_answer,
    encode_references,
)
from sbmlsim.simulation.sampling.distributions import Distribution
from sbmlsim.simulation.scan import Dimension
from sbmlsim.simulator.simulator import ModelLike


def population(
    function: Callable[[dict[str, Any]], Mapping[str, Any]],
    covariates: Mapping[str, Distribution],
    n: int,
    *,
    seed: int | None = None,
    method: str = "random",
    model: ModelLike | None = None,
    simulation: Simulation | None = None,
    id: str = "population",
) -> Dimension:
    """Get a virtual population, see the module.

    Args:
        function: a function of a module, `covariates -> {target: values}`, the
            values of every target for every point.
        covariates: covariate -> its distribution.
        n: the number of individuals.
        seed: the seed; `None` draws one, which the record keeps.
        method: `random` or `lhs`, the design of the covariates.
        model: the model, which a relative distribution of a covariate needs.
        simulation: the simulation whose pre-initialization gives the references.
        id: the id of the dimension.

    Returns:
        The dimension, the targets as its values and the covariates as its
        coordinates.

    Raises:
        ValueError: if the function is no function of a module or returns no
            mapping of targets to `n` values, a covariate as a target, or the
            method is unknown.
    """
    _check_function(function, id)
    _check(covariates)
    name = (
        f"{getattr(function, '__module__', '')}:{getattr(function, '__qualname__', '')}"
    )
    request = {
        "method": "population",
        "distributions": _distributions(covariates),
        "options": {"n": n, "method": method, "function": name},
        "seed": seed,
    }
    refs = _resolve(covariates, model, simulation, request, id)
    drawn = design_answer({**request, "references": encode_references(refs)}, id)
    values: dict[str, Any] = drawn["coordinates"]
    size = int(drawn["record"].options["n"])
    targets = function(values)
    if not isinstance(targets, Mapping):
        raise ValueError(
            f"The function of the population '{id}' returns a mapping of targets to "
            f"values, not {targets!r}."
        )
    for target, column in targets.items():
        if target in values:
            raise ValueError(
                f"The function of the population '{id}' returns the covariate "
                f"'{target}' as a target; a covariate is never set on a model."
            )
        length = len(np.atleast_1d(getattr(column, "magnitude", column)))
        if length != size:
            raise ValueError(
                f"The function of the population '{id}' returns {length} values of "
                f"'{target}' for {size} individuals; the values must have the "
                f"length of the population."
            )
    return Dimension(
        id, values=dict(targets), coordinates=values, design=drawn["record"]
    )
