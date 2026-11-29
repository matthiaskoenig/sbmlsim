"""The designs of a scan: dimensions whose values follow a design.

Every design returns a `Dimension` of values with a `Design` record, which a
scan writes into the provenance of its result:

- `local`: the reference point and every target alone at `1 + delta` and
  `1 - delta` times its reference;
- `random`: independent draws, with a correlation a Gaussian copula;
  `correlation` is the Spearman rank correlation of the values
- `lhs`: a Latin hypercube, with a correlation the rank reordering of Iman
  and Conover, which keeps one point per stratum;
- `sobol`, `fast`, `morris`: the designs of SALib for the sensitivity
  analyses.

A design draws points of the unit cube and maps them through the inverse CDF
of the distribution of every target, see
`sbmlsim.simulation.sampling.distributions`. A relative distribution reads the
reference of its target from the model, see `references`. Every random design
takes `seed`; `None` draws a seed, which the record keeps.

The designs are drawn by sbmlsim-core (`sbmlsim_core.sampling.design`, the
contract `design/1`) from its streams, so a seed gives the same points in
python and in the browser; the record carries `generator: "sbmlsim-core"`.
`sobol`, `fast` and `morris` came from these streams in sbmlsim 0.56 already
and give the same points; `random` and `lhs` drew with numpy and scipy there,
so a seed gives other points than sbmlsim 0.56 and `unit_cube` refuses a
record of theirs without the generator.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from sbmlsim.domains import Domain
from sbmlsim.domains import domains as domains_of
from sbmlsim.engine import core_module
from sbmlsim.model.model import AbstractModel
from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.sampling.distributions import (
    Distribution,
    Number,
    encode_number,
    units_of_host,
    with_unit,
)
from sbmlsim.simulation.sampling.references import references
from sbmlsim.simulation.scan import Design, Dimension
from sbmlsim.simulator.simulator import ModelLike

logger = logging.getLogger(__name__)


def _check(distributions: Mapping[str, Distribution]) -> None:
    """Check that the distributions of a design are a mapping of distributions.

    Raises:
        TypeError: if they are no mapping of targets to distributions.
    """
    if not isinstance(distributions, Mapping):
        raise TypeError(
            f"The distributions of a design map targets to distributions, not "
            f"{distributions!r}."
        )
    for target, distribution in distributions.items():
        if not isinstance(distribution, Distribution):
            raise TypeError(f"'{target}': {distribution!r} is no distribution.")


def _resolve(
    distributions: Mapping[str, Distribution],
    model: ModelLike | None,
    simulation: Simulation | None,
    request: Mapping[str, Any],
    id: str,
) -> dict[str, Number]:
    """Read the references of the relative distributions, the arguments checked first.

    Args:
        distributions: target -> its distribution.
        model: the model, which a relative distribution needs.
        simulation: the simulation whose pre-initialization gives the references.
        request: the request of the design without its references, whose
            arguments are checked before the references are read, see
            `check_arguments`.
        id: the id of the dimension.

    Raises:
        ValueError: if a distribution is relative and there is no model.
    """
    _check(distributions)
    relative = [t for t, d in distributions.items() if d.is_relative]
    if not relative:
        return {}
    check_arguments(request, id)
    if model is None:
        raise ValueError(
            f"The distributions of {relative} are relative to the references of "
            f"their targets: give the design the model (model=)."
        )
    return references(model, relative, simulation)


#: the distribution of every target of the request with which `check_arguments`
#: checks the arguments of a design
_PLAIN: dict[str, Any] = {
    "type": "Uniform",
    "lower": 0.0,
    "upper": 1.0,
    "relative": None,
}


def check_arguments(request: Mapping[str, Any], id: str) -> None:
    """Check the arguments of a design before its references are read.

    The references may load the model, so the arguments which need none (the
    number of points, the seed, the correlation, the options of the method,
    the targets and the delta of a local design) are checked first, by
    sbmlsim-core on the request with a plain distribution for every target
    and a reference for every target of a local design, so its messages are
    the ones of sbmlsim-core.

    Args:
        request: the request `design/1` without its references.
        id: the id of the dimension.

    Raises:
        ValueError: for an argument sbmlsim refuses.
        TypeError: for an argument of a type a design does not take.
    """
    probe = dict(request)
    if "distributions" in probe:
        probe["distributions"] = dict.fromkeys(probe["distributions"], _PLAIN)
    targets = probe.get("targets")
    if isinstance(targets, list):
        probe["references"] = dict.fromkeys(targets, 1.0)
        probe["domains"] = {}
    core_module("sampling").design({**probe, "id": id, **units_of_host(probe)})


def encode_references(refs: Mapping[str, Number]) -> dict[str, Any]:
    """Encode the references of a design for sbmlsim-core, a quantity as `{value, unit}`."""
    return {target: encode_number(value) for target, value in refs.items()}


def design_answer(
    request: Mapping[str, Any], id: str, log: logging.Logger = logger
) -> dict[str, Any]:
    """Draw a design of a request `design/1` with sbmlsim-core.

    The warnings of the design are logged; the values and the coordinates get
    their units. The units sbmlsim defines which the request names are its
    `units`, see `units_of_host`.

    Args:
        request: the request, see `sbmlsim_core.sampling.design`.
        id: the id of the dimension.
        log: the logger of the warnings.

    Returns:
        The answer: `values` and `coordinates` (target -> values, a quantity
        where they have a unit), `labels` and the `record`, a `Design`.

    Raises:
        ValueError: for a value sbmlsim refuses.
        TypeError: for an argument of a type a design does not take.
    """
    answer = core_module("sampling").design(
        {**request, "id": id, **units_of_host(request)}
    )
    for warning in answer["warnings"]:
        log.warning("%s", warning)

    def columns(found: Mapping[str, Any]) -> dict[str, Any]:
        return {t: with_unit(v["values"], v["unit"]) for t, v in found.items()}

    return {
        "values": columns(answer["values"]),
        "coordinates": columns(answer["coordinates"]),
        "labels": answer["labels"],
        "record": Design.from_dict(answer["record"]),
    }


def designed(
    request: Mapping[str, Any], id: str, log: logging.Logger = logger
) -> Dimension:
    """Get the dimension of a design of a request `design/1`, see `design_answer`."""
    answer = design_answer(request, id, log)
    return Dimension(
        id, values=answer["values"], labels=answer["labels"], design=answer["record"]
    )


def _distributions(distributions: Mapping[str, Distribution]) -> dict[str, Any]:
    """Get the distributions of a request, every one as its `to_dict`."""
    return {t: d.to_dict() for t, d in distributions.items()}


def local(
    targets: Sequence[str],
    delta: float = 0.1,
    *,
    model: ModelLike,
    simulation: Simulation | None = None,
    id: str = "local",
    domains: Mapping[str, Domain] | None = None,
) -> Dimension:
    """Get the local design: the reference and every target alone at `1 ± delta` times it.

    A step which leaves the domain of its target, the values the model accepts
    for it (`sbmlsim.domains`), is clamped to the domain: a fraction whose
    reference is 0.94 is not evaluated at 1.081 but at 1, and a step of a class
    of integers, which is no value of its domain, is rounded, so such a
    parameter stays at its reference (#592). Every clamped target is logged and
    the record of the design keeps the two values it was stepped to, which the
    local sensitivities differentiate over (`sbmlsim.sensitivity.indices.local`).

    The domains are those of the model, read from its SBML, unless they are
    given; the ids are matched as written, so the domain of a target given as a
    selection (`[S]`) is not read.

    Args:
        targets: the targets, e.g. the parameters of `parameters_of`.
        delta: the relative change, `0 < delta < 1`.
        model: the model, whose references the design varies.
        simulation: the simulation whose pre-initialization gives the references.
        id: the id of the dimension.
        domains: the domain of a target, by its id, for a model which states
            none or to override what it states; the domains of the model by
            default, and an empty mapping clamps nothing.

    Returns:
        The dimension of `2 k + 1` points, labelled `reference`, `<target>+`,
        `<target>-`.

    Raises:
        TypeError: if the targets are a string.
        ValueError: if `delta` is not in `(0, 1)`, there is no target or a target
            is no target of the model.
    """
    request: dict[str, Any] = {
        "method": "local",
        "targets": targets if isinstance(targets, str) else list(targets),
        "options": {"delta": delta},
    }
    check_arguments(request, id)
    refs = references(model, list(dict.fromkeys(targets)), simulation)
    bounds = model_domains(model) if domains is None else dict(domains)
    request |= {
        "references": encode_references(refs),
        "domains": {
            target: {
                "lower": domain.lower,
                "upper": domain.upper,
                "values": domain.values.value,
            }
            for target, domain in bounds.items()
        },
    }
    return designed(request, id)


def model_domains(model: ModelLike) -> dict[str, Domain]:
    """Get the domains the SBML of a model states for its quantities.

    Args:
        model: the model, loaded or a source.

    Returns:
        The domain of every quantity which states one, by its id, see
        `sbmlsim.domains.domains`; empty for a model which is no SBML model.
    """
    if isinstance(model, SBMLModel):
        # the flattened SBML of the model, which the engine simulates
        return domains_of(model.sbml)
    if isinstance(model, AbstractModel):
        source = model.source
        sbml = source.content if source.content is not None else source.path
        return domains_of(sbml) if sbml is not None else {}
    return domains_of(model)


def _drawn(
    method: str,
    distributions: Mapping[str, Distribution],
    options: Mapping[str, Any],
    seed: int | None,
    model: ModelLike | None,
    simulation: Simulation | None,
    id: str,
    correlation: ArrayLike | None = None,
) -> Dimension:
    """Get a design of distributions: read the references, draw it with sbmlsim-core.

    Args:
        method: the name of the design.
        distributions: target -> its distribution.
        options: the options of the design.
        seed: the seed, `None` draws one.
        model: the model, which a relative distribution needs.
        simulation: the simulation whose pre-initialization gives the references.
        id: the id of the dimension.
        correlation: the asked rank correlation of `random` and `lhs`.

    Returns:
        The dimension.
    """
    _check(distributions)
    request: dict[str, Any] = {
        "method": method,
        "distributions": _distributions(distributions),
        "options": dict(options),
        "seed": seed,
    }
    if method in ("random", "lhs"):
        request["correlation"] = correlation
    refs = _resolve(distributions, model, simulation, request, id)
    return designed({**request, "references": encode_references(refs)}, id)


def random(
    distributions: Mapping[str, Distribution],
    n: int,
    *,
    seed: int | None = None,
    correlation: ArrayLike | None = None,
    model: ModelLike | None = None,
    simulation: Simulation | None = None,
    id: str = "random",
) -> Dimension:
    """Get `n` random draws of the distributions.

    Without a correlation the points of the unit cube are uniform draws of the
    stream of the seed; with one they are standard normals with the Cholesky
    factor of the correlation of normal scores which has the asked rank
    correlation, `2 sin(pi rho / 6)`, mapped through the normal CDF (a
    Gaussian copula), so the Spearman rank correlation of the values is the
    asked one for any marginals.

    Args:
        distributions: target -> its distribution.
        n: the number of points.
        seed: the seed, not negative; `None` draws one, which the record keeps.
        correlation: the Spearman rank correlation of the values of the
            targets, in the order of `distributions`.
        model: the model, which a relative distribution needs.
        simulation: the simulation whose pre-initialization gives the references.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        TypeError: if the distributions or the seed have the wrong type.
        ValueError: if `n` is no positive integer, the seed is negative, the
            correlation is not valid, or a relative distribution has no model.
    """
    return _drawn(
        "random", distributions, {"n": n}, seed, model, simulation, id, correlation
    )


def lhs(
    distributions: Mapping[str, Distribution],
    n: int,
    *,
    seed: int | None = None,
    correlation: ArrayLike | None = None,
    model: ModelLike | None = None,
    simulation: Simulation | None = None,
    id: str = "lhs",
) -> Dimension:
    """Get a Latin hypercube of `n` points of the distributions.

    One point per stratum of every target; with a correlation the columns are
    reordered by the method of Iman and Conover, which keeps the strata, so
    the Spearman rank correlation of the values is the asked one.

    Args:
        distributions: target -> its distribution.
        n: the number of points, more than the number of targets with a
            correlation.
        seed: the seed, not negative; `None` draws one, which the record keeps.
        correlation: the Spearman rank correlation of the values of the
            targets, in the order of `distributions`.
        model: the model, which a relative distribution needs.
        simulation: the simulation whose pre-initialization gives the references.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        TypeError: if the distributions or the seed have the wrong type.
        ValueError: see `random`, and a correlated hypercube with too few points.
    """
    return _drawn(
        "lhs", distributions, {"n": n}, seed, model, simulation, id, correlation
    )


def unit_problem(d: int) -> dict[str, Any]:
    """Get the problem of SALib on the unit cube of `d` dimensions.

    Args:
        d: the number of targets.

    Returns:
        The problem, `d` variables with the bounds `[0, 1]`, for a comparison of a
        design or an analysis with SALib.
    """
    return {
        "num_vars": d,
        "names": [f"x{k}" for k in range(d)],
        "bounds": [[0.0, 1.0]] * d,
    }


def unit_cube(design: Design, d: int) -> np.ndarray:
    """Get the points of the unit cube of a recorded design.

    The points follow from the method, the options and the seed of the
    record, so a result of the design needs not store them; an analysis
    creates them again from the record of the result, with sbmlsim-core
    (`sbmlsim_core.sampling.unit_cube`).

    Args:
        design: the record of a design of `random`, `lhs`, `sobol`, `fast` or
            `morris`.
        d: the number of targets.

    Returns:
        The points, a row per point of the dimension and a column per target.

    Raises:
        ValueError: if the record is of another method, or of `random` or
            `lhs` without the generator of sbmlsim-core, written by sbmlsim
            0.56 or earlier with the generators of numpy and scipy.
    """
    return np.asarray(
        core_module("sampling").unit_cube(design.to_dict(), d), dtype=float
    )


def sobol(
    distributions: Mapping[str, Distribution],
    n: int,
    *,
    seed: int | None = None,
    second_order: bool = False,
    model: ModelLike | None = None,
    simulation: Simulation | None = None,
    id: str = "sobol",
) -> Dimension:
    """Get the design of Saltelli for the Sobol indices.

    The matrix of Saltelli of `SALib.sample.sobol.sample` on the unit cube,
    on the Sobol' sequence of sbmlsim-core scrambled with the draws of the
    seed, mapped through the distributions: `n (d + 2)` points, `n (2 d + 2)` with
    second order. The targets are independent, a correlation is not taken.

    Args:
        distributions: target -> its distribution.
        n: the base number of points, a power of two.
        seed: the seed, not negative; `None` draws one, which the record keeps.
        second_order: include the points of the second order indices.
        model: the model, which a relative distribution needs.
        simulation: the simulation whose pre-initialization gives the references.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        TypeError: if the distributions or the seed have the wrong type.
        ValueError: if `n` is no power of two, or see `random`.
    """
    options = {"n": n, "second_order": bool(second_order)}
    return _drawn("sobol", distributions, options, seed, model, simulation, id)


def fast(
    distributions: Mapping[str, Distribution],
    n: int,
    *,
    m: int = 4,
    seed: int | None = None,
    model: ModelLike | None = None,
    simulation: Simulation | None = None,
    id: str = "fast",
) -> Dimension:
    """Get the design of the extended FAST.

    The search curves of `SALib.sample.fast_sampler.sample` on the unit cube
    with the phases of the seed, mapped through the distributions: `n d`
    points. The targets are independent, a correlation is not taken.

    Args:
        distributions: target -> its distribution.
        n: the number of points per target, more than `4 m^2`.
        m: the interference factor.
        seed: the seed, not negative; `None` draws one, which the record keeps.
        model: the model, which a relative distribution needs.
        simulation: the simulation whose pre-initialization gives the references.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        TypeError: if the distributions or the seed have the wrong type.
        ValueError: if `n` is not more than `4 m^2`, or see `random`.
    """
    return _drawn("fast", distributions, {"n": n, "m": m}, seed, model, simulation, id)


def morris(
    distributions: Mapping[str, Distribution],
    trajectories: int,
    *,
    levels: int = 4,
    seed: int | None = None,
    model: ModelLike | None = None,
    simulation: Simulation | None = None,
    id: str = "morris",
) -> Dimension:
    """Get the design of Morris for the elementary effects.

    The trajectories of `SALib.sample.morris.sample` on the unit cube:
    `trajectories (d + 1)` points. The level `k` of the grid of SALib (`0` to
    `1` in `levels - 1` steps) is mapped to `(k + 0.5) / levels`, the centre of
    the stratum of that level, so an unbounded marginal stays finite. The
    targets are independent, a correlation is not taken.

    Args:
        distributions: target -> its distribution.
        trajectories: the number of trajectories.
        levels: the number of levels of the grid, at least two.
        seed: the seed, not negative; `None` draws one, which the record keeps.
        model: the model, which a relative distribution needs.
        simulation: the simulation whose pre-initialization gives the references.
        id: the id of the dimension.

    Returns:
        The dimension.

    Raises:
        TypeError: if the distributions or the seed have the wrong type.
        ValueError: if `levels` is below two, or see `random`.
    """
    options = {"trajectories": trajectories, "levels": levels}
    return _drawn("morris", distributions, options, seed, model, simulation, id)
