"""The contract `fitproblem/1.2`: an initialized optimization problem as JSON types.

`OptimizationProblem.initialize` resolves a fit from its definition: the
experiments are run up to their tasks, the fit mappings are read, their data
is converted into the units of the model, the errors become standard
deviations, the weights are computed, the mappings which share a simulation
are grouped and the selectors of the parameters are resolved to the targets
they write in every group. `fit_problem` writes what it resolved, and only
that, as one declarative document of JSON types, from which a host without
python (sbmlsim-core) builds the request of `fit/1`, the residuals and the
analyses of the fit. The text of the contract, every field with its JSON type,
its unit and its order, is `tests/data/fit_fixtures/README.md`.

The simulation of every group is a request `scan/1` as
`sbmlsim.simulator.scan_core.scan_request` writes it: the simulation of the
task with the changes of its model and the fixed values of the problem as the
defaults of its pre-initialization (`OptimizationProblem.simulations`), the
dimensions of its scan, the observables its mappings read and the selections
they keep. The models are named by the id their conditions name them by
(`model_ids`) and are no part of the document, as the models of a request
`scan/1` are not.

A group whose simulation has derived changes (the hybridizations of a neural
network, `sbmlsim.fit.derived`) names the entities they set (`derived`): a
derived change is a function of python, whose values the host answers for the
parameters at every evaluation.

The engine core builds everything a fit evaluates from the document, see
`sbmlsim.fit.core_problem`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from sbmlsim.fit.objects import NoiseModel, ObservableModel
from sbmlsim.fit.options import FitSettings, ParameterScaleType
from sbmlsim.simulation import Scan, Simulation
from sbmlsim.simulator.plans import jsonable, with_host_units

if TYPE_CHECKING:
    from sbmlsim.fit.optimization import OptimizationProblem
    from sbmlsim.model import SBMLModel
    from sbmlsim.simulation.observables import Observable

#: the name and the version of the contract
CONTRACT: Final = "fitproblem/1.2"

#: the scale of a parameter in the document, by the scale of the fit
SCALES: Final[dict[ParameterScaleType, str]] = {
    ParameterScaleType.LINEAR: "lin",
    ParameterScaleType.LOG: "log",
    ParameterScaleType.LOG10: "log10",
}


#: the attribute of a problem which keeps its `group_customs`, with the runner it
#: was computed for
_CUSTOMS = "_group_customs"


def group_customs(problem: OptimizationProblem) -> list[dict[str, Observable]]:
    """Get the observables of every group which the document writes otherwise.

    The `Custom` observables of the experiment of a group which its mappings
    read have an id in the document: an id which two experiments of the
    problem define differently is `<id>__<group>` in every group which reads
    it (with more `_` where the name is an id of an observable of the problem
    or of an entity of one of its models already), so the host answers every
    group with the function of its own experiment, as sbmlsim 0.57 evaluated
    every group with its own observables, and a `Formula` of the group which
    reads such an observable reads it by that id; every other observable keeps
    its id. Computed once per problem and runner (`initialize` makes a new
    runner).

    Returns:
        Per group the observables it reads which the document writes otherwise,
        by their id in the experiment: a renamed `Custom` and a `Formula` which
        reads one.
    """
    from dataclasses import replace

    from sbmlsim.simulation.observables import Custom, Formula

    runner = problem.runner_initialized
    cached = problem.__dict__.get(_CUSTOMS)
    if cached is not None and cached[0] is runner:
        return cached[1]
    needed_of: list[list[Observable]] = []
    for group in problem.mapping_groups:
        k0 = group[0]
        experiment = runner.experiments[problem.experiment_keys[k0]]
        observed = [problem.yid_observable[k] for k in group if problem._observed[k]]
        needed_of.append(experiment._needed_observables(observed) if observed else [])
    definitions: dict[str, set[str]] = {}
    for needed in needed_of:
        for o in needed:
            if isinstance(o, Custom):
                definitions.setdefault(o.id, set()).add(repr(o.to_dict()))
    conflicting = {oid for oid, defined in definitions.items() if len(defined) > 1}
    taken = {o.id for needed in needed_of for o in needed}
    taken |= {
        oid
        for experiment in runner.experiments.values()
        for oid in getattr(experiment, "_observables", {})
    }
    # the entities of the models, whose ids a selection reads
    for model in models_of(problem):
        symbols = model.symbols
        taken |= {*symbols.parameters, *symbols.compartments, *symbols.species}
    result: list[dict[str, Observable]] = []
    for g, needed in enumerate(needed_of):
        renamed: dict[str, str] = {}
        for o in needed:
            if isinstance(o, Custom) and o.id in conflicting:
                name = f"{o.id}__{g}"
                while name in taken:
                    name += "_"
                taken.add(name)
                renamed[o.id] = name
        of_group: dict[str, Observable] = {}
        for o in needed:
            if o.id in renamed:
                of_group[o.id] = replace(o, id=renamed[o.id])
            elif isinstance(o, Formula) and any(r in o.reads for r in renamed):
                of_group[o.id] = replace(o, formula=_renamed(o.formula, renamed))
        result.append(of_group)
    problem.__dict__[_CUSTOMS] = (runner, result)
    return result


def _renamed(formula: str, renamed: Mapping[str, str]) -> str:
    """Get a formula with every whole identifier of `renamed` written by its new name."""
    import re

    if not renamed:
        return formula
    pattern = re.compile(
        r"(?<![\w.\[])(" + "|".join(re.escape(k) for k in renamed) + r")(?![\w.\]])"
    )
    return pattern.sub(lambda m: renamed[m.group(1)], formula)


def models_of(problem: OptimizationProblem) -> list[SBMLModel]:
    """Get the models of the fit mappings of a problem, every one of them once.

    Args:
        problem: the initialized problem.

    Returns:
        The models in the order of the mappings which first read them.
    """
    return list({id(model): model for model in problem.models}.values())


def model_ids(problem: OptimizationProblem) -> list[str]:
    """Get the id of every model of a problem, which its groups name it by.

    The id of a model is the key of the task which reads it
    (`OptimizationProblem.model_keys`, the id of the model in its simulation
    experiment), and the position of the model among the models of the problem
    where two experiments of one fit read different models under one key, so
    that the ids of a document are distinct whatever the experiments are
    called.

    Args:
        problem: the initialized problem.

    Returns:
        The ids, one per model of `models_of` in its order.
    """
    models = models_of(problem)
    first: dict[int, str] = {}
    for model, key in zip(problem.models, problem.model_keys, strict=True):
        first.setdefault(id(model), key)
    ids: list[str] = []
    for at, model in enumerate(models):
        key = first.get(id(model), f"model{at}")
        ids.append(key if key not in ids else f"{key}-{at}")
    return ids


def fit_problem(problem: OptimizationProblem) -> dict[str, Any]:
    """Get the document `fitproblem/1` of an initialized problem.

    Args:
        problem: the initialized problem.

    Returns:
        The document, a dictionary of JSON types whose mappings keep the order
        the problem resolved them in, see the module.

    Raises:
        ValueError: if the problem is not initialized.
    """
    if not problem.is_initialized:
        raise ValueError(
            f"'{problem.opid}': the document '{CONTRACT}' is what 'initialize' "
            f"resolved, and the problem is not initialized."
        )
    models = models_of(problem)
    ids = model_ids(problem)
    model_of = {id(model): ids[at] for at, model in enumerate(models)}
    group_of = {
        k: group
        for group, mappings in enumerate(problem.mapping_groups)
        for k in mappings
    }
    scales = problem.scales_initialized
    units = problem.parameter_units
    document: dict[str, Any] = {
        "contract": CONTRACT,
        "id": problem.opid,
        "settings": document_settings(problem.settings_initialized),
        "models": ids,
        # the noise parameters of the error models follow them, which
        # sbmlsim-core joins from the noise of the mappings
        "parameters": [
            _parameter(problem, k, SCALES[scales[k]], units[parameter.pid])
            for k, parameter in enumerate(problem.model_parameters)
        ],
        "fixed_values": jsonable(dict(problem.fixed_values)),
        "prior_correlation": None
        if problem.prior_correlation is None
        else jsonable(problem.prior_correlation.to_dict()),
        "groups": [
            _group(problem, group, model_of[id(problem.models[mappings[0]])])
            for group, mappings in enumerate(problem.mapping_groups)
        ],
        "mappings": [
            _mapping(problem, k, group_of[k]) for k in range(len(problem.mapping_keys))
        ],
    }
    return with_host_units(document)


def _parameter(
    problem: OptimizationProblem, k: int, scale: str, unit: str | None
) -> dict[str, Any]:
    """Get a parameter of the document."""
    parameter = problem.parameters[k]
    groups = [
        group
        for group, targets in enumerate(problem._group_targets)
        if any(index == k for _, index, _ in targets)
    ]
    return {
        "id": parameter.pid,
        "target": parameter.target_id,
        "external": parameter.is_external,
        "versioned": parameter.is_versioned,
        "unit": parameter.unit,
        "resolved_unit": None if unit is None else str(unit),
        "lower": jsonable(float(parameter.lower_bound)),
        "upper": jsonable(float(parameter.upper_bound)),
        "start": jsonable(float(problem.xmodel[k])),
        "start_value": None
        if parameter.start_value is None
        else jsonable(float(parameter.start_value)),
        "scale": scale,
        "prior": None
        if parameter.prior is None
        else jsonable(parameter.prior.to_dict()),
        "groups": groups,
        **_own_scale(problem, parameter),
    }


def _own_scale(problem: OptimizationProblem, parameter: Any) -> dict[str, Any]:
    """Get the field `own_scale` of a parameter, where it changes its start values.

    The sampling of the starts of sbmlsim-core (`create_samples` of sbmlsim
    0.57, bit for bit) draws a parameter of a logarithmic sampling uniformly when
    its scale of its own is linear (`FitParameter.scale`), and log-uniformly
    when it follows the default scale of the settings. The resolved `scale` of
    the document tells the two apart but for a linear scale of its own under a
    linear default, which is the one parameter that carries `own_scale: true`;
    the field is absent for every other one, whose starts follow from `scale`.
    """
    linear = ParameterScaleType.LINEAR
    if (
        parameter.scale is linear
        and problem.settings_initialized.parameter_scale is linear
    ):
        return {"own_scale": True}
    return {}


def _group(problem: OptimizationProblem, group: int, model: str) -> dict[str, Any]:
    """Get a simulation group of the document with its request `scan/1`."""
    from sbmlsim.simulator.scan_core import scan_request

    mappings = problem.mapping_groups[group]
    k0 = mappings[0]
    experiment = problem.runner_initialized.experiments[problem.experiment_keys[k0]]
    observed: list[str] = []
    for k in mappings:
        y = problem.yid_observable[k]
        if problem._observed[k] and y not in observed:
            observed.append(y)
    selections = sorted({s for k in mappings for s in problem.selections[k]})
    customs = group_customs(problem)[group]
    keep = [
        *selections,
        *(
            customs[y].id if y in customs else y
            for y in observed
            if y not in selections
        ),
    ]
    simulation = problem.simulations[k0]
    scan = problem.scans[k0]
    planned: Scan | Simulation = (
        simulation if scan is None else Scan(simulation, list(scan.dimensions))
    )
    request = scan_request(
        problem.models[k0],
        planned,
        [
            customs.get(o.id, o)
            for o in (experiment._needed_observables(observed) if observed else [])
        ],
        keep=keep,
    )
    # the changes of the model are the defaults of the pre-initialization of
    # the simulation already, see `OptimizationProblem._simulation_of`
    request.pop("changes", None)
    # the draws of a fit come from `OptimizationProblem.draw_seed`, which
    # sbmlsim-core gives every condition as its child seed
    request.pop("seed", None)
    points: list[int] | None = None
    positions = problem._positions[k0]
    if scan is not None and positions is not None:
        points = [
            int(point)
            for point in np.ravel_multi_index(
                tuple(np.asarray(positions).T), scan.shape
            )
        ]
    return {
        "id": f"{problem.experiment_keys[k0]}|{problem.mapping_keys[k0]}",
        "experiment": problem.experiment_keys[k0],
        "model": model,
        "task_model": problem.model_keys[k0],
        "simulation": problem.simulation_keys[k0],
        "mappings": list(mappings),
        "points": points,
        "targets": [
            {
                "parameter": problem.parameters[index].pid,
                "target": target,
                "factor": jsonable(float(factor)),
            }
            for target, index, factor in problem._group_targets[group]
        ],
        **_derived(problem, group),
        "scan": request,
    }


def _derived(problem: OptimizationProblem, group: int) -> dict[str, Any]:
    """Get the field `derived` of a group, where its simulation has derived changes.

    The entities the hooks of the group set, by hook in the order of the
    hybridizations and sorted within a hook, whose values the host derives
    from the parameters (`sbmlsim.fit.derived.derived_values`); the
    field is absent for a group without derived changes.
    """
    derived = problem.group_derived[group]
    if not derived:
        return {}
    return {
        "derived": [target for hook, _ in derived for target in sorted(hook.targets())]
    }


def _y_id(problem: OptimizationProblem, k: int, group: int) -> str:
    """Get the id of the observable of a mapping in the document, see `group_customs`."""
    y = problem.yid_observable[k]
    custom = group_customs(problem)[group].get(y) if problem._observed[k] else None
    return y if custom is None else custom.id


def document_settings(settings: FitSettings) -> dict[str, Any]:
    """Get the settings of the document, `FitSettings.to_dict()` as sbmlsim-core reads them.

    The settings of the contract are the ones of the residuals, the weights,
    the loss, the integrator and the objective. `count_weighting` is none of
    them: it is resolved into the weight of every point of a mapping
    (`weights.points`, the count of its row for a mapping weighted by the
    counts of its rows, `OptimizationProblem.point_weights`), so the document
    carries the rule in the weights and not as a setting, which the reader of
    sbmlsim-core, which refuses an unknown field, does not know.

    Args:
        settings: the settings of the problem.

    Returns:
        The settings as JSON values.
    """
    values = settings.to_dict()
    values.pop("count_weighting")
    # the error models are resolved into the noise models of the mappings
    values.pop("error_model")
    return jsonable(values)


def _mapping(problem: OptimizationProblem, k: int, group: int) -> dict[str, Any]:
    """Get a fit mapping of the document with its resolved data."""
    kind = problem.observation_kinds[k]
    observable_model = problem.observable_models[k]
    if observable_model is not None:
        source = "formula"
    elif problem._observed[k]:
        source = "observable"
    else:
        source = "selection"
    x_id = problem.xid_observable[k]
    x: dict[str, Any] | None = None
    if x_id is not None:
        x = {
            "id": x_id,
            "unit": problem.x_units[k],
            "dimension": problem.observation_dims[k],
        }
    return {
        "id": f"{problem.experiment_keys[k]}.{problem.mapping_keys[k]}",
        "experiment": problem.experiment_keys[k],
        "mapping": problem.mapping_keys[k],
        "group": group,
        "kind": problem.mapping_kinds[k].value,
        "observation": kind.value,
        "x": x,
        "y": {"id": _y_id(problem, k, group), "unit": problem.y_units[k]},
        "source": source,
        "observable_model": None
        if observable_model is None
        else _observable_model(observable_model),
        "selections": sorted(problem.selections[k]),
        "data": _data(problem, k),
        "dimension_values": _numbers(problem._dimension_values[k]),
        "weights": {
            "points": _numbers(problem.point_weights(k)),
            "curve": jsonable(float(problem.weights_curves[k])),
        },
        "noise": _noise(problem, k),
        "metadata": dict(problem.mapping_metadata[k]),
    }


def _data(problem: OptimizationProblem, k: int) -> dict[str, Any]:
    """Get the data of a mapping in the units of its model.

    The start of the curve of a timecourse over the time (`start`, since
    `fitproblem/1.2`) is written only where it is before the smallest time of
    the data, see `OptimizationProblem.start_before_data`; absent, the reader
    takes the smallest time.
    """
    scalar = problem.x_units[k] is None
    measured = problem.y_errors_measured[k]
    data: dict[str, Any] = {
        "x": None if scalar else _numbers(problem.x_references[k]),
        "y": _numbers(problem.y_references[k]),
        "sd": _numbers(problem.y_errors[k]),
        "error": problem.y_errors_type[k],
        "log_sd": _numbers(problem.y_errors_log[k]),
        "count": _numbers(problem.y_counts[k]),
        "measured": None if measured is None else [bool(m) for m in measured],
    }
    start = problem.start_before_data(k)
    if start is not None:
        data["start"] = jsonable(start)
    return data


def _noise(problem: OptimizationProblem, k: int) -> dict[str, Any]:
    """Get the noise model of a mapping with the selections it reads.

    The noise model of a mapping which declares none is the one of its
    errors, or of the scale of data without errors,
    `likelihood.default_noise_model`, which a likelihood evaluates.
    """
    from sbmlsim.fit.petab_v2.likelihood import noise_model_of

    noise: NoiseModel = noise_model_of(problem, k)
    estimated = {parameter.pid for parameter in problem.noise_parameters}
    return {
        "declared": problem.noise_models[k] is not None,
        "formula": noise.formula,
        "distribution": noise.distribution.value,
        "observable": noise.observable,
        "placeholders": list(noise.placeholders),
        "placeholder_values": jsonable([list(v) for v in noise.placeholder_values]),
        "parameters": [
            {
                "id": parameter.pid,
                "value": jsonable(float(parameter.value)),
                # the noise parameters of the error models are estimated,
                # sbmlsim-core joins them to the parameters of the fit; the
                # one of a noise model of a mapping is fixed at its value
                "estimate": parameter.estimate and parameter.pid in estimated,
                "lower": None
                if parameter.lower_bound is None
                else jsonable(float(parameter.lower_bound)),
                "upper": None
                if parameter.upper_bound is None
                else jsonable(float(parameter.upper_bound)),
                **(
                    {}
                    if parameter.scale is None
                    else {"scale": SCALES[parameter.scale]}
                ),
            }
            for parameter in noise.parameters
        ],
        "selections": list(problem.noise_selections[k]),
    }


def _observable_model(model: ObservableModel) -> dict[str, Any]:
    """Get the observable model of a mapping."""
    return {
        "formula": model.formula,
        "placeholders": list(model.placeholders),
        "placeholder_values": jsonable([list(v) for v in model.placeholder_values]),
        "unit": model.unit,
    }


def _numbers(values: Any) -> list[Any] | None:
    """Get an array as a list of numbers of JSON, `None` for no array."""
    if values is None:
        return None
    return jsonable(np.asarray(values, dtype=float).ravel())
