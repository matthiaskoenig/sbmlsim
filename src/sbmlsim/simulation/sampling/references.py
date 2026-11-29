"""The references of the targets of a design.

The reference of a target is the value the model gives it after the
pre-initialization of a simulation: the changes of the model and of the
simulation are set, and the initial assignments which read them are evaluated
again. A relative distribution is centred on it, and a local design varies
around it.

The references are computed by the engine core (`sbmlsim_core.scan.references`,
the contract `references/1`) whatever the engine of the model, so the draws of
a design are the same for every engine, in python and in the browser.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from typing import Any

from sbmlsim.engine import Engine
from sbmlsim.model.model_core import CoreSBMLModel, compiled_model
from sbmlsim.model.model_sbml import SBMLModel, load_model
from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.sampling.distributions import Number
from sbmlsim.simulator.plans import (
    changes_of_models,
    jsonable,
    planner,
    scan_error,
    with_host_units,
)
from sbmlsim.simulator.simulator import ModelLike
from sbmlsim.units import ureg

#: a reference below this magnitude is zero for `parameters_of`
ZERO: float = 1e-8


def _loaded(model: ModelLike) -> SBMLModel:
    """Get a loaded model, which the references read the SBML and the units of.

    A loaded model of any engine is used as it is; a description or a source
    is loaded in the engine core (`sbmlsim.model.model_sbml.load_model`).
    """
    if isinstance(model, SBMLModel):
        return model
    return load_model(model, Engine.CORE)


def _engine_model(model: SBMLModel) -> Any:
    """Get the model of the engine core of a loaded model, the `LoadedModel` of the bindings.

    A model of the engine core has it; the SBML of a model of another engine,
    with its added parameters (`SBMLModel.engine_sbml`), is compiled once per
    process, without the optimizer, since the references simulate no time.
    """
    if isinstance(model, CoreSBMLModel):
        return model.loaded
    return compiled_model(model.engine_sbml(), optimize=False, label=model.label)


def _nothing(sid: str) -> bool:
    """Exclude nothing."""
    return False


def references(
    model: ModelLike,
    targets: Sequence[str],
    simulation: Simulation | None = None,
) -> dict[str, Number]:
    """Get the value every target has after the pre-initialization.

    The simulation is compiled with the changes of the model as defaults and
    the pre-initialization of its plan is applied, as in every simulation of
    the model, by the engine core, which holds no state of it, so the model
    keeps no value of the pre-initialization, which e.g. the start values of
    a fit would read (#315).

    The values are computed by the engine core whatever the engine of the
    model, so the draws of a design are the same for every engine.

    Args:
        model: the model, loaded or a source.
        targets: the targets, selections of roadrunner, e.g. `k1`, `S` or `[S]`.
        simulation: the simulation whose pre-initialization counts,
            `Simulation(end=1)` by default.

    Returns:
        Target -> its value, a quantity in the unit of the target in the model
        or a float without a unit.

    Raises:
        ValueError: if a target is no selection of the model, or the
            simulation does not fit it.
        UnsupportedModelError: for a model the engine core does not compile.
    """
    loaded = _loaded(model)
    request: dict[str, Any] = {
        "contract": "references/1",
        "targets": list(targets),
        "simulation": jsonable((simulation or Simulation(end=1.0)).to_dict()),
        **changes_of_models([loaded]),
    }
    with_host_units(request)
    scan = planner()
    try:
        found = scan.references(request, _engine_model(loaded))
    except scan.ScanError as err:
        raise scan_error(err) from err
    values: dict[str, Number] = {}
    for target in targets:
        # the unit of the target in the model, as sbmlsim-core reads it of the SBML
        value = found[target]
        if isinstance(value, dict):
            magnitude, unit = float(value["value"]), value.get("unit") or ""
        else:
            magnitude, unit = float(value), ""
        values[target] = ureg.Quantity(magnitude, unit) if unit else magnitude
    return values


def parameters_of(
    model: ModelLike,
    *,
    species: bool = False,
    exclude: Callable[[str], bool] | Collection[str] | str | None = None,
    exclude_zero: bool = True,
    simulation: Simulation | None = None,
) -> list[str]:
    """List the constant parameters of a model, which an analysis of all parameters varies.

    Args:
        model: the model, loaded or a source.
        species: list the species as well (their amounts), except the
            species of an assignment rule, which a change cannot set.
        exclude: an id, ids, or a function which is true for an id, to leave out.
        exclude_zero: leave out a target whose reference is below `ZERO` in
            magnitude, which a relative change does not change.
        simulation: the simulation whose pre-initialization gives the
            references of `exclude_zero`.

    Returns:
        The ids, sorted, without the parameters added to the model.
    """
    loaded = _loaded(model)
    sbml_ids = loaded.sbml_ids()
    ids = list(sbml_ids.constant_parameters)
    if species:
        rules = loaded.symbols.assignment_rules
        ids.extend(sid for sid in sbml_ids.species if sid not in rules)
    excluded: Callable[[str], bool]
    if exclude is None:
        excluded = _nothing
    elif isinstance(exclude, str):
        excluded = {exclude}.__contains__
    elif isinstance(exclude, Collection):
        excluded = set(exclude).__contains__
    else:
        excluded = exclude
    # `sbml_ids` reads the SBML without the added parameters, so none is listed
    ids = sorted(sid for sid in ids if not excluded(sid))
    if exclude_zero:
        refs = references(loaded, ids, simulation)
        ids = [
            sid
            for sid in ids
            if abs(float(getattr(refs[sid], "magnitude", refs[sid]))) >= ZERO
        ]
    return ids
