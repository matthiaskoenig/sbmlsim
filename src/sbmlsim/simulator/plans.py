"""The plans of simulations and scans, compiled by sbmlsim-core.

Every engine runs plans which sbmlsim-core compiled: `compile_scan` writes
the request `scan/1` of a scan (the scan as `Scan.definition()` and the changes
of the models of a dimension of models), hands it with the compiled model of
every model of the scan to `sbmlsim_core.scan.compile_plans` and reads its
answer, the plans `plan/1`: per simulation and model the `Plan` (every time in
the time unit of the model, every quantity in the unit of its target, the
kinds of the targets, the changes merged into one event per time and the
output times), the values of the dimensions of values in the units of the
model and the times of the dimensions with `at` in its time unit. The
executor of the engine core runs a plan (`sbmlsim.simulator.executor_core`),
and so does a simulator of another engine which builds on the stable API,
e.g. sbmlsim-compare; a scan is planned and run by sbmlsim-core as a whole,
see `sbmlsim.simulator.scan_core`.

The model a plan is compiled against is the model of the engine as
sbmlsim-core describes it (`SBMLModel.planning_model`), so the units and the
symbols of a plan are the ones of the engine core for every engine. A
`Plan` holds numbers, strings and the symbols of the model, which the values
of a point, of a fit or of a subject replace with `Plan.with_values`, a step
on numbers in the units of the model which needs no compiler.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from sbmlsim.engine import UnsupportedModelError, core_module, import_core
from sbmlsim.model.symbols import ModelSymbols
from sbmlsim.simulation.definition import Simulation, _encode
from sbmlsim.simulation.scan import Scan
from sbmlsim.simulator.plan import Plan, model_units, number
from sbmlsim.units import UnitsInformation, host_units, sbml_unit_kinds

#: the contract of the request of a scan
CONTRACT = "scan/1"

#: the start of the message of an error of the simulation of a scan without
#: a dimension of simulations or of models, see `simulation_plan`
_OF_THE_SIMULATION = "The simulation: "


def jsonable(value: Any) -> Any:
    """Get a value as JSON types, the numbers as the planner reads them.

    A NaN is `None` and an infinity the string `"inf"` or `"-inf"`, which the
    planner reads as the numbers they are, also as the value of a change,
    where such a text is a number and no formula; the keys of a mapping keep their
    order, which is semantic in a request (the order of the
    pre-initialization, of the simulations of a dimension).

    Args:
        value: the value, numbers, strings, sequences, mappings and arrays.

    Returns:
        The value of JSON types.

    Raises:
        TypeError: for a value of another type.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        x = float(value)
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return x
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        # Most entries in an output grid are already finite JSON numbers.
        return [
            item if type(item) is float and math.isfinite(item) else jsonable(item)
            for item in value
        ]
    raise TypeError(f"No JSON type for {type(value).__name__}: {value!r}")


@functools.lru_cache(maxsize=32)
def _compiled(sbml: str) -> Any:
    """Compile an SBML with sbmlsim-core for its plans, once per SBML."""
    return import_core().compile_sbml(
        sbml_unit_kinds(sbml), optimize=False, parameter_jacobian=False
    )


def planning_model(sbml: str, label: str, engine: str | None = None) -> Any:
    """Compile an SBML with sbmlsim-core for its plans, once per SBML.

    The description of the compiled model is what `compile_plans` reads of a
    model: the kinds of its entities, which ones a change sets, their units
    and the unit of its time. The module is compiled without the optimizer,
    which changes nothing of the description, and is not loaded. The models
    are kept by their SBML alone, the label and the engine only name the
    model in a message.

    Args:
        sbml: the SBML of the model as its engine loads it, level 3, flat and
            with the added parameters.
        label: the name of the model in a message.
        engine: the engine whose runs need the plans, for a message, `None`
            for a model of no engine.

    Returns:
        The `CompiledModel` of the bindings.

    Raises:
        UnsupportedModelError: for a model sbmlsim-core cannot compile, which
            no engine runs then.
    """
    core = import_core()
    try:
        return _compiled(sbml)
    except core.CompileError as err:
        refused = (
            "sbmlsim-core, which compiles the plans of every engine, refuses the model"
        )
        message = (
            f"{refused} '{label}': {err}"
            if engine is None
            else f"{engine} cannot run the model '{label}': {refused}: {err}"
        )
        raise UnsupportedModelError(message) from err


class PlannedModel(Protocol):
    """A model plans are compiled against, e.g. an `SBMLModel` of any engine."""

    @property
    def symbols(self) -> ModelSymbols:
        """Get the symbols of the model, which a plan carries."""
        ...

    @property
    def uinfo(self) -> UnitsInformation:
        """Get the units of the model, which a plan is checked against."""
        ...

    @property
    def changes(self) -> Mapping[str, Any]:
        """Get the changes of the model, the defaults of its pre-initialization."""
        ...

    def planning_model(self) -> Any:
        """Get the model sbmlsim-core compiles the plans against, see `planning_model`."""
        ...


@dataclass(frozen=True)
class SBMLPlanned:
    """An SBML which plans are compiled against without loading it in an engine.

    Attributes:
        sbml: the SBML as an engine loads it, see `model_sbml.engine_sbml`.
        symbols: the symbols of the model.
        uinfo: the units of the model.
        label: the name of the model in a message.
        changes: the changes of the model.
    """

    sbml: str
    symbols: ModelSymbols
    uinfo: UnitsInformation
    label: str = "model"
    changes: Mapping[str, Any] = field(default_factory=dict)

    def planning_model(self) -> Any:
        """Get the model sbmlsim-core compiles the plans against."""
        return planning_model(self.sbml, self.label)


@dataclass(frozen=True)
class CompiledScan:
    """A scan compiled against its models, see the module.

    Attributes:
        plans: (index of the simulation, index of the model) -> its plan, in
            the order of the simulations and of the models.
        vectors: model -> dimension -> target -> the values of the dimension
            in the unit of the target in the model, none for a dimension of
            simulations or of models.
        at_times: plan -> dimension -> the time of its values in the time unit
            of the model, `None` for a dimension without `at`.
    """

    plans: dict[tuple[int, int], Plan]
    vectors: list[list[dict[str, np.ndarray]]]
    at_times: dict[tuple[int, int], list[float | None]]


def compile_scan(
    scan: Scan | Simulation,
    models: Sequence[PlannedModel],
    keys: Sequence[str] | None = None,
    *,
    model_changes: bool = True,
    include_unit_contract: bool = True,
) -> CompiledScan:
    """Compile every simulation of a scan against every one of its models.

    The changes of a model (`AbstractModel.changes`) are the defaults of the
    pre-initialization of every simulation of it, which the planner applies,
    see `changes_of_models`, unless `model_changes` is false.

    Args:
        scan: the scan, a simulation is a scan without dimensions.
        models: the model of the run, or the model of every key of the
            dimension of models in its order.
        keys: the keys of the dimension of models (`Dimension.models`) of
            `models`, `None` for the model of the run.
        model_changes: whether the changes of the models apply.
        include_unit_contract: record the units for checking a plan reused on
            another model. The planner converts input quantities in either case.

    Returns:
        The plans, the values and the times.

    Raises:
        ValueError: if a simulation, a value or a time does not fit a model,
            e.g. a target which is no target of a model or a quantity which
            cannot be converted into the unit of its target.
        UnsupportedModelError: for a model sbmlsim-core cannot compile.
    """
    scan = Scan.of(scan)
    request: dict[str, Any] = {
        "contract": CONTRACT,
        "scan": jsonable(scan.definition()),
    }
    if model_changes:
        request.update(changes_of_models(models, keys))
    text = json.dumps(with_host_units(request), allow_nan=False)
    if keys is None:
        answer = _compile(text, models[0].planning_model(), None)
    else:
        answer = _compile(
            text,
            None,
            {key: m.planning_model() for key, m in zip(keys, models, strict=True)},
        )
    index = {key: m for m, key in enumerate(keys or [None])}
    plans: dict[tuple[int, int], Plan] = {}
    at_times: dict[tuple[int, int], list[float | None]] = {}
    vectors: list[list[dict[str, np.ndarray]] | None] = [None] * len(models)
    for entry in answer:
        m = index[entry["model"]]
        key = (int(entry["simulation"]), m)
        model = models[m]
        plans[key] = Plan.from_dict(
            entry["plan"],
            model.symbols,
            model_units(model.uinfo) if include_unit_contract else None,
        )
        at_times[key] = [None if t is None else number(t) for t in entry["at"]]
        if vectors[m] is None:
            vectors[m] = [
                {item["target"]: _numbers(item["values"]) for item in of_dimension}
                for of_dimension in entry["values"]
            ]
    return CompiledScan(
        plans=plans,
        vectors=[v if v is not None else [] for v in vectors],
        at_times=at_times,
    )


def changes_of_models(
    models: Sequence[PlannedModel], keys: Sequence[str] | None = None
) -> dict[str, Any]:
    """Get the changes of the models of a request `scan/1`, as JSON types.

    The changes of a model (`AbstractModel.changes`) are the defaults of the
    pre-initialization of every simulation of it, which the planner applies
    (`Simulation.with_preinit_defaults`): `changes` of the model of the run,
    or `model_changes` of the model of every key of a dimension of models.
    A model without changes adds nothing.

    Args:
        models: the model of the run, or the model of every key of the
            dimension of models in its order.
        keys: the keys of the dimension of models, `None` for the model of
            the run.

    Returns:
        The fields of the request.
    """
    if keys is None:
        changes = models[0].changes
        return {"changes": _encoded(changes)} if changes else {}
    of_models = {
        key: _encoded(m.changes)
        for key, m in zip(keys, models, strict=True)
        if m.changes
    }
    return {"model_changes": of_models} if of_models else {}


def with_host_units(request: dict[str, Any]) -> dict[str, Any]:
    """Add the units sbmlsim defines which a request names (`units` of `scan/1`).

    The registry of the planner has the builtin units of pint which sbmlsim
    uses; a unit a model or a study defines in the registry of the package,
    e.g. the international unit of a substance (`define_unit`) or a unit
    definition of a model whose factor is no prefix (`UnitsInformation._define`,
    under a name the description `model/2` of the compiler does not have), is
    given with the request, see `sbmlsim.units.host_units`.

    Args:
        request: the request, changed in place.

    Returns:
        The request.
    """
    units = host_units(request)
    if units:
        request["units"] = units
    return request


def _encoded(changes: Mapping[str, Any]) -> dict[str, Any]:
    """Get changes as JSON types, a quantity as its value and unit."""
    return {target: jsonable(_encode(value)) for target, value in changes.items()}


def simulation_plan(
    model: PlannedModel,
    simulation: Simulation,
    *,
    model_changes: bool = True,
    include_unit_contract: bool = True,
) -> Plan:
    """Compile a simulation against a model, see `compile_scan`.

    A simulation on its own is no simulation of a scan, so the message of an
    error does not name it (`The simulation: ...` of the planner).

    Raises:
        ValueError: if the simulation does not fit the model.
        UnsupportedModelError: for a model sbmlsim-core cannot compile.
    """
    try:
        compiled = compile_scan(
            simulation,
            [model],
            model_changes=model_changes,
            include_unit_contract=include_unit_contract,
        )
    except ValueError as err:
        message = str(err)
        if not message.startswith(_OF_THE_SIMULATION):
            raise
        raise type(err)(message.removeprefix(_OF_THE_SIMULATION)) from err
    return compiled.plans[(0, 0)]


def planner() -> Any:
    """Get the planner of the bindings, the module `sbmlsim_core.scan`."""
    return core_module("scan")


def scan_error(err: Exception) -> Exception:
    """Get the error of sbmlsim of a `ScanError` of the planner.

    The failed point of a scan of `on_error="raise"` (the kind `point`) is the
    `ScanError` of `sbmlsim.simulator.simulator` with the labels and values of
    the point, a simulation the engine does not simulate (`unsupported`) an
    `UnsupportedModelError`, and a request which does not fit itself or its
    models (`request`, `units`) a `ValueError`. A point the wall clock deadline
    of the runtime interrupted names the deadline, see
    `sbmlsim.model.model_core.deadline_message`.
    """
    from sbmlsim.model import model_core
    from sbmlsim.simulator.simulator import ScanError

    kind = getattr(err, "kind", None)
    message = str(err)
    if kind == "point":
        # a wall clock deadline which fired names itself and what to do
        interrupted = model_core.deadline_message("a point of the scan", message)
        return ScanError(message if interrupted is None else interrupted)
    if kind == "unsupported":
        return UnsupportedModelError(message)
    return ValueError(message)


def _compile(
    request: str | dict[str, Any], model: Any, models: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """Get the plans of a request from sbmlsim-core, its errors the ones of sbmlsim."""
    scan = planner()
    try:
        return scan.compile_plans(
            request, model, models=None if models is None else dict(models)
        )
    except scan.ScanError as err:
        raise scan_error(err) from err


def _numbers(values: Sequence[Any]) -> np.ndarray:
    """Get the numbers of `plan/1` as an array, see `plan.number`."""
    return np.asarray([number(v) for v in values], dtype=float)
