"""The observables of a run, compiled against its models.

`compile_observables` orders the observables of a run by what they read,
checks every symbol against the model, derives the kind (a timecourse or a
value per simulation) and the unit of every observable and gives an
`ObservableGraph`: frozen, picklable and free of pint. A run without
observables has the graph of the selections of its model, each a timecourse
of its own name (`identity_graph`).

The planner of sbmlsim-core evaluates the observables of a scan of the
engine core (`sbmlsim.simulator.scan_core`); the graph gives the kinds and
the units of the outputs of a run without running it
(`sbmlsim.simulator.Simulator.output_units`) and the kind and the unit of an
observable of a fit (`sbmlsim.fit.optimization`).
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.result.scan import TIME
from sbmlsim.simulation.observables import (
    PK,
    Custom,
    Formula,
    Observable,
    ObservableKind,
)
from sbmlsim.simulator.formula import compile_formula, evaluate_reduced, reduce_formula
from sbmlsim.simulator.pk import compile_pk
from sbmlsim.simulator.plan import Plan
from sbmlsim.units import Quantity, UnitsInformation, replace_unit_ids, ureg

SCALAR = ObservableKind.SCALAR
TIMECOURSE = ObservableKind.TIMECOURSE


@dataclass(frozen=True)
class ObservableGraph:
    """The observables of a run, see the module.

    Attributes:
        selections: the selections of the model the observables the kept ones
            need read, and the kept selections, without `time`.
        kinds: the kind of every symbol and output: `time` and the selections
            are timecourses.
        units: the unit of every symbol and output, for a formula the declared
            unit if it has one (the values of `evaluate` are in it), else the
            derived one.
        keep: the outputs of the result, in order.
        outputs: every output: the ids of the formulas and customs and the
            parameters of the PK observables; the selections without
            observables.
    """

    selections: tuple[str, ...]
    kinds: dict[str, ObservableKind]
    units: dict[str, str]
    keep: tuple[str, ...]
    outputs: tuple[str, ...]

    @functools.cached_property
    def timecourses(self) -> tuple[str, ...]:
        """Get the kept timecourses, computed once."""
        return tuple(k for k in self.keep if self.kinds[k] is TIMECOURSE)

    @functools.cached_property
    def scalars(self) -> tuple[str, ...]:
        """Get the kept values per simulation, computed once."""
        return tuple(k for k in self.keep if self.kinds[k] is SCALAR)


def identity_graph(
    selections: Sequence[str],
    units: Mapping[str, str] | None = None,
    keep: Sequence[str] | None = None,
) -> ObservableGraph:
    """Get the graph of a run without observables.

    Every kept selection is a timecourse of its own name, and only the kept
    ones are selected.

    Args:
        selections: the selections, without `time`.
        units: the unit of the time and of every selection, `""` by default.
        keep: the selections of the result, every one by default.

    Returns:
        The graph.

    Raises:
        ValueError: if `keep` names no selection.
    """
    names = _keep(keep, tuple(dict.fromkeys(s for s in selections if s != TIME)), {})
    units = dict(units or {})
    return ObservableGraph(
        selections=names,
        kinds={TIME: TIMECOURSE, **dict.fromkeys(names, TIMECOURSE)},
        units={TIME: units.get(TIME, ""), **{s: units.get(s, "") for s in names}},
        keep=names,
        outputs=names,
    )


def compile_observables(
    observables: Sequence[Observable] | None,
    model: SBMLModel,
    *,
    keep: Sequence[str] | None = None,
    plans: Sequence[Plan] = (),
) -> ObservableGraph:
    """Compile the observables of a run against its first model, see the module.

    Args:
        observables: the observables; `None` or none for the selections of
            the model, see `identity_graph`.
        model: the loaded model, whose selections and units they read.
        keep: the outputs of the result, every output by default; the id of a
            PK observable keeps all its parameters, a selection of the model is
            kept as a timecourse of its own name next to the observables.
        plans: the plans of the run, each with the values of a point, whose
            dosing decides the parameters of the PK observables.

    Returns:
        The graph.

    Raises:
        TypeError: if the observables are no sequence of observables or `keep`
            is a string.
        ValueError: for two observables of one id; an id which is a selection
            of the model; a symbol which is neither an observable nor a
            selection; a cycle; a time of `at` which is a timecourse; a unit
            which cannot be derived without `unit=` or not be converted into
            it; a time of `at` which has not the time unit of the model; a
            formula which mixes units of one dimension at different scales; a
            PK observable which does not fit the model (see
            `compile_pk`); or a `keep` which names no output.

    A declared unit is the unit of the observable: the values are converted
    when the formula is evaluated and the observables which read it see them in
    that unit. A formula which adds units of one dimension at different scales
    is refused, but a comparison or a piecewise, which pint cannot evaluate, is
    not checked for mixed scales.
    """
    uinfo = model.uinfo
    time_unit = uinfo.get(TIME, "") or ""
    if not observables:
        selections = [s for s in model.selections or [] if s != TIME]
        units = {s: uinfo.get(s, "") or "" for s in selections}
        return identity_graph(selections, {TIME: time_unit, **units}, keep)
    if isinstance(observables, Observable):
        raise TypeError("The observables of a run are a sequence of observables.")
    definitions: dict[str, Observable] = {}
    for observable in observables:
        if not isinstance(observable, Observable):
            raise TypeError(f"{observable!r} is no observable (Formula, PK, Custom).")
        if observable.id in definitions:
            raise ValueError(f"Two observables have the id '{observable.id}'.")
        definitions[observable.id] = observable
    clash = sorted(name for name in definitions if model.has_selection(name))
    if clash:
        raise ValueError(
            f"The observable ids {clash} are selections of the model: an observable "
            f"and a selection share no name, choose other ids."
        )
    kinds: dict[str, ObservableKind] = {TIME: TIMECOURSE}
    units: dict[str, str] = {TIME: time_unit}
    selections: dict[str, None] = {}
    outputs: dict[str, tuple[str, ...]] = {}
    for name in _order(definitions):
        observable = definitions[name]
        for symbol in observable.reads:
            _resolve(
                symbol, name, model, definitions, outputs, kinds, units, selections
            )
        if isinstance(observable, Formula):
            kinds[name], units[name] = _compile_formula(
                observable, kinds, units, _declared_unit(observable.unit, uinfo, name)
            )
            outputs[name] = (name,)
        elif isinstance(observable, Custom):
            declared = _declared_unit(observable.unit, uinfo, name)
            kinds[name], units[name] = observable.kind, declared or ""
            outputs[name] = (name,)
        elif isinstance(observable, PK):
            pk_units = _compile_pk(observable, model, kinds, units, plans)
            for output, unit in pk_units.items():
                kinds[output], units[output] = SCALAR, unit
            outputs[name] = tuple(pk_units)
        else:
            raise TypeError(f"{observable!r} is no observable (Formula, PK, Custom).")
    kept_selections = _kept_selections(
        keep, [o for name in definitions for o in outputs[name]], model
    )
    for selection in kept_selections:
        kinds[selection] = TIMECOURSE
        units[selection] = uinfo.get(selection, "") or ""
        selections[selection] = None
    every = (*(o for name in definitions for o in outputs[name]), *kept_selections)
    kept = _keep(keep, every, outputs)
    needed = _needed(kept, definitions)
    read = {s for name in needed for s in definitions[name].reads}
    read.update(kept_selections)
    return ObservableGraph(
        selections=tuple(s for s in selections if s in read),
        kinds=kinds,
        units=units,
        keep=kept,
        outputs=every,
    )


def _owner(symbol: str, definitions: Mapping[str, Observable]) -> str | None:
    """Get the observable a symbol is an output of, `None` for a selection."""
    if symbol in definitions:
        return symbol
    head, dot, _ = symbol.partition(".")
    if dot and isinstance(definitions.get(head), PK):
        return head
    return None


def _order(definitions: Mapping[str, Observable]) -> list[str]:
    """Order the observables so that every one comes after what it reads.

    Raises:
        ValueError: if the observables read each other in a cycle.
    """
    order: list[str] = []
    state: dict[str, bool] = {}

    def visit(name: str, path: tuple[str, ...]) -> None:
        if state.get(name) is True:
            return
        if state.get(name) is False:
            cycle = (*path[path.index(name) :], name)
            raise ValueError(
                f"The observables read each other in a cycle: {' -> '.join(cycle)}."
            )
        state[name] = False
        for symbol in definitions[name].reads:
            owner = _owner(symbol, definitions)
            if owner is not None:
                visit(owner, (*path, name))
        state[name] = True
        order.append(name)

    for name in definitions:
        visit(name, ())
    return order


def _resolve(
    symbol: str,
    name: str,
    model: SBMLModel,
    definitions: Mapping[str, Observable],
    outputs: Mapping[str, tuple[str, ...]],
    kinds: dict[str, ObservableKind],
    units: dict[str, str],
    selections: dict[str, None],
) -> None:
    """Resolve a symbol an observable reads: an output or a selection.

    Raises:
        ValueError: if it is a parameter a PK observable does not give, or
            neither an observable nor a selection of the model.
    """
    if symbol in kinds:
        return
    owner = _owner(symbol, definitions)
    if owner is not None:
        raise ValueError(
            f"The observable '{name}' reads '{symbol}', which the PK observable "
            f"'{owner}' does not give: {list(outputs.get(owner, ()))}."
        )
    if not model.has_selection(symbol):
        raise ValueError(
            f"The observable '{name}' reads '{symbol}', which is neither an "
            f"observable nor a selection of the model."
        )
    kinds[symbol] = TIMECOURSE
    units[symbol] = model.uinfo.get(symbol, "") or ""
    selections[symbol] = None


def derive_unit(formula: str, units: Mapping[str, str]) -> str | None:
    """Derive the unit of a formula, `None` where pint cannot.

    The formula is applied to quantities of one in the units of its symbols;
    a symbol without a unit is dimensionless. A warning of pint, e.g. a unit
    which numpy strips, means that no unit can be derived.

    Args:
        formula: the formula, with the reductions of an observable.
        units: the unit of every symbol the formula reads, empty or `None`
            for a dimensionless one.

    Returns:
        The unit as pint writes it, `None` where it cannot be derived.
    """
    reduced = reduce_formula(formula)
    try:
        values = {
            symbol: ureg.Quantity(1.0, units[symbol] or "dimensionless")
            for symbol in reduced.symbols
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with np.errstate(all="ignore"):
                value = evaluate_reduced(formula, values)
    except Exception:
        return None
    if isinstance(value, Quantity):
        return str(value.units)
    try:
        float(value)
    except TypeError, ValueError:
        return None
    return "dimensionless"


def _symbol_quantities(symbols: Sequence[str], units: Mapping[str, str]) -> dict:
    """Get the quantities of one in the units of the symbols."""
    return {
        symbol: ureg.Quantity(1.0, units[symbol] or "dimensionless")
        for symbol in symbols
    }


def _mixes_scales(formula: str, units: Mapping[str, str]) -> bool:
    """Check whether a formula adds units of one dimension at different scales.

    The formula is evaluated on quantities of one in the units of its
    symbols and on plain ones; pint converts the unit of a sum, so a different
    magnitude means that the scales differ, e.g. `ng/ml - mg/l`. A formula
    which pint cannot evaluate, e.g. a comparison or a piecewise, is not
    checked.
    """
    symbols = reduce_formula(formula).symbols
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with np.errstate(all="ignore"):
                quantity = evaluate_reduced(formula, _symbol_quantities(symbols, units))
                plain = evaluate_reduced(formula, dict.fromkeys(symbols, 1.0))
        magnitude = quantity.magnitude if isinstance(quantity, Quantity) else quantity
        return not np.allclose(magnitude, plain, rtol=1e-9, atol=1e-12)
    except Exception:
        return False


def _time_units(formula: str, units: Mapping[str, str]) -> list[Any]:
    """Derive the values of the times of the `at` reductions of a formula.

    Returns:
        The times applied to quantities of one in the units of the
        symbols, in the order of the reductions; empty where pint cannot.
    """
    reduced = reduce_formula(formula)
    scope = _symbol_quantities(reduced.symbols, units)
    times: list[Any] = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with np.errstate(all="ignore"):
                for reduction in reduced.reductions:
                    x = compile_formula(reduction.arguments[0])
                    scope[reduction.symbol] = x.apply([scope[s] for s in x.symbols])
                    if reduction.function == "at":
                        when = compile_formula(reduction.arguments[1])
                        times.append(when.apply([scope[s] for s in when.symbols]))
    except Exception:
        return []
    return times


def _check_times(observable: Formula, units: Mapping[str, str]) -> None:
    """Check that the time of every `at` is a number or in the time unit.

    Raises:
        ValueError: if a time has another unit than the time of the model.
    """
    time_unit = units[TIME] or "dimensionless"
    for when in _time_units(observable.formula, units):
        if not isinstance(when, Quantity):
            continue
        try:
            factor = float(ureg.Quantity(1.0, when.units).to(time_unit).magnitude)
        except Exception:
            factor = None
        if factor is None or abs(factor - 1.0) > 1e-9:
            raise ValueError(
                f"The time of 'at' in the formula of the observable "
                f"'{observable.id}' has the unit '{when.units}', not the time unit "
                f"of the model '{units[TIME]}'; give a number or a time in the "
                f"time unit of the model."
            )


def _compile_formula(
    observable: Formula,
    kinds: Mapping[str, ObservableKind],
    units: Mapping[str, str],
    declared: str | None,
) -> tuple[ObservableKind, str]:
    """Compile a formula: its kind and its unit, which its derived one converts into.

    Returns:
        The kind and the unit of the observable: the declared one, else the
        derived one.

    Raises:
        ValueError: if a time of `at` is a timecourse or has no time unit, the
            formula mixes scales, or the unit cannot be derived without `unit=`
            or not be converted into it.
    """
    reduced = reduce_formula(observable.formula)
    for symbol in reduced.time_symbols:
        if kinds[symbol] is TIMECOURSE:
            raise ValueError(
                f"The time of 'at' in the formula of the observable "
                f"'{observable.id}' reads the timecourse '{symbol}'; it is a number "
                f"or a value per simulation."
            )
    _check_times(observable, units)
    if _mixes_scales(observable.formula, units):
        raise ValueError(
            f"The formula '{observable.formula}' of the observable '{observable.id}' "
            f"mixes units of different scale (e.g. ng/ml and mg/l); the values are "
            f"in the units of their symbols: declare one of them as a Formula with "
            f"unit=..., a factor in the formula does not convert it."
        )
    kind = (
        SCALAR if all(kinds[s] is SCALAR for s in reduced.outer_symbols) else TIMECOURSE
    )
    derived = derive_unit(observable.formula, units)
    if declared is None:
        if derived is None:
            raise ValueError(
                f"The unit of the formula '{observable.formula}' of the observable "
                f"'{observable.id}' cannot be derived, e.g. of a comparison or of "
                f"piecewise; give it as unit=."
            )
        return kind, derived
    unitless = all(not units[s] for s in reduced.symbols)
    if derived is None or (derived == "dimensionless" and unitless):
        return kind, declared
    try:
        ureg.Quantity(1.0, derived).to(declared)
    except Exception as err:
        raise ValueError(
            f"The formula of the observable '{observable.id}' has the unit "
            f"'{derived}', which cannot be converted into its unit "
            f"'{observable.unit}'."
        ) from err
    return kind, declared


def request_unit(unit: str | None, uinfo: UnitsInformation) -> str | None:
    """Get the declared unit of an observable as a request of sbmlsim-core carries it.

    A unit which is a unit id of the model is replaced by the name the
    registry of the host gives it (`psi_unit` of a model whose factor is no
    prefix is `psi_unit_5eb9ed9c`), which the request carries as a unit of the
    host (`sbmlsim.units.host_units`); every other unit is carried as it is
    declared, so the request of an observable in a unit of pint does not
    change (sbmlsim #753).

    Args:
        unit: the declared unit, `None` for an observable without one.
        uinfo: the units of the model the request is about.

    Returns:
        The unit the request carries, `None` without a declared unit.
    """
    if unit is None:
        return None
    resolved = replace_unit_ids(unit, uinfo.unit_ids)
    return str(ureg.Unit(resolved)) if resolved != unit else unit


def _declared_unit(unit: str | None, uinfo: UnitsInformation, name: str) -> str | None:
    """Resolve the declared unit of an observable in the units of the model.

    A declared unit is a unit of pint or a unit id of the model, which the
    model defines in the registry under a name of its own (`mypsi` of a model
    is `mypsi_5eb9ed9c`): a unit id is replaced by its expression, as the
    quantity of a model resolves it (`UnitsInformation.quantity`), so an
    observable is declared in the units its model is written in.

    Args:
        unit: the declared unit, `None` for an observable without one.
        uinfo: the units of the model, with its unit ids.
        name: the id of the observable, for the error.

    Returns:
        The unit as the registry names it, `None` without a declared unit.

    Raises:
        ValueError: if it is neither a unit of pint nor a unit id of the model.
    """
    if unit is None:
        return None
    try:
        return str(ureg.Unit(replace_unit_ids(unit, uinfo.unit_ids)))
    except Exception as err:
        raise ValueError(
            f"The unit '{unit}' of the observable '{name}' is no unit of pint and "
            f"no unit id of its model: {err}"
        ) from err


def _compile_pk(
    observable: PK,
    model: SBMLModel,
    kinds: Mapping[str, ObservableKind],
    units: Mapping[str, str],
    plans: Sequence[Plan],
) -> dict[str, str]:
    """Compile a PK observable against the model, see `compile_pk`.

    Returns:
        The unit of each of its outputs.

    Raises:
        ValueError: if its timecourse is a value per simulation, the dose is no
            target of the model, or `compile_pk` raises.
    """
    if kinds[observable.selection] is not TIMECOURSE:
        raise ValueError(
            f"The PK observable '{observable.id}' analyses '{observable.selection}', "
            f"which is a value per simulation, not a timecourse."
        )
    dose_unit = None
    if isinstance(observable.dose, str):
        if not model.has_selection(observable.dose):
            raise ValueError(
                f"The dose '{observable.dose}' of the observable '{observable.id}' is "
                f"no target of the model."
            )
        dose_unit = model.uinfo.get(observable.dose, "") or ""
    return compile_pk(
        observable,
        unit=units[observable.selection],
        time_unit=units[TIME],
        dose_unit=dose_unit,
        plans=plans,
    )


def _keep(
    keep: Sequence[str] | None,
    outputs: Sequence[str],
    groups: Mapping[str, Sequence[str]],
) -> tuple[str, ...]:
    """Get the kept outputs; a group, the id of a PK observable, keeps all of its.

    Raises:
        TypeError: if `keep` is a string.
        ValueError: if `keep` names no output or keeps nothing.
    """
    if keep is None:
        return tuple(outputs)
    if isinstance(keep, str):
        raise TypeError(f"'keep' is a sequence of ids, not the string {keep!r}.")
    kept: dict[str, None] = {}
    for key in keep:
        names = groups.get(key) or ([key] if key in outputs else None)
        if names is None:
            raise ValueError(
                f"'keep' names '{key}', which is neither an observable of the run "
                f"nor a selection of the model: {list(outputs)}."
            )
        kept.update(dict.fromkeys(names))
    if not kept:
        raise ValueError("'keep' keeps nothing; name at least one observable.")
    return tuple(kept)


def _kept_selections(
    keep: Sequence[str] | None,
    outputs: Sequence[str],
    model: SBMLModel,
) -> tuple[str, ...]:
    """Get the selections of the model which `keep` names next to the observables.

    A kept selection is an output of the graph, a timecourse of its own name,
    as in a run without observables; an observable shares no name with a
    selection, so the name is unambiguous.
    """
    if keep is None or isinstance(keep, str):
        return ()
    return tuple(
        dict.fromkeys(
            k for k in keep if k not in outputs and k != TIME and model.has_selection(k)
        )
    )


def _needed(kept: Sequence[str], definitions: Mapping[str, Observable]) -> set[str]:
    """Get the observables the kept outputs need, the kept ones among them."""
    needed: set[str] = set()
    stack = [owner for k in kept if (owner := _owner(k, definitions)) is not None]
    while stack:
        name = stack.pop()
        if name in needed:
            continue
        needed.add(name)
        stack.extend(
            owner
            for symbol in definitions[name].reads
            if (owner := _owner(symbol, definitions)) is not None
        )
    return needed
