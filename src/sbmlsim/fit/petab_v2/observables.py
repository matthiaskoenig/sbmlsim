"""The observables of the experiments of a fit in the math of PEtab.

The y of a fit mapping is a selection of its model, an observable model, or
an observable of its experiment (`sbmlsim.simulation.observables`), which
sbmlsim evaluates on the simulation. PEtab has no observables of an
experiment: an observable of PEtab is a formula of the entities of the model
at a time. A `Formula` of selections and of other such formulas is written as
its formula, with every observable it reads replaced by its own formula and
with the factor which converts the unit of the formula into the unit the
observable declares, i.e. the values sbmlsim compares. A formula which
reduces over the time (`max`, `min`, `mean`, `at`), a parameter of a `PK`
observable and a `Custom` observable have no such formula, the gap
`experiment-observable` of `sbmlsim.fit.petab_v2.gaps`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import sympy as sp

from sbmlsim.fit.petab_v2.symbols import formula_of_selections
from sbmlsim.simulation.observables import Formula, Observable
from sbmlsim.simulator.formula import reduce_formula
from sbmlsim.simulator.observables import compile_observables, derive_unit
from sbmlsim.units import ureg

if TYPE_CHECKING:
    from sbmlsim.fit.optimization import OptimizationProblem
    from sbmlsim.model.model_sbml import SBMLModel


def experiment_observables(
    problem: OptimizationProblem, k: int
) -> dict[str, Observable]:
    """Get the observables of the experiment the y of a fit mapping needs.

    Args:
        problem: the initialized problem.
        k: index of the fit mapping.

    Returns:
        The observable of the y and the observables it reads, by their id;
        empty for a y which is no observable of the experiment, i.e. a
        selection of the model or an observable model.
    """
    if not problem._observed[k]:
        return {}
    experiment = problem.runner_initialized.experiments[problem.experiment_keys[k]]
    needed = experiment._needed_observables([problem.yid_observable[k]])
    return {observable.id: observable for observable in needed}


def inexpressible(observables: Mapping[str, Observable]) -> list[str]:
    """Get the observables of an experiment which have no formula of PEtab.

    Args:
        observables: the observables of the y of a fit mapping, see
            `experiment_observables`.

    Returns:
        The ids of the observables which are no `Formula` or which reduce
        over the time, in their order; empty if the y has a formula of PEtab.
    """
    return [
        oid
        for oid, observable in observables.items()
        if not isinstance(observable, Formula)
        or reduce_formula(observable.formula).reductions
    ]


def _unit_factor(observable: Formula, units: Mapping[str, str]) -> float:
    """Get the factor which converts the unit of a formula into its declared unit.

    It is the conversion of `sbmlsim.simulator.observables`: a formula
    without a declared unit, whose unit cannot be derived or which is a
    number of dimensionless symbols is not converted.

    Args:
        observable: the formula.
        units: the unit of every observable and selection, see
            `ObservableGraph.units`.

    Returns:
        The factor, `1.0` for a formula which is not converted.
    """
    if observable.unit is None:
        return 1.0
    derived = derive_unit(observable.formula, units)
    unitless = all(not units[s] for s in reduce_formula(observable.formula).symbols)
    if derived is None or (derived == "dimensionless" and unitless):
        return 1.0
    return float(ureg.Quantity(1.0, derived).to(units[observable.id]).magnitude)


def experiment_formula(
    y: str,
    observables: Mapping[str, Observable],
    model: SBMLModel,
    sbml_model: Any = None,
) -> str:
    """Get the formula of PEtab of an observable of an experiment.

    Args:
        y: the id of the observable, the y of a fit mapping.
        observables: the observable and the observables it reads, see
            `experiment_observables`.
        model: the model of the fit mapping, for the units of its selections.
        sbml_model: inspected SBML model of the problem, for the math of the
            selections, see `sbmlsim.fit.petab_v2.symbols`.

    Returns:
        The math of PEtab of the observable, in the unit it declares.

    Raises:
        ValueError: if an observable it reads has no formula of PEtab, see
            `inexpressible`.
    """
    from sbmlsim.fit.petab_v2._authoring import petab_math_str, sympify_petab

    missing = inexpressible(observables)
    if missing:
        raise ValueError(
            f"The observable '{y}' of the experiment reads the observables "
            f"{missing}, which reduce over the time or are no formula, PEtab has "
            f"no formula of them."
        )
    units = compile_observables(list(observables.values()), model, keep=[y]).units
    expressions: dict[str, sp.Expr] = {}

    def expression(oid: str) -> sp.Expr:
        if oid not in expressions:
            observable = observables[oid]
            assert isinstance(observable, Formula)
            expr = cast(
                sp.Expr,
                sympify_petab(formula_of_selections(observable.formula, sbml_model)),
            )
            pairs: list[tuple[sp.Basic, sp.Basic]] = [
                (sp.Symbol(symbol), expression(symbol))
                for symbol in reduce_formula(observable.formula).symbols
                if symbol in observables
            ]
            if pairs:
                expr = cast(sp.Expr, expr.subs(pairs, simultaneous=True))
            factor = _unit_factor(observable, units)
            expressions[oid] = expr if factor == 1.0 else sp.Float(factor) * expr
        return expressions[oid]

    return petab_math_str(expression(y))
