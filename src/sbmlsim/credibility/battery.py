"""The battery of the checks of a model: its variants, not its predictions.

The verification of the predictions (`sbmlsim.credibility.verification`) asks
whether the numbers a context of use is decided on are the solution of the
model. The battery asks whether the model itself is sound, independent of any
data: every variant of the project (`sbmlsim.project.Project.variants`) is
simulated with the engine core (sbmlsim-core) from its initial state, without
a change and with the cases of the battery hook of the project, and the
results are checked against what every model must fulfil (`BATTERY_CHECKS`):

- `non_negativity`: no species becomes negative beyond the floor of the
  integrator in any simulation.
- `steady_state`: without a change every state but the accumulating ones
  (`accumulating_states`, the sinks which nothing drains) stays at its start
  (`BatterySettings.steady_limit`): the model starts at its steady state. A
  model which is not meant to, e.g. a decay or an oscillator, does not; the
  check runs only when the settings say the model starts at its steady state
  (`BatterySettings.steady_state`, off by default) and is not applicable
  otherwise.
- `plausibility`: the initial state has finite values and positive
  compartments, and no value of an adopted fit lies at a bound of its fit
  (`BatterySettings.bound_margin`).
- `rebuild`: the factory of the project builds the models again
  (`sbmlsim.project.Project.create_models` into a temporary directory),
  equal to the package but for the dates of the model history
  (`sbmlsim.project.Project.changed_outputs`).

The check `cross_simulator`, which compared the results of roadrunner with
the ones of the other engines of sbmlsim, is retired since the battery runs on
the engine core (sbmlsim 0.60, `sbmlsim.credibility.verification.RETIRED_CHECKS`):
the settings `cross_simulator`, `engines` and `compile_timeout` of
`BatterySettings`, the field `cross_simulator` of `BatteryCase`, the option
`cross_simulator` of `run_battery` and the id in `BatteryHook.order` are
accepted for one release with a `DeprecationWarning` and ignored. The
comparison of the engines is sbmlsim-compare's (`sbmlsim.engine.COMPARE`).

A domain adds its simulations and checks with a `BatteryHook`, which the
project registers (`sbmlsim.project.CredibilitySettings.battery`): what it
reads from a variant (`BatteryHook.read`), the SBML the battery simulates
instead of the file (`BatteryHook.sbml`, e.g. with parameters which integrate
the flows of the reactions), further selections, the cases of its changes, e.g.
a dose of every route (`BatteryCase`), and further checks on the simulations
of every variant (`BatteryHook.contribute`, `BatteryRun`), which it registers
(`sbmlsim.credibility.verification.register_check`), with sections of plain
data in the record of the battery (`Battery.sections`) which the report shows
(`BatteryHook.report_html`, `BatteryHook.report_tables`). The settings are
the ones of the hook (`BatteryHook.settings`), else the defaults, with the
settings of the project over them
(`sbmlsim.project.CredibilitySettings.battery_settings`, see
`battery_settings_of`), so a project without a hook sets its horizon or its
tolerances as well. A check without what it needs is not
applicable and assesses nothing. A hook also says which generic check does
not apply to which variant (`BatteryHook.not_applicable`, e.g. no steady
state for a model of another kind than the others): the check runs on the
other variants and its statement names the variants left out with their
reason, and when it leaves out every variant the check is not applicable and
its statement gives the reasons per variant. The tables of the hook are
written whether or not the battery ran (`BatteryHook.report_tables`).
"""

from __future__ import annotations

import dataclasses
import logging
import math
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, Self

import numpy as np

from sbmlsim.credibility.verification import (
    BATTERY_CHECKS,
    LISTED_ISSUES,
    NON_NEGATIVITY,
    PLAUSIBILITY,
    REBUILD,
    RETIRED_CHECKS,
    SCALE_FLOOR,
    STEADY_STATE,
    Check,
    check_of,
    retired_option,
)

if TYPE_CHECKING:
    import libsbml
    import pandas as pd

    from sbmlsim.model import SBMLModel
    from sbmlsim.project import Project
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import Simulator

__all__ = [
    "ABSOLUTE_TOLERANCE",
    "BOUND_MARGIN",
    "HORIZON",
    "RELATIVE_TOLERANCE",
    "STEADY_LIMIT",
    "STEPS",
    "Battery",
    "BatteryBuild",
    "BatteryCase",
    "BatteryCollector",
    "BatteryContribution",
    "BatteryHook",
    "BatteryResult",
    "BatteryRun",
    "BatterySettings",
    "BatteryStatus",
    "accumulating_states",
    "battery_settings",
    "battery_settings_of",
    "math_names",
    "not_applicable_result",
    "read_build",
    "run_battery",
]

logger = logging.getLogger(__name__)

#: the end of every simulation by default, in the time of the model
HORIZON: Final = 100.0
#: the intervals of the grid of the results by default
STEPS: Final = 100
#: the relative tolerance of the simulations of the battery
RELATIVE_TOLERANCE: Final = 1e-10
#: the absolute tolerance of the simulations of the battery, also the floor of
#: a value which is zero
ABSOLUTE_TOLERANCE: Final = 1e-16
#: the largest change of a state without a change relative to its start
STEADY_LIMIT: Final = 1e-6
#: the share of the range of a bound (in the scale of the fit) within which a
#: fitted value lies at the bound
BOUND_MARGIN: Final = 1e-3

#: the settings of the retired check `cross_simulator`, accepted for one release
#: and ignored, see `BatterySettings`
RETIRED_SETTINGS: Final = ("cross_simulator", "engines", "compile_timeout")


@unique
class BatteryStatus(StrEnum):
    """The result of a check of the battery."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, kw_only=True)
class BatteryResult:
    """The result of a check of the battery over the variants of a model.

    Attributes:
        check: the check.
        status: whether it passed, failed or was not applicable.
        cases: what was checked, e.g. the species of the non-negativity over
            the variants.
        largest: the largest relative deviation of the check, `NaN` for a
            check without one.
        at: where the largest deviation is, e.g. `default: S1`.
        problems: what failed, a line each.
        statement: what was checked in words, the reason for a check which
            is not applicable.
    """

    check: Check
    status: BatteryStatus
    cases: int
    largest: float
    at: str
    problems: tuple[str, ...]
    statement: str

    @property
    def passed(self) -> bool | None:
        """Get whether the check passed, `None` if it was not applicable."""
        if self.status is BatteryStatus.NOT_APPLICABLE:
            return None
        return self.status is BatteryStatus.PASSED

    def to_dict(self) -> dict[str, object]:
        """Get the result as plain data, `NaN` as `None`.

        The record names the label and the factor of the check, so a check of
        a hook is read without its module.
        """
        return {
            "check": self.check.id,
            "label": self.check.label,
            "factor": self.check.factor,
            "status": self.status.value,
            "cases": self.cases,
            "largest": None if math.isnan(self.largest) else self.largest,
            "at": self.at,
            "problems": list(self.problems),
            "statement": self.statement,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Get the result from plain data, `None` as `NaN`.

        A record of pkpdsim 0.19 has neither the label nor the factor of its
        checks, see `sbmlsim.credibility.verification.check_of`.
        """
        largest = data["largest"]
        return cls(
            check=check_of(data["check"], data.get("factor"), data.get("label")),
            status=BatteryStatus(data["status"]),
            cases=int(data["cases"]),
            largest=math.nan if largest is None else float(largest),
            at=data["at"],
            problems=tuple(data["problems"]),
            statement=data["statement"],
        )


@dataclass(frozen=True, kw_only=True)
class Battery:
    """The results of the battery of a model.

    Attributes:
        results: the result of every check, the generic ones and the ones of
            the hook, in the order of the report.
        sections: the sections of the hook, plain data by their name, e.g.
            the fates of the doses of a PBPK model; a record of pkpdsim 0.19
            has its fates as the section `fates`.
        settings: the settings of the simulations in words.
    """

    results: tuple[BatteryResult, ...]
    sections: Mapping[str, Any]
    settings: str

    def result(self, check: Check | str) -> BatteryResult:
        """Get the result of a check.

        Args:
            check: the check or its id.

        Returns:
            The result.

        Raises:
            KeyError: if the battery has no result of the check.
        """
        check_id = str(check)
        for result in self.results:
            if result.check.id == check_id:
                return result
        raise KeyError(f"The battery has no result of the check '{check_id}'.")

    @property
    def failed(self) -> list[BatteryResult]:
        """Get the checks which failed."""
        return [r for r in self.results if r.status is BatteryStatus.FAILED]

    def to_dict(self) -> dict[str, object]:
        """Get the battery as plain data."""
        return {
            "results": [r.to_dict() for r in self.results],
            "sections": dict(self.sections),
            "settings": self.settings,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Get the battery from plain data.

        A record of pkpdsim 0.19 has its sections as fields of their own,
        `fates`, which are read as the sections.
        """
        sections = (
            dict(data["sections"])
            if "sections" in data
            else {k: v for k, v in data.items() if k not in ("results", "settings")}
        )
        return cls(
            results=tuple(BatteryResult.from_dict(r) for r in data["results"]),
            sections=sections,
            settings=data["settings"],
        )


@dataclass(frozen=True, kw_only=True)
class BatterySettings:
    """The settings of the simulations of the battery.

    Attributes:
        horizon: the end of every simulation in the time of the model.
        steps: the intervals of the grid of the results.
        relative_tolerance: the relative tolerance of every simulation.
        absolute_tolerance: the absolute tolerance, also the floor of a value
            which is zero.
        steady_limit: the largest change of a state without a change relative
            to its start.
        bound_margin: the share of the range of a bound (in the scale of the
            fit) within which a fitted value lies at the bound.
        steady_state: whether the model starts at its steady state, so the
            check `steady_state` runs; it is not applicable without, e.g. for
            a decay or an oscillator.
        cross_simulator: deprecated and ignored, the settings of the retired
            check `cross_simulator` (`RETIRED_SETTINGS`), no attributes.
        engines: deprecated and ignored, see `cross_simulator`.
        compile_timeout: deprecated and ignored, see `cross_simulator`.
    """

    horizon: float = HORIZON
    steps: int = STEPS
    relative_tolerance: float = RELATIVE_TOLERANCE
    absolute_tolerance: float = ABSOLUTE_TOLERANCE
    steady_limit: float = STEADY_LIMIT
    bound_margin: float = BOUND_MARGIN
    steady_state: bool = False
    cross_simulator: InitVar[bool | None] = None
    engines: InitVar[Sequence[str] | None] = None
    compile_timeout: InitVar[float | None] = None

    def __post_init__(
        self,
        cross_simulator: bool | None,
        engines: Sequence[str] | None,
        compile_timeout: float | None,
    ) -> None:
        """Check the settings, warn of the settings of the retired check.

        Raises:
            ValueError: for a horizon, a tolerance or a limit which is not
                positive and fewer than one step.
        """
        given = (cross_simulator, engines, compile_timeout)
        for name, value in zip(RETIRED_SETTINGS, given, strict=True):
            if value is not None:
                # the caller of the generated `__init__`
                retired_option(name, "BatterySettings", stacklevel=4)
        for name in (
            "horizon",
            "relative_tolerance",
            "absolute_tolerance",
            "steady_limit",
            "bound_margin",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(
                    f"The {name} of the battery is positive, not {getattr(self, name)}."
                )
        if self.steps < 1:
            raise ValueError(f"The battery needs a step, not {self.steps}.")

    @property
    def times(self) -> np.ndarray:
        """Get the times of the grid of the results."""
        return np.linspace(0.0, self.horizon, self.steps + 1)


def battery_settings_of(project: Project, hook: BatteryHook | None) -> BatterySettings:
    """Get the settings of the battery of a project.

    The settings of the hook, the defaults without one, with the settings of
    the project over them (`sbmlsim.project.CredibilitySettings.battery_settings`).

    Args:
        project: the project.
        hook: its battery hook.

    Returns:
        The settings.

    Raises:
        ValueError: for a setting of the project which the battery does not
            have or which is not valid.
    """
    settings = BatterySettings() if hook is None else hook.settings()
    overrides = dict(project.credibility_settings.battery_settings)
    known = {f.name for f in dataclasses.fields(BatterySettings)} | set(
        RETIRED_SETTINGS
    )
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(
            f"The battery settings of the project '{project.name}' have "
            f"{unknown}, which are no settings of the battery: {sorted(known)}."
        )
    return dataclasses.replace(settings, **overrides)


@dataclass(frozen=True, kw_only=True)
class BatteryCase:
    """A simulation of the battery with changes, e.g. a dose.

    Attributes:
        name: the name of the case, unique per variant, e.g. `IVDOSE_d`.
        changes: the changes by their time in the time of the model, the
            value of every id at that time; times on the grid of the battery.
        added: the ids whose change is added to their value instead of setting
            it, e.g. the state of a dose.
        cross_simulator: deprecated and ignored, the check `cross_simulator`
            is retired; no attribute.
    """

    name: str
    changes: Mapping[float, Mapping[str, float]]
    added: frozenset[str] = frozenset()
    cross_simulator: InitVar[bool | None] = None

    def __post_init__(self, cross_simulator: bool | None) -> None:
        """Warn of the field of the retired check `cross_simulator`."""
        if cross_simulator is not None:
            retired_option("cross_simulator", "BatteryCase", stacklevel=4)


@dataclass(frozen=True, kw_only=True)
class BatteryBuild:
    """What the battery reads from a variant of a model.

    Attributes:
        variant: the name of the variant, e.g. `default`.
        path: the SBML file.
        sbml: the SBML the battery simulates, the file or the one of the hook.
        species: the species which are states (not constant, no boundary
            condition, no assignment rule), selected as their amounts.
        states: the parameters and compartments with a rate rule.
        accumulating: the states which nothing drains, see
            `accumulating_states`.
        selections: the further selections of the hook.
        cases: the cases of the hook.
        data: what the hook read from the variant (`BatteryHook.read`).
    """

    variant: str
    path: Path
    sbml: str
    species: tuple[str, ...]
    states: tuple[str, ...]
    accumulating: frozenset[str]
    selections: tuple[str, ...] = ()
    cases: tuple[BatteryCase, ...] = ()
    data: object = None

    @property
    def columns(self) -> list[str]:
        """Get the columns of the results: the states, the species first, and the selections of the hook."""
        return list(dict.fromkeys([*self.species, *self.states, *self.selections]))


def math_names(ast: libsbml.ASTNode | None) -> set[str]:
    """Get the names a formula of a model reads.

    Args:
        ast: the formula, `None` for none.

    Returns:
        The names of the formula (`AST_NAME`), not the time.
    """
    import libsbml

    found: set[str] = set()
    stack = [] if ast is None else [ast]
    while stack:
        node = stack.pop()
        if node.getType() == libsbml.AST_NAME:
            found.add(node.getName())
        stack.extend(node.getChild(k) for k in range(node.getNumChildren()))
    return found


def accumulating_states(model: libsbml.Model) -> tuple[str, ...]:
    """Get the states of a parsed model which nothing drains, sorted.

    A state of a rate rule or a species a reaction produces and none consumes
    accumulates when no rate (of a rate rule or a reaction) reads it, also
    through the assignment rules and the compartments of the species read: a
    sink, e.g. the amount in the urine, which grows from its start without a
    change.

    Args:
        model: the model.

    Returns:
        The ids of the accumulating states.
    """
    assigned: dict[str, set[str]] = {}
    rated: dict[str, set[str]] = {}
    for rule in model.getListOfRules():
        if rule.isAssignment():
            assigned[rule.getVariable()] = math_names(rule.getMath())
        elif rule.isRate():
            rated[rule.getVariable()] = math_names(rule.getMath())
    read = set().union(*rated.values())
    consumed: set[str] = set()
    changed: set[str] = set()
    for reaction in model.getListOfReactions():
        law = reaction.getKineticLaw()
        if law is not None:
            local = {p.getId() for p in law.getListOfLocalParameters()}
            read |= math_names(law.getMath()) - local
        consumed |= {r.getSpecies() for r in reaction.getListOfReactants()}
        changed |= {r.getSpecies() for r in reaction.getListOfProducts()}
    # what the rates read through the assignment rules, and the compartments of
    # the species they read
    compartments = {s.getId(): s.getCompartment() for s in model.getListOfSpecies()}
    stack = list(read)
    while stack:
        sid = stack.pop()
        for further in (assigned.get(sid, set()) | {compartments.get(sid, "")}) - read:
            if further:
                read.add(further)
                stack.append(further)
    states = set(rated) | (changed - consumed)
    return tuple(sorted(states - read - consumed))


def read_build(
    variant: str, path: Path, hook: BatteryHook | None = None
) -> BatteryBuild:
    """Read a variant of a model for the battery.

    Args:
        variant: the name of the variant.
        path: its SBML file.
        hook: the battery hook of the project, which reads the variant first
            and may give the SBML, further selections and cases.

    Returns:
        The variant with the SBML the battery simulates.
    """
    import libsbml

    data = None if hook is None else hook.read(variant, path)
    sbml = None if hook is None else hook.sbml(data)
    if sbml is None:
        sbml = path.read_text(encoding="utf-8")
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml)
    model: libsbml.Model = doc.getModel()
    assigned = {r.getVariable() for r in model.getListOfRules() if r.isAssignment()}
    species = tuple(
        sp.getId()
        for sp in model.getListOfSpecies()
        if not sp.getConstant()
        and not sp.getBoundaryCondition()
        and sp.getId() not in assigned
    )
    sized = {p.getId() for p in model.getListOfParameters()} | {
        c.getId() for c in model.getListOfCompartments()
    }
    states = tuple(
        rule.getVariable()
        for rule in model.getListOfRules()
        if rule.isRate() and rule.getVariable() in sized
    )
    return BatteryBuild(
        variant=variant,
        path=path,
        sbml=sbml,
        species=species,
        states=states,
        accumulating=frozenset(accumulating_states(model)),
        selections=() if hook is None else tuple(hook.selections(data)),
        cases=() if hook is None else tuple(hook.cases(data)),
        data=data,
    )


class BatteryRun:
    """The simulations of a variant with the engine core on the grid of the battery.

    Attributes:
        build: the variant.
        settings: the settings of the battery.
        simulator: the simulator of the engine core with the tolerances of the
            battery.
        model: the variant loaded in the engine core.
        columns: the selections of the results without the time, see
            `BatteryBuild.columns`.
        index: the column of every selection.
        compartments: the compartments of the variant, in the order of the
            model, of a hierarchical variant the ones of its flattened model.
        floating: the species of the variant without a boundary condition, in
            the order of the model, of the flattened model.
        values: the value of every global parameter in the initial state, of
            the flattened model.
        zero: the simulation without a change.
        cases: the simulation of every case of the hook, by its name.
    """

    def __init__(self, build: BatteryBuild, settings: BatterySettings) -> None:
        """Load a variant in the engine core with the tolerances of the battery.

        Args:
            build: the variant.
            settings: the settings of the battery.
        """
        import libsbml

        from sbmlsim.engine import Engine
        from sbmlsim.model import AbstractModel
        from sbmlsim.simulator import Simulator

        start = time.perf_counter()
        self.build = build
        self.settings = settings
        self.columns = build.columns
        self.index = {sid: k for k, sid in enumerate(self.columns)}
        self.simulator: Simulator = Simulator(
            n_workers=1,
            engine=Engine.CORE,
            relative_tolerance=settings.relative_tolerance,
            absolute_tolerance=settings.absolute_tolerance,
        )
        self.model: SBMLModel = self.simulator.load(
            AbstractModel(
                build.sbml,
                base_path=build.path.parent,
                selections=["time", *self.columns],
            )
        )
        # the entities of the model the engine loaded, the flattened model of a
        # hierarchical variant with the ids of its submodels, e.g. `sub__k`
        doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(self.model.sbml)
        model: libsbml.Model = doc.getModel()
        self.compartments: tuple[str, ...] = tuple(
            c.getId() for c in model.getListOfCompartments()
        )
        self.floating: tuple[str, ...] = tuple(
            sp.getId()
            for sp in model.getListOfSpecies()
            if not sp.getBoundaryCondition()
        )
        self.values = {
            p.getId(): float(self.model.value(p.getId()))
            for p in model.getListOfParameters()
        }
        logger.info(
            "Load the %s variant '%s' in %.1f s",
            build.variant,
            build.path.name,
            time.perf_counter() - start,
        )
        self.zero = self.run(BatteryCase(name="without a change", changes={}))
        self.cases = {case.name: self.run(case) for case in build.cases}
        logger.info(
            "Simulate the %s variant '%s' in %.1f s",
            build.variant,
            build.path.name,
            time.perf_counter() - start,
        )

    def run(self, case: BatteryCase) -> np.ndarray:
        """Simulate from the initial state with the changes of a case.

        An id of `BatteryCase.added` is increased by its change, any other id
        set to it. The row of a change time is the state before the change,
        except at 0.

        Args:
            case: the case.

        Returns:
            The results on the grid, `steps + 1` rows of the columns.

        Raises:
            ValueError: for a change at a time which is no time of the grid
                before the horizon.
        """
        horizon = self.settings.horizon
        step = horizon / self.settings.steps
        for at in case.changes:
            k = at / step
            if not (0.0 <= at < horizon) or not math.isclose(
                k, round(k), rel_tol=0.0, abs_tol=1e-9 * max(1.0, abs(k))
            ):
                raise ValueError(
                    f"The case '{case.name}' changes the model at {at:g}, which "
                    f"is no time of the grid of the battery before its horizon "
                    f"{horizon:g}, a multiple of {step:g}."
                )
        result = self.simulator.simulate(self.model, _simulation(case, self.settings))
        # the output at the time of a change after the start is two rows, the
        # state before the change and the state after it: the first is kept
        _, first = np.unique(np.asarray(result["time"], dtype=float), return_index=True)
        rows = np.sort(first)
        if not self.columns:
            return np.empty((len(rows), 0))
        values = np.column_stack(
            [np.asarray(result[sid], dtype=float) for sid in self.columns]
        )
        return values[rows]

    def column(self, result: np.ndarray, sid: str) -> np.ndarray:
        """Get the values of a selection over the grid.

        Args:
            result: a simulation of the variant.
            sid: the selection.

        Returns:
            Its values.
        """
        return result[:, self.index[sid]]

    def results(self) -> list[tuple[str, np.ndarray]]:
        """Get every simulation by its name, the one without a change first."""
        return [("without a change", self.zero), *self.cases.items()]

    def scales(self, ids: Sequence[str]) -> np.ndarray:
        """Get the largest absolute value of ids over the simulations.

        Args:
            ids: the selections.

        Returns:
            The largest absolute value of every id.
        """
        columns = [self.index[sid] for sid in ids]
        return np.max(
            np.abs(np.vstack([result[:, columns] for _, result in self.results()])),
            axis=0,
            initial=0.0,
        )


@dataclass
class BatteryCollector:
    """The cases and problems of a check over the variants.

    Attributes:
        cases: what was checked.
        largest: the largest relative deviation, `NaN` without one.
        at: where the largest deviation is.
        problems: what failed, a line each.
    """

    cases: int = 0
    largest: float = math.nan
    at: str = ""
    problems: list[str] = dataclasses.field(default_factory=list)

    def deviation(self, value: float, at: str) -> None:
        """Record a deviation, the largest one is kept, where only above zero.

        Args:
            value: the relative deviation.
            at: where it is.
        """
        if math.isnan(self.largest) or value > self.largest:
            self.largest, self.at = value, at if value > 0 else ""

    def result(self, check: Check, statement: str) -> BatteryResult:
        """Get the result of the check, failed with a problem.

        Args:
            check: the check.
            statement: what it checks in words.

        Returns:
            The result, with the first `LISTED_ISSUES` problems.
        """
        problems = self.problems[:LISTED_ISSUES]
        if len(self.problems) > LISTED_ISSUES:
            problems.append(f"and {len(self.problems) - LISTED_ISSUES} more")
        return BatteryResult(
            check=check,
            status=BatteryStatus.FAILED if self.problems else BatteryStatus.PASSED,
            cases=self.cases,
            largest=self.largest,
            at=self.at,
            problems=tuple(problems),
            statement=statement,
        )


def not_applicable_result(check: Check, reason: str) -> BatteryResult:
    """Get the result of a check which is not applicable.

    Args:
        check: the check.
        reason: why it is not applicable.

    Returns:
        The result.
    """
    return BatteryResult(
        check=check,
        status=BatteryStatus.NOT_APPLICABLE,
        cases=0,
        largest=math.nan,
        at="",
        problems=(),
        statement=reason,
    )


@dataclass(frozen=True, kw_only=True)
class BatteryContribution:
    """What a battery hook adds to the battery.

    Attributes:
        results: the results of its checks, of `BatteryHook.checks`.
        sections: its sections of plain data by their name, e.g. `fates`.
    """

    results: tuple[BatteryResult, ...] = ()
    sections: Mapping[str, Any] = dataclasses.field(default_factory=dict)


class BatteryHook:
    """The simulations and checks a project adds to the battery, see the module.

    A subclass names itself and overrides what it adds; every method adds
    nothing by default. A hook registers its checks
    (`sbmlsim.credibility.verification.register_check`) when its module is
    imported. `BatteryHook.not_applicable` leaves a variant out of a generic check.

    Attributes:
        name: the name of the hook, e.g. `pk`.
        checks: the checks the hook adds, whose results `contribute` gives.
        order: the ids of every check of the battery in the order of the
            report, the generic ones (`BATTERY_CHECKS`) among them; empty for
            the generic checks followed by the checks of the hook.
    """

    name: ClassVar[str] = ""
    checks: ClassVar[tuple[Check, ...]] = ()
    order: ClassVar[tuple[str, ...]] = ()

    def settings(self) -> BatterySettings:
        """Get the settings of the simulations of the battery.

        Returns:
            The settings, the defaults by default.
        """
        return BatterySettings()

    def read(self, variant: str, path: Path) -> object:
        """Read what the hook needs from a variant.

        Args:
            variant: the name of the variant.
            path: its SBML file.

        Returns:
            What `sbml`, `selections`, `cases` and `contribute` get as
            `BatteryBuild.data`, `None` by default.
        """
        return None

    def sbml(self, data: object) -> str | None:
        """Get the SBML the battery simulates instead of the file of the variant.

        Args:
            data: what `read` returned.

        Returns:
            The SBML, `None` for the file.
        """
        return None

    def selections(self, data: object) -> Sequence[str]:
        """Get the further selections of the simulations of a variant.

        Args:
            data: what `read` returned.

        Returns:
            The selections, e.g. parameters which integrate the flows.
        """
        return ()

    def cases(self, data: object) -> Sequence[BatteryCase]:
        """Get the simulations with changes of a variant, e.g. its doses.

        Args:
            data: what `read` returned.

        Returns:
            The cases.
        """
        return ()

    def contribute(self, runs: Sequence[BatteryRun]) -> BatteryContribution:
        """Check the simulations of the variants with the checks of the hook.

        Args:
            runs: the simulations of every variant.

        Returns:
            The results of the checks and the sections of the hook.
        """
        return BatteryContribution()

    def not_applicable(self, check: str, data: object) -> str | None:
        """Get why a generic check does not apply to a variant, None when it does.

        Args:
            check: the id of a generic check of the battery (`BATTERY_CHECKS`:
                `non_negativity`, `steady_state`, `plausibility`, `rebuild`).
            data: what `read` returned for the variant.

        Returns:
            The reason the variant is left out of the check, `None` (by
            default) when the check applies to it.
        """
        return None

    def describe(self) -> str:
        """Get the settings of the cases of the hook in words.

        Returns:
            A sentence the settings of the battery end with, e.g. the doses;
            empty by default.
        """
        return ""

    def report_html(self, sections: Mapping[str, Any]) -> str:
        """Get the HTML of the sections of the hook in the report.

        Args:
            sections: the sections of the hook in the record of the battery.

        Returns:
            The HTML after the table of the battery, e.g. the fates of the
            doses; empty for none.
        """
        return ""

    def report_tables(self, sections: Mapping[str, Any]) -> Mapping[str, pd.DataFrame]:
        """Get the tables the report writes for the sections of the hook.

        Args:
            sections: the sections of the hook in the record of the battery.

        Returns:
            The tables by the name of their file without the suffix, e.g.
            `fates`; empty for none. The report calls this whenever the
            project has a hook, with empty sections when the battery did not
            run, and the hook must then return its tables empty, with their
            columns, so the files of a report depend on the hook only.
        """
        return {}


def battery_settings(settings: BatterySettings, hook: BatteryHook | None) -> str:
    """Get the settings of the simulations of the battery in words.

    Args:
        settings: the settings.
        hook: the battery hook, whose description follows.

    Returns:
        The settings in words.
    """
    text = (
        f"sbmlsim-core CVODE BDF, rtol {settings.relative_tolerance:g}, atol "
        f"{settings.absolute_tolerance:g}; every simulation from 0 to "
        f"{settings.horizon:g} on a grid of {settings.steps} intervals."
    )
    if settings.steady_state:
        text += " The model starts at its steady state, which is checked."
    described = "" if hook is None else hook.describe()
    return f"{text} {described}" if described else text


def _non_negativity(
    runs: Sequence[BatteryRun], collector: BatteryCollector, floor: float
) -> None:
    """Check that no species becomes negative beyond the floor."""
    for run in runs:
        species = list(run.build.species)
        if not species:
            continue
        columns = [run.index[sid] for sid in species]
        scale = run.scales(species)
        limit = np.maximum(SCALE_FLOOR * scale, floor)
        collector.cases += len(species)
        for name, result in run.results():
            low = result[:, columns].min(axis=0)
            relative = np.maximum(-low, 0.0) / np.maximum(scale, floor)
            k = int(np.argmax(relative))
            collector.deviation(
                float(relative[k]), f"{run.build.variant} {name}: {species[k]}"
            )
            for k in np.flatnonzero(low < -limit):
                collector.problems.append(
                    f"{run.build.variant} {name}: '{species[k]}' reaches "
                    f"{low[k]:.3g}, below the floor {-limit[k]:.3g}"
                )


def _steady_state(
    runs: Sequence[BatteryRun], collector: BatteryCollector, settings: BatterySettings
) -> None:
    """Check that every state but the sinks stays at its start without a change.

    A state may change by the steady limit of its start plus the floor of its
    largest value over the simulations of its variant, so a state which
    starts at zero may move by the noise of the integrator.
    """
    floor = settings.absolute_tolerance
    for run in runs:
        build = run.build
        ids = [
            sid
            for sid in dict.fromkeys((*build.species, *build.states))
            if sid not in build.accumulating
        ]
        if not ids:
            continue
        values = run.zero[:, [run.index[sid] for sid in ids]]
        start = values[0]
        change = np.max(np.abs(values - start), axis=0)
        allowed = settings.steady_limit * np.abs(start) + np.maximum(
            SCALE_FLOOR * run.scales(ids), floor
        )
        relative = np.where(
            start != 0.0, change / np.maximum(np.abs(start), floor), 0.0
        )
        collector.cases += len(ids)
        k = int(np.argmax(relative))
        collector.deviation(float(relative[k]), f"{build.variant}: {ids[k]}")
        for k in np.flatnonzero(change > allowed):
            collector.problems.append(
                f"{build.variant}: '{ids[k]}' changes by {change[k]:.3g} from "
                f"{start[k]:.3g} without a change"
            )


def _plausibility(
    project: Project,
    runs: Sequence[BatteryRun],
    collector: BatteryCollector,
    margin: float,
) -> None:
    """Check the values of the initial state and of the adopted fits."""
    for run in runs:
        name = run.build.variant
        for cid in run.compartments:
            size = float(run.model.value(cid))
            collector.cases += 1
            if not math.isfinite(size) or size <= 0.0:
                collector.problems.append(
                    f"{name}: the compartment '{cid}' has the size {size:g}"
                )
        for pid, value in run.values.items():
            collector.cases += 1
            if not math.isfinite(value):
                collector.problems.append(f"{name}: the parameter '{pid}' is {value}")
        for sid in run.floating:
            value = float(run.model.value(sid))
            collector.cases += 1
            if not math.isfinite(value) or value < 0.0:
                collector.problems.append(
                    f"{name}: the species '{sid}' starts at {value:g}"
                )
    try:
        if not project.adopted_fits():
            return
        records = project.fit_records()
    except (FileNotFoundError, ValueError) as err:
        collector.problems.append(str(err))
        return
    for pid, parameter in records.parameters.items():
        collector.cases += 1
        scale = parameter.scale
        value = float(scale.to_scale(parameter.value))
        lower, upper = parameter.lower_bound, parameter.upper_bound
        if not (math.isfinite(lower) and math.isfinite(upper)):
            continue
        span = abs(float(scale.to_scale(upper)) - float(scale.to_scale(lower)))
        for side, bound in (("lower", lower), ("upper", upper)):
            distance = (
                abs(value - float(scale.to_scale(bound))) / span if span > 0 else 0.0
            )
            if distance < margin:
                collector.problems.append(
                    f"the value {parameter.value:g} of '{pid}' of the fit "
                    f"'{parameter.fit_id}' lies at its {side} bound {bound:g}"
                )


def _rebuild(project: Project) -> BatteryResult:
    """Check that the factory builds the models of the project again."""
    from sbmlsim.webapp.assets import is_web_asset

    statement = (
        "The factory builds the models of the project again, equal but for "
        "the dates of the model history."
    )
    if project.factory is None or project.factory_dir is None:
        return not_applicable_result(REBUILD, "The project has no factory.")
    collector = BatteryCollector()
    with tempfile.TemporaryDirectory(prefix="sbmlsim-rebuild-") as tmp:
        out = Path(tmp)
        start = time.perf_counter()
        try:
            # the models, not the web assets: compiling the variants for the
            # browser is no part of what the models are and was most of the
            # time of the check (sbmlsim#664); `run_simulation --action
            # factory --rebuild` checks them
            project.create_models(out, web_app=False)
        except Exception as err:  # a failure of a factory of a model is the result
            collector.problems.append(
                f"the factory failed: {type(err).__name__}: {err}"
            )
            return collector.result(REBUILD, statement)
        logger.info("Rebuild '%s' in %.1f s", project.name, time.perf_counter() - start)
        compared = [
            path for path in project.compared_outputs(out) if not is_web_asset(path)
        ]
        collector.cases = len(compared)
        if not compared:
            collector.problems.append(
                "the rebuild has nothing to compare: no factory_outputs, no "
                "variants and no file of the package the factory wrote (a "
                "tracked one in a git checkout)"
            )
        for path in project.changed_outputs(out):
            if not is_web_asset(path):
                collector.problems.append(
                    f"'{path.as_posix()}' differs from its rebuild"
                )
    return collector.result(REBUILD, statement)


def _simulation(case: BatteryCase, settings: BatterySettings) -> Simulation:
    """Get the simulation of sbmlsim of a case of the battery."""
    from sbmlsim.simulation import Change, Simulation

    changes = [
        Change(
            at,
            {
                sid: (f"{sid} + {value!r}" if sid in case.added else value)
                for sid, value in values.items()
            },
        )
        for at, values in sorted(case.changes.items())
    ]
    return Simulation(
        start=0.0, end=settings.horizon, changes=changes, times=list(settings.times)
    )


_STATEMENTS: Final = {
    NON_NEGATIVITY.id: (
        "No species becomes negative beyond {floor:g} of its largest value."
    ),
    STEADY_STATE.id: (
        "Without a change every state but the sinks stays at its start, within "
        "{steady:g} of it."
    ),
    PLAUSIBILITY.id: (
        "The initial state has finite values, positive compartments and "
        "species which are not negative, and no fitted value lies within "
        "{margin:g} of the range of a bound."
    ),
}


def _statement(check: Check, settings: BatterySettings) -> str:
    """Get what a generic check checks, in words."""
    return _STATEMENTS[check.id].format(
        floor=SCALE_FLOOR, steady=settings.steady_limit, margin=settings.bound_margin
    )


def _ordered(
    results: Mapping[str, BatteryResult], hook: BatteryHook | None
) -> tuple[BatteryResult, ...]:
    """Order the results of the battery, see `BatteryHook.order`.

    Raises:
        ValueError: if the order of the hook is not every check of the battery
            once.
    """
    if hook is not None and hook.order:
        order = list(hook.order)
        retired = [check for check in order if check in RETIRED_CHECKS]
        if retired:
            warnings.warn(
                f"The order of the battery hook '{hook.name}' names the retired "
                f"checks {retired}, which are left out; naming them is deprecated "
                f"and goes in the next release: "
                + "; ".join(f"{c}: {RETIRED_CHECKS[c]}" for c in retired),
                DeprecationWarning,
                stacklevel=3,
            )
            order = [check for check in order if check not in RETIRED_CHECKS]
    else:
        own = () if hook is None else hook.checks
        order = [*(c.id for c in BATTERY_CHECKS), *(c.id for c in own)]
    if sorted(order) != sorted(results):
        raise ValueError(
            f"The order of the battery {order} is not its checks {sorted(results)}."
        )
    return tuple(results[check] for check in order)


def _with_left_out(
    check: Check, result: BatteryResult, left: Mapping[str, str], variants: int
) -> BatteryResult:
    """Name the variants a hook left out of a check, see `BatteryHook.not_applicable`.

    A check which left out every variant is not applicable and gives the
    reasons; a check which ran on the others keeps its status and names them
    in its statement.
    """
    if not left:
        return result
    text = " ".join(f"{v}: {reason.rstrip('.')}." for v, reason in left.items())
    if len(left) == variants:
        return not_applicable_result(check, f"Not applicable to any variant. {text}")
    return dataclasses.replace(result, statement=f"{result.statement} Left out: {text}")


def run_battery(
    project: Project,
    *,
    rebuild: bool = True,
    cross_simulator: bool | None = None,
    hook: BatteryHook | None = None,
) -> Battery:
    """Run the battery of the checks of a project on its variants.

    Args:
        project: the project, every variant of `Project.variants`.
        rebuild: run the check `rebuild`, which runs the factory.
        cross_simulator: deprecated and ignored, the check `cross_simulator`
            is retired (`sbmlsim.credibility.verification.RETIRED_CHECKS`).
        hook: the battery hook, the one of the project
            (`sbmlsim.project.Project.battery_hook`) without.

    Returns:
        The results of the checks and the sections of the hook.

    Raises:
        ValueError: if the hook gives a result of a check it does not add, or
            misses one, and for invalid settings of the project.
    """
    if cross_simulator is not None:
        retired_option("cross_simulator", "run_battery")
    hook = project.battery_hook() if hook is None else hook
    settings = battery_settings_of(project, hook)
    builds = [read_build(name, path, hook) for name, path in project.variants.items()]
    runs = [BatteryRun(build, settings) for build in builds]
    results: dict[str, BatteryResult] = {}
    left: dict[str, dict[str, str]] = {}

    def applying(check: Check) -> list[BatteryRun]:
        """Get the runs of the variants the hook does not leave out of a check."""
        reasons = {}
        if hook is not None:
            for run in runs:
                reason = hook.not_applicable(check.id, run.build.data)
                if reason is not None:
                    reasons[run.build.variant] = reason
        left[check.id] = reasons
        return [r for r in runs if r.build.variant not in reasons]

    def named(check: Check, result: BatteryResult) -> BatteryResult:
        """Name the variants left out of a check in its statement."""
        return _with_left_out(check, result, left[check.id], len(runs))

    checks = [
        (
            NON_NEGATIVITY,
            lambda r, c: _non_negativity(r, c, settings.absolute_tolerance),
            "The model has no species.",
        ),
    ]
    if settings.steady_state:
        checks.append(
            (
                STEADY_STATE,
                lambda r, c: _steady_state(r, c, settings),
                "The model has no state which does not accumulate.",
            )
        )
    else:
        results[STEADY_STATE.id] = not_applicable_result(
            STEADY_STATE,
            "The model is not declared to start at its steady state "
            "(BatterySettings.steady_state), e.g. a decay or an oscillator.",
        )
    for check, function, nothing in checks:
        collector = BatteryCollector()
        function(applying(check), collector)
        results[check.id] = named(
            check,
            collector.result(check, _statement(check, settings))
            if collector.cases
            else not_applicable_result(check, nothing),
        )
    collector = BatteryCollector()
    _plausibility(project, applying(PLAUSIBILITY), collector, settings.bound_margin)
    results[PLAUSIBILITY.id] = named(
        PLAUSIBILITY, collector.result(PLAUSIBILITY, _statement(PLAUSIBILITY, settings))
    )
    rebuilt = applying(REBUILD)
    results[REBUILD.id] = named(
        REBUILD,
        _rebuild(project)
        if rebuild and (rebuilt or not runs)
        else not_applicable_result(REBUILD, "Not run."),
    )
    sections: Mapping[str, Any] = {}
    if hook is not None:
        contribution = hook.contribute(runs)
        given = [r.check.id for r in contribution.results]
        expected = [c.id for c in hook.checks]
        if sorted(given) != sorted(expected):
            raise ValueError(
                f"The battery hook '{hook.name}' gives the results of {given}, not "
                f"of its checks {expected}."
            )
        results.update({r.check.id: r for r in contribution.results})
        sections = dict(contribution.sections)
    return Battery(
        results=_ordered(results, hook),
        sections=sections,
        settings=battery_settings(settings, hook),
    )
