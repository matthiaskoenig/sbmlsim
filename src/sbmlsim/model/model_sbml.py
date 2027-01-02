"""The SBML model of sbmlsim, compiled by the engine core.

`SBMLModel` reads the SBML of a model once, converts a model of a level below
3, flattens a hierarchical model, adds the parameters of its description and
derives its symbols and units, which the planner and the results need, and
compiles it with sbmlsim-core, see `sbmlsim.model.model_core`. `load_model` is
the one place a model is created.

The engine is stateless: a simulation is one request which carries every
value of the simulation, so a model holds nothing of the simulations which
ran, and its values (`value`, `loaded_value`) are the ones of the model as
loaded. The values are read in the selections sbmlsim uses everywhere, `S`
the amount of a species, `[S]` its concentration, the id of a parameter, a
compartment or a reaction (its rate) and `time`, which every request answers
as its first column.

A model with draws of distrib in its initial assignments (`draws`) has no
value as loaded of what its draws move, which a simulation draws from its
seed: `value` and `loaded_value` refuse such a selection. The reference
values of its absolute tolerances are the ones at the medians of its draws,
see `sbmlsim.model.model_core.loaded_values`.
"""

from __future__ import annotations

import codecs
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, TypedDict

from pint.facets.plain import PlainUnit

from sbmlsim.engine import CORE, UnsupportedModelError, core_module, import_core
from sbmlsim.model.model import AbstractModel
from sbmlsim.model.model_core import (
    BACKEND,
    BACKENDS,
    COMPARTMENT,
    DEFAULT_SETTINGS,
    ENGINE_SETTINGS,
    INTEGRATOR,
    ORDER_SETTINGS,
    REQUEST_SETTINGS,
    TIME,
    compiled_model,
    deadline_error,
    drawn_selections,
    drawn_values,
    draws_of,
    load_error,
    loaded_values,
)
from sbmlsim.model.model_resources import Source
from sbmlsim.model.symbols import ModelSymbols
from sbmlsim.model.tolerances import (
    AbsoluteTolerance,
    StateTolerance,
    state_tolerances,
    tolerance_frame,
)
from sbmlsim.units import (
    Quantity,
    UnitRegistry,
    UnitsInformation,
    define_unit,
    sbml_unit_kinds,
    unit_definition_names,
)
from sbmlsim.units import ureg as package_ureg

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

#: a setting of the integrator, see `SBMLModel.set_integrator_settings`
IntegratorSetting = float | int | bool | AbsoluteTolerance


class IntegratorSettings(TypedDict, total=False):
    """The settings of the integrator a simulator takes.

    The settings of CVODE which a request of the engine core has a field for
    (`sbmlsim.model.model_core.REQUEST_SETTINGS`); every other name is
    refused.
    `sbmlsim.simulator.Simulator(**settings)` checks the names and types of
    a dictionary of this type; a dictionary `dict[str, IntegratorSetting]` is
    set with `Simulator.set_integrator_settings` (checked when a model is
    loaded) or `SBMLModel.set_integrator_settings`, which refuse a name that
    is no setting as well.
    """

    absolute_tolerance: float | AbsoluteTolerance
    relative_tolerance: float
    stiff: bool
    replay_rate_rules: bool
    initial_time_step: float
    minimum_time_step: float
    maximum_time_step: float
    maximum_num_steps: int
    maximum_bdf_order: int
    maximum_adams_order: int


@dataclass(frozen=True)
class SBMLIds:
    """The ids of the SBML of a model, see `SBMLModel.sbml_ids`.

    Attributes:
        constant_parameters: the parameters which are constant.
        species: the species.
    """

    constant_parameters: tuple[str, ...]
    species: tuple[str, ...]


class SBMLModel(AbstractModel):
    """An SBML model, compiled by the engine core, see the module.

    Attributes:
        engine: the name of the engine which simulates the model, `"core"`.
        sbml: the SBML of the model as sbmlsim hands it to the engine,
            flattened, before the added parameters: the units of the model
            are read from it.
        hierarchical: whether the model uses the package `comp` of
            hierarchical models, i.e. `sbml` is its flattened SBML.
        symbols: the symbols of the model with the added parameters.
        uinfo: the units of the model.
        selections_given: whether the selections were given, `False` for
            the default selections, see `default_selections`.
        loaded: the compiled model of the engine, a `LoadedModel` of the
            bindings, shared by every model of the same SBML, see
            `sbmlsim.model.model_core.COMPILED`; it is compiled without the
            derivatives in the parameters, which the forward sensitivities
            read from `sensitivity_model`.
        description: the description of the compiled model, `model/2`.
        absolute_tolerance: the absolute tolerance set last, see
            `set_integrator_settings`.
    """

    engine: ClassVar[str] = CORE

    def __init__(
        self,
        source: str | Path | Source,
        base_path: Path | None = None,
        changes: dict | None = None,
        sid: str | None = None,
        name: str | None = None,
        selections: list[str] | None = None,
        ureg: UnitRegistry | None = None,
        settings: dict | None = None,
        parameters: dict[str, float] | None = None,
        backend: str = BACKEND,
        parameter_jacobian: bool = False,
        clamps: Sequence[str] | None = None,
    ):
        """Read the SBML of the model and compile it with the engine core.

        The SBML is read once, a model of a level below 3 is converted and a
        hierarchical model flattened; the `parameters` are added to the model
        as constant parameters, see `AbstractModel`, and are not selected by
        default. The `clamps` add the switch, the slope and the infusion of
        the clamp of their species to the model, see `AbstractModel` and
        `sbmlsim.simulation.clamp`; they are part of `sbml` and selected by
        default. The changes are normalized to the units of the model. The
        compiled model is shared by every model of the same SBML, see
        `sbmlsim.model.model_core.compiled_model`.

        The model is evaluated natively by the Rust/PyO3 engine, with the
        code of `backend`: the JIT (`native-jit`, the default), the C compiler
        of the machine (`native-c`) or both (`native-tiered`), see
        `sbmlsim.model.model_core.BACKENDS`.
        `parameter_jacobian=True` generates parameter
        derivatives at load time; otherwise they are loaded at the first
        forward-sensitivity simulation.

        Raises:
            UnsupportedModelError: for a model the compiler of the engine
                refuses, e.g. one with a fast reaction, or the engine cannot
                load.
            RuntimeError: if the wall clock deadline of the runtime interrupted
                the load, see `sbmlsim.model.model_core.load_error`.
            ValueError: for a selection the model has not, an unknown
                setting, a model which cannot be converted or flattened, or a
                clamp of what cannot be clamped, e.g. a boundary species.
            ImportError: if the bindings of sbmlsim-core are not installed.
        """
        super().__init__(
            source=source,
            language_type=AbstractModel.LanguageType.SBML,
            changes=changes,
            sid=sid,
            name=name,
            base_path=base_path,
            selections=selections,
            parameters=parameters,
            clamps=clamps,
        )

        # check SBML
        if self.language_type != AbstractModel.LanguageType.SBML:
            raise ValueError(f"language_type not supported '{self.language_type}'.")

        # the SBML of the model and its symbols, read once
        sbml: str = (
            self.source.content
            if self.source.content is not None
            else read_sbml_file(Path(str(self.source.path)))
        )
        label = self.sid or str(self.source.path or "model")
        sbml, self.hierarchical = _flat(
            sbml, label, path=self.source.path, base_path=self.base_path
        )
        #: the SBML before the clamps were added, which `description` loads
        #: again with them
        self._sbml_declared: str = sbml
        sbml = _with_clamps(sbml, self.clamps)
        self.sbml: str = sbml
        #: what sbmlsim-core reads of the model, see `model_info`
        self._info: dict[str, Any] = model_info(sbml, label)
        self.symbols: ModelSymbols = ModelSymbols.from_info(
            self._info, tuple(self.parameters or ())
        )
        self.selections_given: bool = selections is not None
        sbml = _with_added_parameters(sbml, self.parameters)

        # normalize model changes
        self.uinfo: UnitsInformation = self.parse_units(
            ureg if ureg is not None else package_ureg
        )
        self.normalize(uinfo=self.uinfo)

        # the model of the engine, compiled from the SBML with the added
        # parameters, against which the plans of the model are compiled too
        self.backend = backend
        self.parameter_jacobian = parameter_jacobian
        self.loaded: Any = compiled_model(
            sbml,
            label=self.label,
            backend=backend,
            parameter_jacobian=parameter_jacobian,
        )
        self.description: dict[str, Any] = self.loaded.description
        # The compiler can name a scaled unit that Pint already knows by
        # another name (e.g. degree). Results can contain either spelling.
        for name, expression in self.description.get("unit_definitions", {}).items():
            define_unit(f"{name} = {expression}", self.uinfo.ureg)
        #: the states which the integrator integrates, in the order of the
        #: state vector of the engine, see `state_ids`
        self._state_ids: tuple[str, ...] = tuple(
            e["id"] for e in self.description["states"]
        )
        #: the selections of the compiled model, see `has_selection`
        self._selection_ids: frozenset[str] = frozenset(
            s["id"] for s in self.description["selections"]
        )
        #: the compartments of the model, the states and the parameters of the
        #: kind `compartment`, see `_initial_volumes`
        self._compartments: tuple[str, ...] = tuple(
            e["id"]
            for e in (*self.description["states"], *self.description["parameters"])
            if e["kind"] == COMPARTMENT
        )
        #: the ids of the draws of distrib in the initial assignments, which a
        #: simulation draws from its seed, empty without
        self.draws: tuple[str, ...] = draws_of(self.description)
        #: the selections the draws move, which have no value as loaded
        self._drawn: frozenset[str] = drawn_selections(self._info, self.draws)
        #: the values of the model as loaded, read once, see `loaded_value`;
        #: the read runs in the engine, which a deadline interrupts as the load
        core = import_core()
        try:
            self._loaded_values: dict[str, float] = loaded_values(self.loaded)
        except (core.LoadError, core.SimulationError) as err:
            raise load_error(self.label, err) from err
        self.absolute_tolerance: AbsoluteTolerance = AbsoluteTolerance()
        #: the instance of the engine the simulations of this model run on,
        #: made at the first one and kept, see `instance`
        self._instance: Any = None
        #: the compiled model with the derivatives in the parameters and its
        #: instance, which the forward sensitivities run on, made at the first
        #: simulation of sensitivities, see `sensitivity_model`
        self._sensitivity_model: Any = None
        self._sensitivity_instance: Any = None
        #: the executors of the batches of this model by their threads, see
        #: `batch_executor`
        self._executors: dict[int, Any] = {}
        #: the absolute tolerance `_state_tolerances` was computed for
        self._tolerance_of: AbsoluteTolerance | None = None
        #: the absolute tolerance of every state, see `_request_tolerance`
        self._state_tolerances: list[StateTolerance] | None = None
        #: the compartments whose volume was reported as raised to the floor of
        #: the reference volumes, once per model, see `_set_state_tolerances`
        self._raised_reported: set[str] = set()
        #: the targets of `resume_targets` with the selections they were
        #: computed for, `_selections_version`
        self._resume_targets: tuple[int, list[str] | None] | None = None
        #: counts the times the selections of the model were set, which is
        #: what `resume_targets` depends on
        self._selections_version: int = 0
        #: the settings of the integrator of a request which were set, see
        #: `request_settings`
        self._settings: dict[str, float | int | bool] = {}
        self.set_selections(selections)
        self.set_integrator_settings(
            **{"absolute_tolerance": AbsoluteTolerance(), **(settings or {})}
        )

    @staticmethod
    def from_abstract_model(
        abstract_model: AbstractModel,
        selections: list[str] | None = None,
        ureg: UnitRegistry | None = None,
        settings: dict | None = None,
        backend: str = BACKEND,
        parameter_jacobian: bool = False,
    ) -> SBMLModel:
        """Create from AbstractModel, see `SBMLModel`."""
        return SBMLModel(
            source=abstract_model.source,
            changes=abstract_model.changes,
            parameters=abstract_model.parameters,
            clamps=abstract_model.clamps,
            sid=abstract_model.sid,
            name=abstract_model.name,
            base_path=abstract_model.base_path,
            selections=abstract_model.selections if selections is None else selections,
            ureg=ureg,
            settings=settings,
            backend=backend,
            parameter_jacobian=parameter_jacobian,
        )

    def planning_model(self) -> Any:
        """Get the model sbmlsim-core compiles the plans of this model against.

        The compiled model of the engine, `loaded`, see
        `sbmlsim.simulator.plans`.

        Returns:
            The `LoadedModel` of the bindings.
        """
        return self.loaded

    def engine_sbml(self) -> str:
        """Get the exact SBML the engine compiles, including added parameters.

        The clamps of the model are part of `sbml` already.

        The model does not keep it, so it is built again from `sbml`; a model
        without added parameters gives `sbml` itself, except for the standard
        spelling of the Celsius unit kind emitted by libsbml.
        """
        return sbml_unit_kinds(_with_added_parameters(self.sbml, self.parameters))

    def sbml_ids(self) -> SBMLIds:
        """Get the constant parameters and the species of the SBML of the model.

        They are read from `sbml`, the SBML of the model without the added
        parameters, once per model and kept: parsing the SBML on every call
        took 4.8 s of the 8.6 s of the initialization of the experiments of
        the acetaminophen model of pkdb_models (403 kB of SBML), which call
        `sampling.parameters_of` for 133 simulations.

        Returns:
            The ids, in the order of the SBML.
        """
        return self._sbml_ids

    @cached_property
    def _sbml_ids(self) -> SBMLIds:
        """Read the ids of `sbml_ids`, once, of what sbmlsim-core reads of the model."""
        return SBMLIds(
            constant_parameters=tuple(
                p["id"] for p in self._info["parameters"] if p["constant"]
            ),
            species=tuple(s["id"] for s in self._info["species"]),
        )

    @property
    def label(self) -> str:
        """Get the name of the model in a message.

        The id of the model, else the id of its SBML model, else the name of
        its SBML model, else `model`.
        """
        return self.sid or self._sbml_label

    @cached_property
    def _sbml_label(self) -> str:
        """Get the id or else the name of the SBML model."""
        return str(self._info["id"] or self._info["name"] or "model")

    def Q(self, value: Any, unit: str | PlainUnit | None = None) -> Quantity:
        """Create a quantity in a unit of pint and of the unit ids of the model.

        A unit id of the model is its expression, e.g. `mg_per_min/kg` is a
        milligram per minute and kilogram for a model whose unit definition
        `mg_per_min` is a milligram per minute, see
        `UnitsInformation.quantity`. `sbmlsim.Q` takes the units of pint only.
        A unit of pint, e.g. the `units` of a quantity, is taken as it is.

        Args:
            value: the magnitude, a number or an array.
            unit: the unit, a string or a unit of pint, dimensionless without
                one.

        Returns:
            The quantity.

        Raises:
            UndefinedUnitError: for a unit which is neither a unit of pint nor
                a unit id of the model.
        """
        return self.uinfo.quantity(value, unit)

    def parse_units(self, ureg: UnitRegistry) -> UnitsInformation:
        """Get the units of the model in a registry, see `sbml`.

        The units sbmlsim-core reads of the SBML of the model (`model_info`),
        with the unit ids named in the registry, see
        `UnitsInformation.from_model_info`. A hierarchical model has the units
        of its flattened SBML, which include the ones of its submodels.
        """
        return UnitsInformation.from_model_info(self._info, ureg=ureg)

    def default_selections(self) -> list[str]:
        """Get the selections of a model loaded without selections.

        Every entity of the model which has a value, in the order the
        selections of sbmlsim have always had (the default selections of
        libroadrunner): the time, the amounts of
        the floating and of the boundary species, the global parameters, the
        species references with an id whose species is a boundary species
        (the other ones are entries of the stoichiometry matrix), the
        reactions and the compartments, then the concentrations of the
        floating and of the boundary species. The species, the parameters and
        the compartments are each in the order of the SBML with the entities
        without a rule first and the ones of a rate or an assignment rule
        after them (an initial assignment or an event assignment is no rule).
        A compartment whose size is `NaN` and set by no initial assignment or
        rule, e.g. a membrane whose area the model does not use, has no value
        to record (a compartment without a size has the size 1); the
        parameters added to the model are not selected.

        Returns:
            The selections.
        """
        info = self._info
        ruled = {r["variable"] for r in info["rules"] if r["kind"] != "algebraic"}

        def ordered(ids: list[str]) -> list[str]:
            return [
                *(i for i in ids if i not in ruled),
                *(i for i in ids if i in ruled),
            ]

        floating: list[str] = []
        boundary: list[str] = []
        for s in info["species"]:
            (boundary if s["boundary_condition"] else floating).append(s["id"])
        floating, boundary = ordered(floating), ordered(boundary)
        sized = {a["symbol"] for a in info["initial_assignments"]} | ruled
        compartments = ordered(
            [
                c["id"]
                for c in info["compartments"]
                if c["id"] in sized
                or not (c["size"] is not None and math.isnan(c["size"]))
            ]
        )
        stoichiometries = [
            reference["id"]
            for reaction in info["reactions"]
            for reference in reaction["references"]
            if reference["species"] in boundary
        ]
        added = self.parameters or {}
        return [
            "time",
            *floating,
            *boundary,
            *ordered([p["id"] for p in info["parameters"] if p["id"] not in added]),
            *stoichiometries,
            *[r["id"] for r in info["reactions"]],
            *compartments,
            *[f"[{sid}]" for sid in (*floating, *boundary)],
        ]

    def loaded_value(self, selection: str) -> float:
        """Get the value of a parameter, a compartment or a species of the model as loaded.

        Args:
            selection: the id of a parameter, a compartment or a species (its
                amount), or `[S]`, the concentration of the species `S`.

        Returns:
            The value as loaded.

        Raises:
            KeyError: if the selection is none of these.
            ValueError: if the draws of distrib of the model move the
                selection, see the module.
        """
        self._check_drawn(selection)
        return self._loaded_values[selection]

    def value(self, selection: str) -> float:
        """Get the value of a selection of the model as loaded.

        The engine is stateless, a model holds no values of a simulation: the
        value is the one of the model as loaded, and `time` is 0, the time a
        model is initialized at, see `sbmlsim.model.model_core`.

        Args:
            selection: the selection, e.g. `S`, `[S]`, a parameter, a
                compartment, a reaction or `time`.

        Returns:
            The value of the model as loaded.

        Raises:
            RuntimeError: if the model has no selection of the name.
            ValueError: if the draws of distrib of the model move the
                selection, see the module.
        """
        if selection == TIME:
            return 0.0
        self._check_drawn(selection)
        try:
            return self._loaded_values[selection]
        except KeyError:
            raise RuntimeError(
                f"The engine 'core' has no selection '{selection}' in the model "
                f"'{self.label}'."
            ) from None

    def drawn_values(self, seed: int) -> dict[str, float]:
        """Get the values of the model after its initialization with the draws of a seed.

        The values of the selections at the time 0 of a simulation of the
        seed, what `loaded_value` is for a model without draws: the draws of
        distrib of the model are drawn from the seed, as the ones of a
        `Simulation(seed=seed)`.

        Args:
            seed: the seed, an integer in `[0, 2^64)`.

        Returns:
            Selection -> its value, e.g. `k`, `S` (the amount) and `[S]`.

        Raises:
            ValueError: for a seed which is no integer in `[0, 2^64)`.
            RuntimeError: naming the model, for a draw whose initialization
                fails, see `load_error`.
        """
        from sbmlsim.simulation.definition import check_seed

        checked = check_seed(seed)
        if checked is None:
            raise ValueError("The values of the draws of a model need a seed.")
        core = import_core()
        try:
            return drawn_values(self.loaded, checked)
        except (core.LoadError, core.SimulationError) as err:
            raise load_error(self.label, err) from err

    def is_drawn(self, selection: str) -> bool:
        """Check whether the draws of distrib of the model move a selection.

        Such a selection has no value as loaded, see `loaded_value`.

        Args:
            selection: the selection, e.g. `k` or `[S]`.

        Returns:
            `True` for a target of a draw and every selection which follows
            one, `False` otherwise and for a model without draws.
        """
        return selection in self._drawn

    def draws_at(self, target: str) -> tuple[str, ...]:
        """Get the draws of distrib whose value a symbol takes.

        Args:
            target: the id of a symbol, e.g. `k` of `k = normal(mu, 0.1)`.

        Returns:
            The ids of its draws, `<target>__<n>`, e.g. `k__0`, empty for a
            symbol which is no target of a draw.
        """
        return tuple(draw for draw in self.draws if draw.rsplit("__", 1)[0] == target)

    def assignment_reads(self, symbol: str) -> tuple[str, ...]:
        """Get the symbols the initial assignment of a symbol reads.

        Args:
            symbol: the id of a symbol, e.g. `k` of `k = normal(mu, 0.1)`.

        Returns:
            The symbols, e.g. `mu`, empty for a symbol without an initial
            assignment.
        """
        for entry in self._info["initial_assignments"]:
            if entry["symbol"] == symbol:
                return tuple(entry["reads"])
        return ()

    def _check_drawn(self, selection: str) -> None:
        """Refuse a selection the draws of distrib of the model move.

        Raises:
            ValueError: for such a selection, which has no value as loaded.
        """
        if selection in self._drawn:
            raise ValueError(
                f"The value of '{selection}' of the model '{self.label}' depends "
                f"on the draws of distrib {', '.join(self.draws)} of its initial "
                f"assignments, which a simulation draws from its seed: it has no "
                f"value as loaded."
            )

    def has_selection(self, selection: str) -> bool:
        """Check whether the model has a selection of a name.

        A selection is not an entity: the id of a reaction, which selects its
        rate, is a selection as well, and so is `time`. A caller which asks
        for an entity asks `symbols` instead.

        Args:
            selection: the name, e.g. `S`, `[S]`, a parameter, a reaction or
                `time`.

        Returns:
            Whether the model can select it. `time` is the first column of
            every request and no selection of the description.
        """
        return selection == TIME or selection in self._selection_ids

    def set_selections(self, selections: Sequence[str] | None) -> None:
        """Set the selections of the simulations of the model.

        Args:
            selections: the selections, `default_selections` for `None`,
                see `selections_given`.

        Raises:
            ValueError: if the model has no selection of a name.
        """
        chosen = self.default_selections() if selections is None else list(selections)
        unknown = [s for s in chosen if not self.has_selection(s)]
        if unknown:
            raise ValueError(
                f"The engine 'core' has no selections {unknown} in the model "
                f"'{self.label}'."
            )
        self.selections = chosen
        self.selections_given = selections is not None
        # `resume_targets` reads the selections, so its cache is dropped
        self._selections_version += 1

    def set_integrator_settings(self, **settings: IntegratorSetting) -> None:
        """Set settings of the integrator, CVODE of the engine.

        A request of the engine has a field for `absolute_tolerance` (a float
        or an `AbsoluteTolerance`, sent as the tolerance of every state, see
        `request_settings`), `relative_tolerance`, `maximum_num_steps`,
        `maximum_time_step`, `initial_time_step`, `stiff`, `replay_rate_rules`,
        `maximum_bdf_order`, `maximum_adams_order` and `minimum_time_step`
        (`REQUEST_SETTINGS`), every other name is refused: the linear solver
        and the Jacobian are chosen by the engine and the output is stated
        by a simulation.

        An order of a method the run does not use is left to the engine, which
        takes the order of the BDF for `stiff` true and for a model of
        algebraic rules, and the order of the Adams method for `stiff` false;
        `0` is the default of the solver.

        Args:
            **settings: the settings by their names.

        Raises:
            ValueError: if the integrator has no setting of a name, or a value
                is not valid.
        """
        # every setting is checked before one is set, so a value which is not
        # valid leaves the settings of the model as they were: an absolute
        # tolerance is valid when the tolerances of the states can be computed
        # from it, e.g. its scales name states of the model
        checked = _checked_settings(settings)
        tolerance = next(
            (v for v in checked.values() if isinstance(v, AbsoluteTolerance)), None
        )
        states = self._candidate_tolerances(tolerance)
        for key, value in checked.items():
            if not isinstance(value, AbsoluteTolerance):
                self._settings[key] = value
        if tolerance is not None and states is not None:
            # the tolerances of the states are computed when they are set,
            # which reports a degenerate compartment at the load of a model
            self._set_state_tolerances(tolerance, states)

    def request_settings(self) -> dict[str, object]:
        """Get the settings of the integrator of a request of the engine.

        The complete `settings` of a request of `simulation/1`: the settings
        which were set (`set_integrator_settings`), the defaults of the
        contract for the ones which were not (`DEFAULT_SETTINGS`) and the
        settings which the engine chooses (`ENGINE_SETTINGS`).

        The absolute tolerance is the tolerance of every state in the order of
        `state_ids`, `{"per_state": [...]}`, computed from the initial volumes
        and the initial values of the model as loaded, see
        `sbmlsim.model.tolerances`: a float setting is the tolerance of every
        kind (`AbsoluteTolerance.of`), so the engine integrates with its
        tolerances and not with one number, which `{"scalar": value}` of the
        contract would be.

        Returns:
            The settings of a request.
        """
        return {
            **DEFAULT_SETTINGS,
            **self._settings,
            **ENGINE_SETTINGS,
            "absolute_tolerance": self._request_tolerance(),
        }

    def _request_tolerance(self) -> dict[str, object]:
        """Get the absolute tolerance of a request, see `request_settings`.

        The tolerances are computed once per `absolute_tolerance` of the
        model: everything else they read is the model as loaded, which does
        not change, so only `set_integrator_settings` moves them. Every
        request gets a list of its own, so a caller which changes the values
        of its request does not reach the ones of the next.

        Returns:
            The tolerance of every state in the order of `state_ids`.
        """
        states = self._tolerances_of_states()
        return {"per_state": [state.absolute_tolerance for state in states]}

    def _tolerances_of_states(self) -> list[StateTolerance]:
        """Get the absolute tolerance of every state, see `_request_tolerance`."""
        if (
            self._state_tolerances is None
            or self._tolerance_of != self.absolute_tolerance
        ):
            self._set_state_tolerances(
                self.absolute_tolerance,
                self._computed_tolerances(self.absolute_tolerance),
            )
        assert self._state_tolerances is not None
        return self._state_tolerances

    def _candidate_tolerances(
        self, tolerance: AbsoluteTolerance | None
    ) -> list[StateTolerance] | None:
        """Get the tolerances of the states of a tolerance which is to be set.

        The ones the model has when the tolerance is the one it was computed
        for, so a simulator which applies its settings before every
        simulation computes nothing; `None` without a tolerance.

        Raises:
            ValueError: see `_computed_tolerances`.
        """
        if tolerance is None:
            return None
        if self._state_tolerances is not None and self._tolerance_of == tolerance:
            return self._state_tolerances
        return self._computed_tolerances(tolerance)

    def _computed_tolerances(
        self, tolerance: AbsoluteTolerance
    ) -> list[StateTolerance]:
        """Compute the absolute tolerance of every state for a tolerance, set nothing.

        Raises:
            ValueError: for a tolerance whose tolerances of the states cannot be
                computed, e.g. a scale of no state.
        """
        return state_tolerances(
            self.state_ids(),
            self.symbols,
            self._initial_volumes(),
            tolerance,
            initial_values=self._loaded_values,
            stored_concentrations=self.stored_concentrations(),
        )

    def _set_state_tolerances(
        self, tolerance: AbsoluteTolerance, states: list[StateTolerance]
    ) -> None:
        """Set the absolute tolerance and the tolerances of the states computed for it.

        A compartment whose initial volume is raised to the floor of the
        reference volumes (`sbmlsim.model.tolerances.VOLUME_FLOOR`) is reported
        once per model.
        """
        self.absolute_tolerance = tolerance
        self._state_tolerances = states
        self._tolerance_of = tolerance
        volumes = self._initial_volumes()
        for state in states:
            if (
                state.volume_raised
                and state.compartment is not None
                and state.compartment not in self._raised_reported
            ):
                self._raised_reported.add(state.compartment)
                logger.warning(
                    "The compartment '%s' of the model '%s' has the initial "
                    "volume %s; the absolute tolerances of its species use the "
                    "volume %s.",
                    state.compartment,
                    self.label,
                    volumes.get(state.compartment),
                    state.volume,
                )

    def tolerances(self) -> pd.DataFrame:
        """Get the absolute tolerance of every state, as a request carries it.

        Returns:
            The table of `sbmlsim.model.tolerances.tolerance_frame`, a row per
            state in the order of `state_ids`.
        """
        return tolerance_frame(self._tolerances_of_states(), self.symbols)

    def resume_targets(self) -> list[str] | None:
        """Get the targets a segment which resumes sets the state with, or `None`.

        A segment of the fold of the executor which resumes sets the state of
        the model at its start with a change there, so it integrates its own
        interval instead of the one from the start of the simulation, see
        `_state_at` of `sbmlsim.simulator.executor_core`. The targets are
        every parameter, every compartment and the amount of every species
        which is not the variable of an assignment rule, which follows the
        others, so every species is a target of such a change and the rule
        that a compartment keeps the concentrations of the species in it
        (PEtab v2) keeps none of them. A reaction is an output of the engine
        and no target.

        They are the same for every point of a scan, so they are computed
        once per model and selections, which is what they read.

        Returns:
            The targets, sorted, or `None` if the model has a state which is
            none of them, e.g. a species reference which is not constant:
            such a state would silently keep the value of the model as
            loaded, so the segments of that model start at the start of the
            simulation instead.
        """
        cached = self._resume_targets
        if cached is not None and cached[0] == self._selections_version:
            return cached[1]
        symbols = self.symbols
        entities = symbols.parameters | symbols.compartments | symbols.species
        stored = self.stored_concentrations()
        targets: list[str] | None = sorted(
            target
            for t in entities - symbols.assignment_rules
            if self.has_selection(target := f"[{t}]" if t in stored else t)
        )
        if targets is not None and not {
            ModelSymbols.entity(t) for t in self.state_ids()
        } <= {ModelSymbols.entity(t) for t in targets}:
            targets = None
        self._resume_targets = (self._selections_version, targets)
        return targets

    def stored_concentrations(self) -> frozenset[str]:
        """Get the species which the engine stores as their concentration.

        A species of a concentration which is the target of a rate rule stores
        its concentration in the engine (`stores_concentration` of the
        description): its amount `S` is read as `stored * size` and a change
        of `S` stores `amount / size`, which is not the stored value again in
        general (a size which is no power of two), so `resume_targets` hands
        such a species over as `[S]`, which the engine reads and sets as it
        stores it.

        Returns:
            The ids of the species.
        """
        species: set[str] = set()
        for entity in self.description["states"]:
            kind = entity["kind"]
            if isinstance(kind, dict) and kind.get("species", {}).get(
                "stores_concentration"
            ):
                species.add(entity["id"])
        return frozenset(species)

    def resumes_exactly(self) -> bool:
        """Whether a segment which resumes continues as the one from the start does.

        A request which starts at a change with a change of every target of
        `resume_targets` there continues exactly as the request from the start
        of the simulation does after that change, where the engine starts
        CVODE again from the state after it, for a model whose engine holds
        nothing across a change but the state and the parameters: a model of
        no event, no delay, no algebraic rule and no driven species, whose
        triggers and pending executions, history, consistent initialization
        or reference time of a path are no values a change sets. A model with
        an initial assignment of a value the targets do not set (a species
        reference), which the initialization of the resumed request evaluates
        again at its start, does not resume either. The state is handed over
        as the values the engine stores, see `stored_concentrations`.

        The guard of the engine against roots of discontinuities which chatter
        (the time of the last root it applied, the stops close to each other)
        persists across a change as well: the requests of a chain carry it
        (`root_guard` of `simulation/1`), so a model with discontinuities of
        its math resumes exactly.

        The fold of the executor is then a chain, whose request of the plan
        resumes from the state after its last formula as well, see `_Fold` of
        `sbmlsim.simulator.executor_core`; the planner of sbmlsim-core decides
        it with the same rule (`ModelInfo::resumes_exactly`).

        Returns:
            Whether the fold of a plan of this model may be a chain.
        """
        targets = self.resume_targets()
        if targets is None:
            return False
        description = self.description
        return (
            not description["events"]
            and not description.get("n_delays", 0)
            and not description.get("n_algebraic", 0)
            and not description.get("driven")
            and set(description.get("initial_assignments", ())) <= set(targets)
        )

    def instance(self) -> Any:
        """Get the instance of the engine the simulations of this model run on.

        The engine holds no state between two requests (the contract
        `simulation/1`, see the module), so one instance is made and kept
        instead of one per simulation: the result is the one of a new
        instance bitwise and making one costs more than a simulation of a
        small model (0.33 ms against 0.25 ms of one simulation of the HCTZ
        model, which is why it is kept). The instance lives as long as the
        model, as its compiled module does.

        Returns:
            The instance, made at the first simulation.

        Raises:
            RuntimeError: if the wall clock deadline of the runtime interrupted
                making the instance, see `deadline_error`, or the engine failed
                to make it.
        """
        if self._instance is None:
            self._instance = self._instance_of(self.loaded)
        return self._instance

    def sensitivity_model(self) -> Any:
        """Get the compiled model the forward sensitivities of this model run on.

        `loaded` is compiled without the derivatives of the right hand side
        in the parameters (`model_jac_p`), which only the forward
        sensitivities read and which were up to two thirds of a compile, see
        `sbmlsim.model.model_core.PARAMETER_JACOBIAN`; the model with them is
        compiled from the SBML of the engine at the first simulation of
        sensitivities and kept, shared by every model of the same SBML as
        `loaded` is. Its states, parameters and selections are the ones of
        `loaded`, so a request of this model runs on either.

        Returns:
            The `LoadedModel` of the bindings.

        Raises:
            UnsupportedModelError: if the engine cannot compile or load it.
            RuntimeError: if the wall clock deadline of the runtime
                interrupted the load, see `load_error`.
        """
        if self._sensitivity_model is None:
            self._sensitivity_model = compiled_model(
                self.engine_sbml(),
                parameter_jacobian=True,
                label=self.label,
                backend=self.backend,
            )
        return self._sensitivity_model

    def sensitivity_instance(self) -> Any:
        """Get the instance of the engine the forward sensitivities of this model run on.

        `instance` of `sensitivity_model`, made at the first simulation of
        sensitivities and kept.

        Returns:
            The instance.

        Raises:
            UnsupportedModelError: if the engine cannot compile or load the
                model, see `sensitivity_model`.
            RuntimeError: if the wall clock deadline of the runtime interrupted
                making the instance, see `deadline_error`, or the engine failed
                to make it.
        """
        if self._sensitivity_instance is None:
            self._sensitivity_instance = self._instance_of(self.sensitivity_model())
        return self._sensitivity_instance

    def _instance_of(self, loaded: Any) -> Any:
        """Make an instance of a compiled model of this model, see `instance`."""
        core = import_core()
        try:
            return loaded.instance()
        except core.LoadError as err:
            interrupted = deadline_error(self.label, str(err))
            if interrupted is not None:
                raise interrupted from err
            raise RuntimeError(
                f"The engine 'core' failed to make an instance of the model "
                f"'{self.label}': {err}"
            ) from err

    def batch_executor(self, threads: int) -> Any:
        """Get the executor the batches of `threads` threads of this model run on.

        The executor of the bindings keeps the pool of its threads and the
        instance of every one of them across its calls, where
        `LoadedModel.simulate_many` builds both for every batch, which is
        most of the time of a chunk of a small model (a chunk of 250 points
        of the demo model takes 5.0 ms against 3.1 ms). An executor runs on
        at most the threads it was made with, so one is kept per number of
        threads, and it holds one instance per thread for as long as the
        model does.

        Args:
            threads: the threads of the batch, at least one.

        Returns:
            The executor, made at the first batch of that number of threads.

        Raises:
            ValueError: if the engine refuses an executor of these threads.
        """
        executor = self._executors.get(threads)
        if executor is None:
            executor = self.loaded.batch_executor(threads=threads)
            self._executors[threads] = executor
        return executor

    def _initial_volumes(self) -> dict[str, float]:
        """Get the initial volume of every compartment of the model as loaded.

        The reference volumes of the absolute tolerances of the species of a
        concentration, see `sbmlsim.model.tolerances`. They are the volumes of
        the model as loaded, so the tolerances of a simulation do not depend
        on the pre-initialization of another one.
        """
        return {cid: self._loaded_values[cid] for cid in self._compartments}

    def integrator_state(self) -> tuple[str, tuple[tuple[str, Any], ...]]:
        """Get the name of the integrator of the model and every one of its settings.

        The settings are every setting of a request, the defaults of the contract for
        the ones which were not set, so that two models of equal settings have one state
        whatever was set on them, and `set_integrator_state` is the inverse of this. The
        absolute tolerance is the `AbsoluteTolerance` of the model and not the
        tolerances of its states, see `request_settings`.

        Returns:
            The name of the integrator and its settings, sorted by name.
        """
        settings: dict[str, Any] = {
            **DEFAULT_SETTINGS,
            **self._settings,
            "absolute_tolerance": self.absolute_tolerance,
        }
        return INTEGRATOR, tuple((key, settings[key]) for key in sorted(settings))

    def set_integrator_state(
        self, state: tuple[str, tuple[tuple[str, Any], ...]]
    ) -> None:
        """Set the settings of the integrator, see `integrator_state`.

        The state replaces the settings of the model: a setting which the
        model had and the state has not, e.g. a `maximum_bdf_order` set after
        the state was taken, is dropped, so the state of the model is the
        state again (`OptimizationProblem.integrating` sets the settings of a
        check and restores the state after it).

        Args:
            state: the name of the integrator, `cvode`, and its settings.

        Raises:
            ValueError: if the integrator is not the one of the engine, or it
                has no setting of a name.
        """
        integrator, settings = state
        if integrator != INTEGRATOR:
            raise ValueError(
                f"The engine 'core' integrates with '{INTEGRATOR}', not with "
                f"'{integrator}'."
            )
        # checked before the settings are replaced, so a state which is not
        # valid leaves the settings of the model as they were
        checked = _checked_settings(dict(settings))
        tolerance = next(
            (v for v in checked.values() if isinstance(v, AbsoluteTolerance)), None
        )
        states = self._candidate_tolerances(tolerance)
        self._settings = {
            key: value
            for key, value in checked.items()
            if not isinstance(value, AbsoluteTolerance)
        }
        if tolerance is not None and states is not None:
            self._set_state_tolerances(tolerance, states)

    def state_ids(self) -> list[str]:
        """Get the ids of the states which the integrator integrates.

        The states of the state vector of the engine, in the order of the
        `states` of the description, which a tolerance per state follows: the
        species which reactions or a rate rule change, in the order of the
        SBML, then the other targets of rate rules.
        """
        return list(self._state_ids)


def description(model: SBMLModel) -> AbstractModel:
    """Get the description of a loaded model, which loads it again.

    Its SBML as the source, so a file rewritten or deleted after the model was loaded
    changes nothing, with the path of its file, its added parameters, its clamps (the
    source is the SBML before they were added), its changes, its selections (none for the default selections, so the engine selects its own defaults,
    see `SBMLModel.selections_given`), its id, its name and its base path; a state set
    on the model is not part of it.

    Args:
        model: a loaded model.

    Returns:
        The description of the model.
    """
    return AbstractModel(
        source=Source(
            source=model.source.source,
            path=model.source.path,
            content=model._sbml_declared,
        ),
        sid=model.sid,
        name=model.name,
        language_type=model.language_type,
        base_path=model.base_path,
        changes=dict(model.changes),
        selections=(
            list(model.selections)
            if model.selections_given and model.selections is not None
            else None
        ),
        parameters=model.parameters,
        clamps=model.clamps,
    )


def load_model(
    model: AbstractModel | str | Path,
    *,
    ureg: UnitRegistry | None = None,
    reload: bool = False,
    backend: str | None = None,
    parameter_jacobian: bool | None = None,
) -> SBMLModel:
    """Load a model in the engine core.

    A loaded model is the model itself, as it is: `ureg` does not apply to
    it, unless `reload` loads it again from its `description`.

    Args:
        model: a loaded model, the description of a model or its path or SBML.
        ureg: the unit registry of the units of the model, the registry of
            the package without one; a loaded model which is loaded again
            keeps its own without one.
        reload: load a loaded model again as well, e.g. with another unit
            registry.
        backend: one of the native backends `BACKENDS` of
            `sbmlsim.model.model_core`, `BACKEND` (the JIT) by default.
        parameter_jacobian: generate parameter derivatives at load time. A
            loaded model keeps its choice when omitted.

    Returns:
        The model.

    Raises:
        ImportError: without the bindings of sbmlsim-core.
    """
    if isinstance(model, SBMLModel):
        if model.loaded.backend not in BACKENDS:
            raise ValueError(
                "sbmlsim requires a native model; reload its SBML natively"
            )
        if (
            not reload
            and (backend is None or backend == model.backend)
            and (
                parameter_jacobian is None
                or parameter_jacobian == model.parameter_jacobian
            )
        ):
            return model
        if backend is None:
            backend = model.backend
        if parameter_jacobian is None:
            parameter_jacobian = model.parameter_jacobian
        if ureg is None:
            ureg = model.uinfo.ureg
        model = description(model)
    chosen_backend = BACKEND if backend is None else backend
    chosen_jacobian = False if parameter_jacobian is None else parameter_jacobian
    if isinstance(model, AbstractModel):
        return SBMLModel.from_abstract_model(
            abstract_model=model,
            ureg=ureg,
            backend=chosen_backend,
            parameter_jacobian=chosen_jacobian,
        )
    return SBMLModel(
        source=model,
        ureg=ureg,
        backend=chosen_backend,
        parameter_jacobian=chosen_jacobian,
    )


def engine_sbml(
    path: Path, label: str, parameters: Mapping[str, float] | None = None
) -> str:
    """Get the SBML of a file as the engine compiles it, without compiling it.

    The steps of `SBMLModel`: level 3, the package `comp` flattened and the
    added parameters, e.g. for the plans of a model which is not loaded, see
    `sbmlsim.simulator.plans.SBMLPlanned`.

    Args:
        path: the file of the SBML.
        label: the name of the model in a message.
        parameters: the parameters added to the model, see `AbstractModel`.

    Returns:
        The SBML.

    Raises:
        ValueError: if the model cannot be converted or flattened.
    """
    sbml, _ = _flat(read_sbml_file(path), label, path=path)
    return _with_added_parameters(sbml, parameters)


#: the encoding of an XML declaration
_ENCODING = re.compile(
    rb'^(?:\xef\xbb\xbf)?\s*<\?xml[^>]*?encoding\s*=\s*["\']([A-Za-z0-9._-]+)["\']'
)


#: the encoding of the XML declaration of a text
_DECLARED = re.compile(r'^(\s*<\?xml[^>]*?encoding\s*=\s*["\'])[A-Za-z0-9._-]+(["\'])')


def read_sbml_file(path: Path) -> str:
    """Read an SBML file in the encoding of its XML declaration, UTF-8 without one.

    A byte order mark of UTF-8 is dropped, a file with the byte order mark
    of UTF-16 is read as UTF-16, and every line end is LF, as XML reads it
    (`_xml_line_ends`). The SBML is text, which libsbml and the engine read
    as UTF-8, so the XML declaration of a file of another encoding names
    UTF-8 in it (`_DECLARED`).

    Args:
        path: the SBML file.

    Returns:
        The SBML.

    Raises:
        ValueError: for an encoding which python does not know.
    """
    data = path.read_bytes()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    else:
        match = _ENCODING.match(data)
        encoding = match.group(1).decode("ascii") if match else "utf-8"
    if encoding.lower().replace("_", "-") in ("utf-8", "utf8"):
        return _xml_line_ends(data.decode("utf-8-sig"))
    try:
        text = data.decode(encoding)
    except LookupError as err:
        raise ValueError(
            f"The SBML file '{path}' declares the encoding '{encoding}', which is "
            f"no encoding python knows."
        ) from err
    return _xml_line_ends(_DECLARED.sub(r"\1UTF-8\2", text, count=1))


def _xml_line_ends(text: str) -> str:
    """Get a text with every line end of CR LF or CR as LF, as XML reads them.

    A checkout of git on windows ends the lines of a text file with CR LF,
    which a file read as text gave as LF as well, so the SBML of a model and
    its hash are the ones of every platform.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _flat(
    sbml: str, label: str, path: Path | None, base_path: Path | None = None
) -> tuple[str, bool]:
    """Get an SBML flat, as the engine compiles it.

    A hierarchical model (the package `comp`) is flattened by sbmlsim-core
    (`sbmlsim_core.flatten_comp`, as the specification of the package and
    libSBML flatten it), the documents of its external model definitions read
    relative to the file of the model, else to `base_path`, else to the
    current directory. A model of any level is compiled as it is, the engine
    reads every level and version of SBML.

    Args:
        sbml: the SBML.
        label: the name of the model in a message.
        path: the file of the SBML, which its submodels are relative to.
        base_path: the directory a hierarchical model given as a string
            resolves its submodels against.

    Returns:
        The SBML and whether the model was hierarchical.

    Raises:
        UnsupportedModelError: if the model cannot be flattened.
    """
    if not _is_hierarchical(sbml):
        return sbml, False
    core = import_core()
    directory = (
        path.parent if path is not None else (base_path or Path.cwd())
    ).resolve()

    def source(name: str) -> str:
        return read_sbml_file(directory / name)

    try:
        flat = str(core.flatten_comp(sbml, sources=source))
    except core.CompileError as err:
        raise UnsupportedModelError(
            f"The hierarchical model '{label}' cannot be flattened: {err}"
        ) from err
    return flat, flat != sbml


#: the namespace of the package `comp` of hierarchical models
_COMP_NS: Final = "http://www.sbml.org/sbml/level3/version1/comp/version1"


def _is_hierarchical(sbml: str) -> bool:
    """Check whether an SBML declares the package `comp` of hierarchical models."""
    return _COMP_NS in sbml


#: what sbmlsim-core read of the SBML read last, by the text, see `model_info`
_INFO: dict[str, dict[str, Any]] = {}

#: the number of texts `_INFO` keeps
_INFO_SIZE: Final = 8


def model_info(sbml: str, label: str = "model") -> dict[str, Any]:
    """Get what sbmlsim-core reads of the model of an SBML, `modelinfo/1`.

    `sbmlsim_core.model_info`: the units, entities, rules, initial
    assignments, reactions and events of the model, read in Rust from the
    text, so the load of a model parses its SBML in the engine only. The
    answer of the texts read last is kept (`_INFO`), a model loaded again
    reads nothing; it is data, which a caller does not change.

    Args:
        sbml: the SBML, flat.
        label: the name of the model in a message.

    Returns:
        The information, see `sbmlsim_core.model_info`, and `unit_names`, the
        names of the unit definitions by their ids (`unit_definition_names`).

    Raises:
        UnsupportedModelError: if the engine cannot read the SBML.
    """
    info = _INFO.get(sbml)
    if info is not None:
        return info
    core = import_core()
    try:
        info = core.model_info(sbml)
    except core.CompileError as err:
        raise UnsupportedModelError(
            f"The engine 'core' cannot compile the model '{label}': {err}"
        ) from err
    # the names of the unit definitions, which a reader sees for a unit whose
    # factor is no prefix (`sbmlsim.units.short_unit`)
    info["unit_names"] = unit_definition_names(sbml)
    if len(_INFO) >= _INFO_SIZE:
        _INFO.pop(next(iter(_INFO)))
    _INFO[sbml] = info
    return info


def _with_added_parameters(sbml: str, parameters: Mapping[str, float] | None) -> str:
    """Get an SBML with the parameters added to it, see `AbstractModel`.

    The parameters are written into the text as constant parameters of their
    values, every other byte of the text as it is (`sbmlsim_core.with_parameters`).

    Raises:
        ValueError: if the model already has an entity of the id of a
            parameter.
    """
    if not parameters:
        return sbml
    return str(
        import_core().with_parameters(
            sbml, [(pid, float(value)) for pid, value in parameters.items()]
        )
    )


def _with_clamps(sbml: str, clamps: Sequence[str]) -> str:
    """Get an SBML with the clamps of species added to it, see `AbstractModel`.

    Per clamped species `S` the switch `S__clamp`, the slope of the target
    `S__clamp_slope` and the reaction `S__clamp_rate` are written into the
    text, every other byte of the text as it is (`sbmlsim_core.sbml.clamp`).

    Raises:
        ValueError: for a target which cannot be clamped, naming it: no
            species, a boundary or constant species, a species of a rule, a
            concentration in a compartment whose size changes, or a model
            which has an entity of an id of the clamp already.
    """
    if not clamps:
        return sbml
    return str(core_module("sbml").clamp(sbml, list(clamps)))


def check_setting_names(settings: Mapping[str, object]) -> None:
    """Check that every name of settings is a setting of the integrator.

    Args:
        settings: the settings by their names.

    Raises:
        ValueError: naming the names which are no setting of the integrator.
    """
    unknown = sorted(set(settings) - REQUEST_SETTINGS)
    if unknown:
        raise ValueError(
            f"The integrator '{INTEGRATOR}' of the engine 'core' has no "
            f"settings {unknown}, its settings are {sorted(REQUEST_SETTINGS)}; "
            "the linear solver and the Jacobian are chosen by the engine and "
            "the output is stated by a simulation."
        )


def _checked_settings(
    settings: Mapping[str, IntegratorSetting],
) -> dict[str, float | int | bool | AbsoluteTolerance]:
    """Check settings of the integrator and get them validated.

    Args:
        settings: the settings by their names.

    Returns:
        The settings of a request: the absolute tolerance an
        `AbsoluteTolerance`, the maximum number of steps and the orders
        integers, `stiff` and `replay_rate_rules` booleans, the others floats.

    Raises:
        ValueError: if the integrator has no setting of a name, or a value
            is not valid.
    """
    check_setting_names(settings)
    checked: dict[str, float | int | bool | AbsoluteTolerance] = {}
    for key, value in settings.items():
        if key == "absolute_tolerance":
            if isinstance(value, bool):
                raise ValueError("The absolute tolerance is a number.")
            checked[key] = AbsoluteTolerance.of(value)
        elif key in ("stiff", "replay_rate_rules"):
            if isinstance(value, AbsoluteTolerance) or float(value) not in (
                0.0,
                1.0,
            ):
                raise ValueError(f"The setting '{key}' is a boolean, not {value}.")
            checked[key] = bool(value)
        elif key == "maximum_num_steps":
            if (
                isinstance(value, bool | AbsoluteTolerance)
                or not float(value).is_integer()
                or value < 1
            ):
                raise ValueError(
                    f"The maximum number of steps is a positive integer, not {value}."
                )
            checked[key] = int(value)
        elif key in ORDER_SETTINGS:
            if (
                isinstance(value, bool | AbsoluteTolerance)
                or not float(value).is_integer()
                or value < 0
            ):
                raise ValueError(
                    f"The setting '{key}' is the order of a method, a whole "
                    f"number which is not negative (0 is not set), not {value}."
                )
            checked[key] = int(value)
        else:
            if isinstance(value, bool | AbsoluteTolerance) or not value >= 0:
                raise ValueError(f"The setting '{key}' is a number, not {value}.")
            checked[key] = float(value)
    return checked
