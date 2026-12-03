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
from typing import TYPE_CHECKING, Any, ClassVar, TypedDict

import libsbml
from pint.facets.plain import PlainUnit

from sbmlsim.engine import CORE, import_core
from sbmlsim.model.model import AbstractModel
from sbmlsim.model.model_core import (
    COMPARTMENT,
    DEFAULT_SETTINGS,
    ENGINE_SETTINGS,
    INTEGRATOR,
    ORDER_SETTINGS,
    REQUEST_SETTINGS,
    TIME,
    compiled_model,
    deadline_error,
    load_error,
)
from sbmlsim.model.model_resources import Source
from sbmlsim.model.symbols import (
    ModelSymbols,
    keep_document,
    kept_document,
    read_document,
)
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
    core_unit_names,
    replace_unit_ids,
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
    ):
        """Read the SBML of the model and compile it with the engine core.

        The SBML is read once, a model of a level below 3 is converted and a
        hierarchical model flattened; the `parameters` are added to the model
        as constant parameters, see `AbstractModel`, and are not selected by
        default. The changes are normalized to the units of the model. The
        compiled model is shared by every model of the same SBML, see
        `sbmlsim.model.model_core.compiled_model`.

        Raises:
            UnsupportedModelError: for a model the compiler of the engine
                refuses, e.g. one with a fast reaction, or the engine cannot
                load.
            RuntimeError: if the wall clock deadline of the runtime interrupted
                the load, see `sbmlsim.model.model_core.load_error`.
            ValueError: for a selection the model has not, an unknown
                setting, or a model which cannot be converted or flattened.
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
        sbml, self.hierarchical = _flat_level3(
            sbml,
            self.sid or str(self.source.path or "model"),
            path=self.source.path,
            base_path=self.base_path,
        )
        self.sbml: str = sbml
        sbml = _with_added_parameters(sbml, self.parameters)
        self.symbols: ModelSymbols = ModelSymbols.from_sbml(sbml)
        self.selections_given: bool = selections is not None

        # normalize model changes
        self.uinfo: UnitsInformation = self.parse_units(
            ureg if ureg is not None else package_ureg
        )
        self.normalize(uinfo=self.uinfo)

        # the model of the engine, compiled from the SBML with the added
        # parameters, against which the plans of the model are compiled too
        self.loaded: Any = compiled_model(sbml, label=self.label)
        self.description: dict[str, Any] = self.loaded.description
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
        #: the values of the model as loaded, read once, see `loaded_value`;
        #: the read runs in the engine, which a deadline interrupts as the load
        core = import_core()
        try:
            self._loaded_values: dict[str, float] = dict(self.loaded.initial_values())
        except core.LoadError as err:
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
    ) -> SBMLModel:
        """Create from AbstractModel, see `SBMLModel`."""
        return SBMLModel(
            source=abstract_model.source,
            changes=abstract_model.changes,
            parameters=abstract_model.parameters,
            sid=abstract_model.sid,
            name=abstract_model.name,
            base_path=abstract_model.base_path,
            selections=abstract_model.selections if selections is None else selections,
            ureg=ureg,
            settings=settings,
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
        """Get the SBML the engine compiles: `sbml` with the added parameters.

        The model does not keep it, so it is built again from `sbml`; a model
        without added parameters gives `sbml` itself.
        """
        return _with_added_parameters(self.sbml, self.parameters)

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
        """Read the ids of `sbml_ids`, once."""
        doc: libsbml.SBMLDocument = read_document(self.sbml)
        sbml_model: libsbml.Model = doc.getModel()
        return SBMLIds(
            constant_parameters=tuple(
                p.getId() for p in sbml_model.getListOfParameters() if p.getConstant()
            ),
            species=tuple(s.getId() for s in sbml_model.getListOfSpecies()),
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
        """Get the id or else the name of the SBML model, read once."""
        doc: libsbml.SBMLDocument = read_document(self.sbml)
        model: libsbml.Model | None = doc.getModel()
        if model is None:
            return "model"
        return str(model.getId() or model.getName() or "model")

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

    def core_units(self, units: Mapping[str, str]) -> dict[str, str]:
        """Get the units of an answer of sbmlsim-core with the names of sbmlsim.

        sbmlsim-core names a unit definition with a factor which is no prefix
        by its id (`unit_definitions` of the description `model/2`), sbmlsim
        by `<id>_<hash>` in the registry the models of the process share, see
        `sbmlsim.units.core_unit_names`.

        Args:
            units: the units of an answer of sbmlsim-core for this model by
                their key, e.g. of the variables of a scan or of references.

        Returns:
            The units with the names of the units of sbmlsim.
        """
        definitions = self.description.get("unit_definitions") or {}
        if not definitions:
            return dict(units)
        names = core_unit_names(definitions, self.uinfo.unit_ids, self.uinfo.ureg)
        return {key: replace_unit_ids(unit, names) for key, unit in units.items()}

    def parse_units(self, ureg: UnitRegistry) -> UnitsInformation:
        """Parse the units of the model from its SBML, see `sbml`.

        A hierarchical model has the units of its flattened SBML, which include
        the ones of its submodels. The SBML is read once for the reads of the
        model (`read_document`); a document whose read reported an error or
        a warning is read again by `UnitsInformation.from_sbml`, which reports
        them.
        """
        doc: libsbml.SBMLDocument = read_document(self.sbml)
        if doc.getNumErrors() == 0:
            return UnitsInformation.from_sbml_doc(doc, ureg=ureg, sbml=self.sbml)
        return UnitsInformation.from_sbml(sbml=self.sbml, ureg=ureg)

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
        doc: libsbml.SBMLDocument = read_document(self.sbml)
        model: libsbml.Model = doc.getModel()
        ruled = {r.getVariable() for r in model.getListOfRules() if not r.isAlgebraic()}

        def ordered(ids: list[str]) -> list[str]:
            return [
                *(i for i in ids if i not in ruled),
                *(i for i in ids if i in ruled),
            ]

        floating: list[str] = []
        boundary: list[str] = []
        for s in model.getListOfSpecies():
            (boundary if s.getBoundaryCondition() else floating).append(s.getId())
        floating, boundary = ordered(floating), ordered(boundary)
        sized = {a.getSymbol() for a in model.getListOfInitialAssignments()} | ruled
        compartments = ordered(
            [
                c.getId()
                for c in model.getListOfCompartments()
                if c.getId() in sized or not (c.isSetSize() and math.isnan(c.getSize()))
            ]
        )
        stoichiometries = [
            sr.getId()
            for reaction in model.getListOfReactions()
            for sr in (*reaction.getListOfReactants(), *reaction.getListOfProducts())
            if sr.isSetId() and sr.getSpecies() in boundary
        ]
        return [
            "time",
            *floating,
            *boundary,
            *ordered(
                [
                    p.getId()
                    for p in model.getListOfParameters()
                    if p.getId() not in self.parameters
                ]
            ),
            *stoichiometries,
            *[r.getId() for r in model.getListOfReactions()],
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
        """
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
        """
        if selection == TIME:
            return 0.0
        try:
            return self._loaded_values[selection]
        except KeyError:
            raise RuntimeError(
                f"The engine 'core' has no selection '{selection}' in the model "
                f"'{self.label}'."
            ) from None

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
        `maximum_time_step`, `initial_time_step`, `stiff`,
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
                self.engine_sbml(), parameter_jacobian=True, label=self.label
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

    Its `sbml` as the source, so a file rewritten or deleted after the model was loaded
    changes nothing, with the path of its file, its added parameters, its changes, its
    selections (none for the default selections, so the engine selects its own defaults,
    see `SBMLModel.selections_given`), its id, its name and its base path; a state set
    on the model is not part of it.

    Args:
        model: a loaded model.

    Returns:
        The description of the model.
    """
    return AbstractModel(
        source=Source(
            source=model.source.source, path=model.source.path, content=model.sbml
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
    )


def load_model(
    model: AbstractModel | str | Path,
    *,
    ureg: UnitRegistry | None = None,
    reload: bool = False,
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

    Returns:
        The model.

    Raises:
        ImportError: without the bindings of sbmlsim-core.
    """
    if isinstance(model, SBMLModel):
        if not reload:
            return model
        if ureg is None:
            ureg = model.uinfo.ureg
        model = description(model)
    if isinstance(model, AbstractModel):
        return SBMLModel.from_abstract_model(abstract_model=model, ureg=ureg)
    return SBMLModel(source=model, ureg=ureg)


#: the SBML below level 3 converted last, its level and version and its
#: converted text, see `to_level3`
_LAST_CONVERTED: tuple[str, int, int, str] | None = None

#: a number of an attribute or of a `cn` element of MathML, the text of a
#: double libsbml reads, see `_round_trips`
_NUMBER = re.compile(
    r"""(?:=\s*["']|<cn\b[^>]*>|<sep\s*/>)\s*[-+]?(\d*)\.?(\d*)(?:[eE][-+]?\d+)?\s*["'<]"""
)

#: the significant digits of a double libsbml writes, see `_round_trips`
_WRITTEN_DIGITS = 15


def _round_trips(sbml: str) -> bool:
    """Check whether every number of an SBML has at most the digits libsbml writes.

    libsbml writes a double with 15 significant digits, so a number of more
    digits of the SBML a document was read from is another double in the text
    it writes. A number of at most 15 significant digits is the same double
    in both: the decimal of at most 15 digits is what the double is written
    as, and reads back as the same double. The numbers are the ones of the
    attributes and of the `cn` elements of MathML (a mantissa and an exponent
    of `e-notation` each); a number of an annotation which is no double of
    the model, e.g. a coordinate of a layout, may refuse a document whose
    doubles round trip, never the other way round.

    Args:
        sbml: the SBML.

    Returns:
        Whether every number has at most `_WRITTEN_DIGITS` significant digits,
        leading and trailing zeros not counted.
    """
    for match in _NUMBER.finditer(sbml):
        digits = (match.group(1) + match.group(2)).strip("0")
        if len(digits) > _WRITTEN_DIGITS:
            return False
    return True


def to_level3(sbml: str, label: str) -> str:
    """Get the SBML as level 3 version 2, the text as given when it is level 3.

    A conversion is logged at `DEBUG` with the model and its level, so that a
    bare failure of the engine afterwards names its cause.

    Args:
        sbml: the SBML of the model.
        label: the name of the model in a message.

    Returns:
        The SBML converted to level 3 version 2 when its level is below 3,
        else `sbml` unchanged, also when libsbml could not read it, whether it
        read nothing at all or read a part of it, which the engine then reports
        with its own read error.

    The converted text of the SBML converted last is kept, so a model loaded
    again converts nothing, and so is its converted document as the document
    of the converted text (`keep_document`), which the reads of the model
    which follow (its symbols, its units, its selections) would otherwise
    parse again, 0.2 s of the 1.6 s of the load of BIOMD0000000470. It is the
    document the text was written from, the one a read of the text gives,
    unless a number of the SBML has more digits than libsbml writes, which a
    read of the text gives as another double: such a converted document is not
    kept, see `_round_trips`. Its log is cleared, as a document read from the
    text libsbml wrote has nothing to report.

    Raises:
        ValueError: if libsbml cannot convert the model, or converts it and
            logs an error for what it could not convert, e.g. the `fast`
            attribute of a reaction, which level 3 version 2 does not have and
            which the converted model would silently lose. A document which is
            level 3 already is not converted and so loses nothing, it is
            returned as it is whatever it contains; the refusal is about what a
            conversion drops, not about what sbmlsim can simulate.
    """
    global _LAST_CONVERTED
    last = _LAST_CONVERTED
    if last is not None and last[0] == sbml:
        _log_conversion(label, last[1], last[2])
        return last[3]
    # the document is read once: a document of level 3 is kept for the reads of
    # the model which follow (`read_document`), one below level 3 is the one
    # the conversion changes, so it is not kept
    kept: libsbml.SBMLDocument | None = kept_document(sbml)
    doc: libsbml.SBMLDocument = (
        kept if kept is not None else libsbml.readSBMLFromString(sbml)
    )
    log: libsbml.SBMLErrorLog = doc.getErrorLog()
    # a document libsbml could not read is no document below level 3: level 0
    # is text it read nothing of, and an error of the read is a document it
    # read a part of, whose conversion would hand the engine an empty or a
    # truncated model instead of the text and the read error of the engine
    unread = doc.getLevel() == 0 or any(
        log.getError(i).isError() or log.getError(i).isFatal()
        for i in range(log.getNumErrors())
    )
    if unread or doc.getLevel() >= 3:
        if kept is None:
            keep_document(sbml, doc)
        return sbml
    level, version = doc.getLevel(), doc.getVersion()
    _log_conversion(label, level, version)
    # a kept document is shared, the conversion changes a document of its own;
    # reading logs entries of its own, only what the conversion logs counts
    if kept is not None:
        doc = libsbml.readSBMLFromString(sbml)
    log = doc.getErrorLog()
    log.clearLog()
    converted = doc.setLevelAndVersion(3, 2, False)
    problems = [
        f"{log.getError(i).getMessage().strip()} (id {log.getError(i).getErrorId()})"
        for i in range(log.getNumErrors())
        if log.getError(i).isError() or log.getError(i).isFatal()
    ]
    if not converted or problems:
        raise ValueError(
            f"The model '{label}' of level {level} version {version} cannot be "
            f"converted to SBML level 3 version 2"
            + (f": {' '.join(problems)}" if problems else ".")
        )
    converted_text = str(libsbml.writeSBMLToString(doc))
    if _round_trips(sbml):
        log.clearLog()
        keep_document(converted_text, doc)
    _LAST_CONVERTED = (sbml, level, version, converted_text)
    return converted_text


def _log_conversion(label: str, level: int, version: int) -> None:
    """Log the conversion of a model to level 3 version 2 at `DEBUG`, see `to_level3`."""
    # a conversion is faithful but not free: it can hand the engine a model
    # it integrates otherwise, e.g. the cases 01435 to 01443 of the SBML Test
    # Suite (see `docs/testsuite.md`), and it is the one step between the file
    # of the user and the engine, so it is named here and a bare failure of
    # the engine afterwards can be read against it
    logger.debug(
        "The model '%s' of SBML level %s version %s is converted to level 3 "
        "version 2, which the engine compiles; the conversion translates "
        "what level 3 has no element of, e.g. a stoichiometry math into an "
        "assignment rule of a non-constant species reference",
        label,
        level,
        version,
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
    sbml, _ = _flat_level3(read_sbml_file(path), label, path=path)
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


def _flat_level3(
    sbml: str, label: str, path: Path | None, base_path: Path | None = None
) -> tuple[str, bool]:
    """Get an SBML in level 3 and flat, as the engine compiles it.

    The engine compiles SBML level 3, a model of a lower level is converted
    before `comp` is flattened, so the symbols of the model are the ones the
    engine simulates.

    Args:
        sbml: the SBML.
        label: the name of the model in a message.
        path: the file of the SBML, which its submodels are relative to.
        base_path: the directory a hierarchical model given as a string
            resolves its submodels against.

    Returns:
        The SBML and whether the model was hierarchical.

    Raises:
        ValueError: if the model cannot be converted or flattened.
    """
    sbml = to_level3(sbml, label)
    hierarchical = _is_hierarchical(sbml)
    if hierarchical:
        sbml = _flatten(sbml, path=path, base_path=base_path)
    return sbml, hierarchical


def _with_added_parameters(sbml: str, parameters: Mapping[str, float] | None) -> str:
    """Get an SBML with the parameters added to it, see `AbstractModel`."""
    return _with_parameters(sbml, parameters) if parameters else sbml


def _is_hierarchical(sbml: str) -> bool:
    """Check whether a model uses the package `comp` of hierarchical models."""
    if "comp" not in sbml:
        return False
    doc: libsbml.SBMLDocument = read_document(sbml)
    return bool(doc.isPackageEnabled("comp"))


def _flatten(sbml: str, path: Path | None, base_path: Path | None = None) -> str:
    """Flatten a hierarchical model.

    The model is read from its file if it has one, so that libsbml resolves
    its external model definitions relative to the file. Inline SBML resolves
    external models relative to its base directory.

    Args:
        sbml: the SBML of the model.
        path: the file of the model, `None` for the SBML as a string.
        base_path: the resource directory of inline SBML, the current working
            directory by default.

    Returns:
        The SBML of the flattened model.

    Raises:
        ValueError: if the model cannot be flattened.
    """
    doc: libsbml.SBMLDocument = (
        libsbml.readSBMLFromFile(str(path))
        if path is not None
        else libsbml.readSBMLFromString(sbml)
    )
    if path is None:
        # libsbml accepts native absolute paths as location URIs, as used by
        # readSBMLFromFile. It does not decode escaped spaces in file:// URIs.
        location = (base_path or Path.cwd()).resolve() / "__sbmlsim_inline__.xml"
        doc.setLocationURI(str(location))
    properties = libsbml.ConversionProperties()
    properties.addOption("flatten comp", True)
    properties.addOption("performValidation", False)
    if doc.convert(properties) != libsbml.LIBSBML_OPERATION_SUCCESS:
        errors = [
            doc.getError(k).getMessage().strip()
            for k in range(doc.getNumErrors())
            if doc.getError(k).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
        ]
        raise ValueError(
            f"The hierarchical model '{path or sbml[:200]}' cannot be flattened: "
            + "; ".join(errors)
        )
    return libsbml.writeSBMLToString(doc)


def _with_parameters(sbml: str, parameters: Mapping[str, float]) -> str:
    """Add constant parameters to a model.

    Args:
        sbml: the SBML of the model.
        parameters: the parameters by their id and value.

    Returns:
        The SBML with the parameters.

    Raises:
        ValueError: if the model already has an entity of the id of a
            parameter.
    """
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml)
    model: libsbml.Model = doc.getModel()
    for pid, value in parameters.items():
        if model.getElementBySId(pid) is not None:
            raise ValueError(
                f"The parameter '{pid}' which is added to the model is an entity "
                f"of the model already."
            )
        parameter: libsbml.Parameter = model.createParameter()
        parameter.setId(pid)
        parameter.setValue(float(value))
        parameter.setConstant(True)
    return libsbml.writeSBMLToString(doc)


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
        integers, `stiff` a boolean, the others floats.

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
        elif key == "stiff":
            # the one boolean setting, BDF or Adams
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
