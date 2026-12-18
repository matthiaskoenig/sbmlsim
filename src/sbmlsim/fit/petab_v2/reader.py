"""Read a PEtab v2 problem into an `sbmlsim` optimization problem.

The tables of a PEtab problem are translated into a `SimulationExperiment`, in
the same way a SED-ML parser builds an experiment from a SED-ML
document: the models of the problem are the models of the experiment, its
experiments are the timecourse simulations, its observables are the fit
mappings and the measurements of an observable are its dataset.

A problem which was written by `sbmlsim.fit.petab_v2.export` carries the
`sbmlsim` extension, which holds what the tables do not: the units, the
settings of the fit, the kind of every mapping and the timecourses with their
output grid. The reader uses it when it is there, so that a round trip gives
the fit which was written, and falls back on the tables when it is not, which
is the case for a problem of another tool.
"""

import copy
import copyreg
import functools
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast, override
from urllib.request import url2pathname

import libsbml
import numpy as np
import pandas as pd
import petab.v2 as petab_v2
from petab.v2 import Problem as PetabProblem
from petab.v2.math import petab_math_str, sympify_petab
from pydantic import AnyUrl

from sbmlsim.data import DataSet
from sbmlsim.experiment import SimulationExperiment
from sbmlsim.fit.error_model import ErrorModel
from sbmlsim.fit.helpers import filter_keys
from sbmlsim.fit.objects import (
    FitData,
    FitMapping,
    FitMappingCollection,
    FitParameter,
    MappingKind,
    NoiseDistribution,
    NoiseModel,
    NoiseParameter,
    ObservableModel,
    Prior,
)
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.options import (
    DataAtChangeType,
    FitSettings,
    ObjectiveType,
    ParameterScaleType,
)
from sbmlsim.fit.parameters import ParameterSet
from sbmlsim.fit.petab_v2.extension import (
    EXTENSION_ID,
    SCIML_EXTENSION_ID,
    SbmlsimExtension,
    check_extensions,
    extension_of,
    known_extensions,
)
from sbmlsim.fit.petab_v2.likelihood import nominal_parameters
from sbmlsim.fit.petab_v2.symbols import (
    formula_of_selections,
    is_entity,
    selection_of_formula,
    selection_of_target,
    selections_of_formula,
)
from sbmlsim.model import AbstractModel
from sbmlsim.model.model_sbml import engine_sbml
from sbmlsim.model.symbols import ModelSymbols
from sbmlsim.simulation import Change, Simulation, SteadyState
from sbmlsim.simulator.plans import SBMLPlanned, simulation_plan
from sbmlsim.task import Task
from sbmlsim.units import Quantity, UnitRegistry, UnitsInformation
from sbmlsim.units import ureg as package_ureg

if TYPE_CHECKING:
    from petab.v2.extensions.sciml import SciMLConfig

    from sbmlsim.fit.petab_v2.sciml import SciMLReader
    from sbmlsim.uncertainty.covariance import Covariance

logger = logging.getLogger(__name__)

#: unit of the time of a measurement if neither the `sbmlsim` extension nor
#: the model says what it is
DEFAULT_TIME_UNIT = "dimensionless"

#: unit of a measurement if neither the extension nor the model says
DEFAULT_VALUE_UNIT = "dimensionless"

#: duration of a simulation whose measurements are all at its start, a
#: simulation needs an end after its start
MINIMAL_DURATION = 1.0

#: id of the experiment of the measurements which name none. PEtab reads an
#: empty `experimentId` as "use the model as is", i.e. a simulation from the
#: initial time of the model without conditions. It is not `model`, the id the
#: PEtab documentation and the helpers of `petab_sciml` give the model, because
#: the keys of the models, the simulations and the tasks of an experiment share
#: one namespace
DEFAULT_EXPERIMENT = "default_experiment"

#: prefix of the dataset of an observable. The keys of the datasets, the
#: simulations, the tasks and the fit mappings of a simulation experiment share
#: one namespace, and an observable is a mapping and the data behind it
DATASET_PREFIX = "data_"


def dataset_id(observable_id: str) -> str:
    """Get the id of the dataset which holds the measurements of an observable."""
    return f"{DATASET_PREFIX}{observable_id}"


@dataclass
class _PetabExperimentDefinition:
    """Serializable tables, model XML and paths, without runtime registries."""

    problem: PetabProblem
    base_path: Path
    name: str
    derived_dir: Path | None
    sciml: Any
    model_sources: dict[Path, Path] = field(default_factory=dict)
    _reader: PetabReader | None = field(default=None, repr=False)

    def reader(self) -> PetabReader:
        """Construct runtime state once per bound experiment class."""
        if self._reader is None:
            self._reader = PetabReader(
                self.problem,
                base_path=self.base_path,
                name=self.name,
                derived_dir=self.derived_dir,
                sciml=self.sciml,
            )
            self._reader._model_sources.update(self.model_sources)
        return self._reader

    def __getstate__(self) -> dict[str, Any]:
        """Keep compiled paths, excluding the reader and its native caches."""
        state = self.__dict__.copy()
        reader = state.pop("_reader", None)
        if reader is not None:
            state["model_sources"] = dict(reader._model_sources)
            state["derived_dir"] = reader.derived_dir
        return state


class _PetabExperimentMeta(type):
    """Identify only bound PEtab classes for definition-based pickling."""


class PetabExperiment(SimulationExperiment):
    """Importable implementation of an experiment backed by PEtab data."""

    _definition: ClassVar[_PetabExperimentDefinition]

    @override
    def models(self) -> dict[str, AbstractModel | Path]:
        """Get the model definitions of the bound PEtab problem."""
        return dict(self._definition.reader().models())

    @override
    def datasets(self) -> dict[str, DataSet]:
        """Get the measurements of the bound PEtab problem."""
        return self._definition.reader().datasets()

    @override
    def simulations(self) -> dict[str, Simulation]:
        """Get the simulations of the bound PEtab problem."""
        return self._definition.reader().simulations()

    @override
    def tasks(self) -> dict[str, Task]:
        """Get the tasks of the bound PEtab problem."""
        return self._definition.reader().tasks()

    @override
    def fit_mappings(self) -> dict[str, FitMapping]:
        """Bind measurements and model predictions to this experiment."""
        return self._definition.reader().fit_mappings(self)


def _rebuild_petab_experiment(
    name: str, definition: _PetabExperimentDefinition
) -> type[PetabExperiment]:
    """Bind definition data without registering a generated global name."""
    return cast(
        type[PetabExperiment],
        _PetabExperimentMeta(name, (PetabExperiment,), {"_definition": definition}),
    )


def _reduce_petab_experiment(
    experiment: _PetabExperimentMeta,
) -> tuple[Any, tuple[str, _PetabExperimentDefinition]]:
    """Serialize only PEtab classes, preserving independently bound names."""
    bound = cast(type[PetabExperiment], experiment)
    return _rebuild_petab_experiment, (bound.__name__, bound._definition)


copyreg.pickle(_PetabExperimentMeta, _reduce_petab_experiment)


class PetabReader:
    """Read a PEtab v2 problem as an `sbmlsim` simulation experiment and fit.

    Attributes:
        sciml: the networks of a problem of PEtab SciML, `None` for a problem
            without them.
    """

    sciml: SciMLReader | None = None

    def __init__(
        self,
        petab_problem: PetabProblem,
        base_path: Path | None = None,
        name: str | None = None,
        derived_dir: Path | None = None,
        sciml: SciMLConfig | Mapping[str, Any] | None = None,
    ):
        """Initialize the reader.

        Args:
            petab_problem: problem to read.
            base_path: directory the files of the problem are relative to, the
                directory of its YAML file by default.
            name: name of the simulation experiment class which is created, the
                id of the problem by default.
            derived_dir: directory the model the fit simulates is written to,
                next to the model by default: the model which carries the
                networks of the problem, `<stem>_sciml.xml`. It is only
                written if the problem has networks in the model.
            sciml: the block of the extension of PEtab SciML, a `SciMLConfig`
                or the dictionary of the YAML. It is the block of the
                configuration of the problem by default, which a problem
                carries that `petab` has read with its networks. `from_yaml`
                reads the tables without the block and hands it over.

        Raises:
            ImportError: if the problem has neural networks and the extra
                `sciml-authoring` is not installed.
            ValueError: if the problem has no model or no measurements, if
                it requires an extension `sbmlsim` does not know, or if its
                networks cannot be read, see
                `sbmlsim.fit.petab_v2.sciml.SciMLReader`.
        """
        self.petab_problem = petab_problem
        extensions = dict(getattr(petab_problem.config, "extensions", None) or {})
        if sciml is not None:
            extensions[SCIML_EXTENSION_ID] = sciml
        for extension_id in check_extensions(extensions):
            logger.warning(
                "The extension '%s' of the PEtab problem is not known to "
                "`sbmlsim` and is ignored, which the problem allows: it is not "
                "required.",
                extension_id,
            )
        self.extension: SbmlsimExtension | None = extension_of(petab_problem.config)

        config_path = getattr(petab_problem.config, "base_path", None)
        self.base_path: Path = _local_path(base_path or config_path or ".")

        if not petab_problem.models:
            raise ValueError("The PEtab problem has no model.")
        if not petab_problem.measurements:
            raise ValueError("The PEtab problem has no measurements.")

        #: the model the fit simulates, by the file it came from
        self._model_sources: dict[Path, Path] = {}
        self.derived_dir: Path | None = (
            Path(derived_dir) if derived_dir is not None else None
        )

        self.name: str = name or (
            self.extension.opid
            if self.extension and self.extension.opid
            else (getattr(petab_problem.config, "id", None) or "PetabExperiment")
        )
        # the units of the models: the registry has to know their definitions,
        # a `mmole_per_min` of an SBML model is not a unit pint knows, and a
        # problem without the `sbmlsim` extension has the units of the model,
        # which is what PEtab says its measurements are in
        #: the units of every model whose units could be read, by its id
        self._units_by_model: dict[str, UnitsInformation] = {}
        self.uinfo: UnitsInformation | None = self._model_units()
        self.ureg: UnitRegistry = (
            self.uinfo.ureg if self.uinfo is not None else package_ureg
        )

        #: the measurements of every fit mapping, in the order of their time.
        #: A fit mapping is an observable in an experiment: its key is the id
        #: of the observable, and `<observable>_<experiment>` for an
        #: observable which is measured in several experiments
        self._measurements: dict[str, list[petab_v2.Measurement]] = {}
        #: the observable of every fit mapping
        self._observable_ids: dict[str, str] = {}
        experiments: dict[str, list[str]] = {}
        for measurement in petab_problem.measurements:
            experiment_ids = experiments.setdefault(measurement.observable_id, [])
            experiment_id = measurement.experiment_id or DEFAULT_EXPERIMENT
            if experiment_id not in experiment_ids:
                experiment_ids.append(experiment_id)
        # the observable and the experiment of every key, two must not share one
        pairs: dict[str, tuple[str, str]] = {}
        for measurement in petab_problem.measurements:
            observable_id = measurement.observable_id
            experiment_id = measurement.experiment_id or DEFAULT_EXPERIMENT
            key = observable_id
            if len(experiments[observable_id]) > 1:
                key = f"{observable_id}_{experiment_id}"
                if key in experiments:
                    raise ValueError(
                        f"The observable '{observable_id}' is measured in the "
                        f"experiments {experiments[observable_id]}, its fit "
                        f"mapping of the experiment '{experiment_id}' is "
                        f"'{key}', which is the id of another observable."
                    )
            pair = (observable_id, experiment_id)
            if pairs.setdefault(key, pair) != pair:
                raise ValueError(
                    f"The fit mapping '{key}' is the one of the observable and "
                    f"experiment {pairs[key]} and of {pair}, the ids of the "
                    "observables and experiments are ambiguous."
                )
            self._measurements.setdefault(key, []).append(measurement)
            self._observable_ids[key] = observable_id
        for measurements in self._measurements.values():
            measurements.sort(key=lambda m: m.time)

        #: the observables and the parameters of the problem by their id
        self._observables: dict[str, petab_v2.Observable] = {
            observable.id: observable for observable in petab_problem.observables
        }
        self._parameters: dict[str, petab_v2.Parameter] = {
            parameter.id: parameter for parameter in petab_problem.parameters
        }
        #: the noise models by the id of their observable, read once: the
        #: mappings are resolved again by every `initialize`
        self._noise_models: dict[str, NoiseModel] = {}
        #: the observable model of every fit mapping, see `observable_model`
        self._observable_models: dict[str, ObservableModel | None] = {}
        self._warned_simulation_discrepancies: set[tuple[str, str]] = set()
        #: the symbols of every model with the parameters of the problem, by
        #: its id, see `_standard_differences`
        self._symbols_by_model: dict[str, ModelSymbols] = {}
        #: the SBML of every model as its engine loads it, see
        #: `_standard_differences`
        self._sbml_by_model: dict[str, str] = {}

        self.sciml = self._read_sciml(extensions)

    @staticmethod
    def from_yaml(
        yaml_file: Path,
        name: str | None = None,
        *,
        derived_dir: Path | None = None,
    ) -> PetabReader:
        """Read the problem of a PEtab YAML file.

        Args:
            yaml_file: path of the YAML file of the problem.
            name: name of the simulation experiment class which is created.
            derived_dir: directory for compiled models, next to the source
                model by default, see the constructor.

        Returns:
            The reader of the problem.

        Raises:
            ImportError: if the problem has neural networks and the extra
                `sciml-authoring` is not installed.
            ValueError: if the problem is a problem of PEtab v1, which is
                converted first, or requires an extension `sbmlsim` does
                not know. The extensions are checked on the YAML, before
                `petab` reads the problem: it needs the package of an
                extension to read its files.
        """
        yaml_file = Path(yaml_file)
        config = petab_v2.load_yaml(yaml_file) or {}
        version = str(config.get("format_version", ""))
        if version.split(".")[0] == "1":
            raise ValueError(
                f"'{yaml_file}' is a problem of PEtab '{version}', sbmlsim reads "
                f"PEtab v2: convert it with `petab.v2.petab1to2`, see "
                f"`sbmlsim.fit.petab_v2.conversion.convert_v1`."
            )
        extensions = dict(config.get("extensions") or {})
        check_extensions(extensions)
        sciml = extensions.pop(SCIML_EXTENSION_ID, None)
        if sciml is None:
            petab_problem = PetabProblem.from_yaml(yaml_file)
            return PetabReader(
                petab_problem,
                base_path=yaml_file.parent,
                name=name,
                derived_dir=derived_dir,
            )
        # `petab` reads the networks of a problem through PyTorch, which is
        # no dependency, and needs `petab_sciml` for the block, which is the
        # extra: it reads the tables, `SciMLReader` the networks, and a block
        # which is not required is ignored without the extra
        petab_problem = PetabProblem.from_yaml(
            {**config, "extensions": extensions}, base_path=yaml_file.parent
        )
        return PetabReader(
            petab_problem,
            base_path=yaml_file.parent,
            name=name,
            derived_dir=derived_dir,
            sciml=sciml,
        )

    def _read_sciml(self, extensions: dict[str, Any]) -> SciMLReader | None:
        """Read the networks of a problem of PEtab SciML.

        Args:
            extensions: the blocks of the extensions of the problem.

        Returns:
            The reader of the networks, `None` for a problem without the
            extension and for a problem whose extension is not required
            while the extra `sciml-authoring` is not installed.

        Raises:
            ValueError: if the networks cannot be read.
        """
        if (
            SCIML_EXTENSION_ID not in extensions
            or SCIML_EXTENSION_ID not in known_extensions()
        ):
            return None
        # the import needs the extra `sciml-authoring`
        from sbmlsim.fit.petab_v2 import sciml

        config = sciml.read_sciml_config(extensions)
        if config is None:
            return None
        return sciml.SciMLReader(
            petab_problem=self.petab_problem,
            config=config,
            base_path=self.base_path,
            simulations=self._start_conditions(),
            later_periods=self._later_periods(),
            fallbacks=self.extension.inputs if self.extension is not None else None,
        )

    def _later_periods(self) -> dict[str, list[tuple[float, list[str]]]]:
        """Get the periods after the first of every experiment.

        Returns:
            id of the experiment -> the time and the ids of the conditions of
            every period after the first, in the order of their time.
        """
        return {
            experiment.id: [
                (float(period.time), list(period.condition_ids))
                for period in sorted(experiment.periods, key=lambda p: p.time)[1:]
            ]
            for experiment in self.petab_problem.experiments
        }

    def _start_conditions(self) -> dict[str, list[str]]:
        """Get the conditions every simulation starts with.

        Returns:
            id of the experiment -> the ids of the conditions of its first
            period, none for the measurements which name no experiment.
        """
        conditions: dict[str, list[str]] = {
            experiment_id: [] for experiment_id in self.experiment_ids
        }
        for experiment in self.petab_problem.experiments:
            periods = sorted(experiment.periods, key=lambda p: p.time)
            if periods:
                conditions[experiment.id] = list(periods[0].condition_ids)
        return conditions

    # --- INFORMATION OF THE EXTENSION ---

    def observable_info(self, key: str) -> dict[str, Any]:
        """Get what the extension says about a fit mapping, empty without one.

        Args:
            key: key of the fit mapping, which keys the block `observables`
                of the extension: an observable measured in several
                experiments is one observable of several fit mappings, each
                with its own kind and weight.
        """
        if self.extension is None:
            return {}
        info = self.extension.observables.get(key)
        return info or {}

    def _experiment_info(self, experiment_id: str) -> dict[str, Any]:
        """Get what the extension says about an experiment, empty without one."""
        if self.extension is None:
            return {}
        return self.extension.experiments.get(experiment_id, {})

    @property
    def settings(self) -> FitSettings:
        """Get the settings of the fit, the defaults without the extension.

        Without the extension the settings are the ones of PEtab: a data
        point at the time of a change is compared with the state after the
        change (`DataAtChangeType.AFTER`), and the fit minimizes the negative
        log-likelihood of the noise models (`ObjectiveType.LIKELIHOOD`), so the
        parameters of the noise are estimated as PEtab defines them.
        """
        if self.extension is None or not self.extension.settings:
            logger.info(
                "The PEtab problem does not carry the 'sbmlsim' extension, the "
                "`FitSettings` of PEtab are used: the measurements at the time "
                "of a change after the change and the negative log-likelihood "
                "as the objective."
            )
            return FitSettings(
                data_at_change=DataAtChangeType.AFTER,
                objective=ObjectiveType.LIKELIHOOD,
            )
        return FitSettings.from_dict(self.extension.settings)

    # --- THE PARTS OF THE SIMULATION EXPERIMENT ---

    def _model_path(self, model: Any) -> Path:
        """Get the file of a model of the problem.

        Args:
            model: model of the PEtab problem.

        Returns:
            The path of the file, resolved against the directory of the problem.

        Raises:
            ValueError: if the model is not a file.
        """
        location = getattr(model, "rel_path", None)
        if location is None:
            raise ValueError(
                f"The model '{model.model_id}' of the PEtab problem has no "
                f"file, only a model which is a file can be read."
            )
        path = Path(location)
        return path if path.is_absolute() else self.base_path / path

    def _model_units(self) -> UnitsInformation | None:
        """Get the units of the models of the problem.

        The data of a fit is converted into the units of the model, and a model
        defines units of its own, e.g. the `mmole_per_min` of a reaction, so
        the registry has to be the one of the models. The units themselves are
        what a problem without the `sbmlsim` extension says its data is in:
        PEtab measures in the units of the model. The units of every model are
        kept by its id in `_units_by_model`.

        Returns:
            The units of the models, `None` if none of them could be read.
        """
        uinfo: UnitsInformation | None = None
        for model in self.petab_problem.models:
            try:
                ureg = uinfo.ureg if uinfo is not None else None
                uinfo = UnitsInformation.from_sbml(self._model_path(model), ureg)
                self._units_by_model[model.model_id] = uinfo
            except Exception as err:
                logger.warning(
                    "The units of the model '%s' could not be read: %s: %s",
                    getattr(model, "model_id", "?"),
                    type(err).__name__,
                    err,
                )
        return uinfo

    def _unit_of(
        self, sid: str, default: str | None, model_id: str | None = None
    ) -> str | None:
        """Get the unit of an entity of the model.

        PEtab has no units: its measurements are in the units of the model and
        so are its parameters, so the model is what says what a number means.

        Args:
            sid: identifier of the entity, `time` for the time of the model.
            default: unit if the models do not say.
            model_id: model whose units are used, all models by default.

        Returns:
            The unit of the entity in the models, `default` if it has none. A
            model which declares an entity as dimensionless says so with an
            empty unit, which is `dimensionless` here so that it reads as a
            unit and not as a missing one.
        """
        uinfo = self.uinfo if model_id is None else self._units_by_model.get(model_id)
        if uinfo is None:
            return default
        try:
            unit = str(uinfo[sid])
        except KeyError, TypeError:
            return default
        return unit if unit else DEFAULT_VALUE_UNIT

    def models(self) -> dict[str, AbstractModel]:
        """Get the models of the experiment, one per model of the problem."""
        changes = self._nominal_changes()
        return {
            model.model_id: AbstractModel(
                source=str(self._model_source(model)),
                sid=model.model_id,
                language_type=AbstractModel.LanguageType.SBML,
                changes=dict(changes),
                parameters=self._added_parameters(model),
            )
            for model in self.petab_problem.models
        }

    def _added_parameters(self, model: Any) -> dict[str, float]:
        """Get the parameters of the parameter table which the model lacks.

        A parameter of the parameter table which is not an entity of the
        model, e.g. a scaling of an observable or a standard deviation of the
        noise, is added to the model as a constant parameter with its nominal
        value: the conditions, the observables and the noise read it like any
        parameter of the model, and the fit sets it like any parameter.

        Args:
            model: model of the PEtab problem.

        Returns:
            The nominal value of every such parameter, `0.0` without one.
        """
        # the model the fit simulates, which may be derived from the model of
        # the problem, e.g. with the networks of PEtab SciML
        document: libsbml.SBMLDocument = libsbml.readSBMLFromFile(
            str(self._model_source(model))
        )
        source_model: libsbml.Model = document.getModel()
        added: dict[str, float] = {}
        for parameter in self.petab_problem.parameters:
            if model.has_entity_with_id(parameter.id) or (
                source_model is not None
                and source_model.getElementBySId(parameter.id) is not None
            ):
                continue
            if self.sciml is not None and parameter.id in self.sciml.parameter_ids:
                # an array of a network, which its hybridization holds
                continue
            if self._is_error_model_parameter(parameter.id):
                # sbmlsim-core gives the noise of the document its value
                continue
            nominal = parameter.nominal_value
            added[parameter.id] = (
                float(nominal) if isinstance(nominal, int | float) else 0.0
            )
        return added

    def _nominal_changes(self) -> dict[str, Quantity]:
        """Get the values of the parameters which are not estimated.

        PEtab applies the nominal value of a parameter which is not estimated
        to the model before it simulates (PEtab v2, initialization), i.e. the
        parameter table overrides what the model says. PEtab has no units, a
        value is in the unit of the entity in the model.

        Returns:
            The nominal value per parameter of the table which is an entity of
            a model and is not estimated, as a quantity in the unit of the
            model, dimensionless if the units of the models could not be
            read.
        """
        changes: dict[str, Quantity] = {}
        for parameter in self.petab_problem.parameters:
            if self._is_fit_parameter(parameter) or parameter.nominal_value is None:
                continue
            if not isinstance(parameter.nominal_value, int | float):
                # `array` values are not a change of the model
                continue
            if self._in_model(parameter.id):
                changes[parameter.id] = self.ureg.Quantity(
                    float(parameter.nominal_value),
                    self._unit_of(parameter.id, DEFAULT_VALUE_UNIT),
                )
        return changes

    def _model_source(self, model: Any) -> Path:
        """Get the file of the model the fit simulates.

        The model of the problem is used as it is when it has no networks.
        Otherwise the networks of the right hand side and of the observables
        are compiled into a copy, `<stem>_sciml.xml`, see `derived_dir`. The
        model is written once.

        Args:
            model: model of the PEtab problem.

        Returns:
            The path of the model the fit simulates.

        Raises:
            SciMLProblemError: if a network cannot be compiled, which is the
                gap `sciml-layer-sbml`.
        """
        path = self._model_path(model)
        if path in self._model_sources:
            return self._model_sources[path]
        derived_dir = self.derived_dir or path.parent
        source = path
        if self.sciml is not None:
            # the import needs the extra `sciml-authoring`
            from sbmlsim.fit.petab_v2.sciml import SciMLProblemError
            from sbmlsim.sciml.compiler import compile_network, compiled_path
            from sbmlsim.sciml.errors import NetworkCompilationError

            hybridizations = [
                hybridization
                for hybridization in self.sciml.hybridizations()
                if hybridization.pattern.is_compiled
                and hybridization.model == model.model_id
            ]
            if hybridizations:
                try:
                    source = compile_network(
                        path, hybridizations, compiled_path(path, derived_dir)
                    )
                except NetworkCompilationError as err:
                    # e.g. `gelu` with the error function, which has no MathML
                    raise SciMLProblemError(str(err), gap="sciml-layer-sbml") from err
        self._model_sources[path] = source
        return source

    def model_source(self, model_id: str | None = None) -> Path:
        """Get the file of the model the fit simulates.

        Args:
            model_id: id of the model, the first model of the problem by
                default.

        Returns:
            The path of the model, see `_model_source`.

        Raises:
            ValueError: if the problem has no model of the id.
        """
        for model in self.petab_problem.models:
            if model_id is None or model.model_id == model_id:
                return self._model_source(model)
        raise ValueError(
            f"The problem has no model '{model_id}', its models are "
            f"{[m.model_id for m in self.petab_problem.models]}."
        )

    @property
    def experiment_ids(self) -> list[str]:
        """Get the experiments which are simulated.

        A measurement which names no experiment is "use the model as is", i.e.
        `DEFAULT_EXPERIMENT`, which a problem of one condition does not have to
        declare (PEtab v2, measurement table).
        """
        ids = [experiment.id for experiment in self.petab_problem.experiments]
        if any(not m.experiment_id for m in self.petab_problem.measurements):
            ids.append(DEFAULT_EXPERIMENT)
        return ids

    def simulations(self) -> dict[str, Simulation]:
        """Get the simulations, one per experiment of the problem.

        The simulation of the extension is used if the problem carries it,
        which keeps the output and the units of the fit which was written.
        Without it a simulation is built from the periods of the experiment.
        """
        experiments = {
            experiment.id: experiment for experiment in self.petab_problem.experiments
        }
        simulations: dict[str, Simulation] = {}
        for experiment_id in self.experiment_ids:
            info = self._experiment_info(experiment_id)
            if info.get("simulation") or info.get("timecourses"):
                simulation = self._simulation_of_extension(info)
                self._check_standard_simulation(
                    experiments.get(experiment_id), simulation
                )
                simulations[experiment_id] = simulation
            elif experiment_id in experiments:
                simulations[experiment_id] = self._simulation_of_periods(
                    experiments[experiment_id]
                )
            else:
                # the model as it is, simulated over the measurements
                simulations[experiment_id] = Simulation(
                    start=0.0, end=self._simulation_end(None, 0.0)
                )
        return simulations

    def _check_standard_simulation(
        self, experiment: petab_v2.Experiment | None, simulation: Simulation
    ) -> None:
        """Warn when standard changes disagree with the extension's semantics.

        Compile only the extension's changes into model units. Output grids,
        integration settings and the simulation end remain extension metadata.
        Model changes and fitted parameter bindings are represented separately.
        The check only warns: a comparison which fails, e.g. at a formula
        which cannot be read, is reported, and the extension simulation is
        used all the same.
        """
        if experiment is None:
            return
        model_id = self._model_of_experiment(experiment.id)
        uinfo = self._units_by_model.get(model_id)
        if uinfo is None:
            logger.warning(
                "Experiment '%s': standard periods and conditions cannot be "
                "checked against the sbmlsim extension because model '%s' "
                "has no readable units.",
                experiment.id,
                model_id,
            )
            return
        try:
            actual, expected, differences = self._standard_differences(
                experiment, simulation, model_id, uinfo
            )
        except Exception as err:
            signature = (experiment.id, f"{type(err).__name__}: {err}")
            if signature in self._warned_simulation_discrepancies:
                return
            self._warned_simulation_discrepancies.add(signature)
            logger.warning(
                "Experiment '%s': standard periods/conditions cannot be compared "
                "with the sbmlsim extension simulation: %s. The extension "
                "simulation is used; its normal validation still applies.",
                experiment.id,
                signature[1],
            )
            return
        if not differences:
            return
        signature = (experiment.id, repr((actual, expected)))
        if signature in self._warned_simulation_discrepancies:
            return
        self._warned_simulation_discrepancies.add(signature)
        conditions = sorted(
            {key for period in experiment.periods for key in period.condition_ids}
        )
        logger.warning(
            "Experiment '%s', conditions %s: standard PEtab periods/conditions "
            "disagree with the sbmlsim extension simulation (%s). The extension "
            "simulation is used to preserve its units and output. Update both "
            "representations or remove the experiment's simulation from the "
            "extension to use the standard periods/conditions.",
            experiment.id,
            conditions,
            ", ".join(sorted(differences)),
        )

    def _standard_differences(
        self,
        experiment: petab_v2.Experiment,
        simulation: Simulation,
        model_id: str,
        uinfo: UnitsInformation,
    ) -> tuple[
        list[tuple[float, dict[str, Any]]], list[tuple[float, dict[str, Any]]], set[str]
    ]:
        """Compare the standard periods and conditions with the extension.

        The symbols of a model are read once per reader.

        Args:
            experiment: the experiment of the standard tables.
            simulation: the simulation of the extension.
            model_id: the model of the experiment.
            uinfo: the units of the model.

        Returns:
            The changes of the standard periods and the changes the extension
            simulation has at their times, as pairs of the time and the
            values by target, and the targets which differ, `period times`
            for differing times.
        """
        symbols = self._symbols_by_model.get(model_id)
        if symbols is None:
            source = next(
                m for m in self.petab_problem.models if m.model_id == model_id
            )
            symbols = ModelSymbols.from_sbml(self._model_source(source))
            symbols = replace(
                symbols, parameters=symbols.parameters | self._parameters.keys()
            )
            self._symbols_by_model[model_id] = symbols
            self._sbml_by_model[model_id] = engine_sbml(
                self._model_source(source), model_id, self._added_parameters(source)
            )
        changes_only = copy.copy(simulation)
        changes_only.times = None
        changes_only.steps = None
        planned = SBMLPlanned(
            self._sbml_by_model[model_id], symbols, uinfo, label=model_id
        )
        plan = simulation_plan(planned, changes_only, model_changes=False)
        first = {
            a.target: a.value if a.value is not None else a.formula
            for a in plan.preinit
        }
        # A model's fixed changes are folded into the standard first period.
        if self.extension is not None:
            first = {
                **self.extension.models.get(model_id, {}).get("changes", {}),
                **first,
            }
        events = {
            event.time: {
                a.target: a.value if a.value is not None else a.formula
                for a in event.assignments
            }
            for event in plan.events
        }
        expected: list[tuple[float, dict[str, Any]]] = []
        if plan.steady_state is not None:
            steady = {a.target: a.value for a in plan.steady_state.preinit}
            expected.append((float("-inf"), {**steady, **first}))
            expected.append((plan.start + plan.time_shift, events.pop(plan.start, {})))
        else:
            expected.append(
                (plan.start + plan.time_shift, {**first, **events.pop(plan.start, {})})
            )
        expected.extend(
            (time + plan.time_shift, values)
            for time, values in sorted(events.items())
            if values
        )
        actual: list[tuple[float, dict[str, Any]]] = []
        for position, period in enumerate(
            sorted(experiment.periods, key=lambda p: p.time)
        ):
            values = self._period_changes(experiment, period, self._conditions)
            if (
                values
                or position == 0
                or np.isinf(period.time)
                or (plan.steady_state is not None and len(actual) == 1)
            ):
                actual.append((float(period.time), values))

        def equal(left: Any, right: Any) -> bool:
            if isinstance(left, int | float) and isinstance(right, int | float):
                return bool(np.isclose(left, right, rtol=1e-12, atol=0))
            if isinstance(left, str) and isinstance(right, str):
                model = self._sbml_model(model_id)
                return sympify_petab(
                    formula_of_selections(left, model)
                ) == sympify_petab(formula_of_selections(right, model))
            return left == right

        differences: set[str] = set()
        if len(actual) != len(expected):
            differences.add("period times")
        for (at, values), (time, changes) in zip(actual, expected, strict=False):
            if not equal(at, time):
                differences.add("period times")
            for target in values.keys() | changes.keys():
                if not equal(values.get(target), changes.get(target)):
                    differences.add(target)
        return actual, expected, differences

    def _simulation_of_extension(self, info: dict[str, Any]) -> Simulation:
        """Get the simulation the extension describes, i.e. the exact one."""
        return Simulation.from_dict(info["simulation"])

    def _simulation_of_periods(self, experiment: petab_v2.Experiment) -> Simulation:
        """Build a simulation from the periods of a PEtab experiment.

        The time of a period is the time of the simulation its conditions are
        applied at; the first period which is not the pre-equilibration is the
        start of the simulation and the last measurement its end. The
        conditions of the first period are applied before the initialization
        of the model, the ones of a later period at its time (PEtab v2,
        initialization and reinitialization). A period at `time=-inf` is the
        pre-equilibration, a `SteadyState` whose conditions are applied before
        the initialization; the next period is then a change at the start.
        """
        conditions = self._conditions
        periods = sorted(experiment.periods, key=lambda p: p.time)
        steady = [p for p in periods if np.isinf(p.time)]
        finite = [p for p in periods if not np.isinf(p.time)]
        start = float(finite[0].time) if finite else 0.0

        presimulation: SteadyState | None = None
        if steady:
            presimulation = SteadyState(
                preinit_changes=self._period_changes(experiment, steady[0], conditions)
            )
        preinit: dict[str, Any] = {}
        changes: list[Change] = []
        for k, period in enumerate(finite):
            values = self._period_changes(experiment, period, conditions)
            if k == 0 and presimulation is None:
                preinit = values
            elif values:
                changes.append(Change(float(period.time), values))
        return Simulation(
            start=start,
            end=self._simulation_end(experiment.id, start),
            preinit_changes=preinit,
            changes=changes,
            presimulation=presimulation,
        )

    def _period_changes(
        self,
        experiment: petab_v2.Experiment,
        period: petab_v2.ExperimentPeriod,
        conditions: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Get the changes of the conditions of a period.

        Raises:
            ValueError: if the period uses a condition the problem does not
                define.
        """
        versions = self._versions()
        sbml_model = self._sbml_model(self._model_of_experiment(experiment.id))
        changes: dict[str, Any] = {}
        for condition_id in period.condition_ids:
            condition = conditions.get(condition_id)
            if (
                condition is None
                and self.sciml is not None
                and condition_id in self.sciml.condition_ids
            ):
                # a condition of the array files, which selects the arrays of
                # the inputs of the networks
                continue
            if condition is None:
                raise ValueError(
                    f"The experiment '{experiment.id}' uses the condition "
                    f"'{condition_id}', which the problem does not define."
                )
            for change in condition.changes:
                if self.sciml is not None and (
                    change.target_id in self.sciml.input_ids
                ):
                    # the input of a network, which its hybridization holds for
                    # the simulation of the experiment
                    continue
                # the ids of PEtab mean what the model means, a concentration
                # based species is its concentration
                target = selection_of_target(change.target_id, sbml_model)
                if _is_number(change.target_value):
                    changes[target] = _to_float(change.target_value)
                    continue
                if str(change.target_value) in versions:
                    # the value is the id of a versioned parameter, i.e. its
                    # binding rather than a number: `ParameterMapping` sets
                    # the target of every simulation of the group it covers,
                    # see `_versions`
                    continue
                changes[target] = selections_of_formula(
                    petab_math_str(change.target_value), sbml_model
                )
        return changes

    def _simulation_end(self, experiment_id: str | None, start: float) -> float:
        """Get the time the simulation of an experiment runs to.

        The simulation ends at the last measurement, and a simulation whose
        measurements are all at its start runs for `MINIMAL_DURATION`.

        Args:
            experiment_id: id of the experiment, `None` for the measurements
                which name no experiment.
            start: start of the simulation.

        Returns:
            The end of the simulation.
        """
        end = self._last_measurement_time(experiment_id)
        return end if end > start else start + MINIMAL_DURATION

    def _last_measurement_time(self, experiment_id: str | None) -> float:
        """Get the last time a measurement of an experiment was taken.

        Args:
            experiment_id: id of the experiment, `None` for the measurements
                which name no experiment.
        """
        return self._last_times.get(experiment_id, 0.0)

    @functools.cached_property
    def _last_times(self) -> dict[str | None, float]:
        """Get the last finite time of the measurements of every experiment."""
        last: dict[str | None, float] = {}
        for measurement in self.petab_problem.measurements:
            if not np.isfinite(measurement.time):
                continue
            experiment_id = measurement.experiment_id or None
            last[experiment_id] = max(
                last.get(experiment_id, -np.inf), float(measurement.time)
            )
        return last

    @functools.cached_property
    def _conditions(self) -> dict[str, Any]:
        """Get the conditions of the problem by their id."""
        return {condition.id: condition for condition in self.petab_problem.conditions}

    def tasks(self) -> dict[str, Task]:
        """Get the tasks, one per experiment of the problem."""
        return {
            f"task_{experiment_id}": Task(
                model=self._model_of_experiment(experiment_id),
                simulation=experiment_id,
            )
            for experiment_id in self.experiment_ids
        }

    def _model_of_experiment(self, experiment_id: str) -> str:
        """Get the model an experiment is simulated with.

        A PEtab problem with one model simulates everything with it. With
        several models the extension says which one, and a measurement may name
        its model as well.
        """
        return self._experiment_models[experiment_id]

    @functools.cached_property
    def _experiment_models(self) -> dict[str, str]:
        """Resolve each experiment's model without accepting conflicting bindings."""
        model_ids = [model.model_id for model in self.petab_problem.models]
        selected: dict[str, set[str]] = {
            experiment_id: set() for experiment_id in self.experiment_ids
        }
        for experiment in self.petab_problem.experiments:
            selected.setdefault(experiment.id, set())
        for key, measurements in self._measurements.items():
            experiment_id = measurements[0].experiment_id or DEFAULT_EXPERIMENT
            model = self.observable_info(key).get("model")
            if model:
                selected[experiment_id].add(str(model))
            selected[experiment_id].update(
                str(measurement.model_id)
                for measurement in measurements
                if measurement.model_id
            )
        resolved: dict[str, str] = {}
        for experiment_id, models in selected.items():
            if len(models) > 1:
                raise ValueError(
                    f"The experiment '{experiment_id}' uses multiple models "
                    f"{sorted(models)}; use a separate experiment for each model."
                )
            model_id = next(iter(models)) if models else model_ids[0]
            if model_id not in model_ids:
                raise ValueError(
                    f"The experiment '{experiment_id}' uses the undefined model "
                    f"'{model_id}'."
                )
            resolved[experiment_id] = model_id
        return resolved

    def _model_of_mapping(self, key: str) -> str:
        """Get the model whose selections and units a fit mapping uses."""
        experiment_id = self._measurements[key][0].experiment_id or DEFAULT_EXPERIMENT
        return self._model_of_experiment(experiment_id)

    def _experiment_of_observable(self, info: dict[str, Any]) -> str | None:
        """Get the PEtab experiment of an observable of the extension."""
        for observable_id, observable_info in (
            self.extension.observables.items() if self.extension else []
        ):
            if observable_info is info:
                for measurement in self.petab_problem.measurements:
                    if measurement.observable_id == observable_id:
                        return measurement.experiment_id
        return None

    def datasets(self) -> dict[str, DataSet]:
        """Get the datasets, one per fit mapping, from its measurements."""
        datasets: dict[str, DataSet] = {}
        for key, measurements in self._measurements.items():
            info = self.observable_info(key)
            model_id = self._model_of_mapping(key)
            # without the extension the data is in the units of the model,
            # which is what PEtab measures in
            time_unit = info.get("x_unit") or self._unit_of(
                "time", DEFAULT_TIME_UNIT, model_id
            )
            observable_model = self.observable_model(key)
            if observable_model is None:
                yid = info.get("yid_observable") or self._selection_of(key)
                # the unit of the selection: a concentration `[S]` is in the
                # unit of the concentration, not of the amount of `S`
                value_unit = info.get("y_unit") or self._unit_of(
                    yid, DEFAULT_VALUE_UNIT, model_id
                )
            else:
                value_unit = observable_model.unit

            data: dict[str, Any] = {
                "time": [measurement.time for measurement in measurements],
                "time_unit": time_unit,
                "value": [measurement.measurement for measurement in measurements],
                "value_unit": value_unit,
            }
            errors = [
                _to_float(measurement.noise_parameters[0])
                if measurement.noise_parameters
                and _is_number(measurement.noise_parameters[0])
                else np.nan
                for measurement in measurements
            ]
            # the noise of data without errors is the scale of its values,
            # which the extension marks as data without errors (#920)
            without_errors = "error_type" in info and info["error_type"] is None
            if not without_errors and not all(np.isnan(error) for error in errors):
                if self._is_log_sd(key) or self._is_log_error_model(key):
                    # the SD of the logarithm of a geometric mean, `log(gsd)`
                    data["value_gsd"] = np.exp(errors)
                    data["value_gsd_unit"] = "dimensionless"
                else:
                    data["value_sd"] = errors
                    data["value_sd_unit"] = value_unit

            counts = info.get("counts")
            if counts is not None:
                # the count of every measurement, the weight of its row,
                # see `PetabExporter._counts`
                if len(counts) != len(measurements):
                    raise ValueError(
                        f"The observable '{key}' has {len(measurements)} "
                        f"measurements and {len(counts)} counts in the "
                        f"extension '{EXTENSION_ID}'."
                    )
                data["count"] = [float(n) for n in counts]
            datasets[dataset_id(key)] = DataSet.from_df(
                pd.DataFrame(data), ureg=self.ureg
            )
        return datasets

    def fit_mappings(self, experiment: SimulationExperiment) -> dict[str, FitMapping]:
        """Get the fit mappings, one per observable and experiment.

        Args:
            experiment: experiment the mappings belong to.

        Returns:
            The mappings by their key, which is the id of their observable,
            and `<observable>_<experiment>` for an observable which is
            measured in several experiments.
        """
        mappings: dict[str, FitMapping] = {}
        for key, measurements in self._measurements.items():
            observable_id = self._observable_ids[key]
            info = self.observable_info(key)
            experiment_id = measurements[0].experiment_id or DEFAULT_EXPERIMENT
            task_id = f"task_{experiment_id}"

            observable_model = self.observable_model(key)
            # an observable model observes a formula, its `y` is its name
            observable_yid = (
                observable_id
                if observable_model is not None
                else info.get("yid_observable") or self._selection_of(key)
            )
            observable_xid = info.get("xid_observable") or "time"

            columns = experiment._datasets[dataset_id(key)].columns
            reference = FitData(
                experiment,
                xid="time",
                yid="value",
                yid_sd="value_sd" if "value_sd" in columns else None,
                yid_gsd="value_gsd" if "value_gsd" in columns else None,
                dataset=dataset_id(key),
                count="count" if "count" in columns else None,
            )
            observable = FitData(
                experiment,
                xid=observable_xid,
                yid=observable_yid,
                task=task_id,
            )
            error_model = self._error_model(key)
            mappings[key] = FitMapping(
                experiment,
                reference=reference,
                observable=observable,
                # a mapping weighted by the counts of its rows has no weight
                # of its own, its counts are its weights
                weight=None if "count" in columns else info.get("weight_mapping", 1.0),
                # the noise of an error model is the one `initialize` builds of
                # the errors of the rows, with its noise parameters
                noise=self.noise_model(key) if error_model is None else None,
                error_model=error_model,
                error_group=info.get("error_group") if error_model else None,
                observable_model=observable_model,
                start=info.get("start"),
            )
        return mappings

    def observable_model(self, key: str) -> ObservableModel | None:
        """Get the observable model of a fit mapping of the problem.

        An observable whose formula is the identifier of an entity of the
        model is the selection of the entity, which keeps its unit. Every
        other observable is an `ObservableModel`: its formula in the
        selections, evaluated on the simulation at the
        measurements, with the observable parameters of every measurement as
        the values of its placeholders. The observable model is read once.

        Args:
            key: key of the fit mapping, see `noise_model`.

        Returns:
            The observable model, `None` for an observable which is an entity.

        Raises:
            ValueError: if the problem has no fit mapping of the key, or if a
                measurement does not have a value for every placeholder.
        """
        if key not in self._observable_models:
            self._observable_models[key] = self._read_observable_model(key)
        return self._observable_models[key]

    def _read_observable_model(self, key: str) -> ObservableModel | None:
        """Read the observable model of a fit mapping, see `observable_model`."""
        observable_id = self.observable_id(key)
        info = self.observable_info(key)
        if info.get("yid_observable"):
            # the selection of the fit which was written
            return None
        observable = self._observables[observable_id]
        sbml_model = self._sbml_model(self._model_of_mapping(key))
        if is_entity(str(observable.formula), sbml_model):
            return None

        def selections(value: Any) -> float | str:
            formula = _formula(value)
            if isinstance(formula, str):
                return selections_of_formula(formula, sbml_model)
            return formula

        placeholders = tuple(str(p) for p in observable.observable_placeholders)
        rows: list[tuple[float | str, ...]] = []
        if placeholders:
            rows = [
                tuple(selections(value) for value in measurement.observable_parameters)
                for measurement in self._measurements.get(key, [])
            ]
        try:
            return ObservableModel(
                formula=selections_of_formula(
                    petab_math_str(observable.formula), sbml_model
                ),
                placeholders=placeholders,
                placeholder_values=tuple(rows),
                unit=info.get("y_unit") or DEFAULT_VALUE_UNIT,
            )
        except ValueError as err:
            raise ValueError(f"Observable '{observable_id}': {err}") from err

    def measurement_rows(self) -> list[tuple[str, int]]:
        """Get the data point of every measurement of the problem.

        The measurements of a fit mapping are its data in the order of their
        time, so the measurement table and the data of the fit differ in
        their order.

        Returns:
            The key of the fit mapping and the position in its data of every
            measurement, in the order of the measurement table.
        """
        positions = {
            id(measurement): (key, position)
            for key, measurements in self._measurements.items()
            for position, measurement in enumerate(measurements)
        }
        return [
            positions[id(measurement)]
            for measurement in self.petab_problem.measurements
        ]

    def observable_id(self, key: str) -> str:
        """Get the observable of a fit mapping of the problem.

        Args:
            key: key of the fit mapping, which is the id of its observable,
                and `<observable>_<experiment>` for an observable which is
                measured in several experiments.

        Returns:
            The id of the observable.

        Raises:
            ValueError: if the problem has no fit mapping of the key.
        """
        if key not in self._observable_ids:
            raise ValueError(
                f"The problem has no fit mapping '{key}', its fit mappings are "
                f"{sorted(self._observable_ids)}."
            )
        return self._observable_ids[key]

    def _error_model(self, key: str) -> ErrorModel | None:
        """Get the error model of a fit mapping, `None` without one.

        The extension names the error model and the error group of a mapping
        whose noise is the one of an error model (`sbmlsim.fit.error_model`):
        the mapping is read with them, and its noise parameters are the
        `NoiseFitParameter`s which `initialize` adds, not parameters of the
        definition, see `fit_parameters`.

        Args:
            key: key of the fit mapping, see `noise_model`.
        """
        data = self.observable_info(key).get("error_model")
        return None if data is None else ErrorModel.from_dict(data)

    def _is_error_model_parameter(self, pid: str) -> bool:
        """Check whether a parameter is a noise parameter of an error model.

        The extension gives such a parameter its group and its role, see
        `NoiseFitParameter`: it is neither a parameter of the definition nor
        of a model, the error model of its mappings adds it.
        """
        return self.extension is not None and "role" in self.extension.parameters.get(
            pid, {}
        )

    def _is_log_error_model(self, key: str) -> bool:
        """Check whether the noise parameters of a mapping are SDs of logarithms of an error model.

        The noise parameter of a measurement of a log-normal error model is
        the standard deviation of the logarithm of its value, `log(gsd)`, the
        known part of its noise, see `sbmlsim.fit.error_model.sd_of_rows`.

        Args:
            key: key of the fit mapping, see `noise_model`.
        """
        model = self._error_model(key)
        return model is not None and model.is_log

    def _is_log_sd(self, key: str) -> bool:
        """Check whether the noise parameters of a mapping are SDs of logarithms.

        The noise of the observable is log-normal and its formula is its one
        placeholder, so the noise parameter of a measurement is the standard
        deviation of the logarithm of its value, `log(gsd)`, which the data
        has as its geometric standard deviation (#403).

        Args:
            key: key of the fit mapping, see `noise_model`.
        """
        noise = self.noise_model(key)
        return (
            noise.distribution is NoiseDistribution.LOG_NORMAL
            and len(noise.placeholders) == 1
            and noise.formula.strip() == noise.placeholders[0]
        )

    def noise_model(self, key: str) -> NoiseModel:
        """Get the noise model of a fit mapping of the problem.

        The noise model is read once, see `_read_noise_model`.

        Args:
            key: key of the fit mapping, which is the id of its observable,
                and `<observable>_<experiment>` for an observable which is
                measured in several experiments.

        Returns:
            The noise model of the fit mapping.

        Raises:
            ValueError: if the problem has no fit mapping of the key, or if a
                measurement does not have a value for every placeholder.
        """
        if key not in self._noise_models:
            self._noise_models[key] = self._read_noise_model(key)
        return self._noise_models[key]

    def _read_noise_model(self, key: str) -> NoiseModel:
        """Read the noise model of a fit mapping of the problem.

        The noise formula and the distribution of the observable are kept as
        they are, with the noise parameters of its measurements as the values
        of the placeholders. The parameters of the parameter table which the
        formula uses and which the fit does not estimate are the parameters of
        the noise model, with their nominal value: a parameter of the noise
        which PEtab estimates is one of them, see the `noise-parameters` gap.

        Args:
            key: key of the fit mapping, see `noise_model`.

        Returns:
            The noise model of the fit mapping.

        Raises:
            ValueError: if the problem has no fit mapping of the key, or if a
                measurement does not have a value for every placeholder.
        """
        observable_id = self.observable_id(key)
        if observable_id not in self._observables:
            raise ValueError(f"The problem has no observable '{observable_id}'.")
        observable = self._observables[observable_id]

        sbml_model = self._sbml_model(self._model_of_mapping(key))

        def selections(value: Any) -> float | str:
            # the identifiers of PEtab are what the model means, i.e. a
            # concentration based species is its concentration `[S]`
            formula = _formula(value)
            if isinstance(formula, str):
                return selections_of_formula(formula, sbml_model)
            return formula

        placeholders = tuple(str(p) for p in observable.noise_placeholders)
        # a placeholder of the observable in the noise formula, e.g. its scale,
        # has the observable parameter of the measurement
        formula_symbols = {
            str(symbol)
            for symbol in getattr(observable.noise_formula, "free_symbols", set())
        }
        observable_placeholders = [
            (k, str(placeholder))
            for k, placeholder in enumerate(observable.observable_placeholders)
            if str(placeholder) in formula_symbols
            and str(placeholder) not in placeholders
        ]
        placeholders += tuple(placeholder for _, placeholder in observable_placeholders)
        expressions: list[Any] = [observable.noise_formula]
        rows: list[tuple[float | str, ...]] = []
        if placeholders:
            for measurement in self._measurements.get(key, []):
                values = list(measurement.noise_parameters) + [
                    measurement.observable_parameters[k]
                    for k, _ in observable_placeholders
                ]
                expressions.extend(values)
                rows.append(tuple(selections(value) for value in values))

        symbols = sorted(
            {
                str(symbol)
                for expression in expressions
                for symbol in getattr(expression, "free_symbols", set())
            }
            - set(placeholders)
        )
        parameters: list[NoiseParameter] = []
        for symbol in symbols:
            if symbol == observable_id:
                continue
            parameter = self._parameters.get(symbol)
            if parameter is None and self._in_model(symbol):
                # an entity of the model, which the simulation selects
                continue
            if parameter is not None and self._is_fit_parameter(parameter):
                # the value is the one of the parameter set, a nominal value
                # is not needed
                continue
            if parameter is None or not _is_number(parameter.nominal_value):
                logger.warning(
                    "The noise formula '%s' of the observable '%s' uses '%s', "
                    "which is not a parameter of the parameter table with a "
                    "nominal value. The log-likelihood of the problem cannot "
                    "be calculated.",
                    observable.noise_formula,
                    observable_id,
                    symbol,
                )
                continue
            parameters.append(
                NoiseParameter(
                    pid=parameter.id,
                    value=_to_float(parameter.nominal_value),
                    estimate=bool(parameter.estimate),
                    lower_bound=float(parameter.lb)
                    if parameter.lb is not None
                    else None,
                    upper_bound=float(parameter.ub)
                    if parameter.ub is not None
                    else None,
                )
            )

        try:
            return NoiseModel(
                formula=str(selections(observable.noise_formula)),
                distribution=NoiseDistribution(str(observable.noise_distribution)),
                placeholders=placeholders,
                placeholder_values=tuple(rows),
                parameters=tuple(parameters),
                observable=observable_id if observable_id in symbols else None,
            )
        except ValueError as err:
            raise ValueError(f"Observable '{observable_id}': {err}") from err

    def _is_fit_parameter(self, parameter: Any) -> bool:
        """Check whether a parameter of the problem is a parameter of the fit.

        Every estimated parameter is a parameter of the fit, see
        `fit_parameters`, and so is a parameter of the extension of a
        validation problem, which the parameter table fixes at the values of
        the fit, see `SbmlsimExtension.role`.

        Args:
            parameter: parameter of the parameter table.
        """
        if parameter.estimate:
            return True
        return (
            self._is_validation
            and self.extension is not None
            and parameter.id in self.extension.parameters
        )

    @property
    def _is_validation(self) -> bool:
        """Check whether the problem is the validation problem of a fit."""
        return self.extension is not None and self.extension.role == "validation"

    def _kind_of(self, key: str) -> MappingKind:
        """Get the kind of the fit mapping of an observable.

        The kind is the one of the extension, training data without one. The
        validation data of a validation problem is the data of its objective,
        which the problem evaluates the fit on, so it is read as the training
        data of the problem: its cost and its log-likelihood are the ones of
        the validation data.

        Args:
            key: the key of the fit mapping, see `observable_info`.
        """
        kind = MappingKind(
            self.observable_info(key).get("kind", MappingKind.TRAINING.value)
        )
        if self._is_validation and kind is MappingKind.VALIDATION:
            return MappingKind.TRAINING
        return kind

    def _selection_of(self, key: str) -> str:
        """Get the selection which observes an observable.

        Without the `sbmlsim` extension the formula of the observable is what
        the fit observes, i.e. the problem of another tool. The math of PEtab
        and the selections do not agree on the amount and the
        concentration of a species, see `sbmlsim.fit.petab_v2.symbols`.
        """
        observable_id = self.observable_id(key)
        sbml_model = self._sbml_model(self._model_of_mapping(key))
        for observable in self.petab_problem.observables:
            if observable.id != observable_id:
                continue
            return selection_of_formula(str(observable.formula), sbml_model)
        raise ValueError(f"The problem has no observable '{observable_id}'.")

    def _in_model(self, sid: str) -> bool:
        """Check whether an identifier is an entity of one of the models."""
        return any(model.has_entity_with_id(sid) for model in self.petab_problem.models)

    def _sbml_model(self, model_id: str) -> Any:
        """Get the `libsbml.Model` for the selected model of an experiment."""
        for model in self.petab_problem.models:
            if model.model_id == model_id:
                return getattr(model, "sbml_model", None)
        raise ValueError(f"The problem has no model '{model_id}'.")

    # --- THE SIMULATION EXPERIMENT AND THE OPTIMIZATION PROBLEM ---

    def experiment_class(self) -> type[SimulationExperiment]:
        """Create the simulation experiment class of the problem.

        Returns:
            A `SimulationExperiment` subclass which holds the models, the
            simulations, the tasks, the datasets and the fit mappings of the
            PEtab problem.
        """
        return _rebuild_petab_experiment(
            _class_name(self.name),
            _PetabExperimentDefinition(
                problem=self.petab_problem,
                base_path=self.base_path,
                name=self.name,
                derived_dir=self.derived_dir,
                sciml=None if self.sciml is None else self.sciml.config,
                _reader=self,
            ),
        )

    def _mapping_keys_of_condition(self, condition_id: str) -> set[str]:
        """Get the fit mappings of the experiments which use a condition.

        A fit mapping of a problem which is read is an observable in the
        experiment of its measurements, so the mappings of a condition are the
        ones of the experiments which reference it.

        Args:
            condition_id: id of the condition.

        Returns:
            The keys of the fit mappings.
        """
        return self._condition_keys.get(condition_id, set())

    @functools.cached_property
    def _condition_keys(self) -> dict[str, set[str]]:
        """Get the keys of the fit mappings of every condition."""
        keys_of_experiment: dict[str, set[str]] = {}
        for key, measurements in self._measurements.items():
            experiment_id = measurements[0].experiment_id or DEFAULT_EXPERIMENT
            keys_of_experiment.setdefault(experiment_id, set()).add(key)
        keys: dict[str, set[str]] = {}
        for experiment in self.petab_problem.experiments:
            for period in experiment.periods:
                for condition_id in period.condition_ids:
                    keys.setdefault(condition_id, set()).update(
                        keys_of_experiment.get(experiment.id, set())
                    )
        return keys

    def _estimated_parameter_ids(self) -> set[str]:
        """Get the ids of the parameters the PEtab problem estimates.

        This is what tells a versioned parameter's binding, whose target
        value is such an id, apart from a value the layer does not support,
        see `_simulation_of_periods` and `_versions`.

        Returns:
            The ids of the parameters of the problem with `estimate=True`,
            and of the parameters of the fit of a validation problem, see
            `_is_fit_parameter`.
        """
        return {
            p.id for p in self.petab_problem.parameters if self._is_fit_parameter(p)
        }

    def _versions(self) -> dict[str, tuple[str, set[str]]]:
        """Get the versioned parameters of the problem, from its conditions.

        A condition of a problem which `sbmlsim` wrote, i.e. one with the
        `sbmlsim` extension, which assigns an estimated parameter to an
        entity of the model is a version when the parameter is assigned to
        this entity only: the entity is estimated separately for the
        experiments which carry the condition, as the fit was defined. In
        every other case the estimated parameter is a parameter of the model
        the fit simulates, which the condition reads like a formula at the
        time of its period, see `_period_changes`: a version is applied
        before the initialization, which a condition of a later period or
        after a pre-equilibration is not. A change whose
        value is a number stays a change of the timecourse and is not a
        version, see `_simulation_of_periods`, and a change of the input of a
        network is the input, which its hybridization holds. The versions are
        read once.

        Returns:
            For every estimated parameter which is the value of such a change,
            the entity of the model it writes and the ids of the fit mappings
            of the experiments which use a condition assigning it.
        """
        return self._version_table

    @functools.cached_property
    def _version_table(self) -> dict[str, tuple[str, set[str]]]:
        """Get the versioned parameters, see `_versions`."""
        if self.extension is None:
            return {}
        estimated = self._estimated_parameter_ids()
        targets: dict[str, set[str]] = {}
        keys: dict[str, set[str]] = {}
        condition_models: dict[str, set[str]] = {}
        later_conditions: set[str] = set()
        for experiment in self.petab_problem.experiments:
            model_id = self._model_of_experiment(experiment.id)
            periods = sorted(experiment.periods, key=lambda period: period.time)
            for k, period in enumerate(periods):
                for condition_id in period.condition_ids:
                    condition_models.setdefault(condition_id, set()).add(model_id)
                    if k > 0:
                        later_conditions.add(condition_id)
        timed_parameters: set[str] = set()
        for condition in self.petab_problem.conditions:
            for change in condition.changes:
                value = str(change.target_value)
                if value not in estimated:
                    continue
                if self.sciml is not None and change.target_id in self.sciml.input_ids:
                    # the input of a network, which its hybridization holds
                    continue
                # the id means what the model means, a concentration based
                # species is its concentration
                if condition.id in later_conditions:
                    timed_parameters.add(value)
                for model_id in condition_models.get(condition.id, set()):
                    targets.setdefault(value, set()).add(
                        selection_of_target(
                            change.target_id, self._sbml_model(model_id)
                        )
                    )
                keys.setdefault(value, set()).update(
                    self._mapping_keys_of_condition(condition.id)
                )
        versions: dict[str, tuple[str, set[str]]] = {}
        for pid, entities in targets.items():
            if pid in timed_parameters:
                continue
            if len(entities) > 1:
                logger.debug(
                    "The estimated parameter '%s' is assigned to %s, the "
                    "conditions read it.",
                    pid,
                    sorted(entities),
                )
                continue
            versions[pid] = (next(iter(entities)), keys[pid])
        return versions

    def fit_parameters(self) -> list[FitParameter]:
        """Get the parameters which are estimated.

        The parameters of the fit of a validation problem are not estimated in
        its parameter table, they are the parameters of the fit at the values
        the problem evaluates, see `_is_fit_parameter`.

        A parameter which a condition assigns to an entity of the model, see
        `_versions`, is a versioned parameter, built with the `target` it
        writes and the `mappings` selector of its keys. Every other parameter
        writes itself: an entity of the model, or a parameter which the model
        the fit simulates gets, e.g. a parameter of the noise, see `models`.

        Returns:
            The parameters with their bounds, their start value and, if the
            problem carries the extension, their unit.
        """
        versions = self._versions()
        parameters: list[FitParameter] = []
        networks: list[FitParameter] = (
            []
            if self.sciml is None
            else self.sciml.fit_parameters(lambda sid: self._unit_of(sid, None))
        )
        handled = {p.pid for p in networks}
        if self.sciml is not None:
            handled |= self.sciml.parameter_ids
        for parameter in self.petab_problem.parameters:
            if not self._is_fit_parameter(parameter) or parameter.id in handled:
                continue
            if self._is_error_model_parameter(parameter.id):
                # a noise parameter of an error model, which `initialize` adds
                # as a `NoiseFitParameter` of its group and role
                continue
            # a parameter which is not an entity of the model, e.g. of the
            # noise or of an observable, is a parameter of the model the fit
            # simulates, see `models`
            target, keys = versions.get(parameter.id, (None, set()))
            info = (
                self.extension.parameters.get(parameter.id, {})
                if self.extension
                else {}
            )
            nominal = parameter.nominal_value
            start_value = info.get("start_value")
            if start_value is None and isinstance(nominal, int | float):
                start_value = float(nominal)
            lower_bound = float(parameter.lb) if parameter.lb is not None else -np.inf
            upper_bound = float(parameter.ub) if parameter.ub is not None else np.inf
            if start_value is not None and not (
                lower_bound <= start_value <= upper_bound
            ):
                # PEtab evaluates a problem at the nominal values, see
                # `nominal_parameters`, an optimizer starts in the bounds
                clipped = float(np.clip(start_value, lower_bound, upper_bound))
                logger.warning(
                    "The nominal value '%s' of the parameter '%s' is outside of "
                    "its bounds [%s, %s], the fit starts at '%s'.",
                    start_value,
                    parameter.id,
                    lower_bound,
                    upper_bound,
                    clipped,
                )
                start_value = clipped
            parameters.append(
                FitParameter(
                    pid=parameter.id,
                    start_value=start_value,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                    # PEtab has no units, a parameter is in the unit the
                    # model gives it; a versioned parameter is not an entity
                    # itself, so its unit is the one of its target
                    unit=info.get("unit")
                    or self._unit_of(target or parameter.id, None),
                    target=target,
                    mappings=filter_keys(keys) if target is not None else None,
                    scale=self._scale_of(parameter, info),
                    prior=_prior(parameter),
                )
            )
        return parameters + networks

    def nominal_parameters(self, problem: OptimizationProblem) -> ParameterSet:
        """Get the nominal values of the parameters of the fit of the problem.

        The nominal value of PEtab is the value a problem is evaluated at,
        e.g. by the test suite, and it may be outside of the bounds of the
        parameter, while the start value of the `FitParameter` is in them. A
        parameter without a nominal value in the parameter table, e.g. an
        element of a network, has the one of
        `sbmlsim.fit.petab_v2.likelihood.nominal_parameters`.

        Args:
            problem: initialized optimization problem of the reader.

        Returns:
            The parameter set `nominal`.
        """
        defaults = nominal_parameters(problem)
        x = []
        for pid in problem.pids:
            parameter = self._parameters.get(pid)
            nominal = parameter.nominal_value if parameter is not None else None
            x.append(
                float(nominal)
                if isinstance(nominal, int | float)
                else defaults.values[pid]
            )
        return ParameterSet.from_fit_parameters(
            parameters=problem.parameters,
            x=x,
            sid="nominal",
            provenance=f"nominal values of the PEtab problem '{self.name}'",
            units=problem.parameter_units,
        )

    def _scale_of(
        self, parameter: Any, info: dict[str, Any]
    ) -> ParameterScaleType | None:
        """Get the scale of a parameter.

        PEtab v2 has no scale of a parameter. The `sbmlsim` extension carries
        it by its name, and the problems of PEtab SciML carry the column
        `parameterScale`, which is read for them when the extension does not
        give the scale. Without either, a parameter whose lower bound is not
        positive is searched on the linear scale, which the logarithmic
        scales of the settings do not allow: e.g. a parameter which a problem
        estimates as its logarithm, `log10_k`, as the encodings of PEtab v2 of
        the benchmark collection and `petab1to2` with `reparametrize` do.

        Args:
            parameter: parameter of the parameter table.
            info: what the `sbmlsim` extension says about the parameter.

        Returns:
            The scale, `None` for a parameter without a scale, which is the
            scale of the settings.

        Raises:
            ValueError: if the scale of the extension is not the name of a
                `ParameterScaleType`, or if the column `parameterScale` has a
                value which is not a scale.
        """
        name = info.get("scale")
        if name is not None:
            if name not in ParameterScaleType.__members__:
                raise ValueError(
                    f"The 'sbmlsim' extension gives the parameter "
                    f"'{parameter.id}' the scale '{name}', which is not one of "
                    f"{list(ParameterScaleType.__members__)}."
                )
            return ParameterScaleType[name]
        if self.sciml is not None:
            # the import needs the extra `sciml-authoring`
            from sbmlsim.fit.petab_v2.sciml import parameter_scale

            return parameter_scale(parameter)
        if parameter.lb is not None and not float(parameter.lb) > 0.0:
            return ParameterScaleType.LINEAR
        return None

    def mapping_collections(
        self, experiment_class: type[SimulationExperiment]
    ) -> list[FitMappingCollection]:
        """Get the fit mapping collections of the problem, one per experiment.

        An experiment of PEtab is a simulation with its conditions, and the
        observables which are measured in it are the mappings which belong
        together, i.e. one `FitMappingCollection` per experiment of the problem.
        The collection carries the id of the experiment and, with the `sbmlsim`
        extension, the kind the mappings had; without it everything is training
        data, which is what a PEtab problem means.

        Args:
            experiment_class: the simulation experiment the mappings belong to.

        Returns:
            The collections, in the order of the experiments of the problem.
        """
        by_experiment: dict[str, list[str]] = {}
        for key, measurements in self._measurements.items():
            experiment_id = measurements[0].experiment_id or DEFAULT_EXPERIMENT
            by_experiment.setdefault(experiment_id, []).append(key)

        collections: list[FitMappingCollection] = []
        for experiment_id, mappings in by_experiment.items():
            kinds = {self._kind_of(key) for key in mappings}
            if len(kinds) > 1:
                # an experiment whose observables are used differently is one
                # collection per kind, the kind belongs to the selection
                for kind in sorted(kinds):
                    selected = [key for key in mappings if self._kind_of(key) is kind]
                    collections.append(
                        self._collection(
                            experiment_class,
                            sid=f"{experiment_id}_{kind.value}",
                            mappings=selected,
                            kind=kind,
                        )
                    )
                continue
            collections.append(
                self._collection(
                    experiment_class,
                    sid=experiment_id,
                    mappings=mappings,
                    kind=next(iter(kinds)),
                )
            )
        return collections

    @staticmethod
    def _collection(
        experiment_class: type[SimulationExperiment],
        sid: str,
        mappings: list[str],
        kind: MappingKind,
    ) -> FitMappingCollection:
        """Create one collection of the mappings of an experiment."""
        return FitMappingCollection(
            experiment=experiment_class,
            sid=sid,
            mappings=mappings,
            kind=kind,
            # the weights of the mappings are the weights the fit was defined
            # with, see `PetabExporter._weight_mapping`
            use_mapping_weights=True,
        )

    def to_optimization_problem(self, opid: str | None = None) -> OptimizationProblem:
        """Build the optimization problem of the PEtab problem.

        Args:
            opid: id of the problem, the id of the PEtab problem by default.

        Returns:
            The problem, which is not initialized: `initialize(settings)` with
            the `settings` of the reader resolves its data.
        """
        experiment_class = self.experiment_class()
        return OptimizationProblem(
            opid=opid or self.name,
            mapping_collections=self.mapping_collections(experiment_class),
            fit_parameters=self.fit_parameters(),
            base_path=self.base_path,
            data_path=self.base_path,
            hybridizations=None if self.sciml is None else self.sciml.hybridizations(),
            prior_correlation=self.prior_correlation(),
            draw_seed=None if self.extension is None else self.extension.draw_seed,
        )

    def prior_correlation(self) -> Covariance | None:
        """Get the correlation of the priors of the extension, see `sbmlsim.fit.priors`.

        Returns:
            The correlation, `None` for independent priors, which a problem
            without the extension has.
        """
        if self.extension is None or self.extension.prior_correlation is None:
            return None
        from sbmlsim.uncertainty.covariance import Covariance

        return Covariance.from_dict(self.extension.prior_correlation)


def _local_path(location: AnyUrl | Path | str) -> Path:
    """Get the local path of a location of a PEtab configuration.

    `petab` parses a location into a URL when it can, a `Path` otherwise, so
    a path of windows, whose drive looks like the scheme of a URL, and a `file`
    URL both arrive as `AnyUrl`.

    Args:
        location: path or URL of the configuration, e.g. its `base_path`.

    Returns:
        The path of the location on this machine.

    Raises:
        ValueError: if the location is a URL of a server.
    """
    if not isinstance(location, AnyUrl):
        return Path(location)
    if location.scheme == "file":
        return Path(url2pathname(location.path or ""))
    if len(location.scheme) == 1 and location.host is None:
        return Path(str(location))
    raise ValueError(
        f"The files of the PEtab problem are at '{location}', which is not a "
        f"directory of this machine: download the problem and read it from there."
    )


def _class_name(name: str) -> str:
    """Get a python class name from the name of a problem."""
    parts = [part for part in name.replace("-", "_").split("_") if part]
    class_name = "".join(part[:1].upper() + part[1:] for part in parts)
    if not class_name or class_name[0].isdigit():
        class_name = f"Petab{class_name}"
    return class_name


def _prior(parameter: Any) -> Prior | None:
    """Get the prior of a parameter of the parameter table, `None` without one."""
    distribution = parameter.prior_distribution
    if distribution is None:
        return None
    return Prior(
        distribution=getattr(distribution, "value", distribution),
        parameters=tuple(float(value) for value in parameter.prior_parameters),
    )


def _to_float(value: Any) -> float:
    """Get the number of a value of PEtab, which is a sympy expression."""
    return float(value)


def _formula(value: Any) -> float | str:
    """Get a value of PEtab as a number or as a formula of the math of PEtab.

    Args:
        value: sympy expression of a noise formula or of a noise parameter.

    Returns:
        The number as a `float` if the value is one, the formula as a string
        otherwise.
    """
    if _is_number(value):
        return _to_float(value)
    return petab_math_str(value)


def _is_number(value: Any) -> bool:
    """Check whether a value of PEtab is a finite number and not an id.

    Used for a noise parameter of a measurement and for the target value of a
    condition change, both of which are a number or the id of a parameter.
    """
    try:
        return np.isfinite(float(value))
    except TypeError, ValueError:
        return False


def from_petab(
    yaml_file: Path, opid: str | None = None, *, derived_dir: Path | None = None
) -> tuple[OptimizationProblem, FitSettings]:
    """Read a PEtab v2 problem as an optimization problem.

    Args:
        yaml_file: path of the YAML file of the PEtab problem.
        opid: id of the optimization problem.
        derived_dir: directory for compiled models, next to the source model
            by default.

    Returns:
        The problem and the settings of the fit, i.e. what `run_optimization`
        needs. The settings are the defaults if the problem does not carry the
        `sbmlsim` extension.
    """
    reader = PetabReader.from_yaml(Path(yaml_file), derived_dir=derived_dir)
    return reader.to_optimization_problem(opid=opid), reader.settings
