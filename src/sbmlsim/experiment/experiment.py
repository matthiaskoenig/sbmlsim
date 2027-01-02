"""SimulationExperiments and helpers."""

import importlib
import json
import logging
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from pint.errors import UndefinedUnitError
from pint.facets.plain import PlainUnit

from sbmlsim import parallel
from sbmlsim.data import Data, DataSet, check_sel
from sbmlsim.engine import check_removed
from sbmlsim.experiment import progress
from sbmlsim.experiment.draws import UncertaintyRun, apply_uncertainty
from sbmlsim.experiment.progress import Phase, PhaseClock
from sbmlsim.figure_formats import figure_formats_of
from sbmlsim.fit import FitMapping
from sbmlsim.fit.objects import FitDataInitialized
from sbmlsim.memory import release_freed_memory
from sbmlsim.model import AbstractModel, SBMLModel
from sbmlsim.plot import Figure, FigureSettings
from sbmlsim.plot.points import point_linestyles
from sbmlsim.result import ScanResult
from sbmlsim.result.scan import POINT, STATUS, TIME
from sbmlsim.serialization import ObjectJSONEncoder, relative_path
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulation.observables import PK, Observable
from sbmlsim.simulator import OnError, Simulator
from sbmlsim.task import Task
from sbmlsim.units import (
    Quantity,
    UnitRegistry,
    UnitsInformation,
    unit_identifiers,
)
from sbmlsim.units import ureg as package_ureg

if TYPE_CHECKING:
    # the chart builder of sbmlsim-core, imported when a figure is drawn, so
    # importing sbmlsim imports no bindings of sbmlsim-core
    from sbmlsim.experiment.sharing import Transfers
    from sbmlsim.plot.chart import Chart

logger = logging.getLogger(__name__)


#: folder of the datasets in the output path of an experiment, which keeps
#: the tables of the data apart from the figures and the results
DATASETS_DIR = "datasets"

#: the key of the failure of a `charts()` which raised, no valid figure key
HOOK_FAILURE = "charts()"


def _not_a_chart(cls: type, key: str, figure: object) -> str:
    """Get the message of a figure of `charts()` which is no `Chart`."""
    kind = type(figure)
    return (
        f"The figure '{key}' of {cls.__name__}.charts() is a "
        f"{kind.__module__}.{kind.__qualname__}, not a sbmlsim.plot.Chart: every "
        f"figure is drawn by the renderer of sbmlsim-core, so draw it with the "
        f"chart builder (sbmlsim.plot.Chart) or describe it in figures(). "
        f"Figures of matplotlib are no longer saved."
    )


class SimulationExperiment:
    """Generic simulation experiment.

    Consists of models, datasets, simulations, tasks, results, processing, figures
    """

    #: the settings of the figures of the experiment, overrides of the settings
    #: of the run by the names of the fields of `FigureSettings`, which the
    #: settings of a figure override in turn (`Figure(settings=...)`). A
    #: subclass assigns a read-only mapping of its own, e.g.
    #: `figure_settings = MappingProxyType({"legend_fontsize": 10})`, which its
    #: subclasses inherit;
    #: `MappingProxyType({**Base.figure_settings, "fig_dpi": 300})` extends the
    #: one of a base. Checked at `initialize`.
    figure_settings: ClassVar[Mapping[str, Any]] = MappingProxyType({})

    #: Earliest time needed by every figure and mapping in an uncertainty
    #: report, after time shifts. Opt in only for studies with bounded axes
    #: and no consumers of the earlier trajectory. Exports always stay whole.
    uncertainty_report_start: ClassVar[tuple[float, str] | None] = None

    #: Opt into sharing included studies whose simulations are named
    #: <experiment id><separator><simulation id>, see simulation_sources.
    study_separator: ClassVar[str | None] = None

    @classmethod
    def preload_in_forkserver(cls) -> None:
        """Load what every worker which runs the experiment loads, once for all.

        The forkserver of a pool calls it for every experiment class it
        imported (the modules of `preload`, see `sbmlsim.parallel`), after
        its imports, and the workers it forks inherit what it loaded, e.g. a
        model compiled in a cache of the process, instead of loading it each.
        Nothing else calls it, and under the start method `spawn` there is
        no forkserver. It does nothing by default.

        An override loads into a cache which the experiments read (a model
        loaded in the forkserver is the one a worker would load, so the
        results do not change), keys it by what decides its content (e.g.
        the modification time of a file), starts no thread (a fork of a
        process which runs threads may deadlock) and raises for nothing it
        cannot load: the forkserver logs the error and goes on, and a worker
        loads it itself.
        """

    def __init__(
        self,
        sid: str | None = None,
        base_path: Path | None = None,
        data_path: Path | Iterable[Path] | None = None,
        ureg: UnitRegistry | None = None,
        **kwargs,
    ):
        """SimulationExperiement.

        :param sid:
        :param base_path:
        :param data_path:
        :param ureg:
        :param kwargs: the settings of the experiment, `settings`; a removed
            setting, `engine` or `jit_optimization`, raises a `TypeError`
            naming it, see `sbmlsim.engine.REMOVED_ARGUMENTS`.
        """
        check_removed(kwargs, type(self).__name__)
        self.sid: str = sid if sid else self.__class__.__name__
        # the simulator is set by the ExperimentRunner
        self.simulator: Simulator | None = None

        if base_path:
            base_path = Path(base_path).resolve()
            if not base_path.exists():
                raise OSError(f"base_path '{base_path}' does not exist")
        # without a base path a relative path is resolved against the working
        # directory, an absolute path or a dataset of the experiment needs none
        self.base_path = base_path

        data_paths: list[Path] | None = None
        if data_path:
            if isinstance(data_path, (str, Path)):
                data_paths = [Path(data_path).resolve()]
            else:
                data_paths = [Path(p).resolve() for p in data_path]
            for p in data_paths:
                if not p.exists():
                    raise OSError(f"data_path '{p}' does not exist")
        self.data_path: list[Path] | None = data_paths

        # single UnitRegistry per SimulationExperiment (can be shared)
        if not ureg:
            ureg = package_ureg
        self.ureg = ureg

        # settings
        self.settings = kwargs

        # init variables
        self._models: dict[str, SBMLModel] = {}
        self._data: dict[str, Data] = {}
        self._datasets: dict[str, DataSet] = {}
        self._fit_mappings: dict[str, FitMapping] = {}
        self._simulations: dict[str, Simulation | Scan] = {}
        self._observables: dict[str, Observable] = {}
        self._tasks: dict[str, Task] = {}
        self._figures: dict[str, Figure] = {}
        self._results: dict[str, ScanResult] = {}
        self._transfers: Transfers | None = None
        self._report_only = False
        # the results were released after the run wrote its outputs
        self._results_released: bool = False
        # the engine of the simulator which ran the tasks, see `to_dict`
        self._engine: str | None = None

    def initialize(self) -> None:
        """Initialize SimulationExperiment.

        Initialization must be separated from object construction due to
        the parallel execution of the problem later on.
        Certain objects cannot be serialized and must be initialized.

        With the setting `uncertainty`, an `UncertaintyRun`, every simulation
        runs over the draws of the fitted parameters and the curves of the
        simulations become bands, see
        `sbmlsim.experiment.draws.apply_uncertainty`.
        """
        try:
            # initialized from the outside
            # self._models: dict[str, AbstractModel] = self.models()
            self._datasets.update(self.datasets())
            self._simulations.update(self.simulations())
            self._observables.update(self.observables())
            self._tasks.update(self.tasks())
            self._data.update(self.data())
            self._figures.update(self.figures())
            self._fit_mappings.update(self.fit_mappings())

            # validation of information
            self._check_keys()
            self._check_types()
            self._check_task_data()
            self._check_figures()
            self._check_hooks()
            FigureSettings.check(self.figure_settings, f"the experiment '{self.sid}'")
            run = self.uncertainty
        except Exception as err:
            # a note and no log entry: the runner logs the error of an experiment
            # once, with its traceback, which shows the note
            err.add_note(f"The experiment '{self.sid}' cannot be initialized.")
            raise
        if run is not None:
            try:
                apply_uncertainty(self, run)
                self._check_figures()
            except Exception as err:
                err.add_note(
                    f"The experiment '{self.sid}' cannot run over the draws of the "
                    f"fitted parameters."
                )
                raise

    @property
    def uncertainty(self) -> UncertaintyRun | None:
        """The draws of the fitted parameters of a run over them, `None` otherwise.

        The setting `uncertainty` of the experiment, which a run over the draws
        gives every experiment, see `sbmlsim.experiment.draws`.

        Raises:
            TypeError: if the setting `uncertainty` is no `UncertaintyRun`.
        """
        run = self.settings.get("uncertainty")
        if run is not None and not isinstance(run, UncertaintyRun):
            raise TypeError(
                f"The setting 'uncertainty' of '{self.sid}' is no UncertaintyRun: "
                f"{run!r}."
            )
        return run

    def across(self) -> str | None:
        """Get the dimension of the draws of the fitted parameters, `None` without.

        The dimension over which a run over the draws (`uncertainty`) varies
        the fitted parameters, which a figure or an analysis of a scan of the
        experiment leaves out of its own dimensions or makes a band of, e.g.
        `sbmlsim.result.scan.point_band(result, ..., across=self.across())`.
        """
        run = self.uncertainty
        return None if run is None else run.id

    def __str__(self) -> str:
        """Get string representation."""
        info = [
            f"*** SimulationExperiment: {self.__class__.__name__} ***",
            f"{'data':20} {list(self._data.keys())}",
            f"{'datasets':20} {list(self._datasets.keys())}",
            f"{'fit_mappings':20} {list(self._fit_mappings.keys())}",
            f"{'simulations':20} {list(self._simulations.keys())}",
            f"{'observables':20} {list(self._observables.keys())}",
            f"{'tasks':20} {list(self._tasks.keys())}",
            f"{'results':20} {list(self._results.keys())}",
            f"{'figures':20} {list(self._figures.keys())}",
        ]
        return "\n".join(info)

    def Q(
        self,
        value: Any,
        unit: str | PlainUnit | None = None,
        model: str | None = None,
    ) -> Quantity:
        """Create a quantity in a unit of pint and of the unit ids of the models.

        The runner loads the models of an experiment before `initialize`, so
        the unit ids of a model are known in `simulations()` and later, e.g.
        `self.Q(10, "mg_per_min")`; a unit id is replaced by its expression,
        see `UnitsInformation.quantity`. Before the models are loaded `Q`
        takes the units of pint. `sbmlsim.Q` takes the units of pint only. A
        unit of pint, e.g. the `units` of a quantity, is taken as it is.

        Args:
            value: the magnitude, a number or an array.
            unit: the unit, a string or a unit of pint, dimensionless without
                one.
            model: the id of the model whose unit ids the unit has. Without
                it a unit id must have the same expression in every model of
                the experiment which has it.

        Returns:
            The quantity.

        Raises:
            ValueError: for a `model` which is no loaded model of the
                experiment, and without `model` for a unit id which models of
                the experiment define differently.
            UndefinedUnitError: for a unit which is neither a unit of pint nor
                a unit id of the models.
        """
        units = self._model_unit_information()
        if model is not None:
            if model not in units:
                raise ValueError(
                    f"'{model}' is not loaded as a model of the experiment "
                    f"'{self.sid}', its loaded models are {sorted(units)}. The "
                    f"runner loads the models before `initialize`, the unit ids "
                    f"of a model work in `simulations()` and later."
                )
            return units[model].quantity(value, unit)
        # the unit ids of the models which the unit has, in the units of the
        # experiment, which resolve the unit as the units of a model do
        common = UnitsInformation(
            {},
            self.ureg,
            unit_ids=self._unit_ids(unit, units) if isinstance(unit, str) else None,
        )
        try:
            return common.quantity(value, unit)
        except UndefinedUnitError as err:
            if units:
                err.add_note(
                    f"The loaded models of the experiment '{self.sid}' are "
                    f"{sorted(units)}."
                )
            else:
                err.add_note(
                    f"The models of the experiment '{self.sid}' are not loaded "
                    f"and `Q` takes the units of pint. The runner loads the "
                    f"models before `initialize`, the unit ids of a model work "
                    f"in `simulations()` and later."
                )
            raise

    def _model_unit_information(self) -> dict[str, UnitsInformation]:
        """Get the units of the loaded models of the experiment, by model id."""
        units: dict[str, UnitsInformation] = {}
        for model_id, model in self._models.items():
            # a model of an experiment which the runner did not load is the
            # abstract model, without units
            uinfo = getattr(model, "uinfo", None)
            if isinstance(uinfo, UnitsInformation):
                units[model_id] = uinfo
        return units

    def _unit_ids(
        self, unit: str, units: Mapping[str, UnitsInformation]
    ) -> dict[str, str]:
        """Get the expressions of the unit ids of a unit in the models.

        Args:
            unit: the unit.
            units: the units of the models by model id.

        Returns:
            The expression of every identifier of the unit which is a unit id
            of a model.

        Raises:
            ValueError: if models define a unit id of the unit differently.
        """
        unit_ids: dict[str, str] = {}
        for uid in unit_identifiers(unit):
            expressions = {
                model_id: uinfo.unit_ids[uid]
                for model_id, uinfo in units.items()
                if uid in uinfo.unit_ids
            }
            if len(set(expressions.values())) > 1:
                defined = ", ".join(
                    f"'{model_id}': '{expression}'"
                    for model_id, expression in expressions.items()
                )
                raise ValueError(
                    f"The unit id '{uid}' of the unit '{unit}' differs between "
                    f"the models of the experiment '{self.sid}' ({defined}): "
                    f"give the model whose unit it is, `Q(value, unit, "
                    f"model=...)`."
                )
            if expressions:
                unit_ids[uid] = next(iter(expressions.values()))
        return unit_ids

    def variant_of(self, simulation: str) -> str | None:
        """Get the variant of the model of the project a simulation runs on.

        The hook of a framework which builds a model per group of subjects
        (a variant of the model of a `Project`, e.g. a build per population), which
        `sbmlsim.run verify dump` stores per task, so that a study which moves to
        another build is found. A class method of a subclass may implement it
        as well. By default the experiment says nothing and `verify` takes the
        variant whose file is the source of the model of the task.

        Args:
            simulation: the key of the simulation of a task.

        Returns:
            The name of the variant, `None` to leave it to the project.
        """
        return None

    def models(self) -> dict[str, AbstractModel | Path]:
        """Define model definitions.

        The child classes fill out the information.
        """
        return {}

    def datasets(self) -> dict[str, DataSet]:
        """Define dataset definitions (experimental data).

        The child classes fill out the information.
        """
        return {}

    def simulation_sources(self) -> Mapping[str, tuple[str, str]]:
        """Identify simulations included from other experiments in this run.

        Return local simulation ids mapped to pairs of experiment id and
        simulation id. The runner may co-schedule such experiments and hand
        over columns when their resolved requests match. A figure also runs
        alone, without the studies it includes. Override this method if
        the names of the simulations do not follow a common convention.
        """
        if not self.study_separator:
            return {}
        sources = {}
        for sid in self._simulations:
            study, separator, key = sid.partition(self.study_separator)
            if study and separator and key:
                sources[sid] = (study, key)
        return sources

    def uncertainty_report_outputs(
        self, simulation_id: str
    ) -> tuple[Sequence[Observable], Sequence[str]] | None:
        """Choose the observables and selections of a report-only task.

        Return None to use all outputs of the task. This hook is only for
        uncertainty figures that can consume reductions instead of entire
        trajectories. Kept or exported results and fit mappings always use
        the original task outputs.
        """
        return None

    def simulations(self) -> Mapping[str, Simulation | Scan]:
        """Define simulation definitions.

        The child classes fill out the information.
        """
        return {}

    def observables(self) -> dict[str, Observable]:
        """Define the observables of the experiment, by their id.

        A `Formula`, `PK` or `Custom` of `sbmlsim.simulation.observables`. A
        `Data` of a task reads an observable by its id and a parameter of a
        `PK` observable as `<id>.<parameter>`; a task computes the observables
        its data read, see `_run_tasks`. The child classes fill out the
        information.
        """
        return {}

    def tasks(self) -> dict[str, Task]:
        """Define task definitions.

        The child classes fill out the information.
        """
        return {}

    def data(self) -> dict[str, Data]:
        """Define the data of the experiment, including functions of other data.

        This determines the selection in the model.

        The data of tasks, fit mappings and figures determines the selections
        of a simulation experiment; registering the data of a figure here is no
        longer needed. Registered data of a task which no figure or mapping
        reads still counts, e.g. via `add_selections_data`.
        """
        return {}

    def figures(self) -> dict[str, Figure]:
        """Figure definition.

        The data the curves and areas of the figures read counts for the
        selections of the tasks, it needs no registration in `data()`.

        Most figures do not require access to concrete data, but only abstract
        data concepts.
        """
        return {}

    def _check_hooks(self) -> None:
        """Check that the experiment defines no hook of an earlier name.

        Raises:
            TypeError: for a class which defines `figures_mpl()`, the name of
                `charts()` up to sbmlsim 0.62, which would never be called, so
                its figures would be dropped without a word.
        """
        for cls in type(self).__mro__:
            if cls is not SimulationExperiment and "figures_mpl" in vars(cls):
                raise TypeError(
                    f"{cls.__name__} defines `figures_mpl()`, the hook of the charts "
                    f"of sbmlsim 0.62 and earlier, which is `charts()` now: rename "
                    f"the method, it returns the same charts."
                )

    def charts(self) -> Mapping[str, Chart]:
        """Figures drawn after the run, outside of the figure model.

        The hook of figures the figure model cannot describe, called after
        the tasks ran, so the figures read the results. Every figure is a
        `Chart` (`sbmlsim.plot.Chart`), drawn by the renderer of sbmlsim-core
        as the figures of `figures()` are and written with its spec. Any other
        object, e.g. a figure of matplotlib, fails under its key with a
        `TypeError`, see `hook_figures`.

        Selections accessed in these figures must be registered beforehand
        via the data of the experiment.

        A figure is styled with the settings of the experiment,
        `FigureSettings.resolve(experiment=self.figure_settings)`, e.g. its
        `fig_titlesize`; the settings of a run (`figure_settings=` of `run`)
        do not reach this method.
        """
        return {}

    def fit_mappings(self) -> dict[str, FitMapping]:
        """Define fit mappings.

        Mapping reference data on observables.
        Used for the optimization of parameters.
        The child classes fill out the information.
        """
        return {}

    # --- DATA ------------------------------------------------------------------------
    def add_data(self, d: Data) -> None:
        """Add data to the tracked data."""
        self._data[d.sid] = d

    def add_selections_data(
        self,
        selections: Iterable[str],
        task_ids: Iterable[str] | None = None,
    ) -> None:
        """Add selections to given tasks.

        The data for the selections will be part of the results.

        Selections are necessary to access data from simulations.
        Here these selections are added to the tasks. If no tasks are given,
        the selections are added to all tasks.

        :param reset: drop and reset all selections.
        """
        # FIXME: handle reset
        # if reset is False:
        #     self._data = {}

        if task_ids is None:
            task_ids = self._tasks.keys()

        for task_id in task_ids:
            for selection in selections:
                self.add_data(Data(index=selection, task=task_id))

    # --- RESULTS ---------------------------------------------------------------------
    @property
    def results(self) -> dict[str, ScanResult]:
        """Access simulation results.

        Results are mapped on tasks based on the task_ids. E.g.
        to get the results for the task with id 'task_glciv' use
        ```
            simexp.results["task_glciv"]
            self.results["task_glciv"]
        ```
        """
        if self._results_released:
            raise RuntimeError(
                f"The results of '{self.sid}' were released once its outputs were "
                f"written; run it with `keep_results=True` to keep them."
            )
        if self._results is None:
            self._run_tasks(self.simulator)
        return self._results

    # --- VALIDATION ------------------------------------------------------------------
    def _check_keys(self) -> None:
        """Check keys in information dictionaries.

        Raises:
            ValueError: for a key which is no string or a duplicate, and for the
                keys which are no valid SIds, all of them in one error.
        """
        # string keys for main objects must be unique on SimulationExperiment
        all_keys = {}
        allowed_types = dict
        pattern_sid = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
        # every key which is no SId, so that one run names all of them
        invalid: list[str] = []
        for field_key in [
            "_models",
            "_datasets",
            "_simulations",
            "_observables",
            "_tasks",
            "_data",
            "_figures",
            "_fit_mappings",
        ]:
            field = getattr(self, field_key)

            if not isinstance(field, allowed_types):
                raise ValueError(
                    f"SimulationExperiment '{self.sid}': '{field_key} must be a "
                    f"'{allowed_types}', but '{field}' is type '{type(field)}'. "
                    f"Check that the respective definition returns an object of type "
                    f"'{allowed_types}. Often simply the return statement is missing "
                    f"(returning NoneType)."
                )

            for key in getattr(self, field_key):
                if not isinstance(key, str):
                    raise ValueError(
                        f"'{field_key} keys must be str: '{key} -> {type(key)}'"
                    )
                if not pattern_sid.fullmatch(key):
                    invalid.append(f"{field_key} key '{key}'")
                    continue

                if key in all_keys:
                    raise ValueError(
                        f"Duplicate key '{key}' for '{field_key}' and '{all_keys[key]}'"
                    )
                all_keys[key] = field_key

        if invalid:
            raise ValueError(
                f"The keys of the experiment '{self.sid}' must be valid SIds "
                f"({pattern_sid.pattern}), {len(invalid)} "
                f"{'is' if len(invalid) == 1 else 'are'} not: {', '.join(invalid)}"
            )

    def _check_types(self):
        """Check for correctness of types."""
        for key, dset in self._datasets.items():
            if not isinstance(dset, DataSet):
                # FIXME: relaxing for now (re-enable) !!!
                logger.error(
                    "datasets must be of type DataSet, but dataset '%s' has type: '%s'",
                    key,
                    type(dset),
                )
                # raise ValueError(
                #     f"datasets must be of type DataSet, but "
                #     f"dataset '{key}' has type: '{type(dset)}'"
                # )

        for key, model in self._models.items():
            if not isinstance(model, AbstractModel):
                raise ValueError(
                    f"model must be of type AbstractModel, but "
                    f"model '{key}' has type: '{type(model)}'"
                )

        for key, sim in self._simulations.items():
            if not isinstance(sim, Simulation | Scan):
                raise ValueError(
                    f"simulations must be of type Simulation or Scan, but "
                    f"simulation '{key}' has type: '{type(sim)}'"
                )

        for key, observable in self._observables.items():
            if not isinstance(observable, Observable):
                raise ValueError(
                    f"observables must be of type Formula, PK or Custom, but "
                    f"observable '{key}' has type: '{type(observable)}'"
                )
            if observable.id != key:
                raise ValueError(
                    f"The observable of the key '{key}' has the id "
                    f"'{observable.id}': the key of an observable is its id."
                )

        for key, task in self._tasks.items():
            if not isinstance(task, Task):
                raise ValueError(
                    f"tasks must be of type Task, but "
                    f"task '{key}' has type: '{type(task)}'"
                )
            if task.simulation_id not in self._simulations:
                raise ValueError(
                    f"The task '{key}' of the experiment '{self.sid}' runs the "
                    f"simulation '{task.simulation_id}', which is no simulation of "
                    f"the experiment: {sorted(self._simulations)}."
                )
            if task.model_id not in self._models:
                raise ValueError(
                    f"The task '{key}' of the experiment '{self.sid}' runs the "
                    f"model '{task.model_id}', which is no model of the "
                    f"experiment: {sorted(self._models)}."
                )

        for key, data in self._data.items():
            if not isinstance(data, Data):
                raise ValueError(
                    f"data must be of type Data, but "
                    f"task '{key}' has type: '{type(data)}'"
                )

        for key, figure in self._figures.items():
            if not isinstance(figure, Figure):
                raise ValueError(
                    f"figure must be of type Figure, but "
                    f"task '{key}' has type: '{type(figure)}'"
                )

        for key, mapping in self._fit_mappings.items():
            if not isinstance(mapping, FitMapping):
                raise ValueError(
                    f"fit_mappings must be of type FitMapping, but "
                    f"mapping '{key}' has type: '{type(mapping)}'"
                )

    # --- EXECUTE ---------------------------------------------------------------------

    def run(
        self,
        simulator: Simulator | None,
        output_path: Path | None = None,
        show_figures: bool = False,
        save_results: bool = False,
        figure_formats: list[str] | None = None,
        reduced_selections: bool = True,
        keep_results: bool = True,
        on_error: Literal["raise", "log"] = "raise",
        figure_settings: FigureSettings | Mapping[str, Any] | None = None,
        png_dpi: float | None = None,
    ) -> ExperimentResult:
        """Execute given experiment and store results.

        A figure which failed in this run, and every figure of a failed
        experiment which this run did not write, leaves no file of an earlier
        run in the output path, so that no figure looks like one of this run.

        Args:
            simulator: the simulator of the tasks.
            output_path: directory of the outputs (the datasets in its folder
                `DATASETS_DIR`, results, figures and the serialization), none
                are written without it.
            show_figures: show the figures in a notebook, those of
                `charts()` included, also without an output path.
            save_results: write the results of the tasks into the output path.
            figure_formats: formats of the figures, see
                `sbmlsim.figure_formats.figure_formats_of`; the spec of a
                figure is written beside it in any case.
            reduced_selections: simulate only the selections the experiment uses.
            keep_results: keep the results of the tasks after the outputs are
                written. Without them an experiment holds only what its report
                needs, and a run of many experiments only the results of the one
                it runs; `results` then raises.
            on_error: what an error does. `"raise"` (the default) raises it, so
                a user who runs one experiment sees it. `"log"` logs it with its
                traceback and records it in the result, which is what the
                `ExperimentRunner` uses: a failing figure is skipped and the
                others are written (`ExperimentResult.failed_figures`), an error
                of the experiment ends its run (`ExperimentResult.error`).
            figure_settings: the settings of the figures of the run, a
                `FigureSettings` or overrides of its defaults, which the
                `figure_settings` of the experiment and the settings of a
                figure override.
            png_dpi: the resolution of every PNG, the `fig_dpi` of the
                settings of each figure without.

        Returns:
            The result of the experiment, which the report is created from,
            with the seconds of its phases, see `ExperimentResult.timings`.

        Raises:
            ValueError: if a key of `figure_settings` is no setting or a
                format is no figure format, e.g. `html`, also with
                `on_error="log"`.
        """
        settings = FigureSettings.resolve(run=figure_settings)
        formats = figure_formats_of(figure_formats)

        failed_figures: dict[str, str] = {}
        # the formats this run wrote of every figure
        written: dict[str, list[str]] = {}
        # the keys of the charts of the hook `charts()`, known once it returned
        hook_keys: list[str] = []
        error: str | None = None
        completed = False
        saved_datasets: list[str] = []
        # the seconds of every phase, which the runner shows
        clock = PhaseClock(self.sid)
        try:
            if output_path is not None and not output_path.exists():
                output_path.mkdir(parents=True)
                logger.debug("'output_path' created: '%s'", output_path)

            # run simulations (sets self._results)
            self._results_released = False
            from sbmlsim.simulator.scan_core import equilibration_batch

            with (
                clock.phase(Phase.SIMULATIONS, "simulations", len(self._tasks)),
                equilibration_batch(),
            ):
                self._report_only = (
                    self.uncertainty is not None
                    and not (keep_results or save_results)
                    and output_path is not None
                )
                self._run_tasks(
                    simulator,
                    reduced_selections=reduced_selections,
                    retain_from=self.uncertainty_report_start
                    if self._report_only
                    else None,
                )

            # evaluate mappings
            with clock.phase(Phase.DATA, "fit mappings", len(self._fit_mappings)):
                self.evaluate_fit_mappings()

            # create outputs
            if output_path is None:
                if save_results:
                    logger.error("'output_path' required to save results.")
            else:
                # save outputs
                with clock.phase(
                    Phase.OUTPUTS, "writing datasets", len(self._datasets)
                ):
                    self.save_datasets(output_path)
                saved_datasets = list(self._datasets)

                # Saving takes often much longer then simulation
                if save_results:
                    with clock.phase(
                        Phase.OUTPUTS, "writing results", len(self._results or {})
                    ):
                        self.save_results(output_path)

            # resolve the figures only when something looks at them
            if show_figures or output_path is not None:
                with clock.phase(Phase.FIGURES, "drawing figures", len(self._figures)):
                    charts = self.create_figures(
                        on_error=on_error,
                        failed=failed_figures,
                        figure_settings=settings,
                    )
                    hook = self.hook_figures(on_error=on_error, failed=failed_figures)
                hook_keys = list(hook)
                if show_figures:
                    self._show_figures({**charts, **hook})
                if output_path is not None:
                    with clock.phase(
                        Phase.FIGURES, "writing figures", len(charts) + len(hook)
                    ):
                        saved = self.save_figures(
                            output_path,
                            charts,
                            figure_formats=formats,
                            on_error=on_error,
                            failed=failed_figures,
                            dpi=png_dpi,
                        )
                        hooked = self.save_hook_figures(
                            output_path,
                            formats,
                            on_error=on_error,
                            failed=failed_figures,
                            dpi=png_dpi,
                            figures=hook,
                        )
                    for key, paths in {**saved, **hooked}.items():
                        written[key] = [path.suffix[1:] for path in paths]
                # a chart holds the data of its figure
                del charts, hook

            # only perform serialization after data evaluation (to access units)
            if output_path:
                with clock.phase(Phase.OUTPUTS, "writing JSON"):
                    self._write_json(output_path / f"{self.sid}.json")
            completed = True

        except Exception as err:
            if on_error == "raise":
                raise
            logger.exception("The experiment '%s' failed", self.sid)
            error = f"{type(err).__name__}: {err}"

        finally:
            self._report_only = False
            if not keep_results:
                # every output is written, the report needs no results
                self._results = {}
                self._results_released = True
                release_freed_memory()
            if output_path is not None:
                # a figure of the hook which is no chart failed under its key
                failed_keys = [k for k in failed_figures if k != HOOK_FAILURE]
                keys = dict.fromkeys([*self._figures, *hook_keys, *failed_keys])
                self._remove_figure_files(
                    output_path,
                    [k for k in keys if not completed or k in failed_figures],
                    formats,
                    written=written,
                )

        return ExperimentResult(
            experiment=self,
            output_path=output_path,
            error=error,
            failed_figures=failed_figures,
            datasets=saved_datasets,
            figures={
                key: written[key]
                for key in dict.fromkeys([*self._figures, *hook_keys, *written])
                if key in written
            },
            timings=clock.timings,
        )

    def _run_tasks(
        self,
        simulator: Simulator | None,
        reduced_selections: bool = True,
        retain_from: tuple[float, str] | None = None,
    ) -> None:
        """Run the tasks of the experiment, the tasks of a model one after another.

        The selections of a task are the selections its data read (the data
        of `data()`, of the fit mappings and of the figures), without
        `reduced_selections` every selection of the model and the ones its
        data read; they are set on the model right before the task runs. A
        task whose data read observables runs with the observables they need
        and keeps them next to its selections in one run. The changes of a
        model are defaults of the pre-initialization changes of every
        simulation of it, see `Simulator.compile`.

        Raises:
            ValueError: without a simulator.
        """
        if simulator is None:
            raise ValueError(
                f"The experiment '{self.sid}' has no simulator: run it with a "
                f"Simulator or through an ExperimentRunner with one."
            )
        if self._results is None:
            self._results = {}
        self._engine = simulator.engine
        outputs = self._task_outputs()
        model_tasks: dict[str, list[str]] = defaultdict(list)
        for task_key, task in self._tasks.items():
            model_tasks[task.model_id].append(task_key)
        for model_id, task_keys in model_tasks.items():
            model = self._models[model_id]
            if not reduced_selections:
                model.set_selections(None)
                every = [s for s in model.selections or [] if s != TIME]
            for task_key in task_keys:
                task = self._tasks[task_key]
                scan = self._simulations[task.simulation_id]
                observed, selections = outputs[task_key]
                if not reduced_selections:
                    selections = [*every, *(s for s in selections if s not in every)]
                if not observed:
                    # Keep the declared selections of the task on the model
                    # even when the report only retains their reductions.
                    model.set_selections(sorted({TIME, *selections}))
                report = (
                    self.uncertainty_report_outputs(task.simulation_id)
                    if self._report_only
                    and reduced_selections
                    and not self._fit_mappings
                    else None
                )
                if report is not None or observed:
                    if report is None:
                        observables = self._needed_observables(observed)
                        keep = [*observed, *selections]
                    else:
                        observables, curves = report
                        keep = [*(o.id for o in observables), *curves]
                    self._results[task_key] = simulator.run(
                        model,
                        scan,
                        observables,
                        keep=keep,
                        on_error=self._on_error(scan),
                        progress=progress.scan_progress(),
                    )
                elif self._transfers is None:
                    self._results[task_key] = simulator.run(
                        model,
                        scan,
                        on_error=self._on_error(scan),
                        retain_from=retain_from,
                        progress=progress.scan_progress(),
                    )
                else:
                    self._results[task_key] = self._transfers.run(
                        (self.sid, task_key),
                        simulator,
                        model,
                        scan,
                        on_error=self._on_error(scan),
                        retain_from=retain_from,
                        progress=progress.scan_progress(),
                    )
                self._report_failed_draws(task_key)
                progress.advance()

    def _on_error(self, simulation: Simulation | Scan) -> OnError:
        """Get what a point of a simulation which the engine cannot simulate does.

        A run over the draws of the fitted parameters reaches the tails of
        their distributions, where a model is not always integrable: the scan
        over the draws flags such a draw instead of ending the experiment, see
        `sbmlsim.experiment.draws.UncertaintySettings`. A simulation which
        does not run over the draws, and every other run, raises.

        Args:
            simulation: the simulation or the scan of the task.

        Returns:
            `"flag"` or `"raise"`.
        """
        run = self.uncertainty
        if run is None or not isinstance(simulation, Scan):
            return "raise"
        over = any(dimension.id == run.id for dimension in simulation.dimensions)
        return run.settings.on_error if over else "raise"

    def _report_failed_draws(self, task_key: str) -> None:
        """Log the draws of a task which the engine could not simulate.

        The values of such a draw are `NaN`, which the quantiles of a band
        ignore, so the band of the task is the band of the draws which ran.

        Args:
            task_key: the key of the task which ran.

        Raises:
            ValueError: if no draw of the task ran, which leaves no band.
        """
        run = self.uncertainty
        if run is None or self._results is None:
            return
        status = self._results[task_key].ds.get(STATUS)
        if status is None:
            return
        failed = int(np.sum(np.asarray(status.values)))
        total = int(np.size(status.values))
        if not failed:
            return
        where = f"the task '{task_key}' of the experiment '{self.sid}'"
        if failed == total:
            raise ValueError(
                f"Every one of the {total} draws of {where} failed to "
                f"simulate, which leaves no band: see the errors of the "
                f"points above."
            )
        logger.warning(
            "%s of the %s draws of %s failed to simulate: its bands are the "
            "quantiles of the %s draws which ran.",
            failed,
            total,
            where,
            total - failed,
        )

    def _figure_data(self) -> Iterator[Data]:
        """Iterate the data the curves and areas of the figures read."""
        for figure in self._figures.values():
            for plot in figure.get_plots():
                for curve in plot.curves:
                    for d in (curve.x, curve.y, curve.xerr, curve.yerr):
                        if d is not None:
                            yield d
                for area in plot.areas:
                    yield from (area.x, area.yfrom, area.yto)
                for band in plot.bands:
                    yield from (band.x, band.y)

    def _task_data(self) -> Iterator[Data]:
        """Iterate the data of the experiment which comes from a task.

        The data of `data()`, of every fit mapping and of every figure, and
        the variables of a function among them, i.e. everything a run has to
        simulate. A `FitData` builds its `Data` when it is created and does
        not register it, so a fit mapping is asked for its data here rather
        than looked up in `self._data`.

        Yields:
            Every `Data` of the experiment which reads a task.
        """

        def walk(d: Data) -> Iterator[Data]:
            if d.is_task():
                yield d
            elif d.is_function():
                for variable in d.variables.values():
                    found = (
                        self._data.get(variable)
                        if isinstance(variable, str)
                        else variable
                    )
                    if isinstance(found, Data):
                        yield from walk(found)

        sources: list[Data] = list(self._data.values())
        for mapping in self._fit_mappings.values():
            for fit_data in (mapping.reference, mapping.observable):
                for key in FitDataInitialized.KEYS:
                    # the `y` of an observable model is the name of a formula
                    # of selections, not an index of the simulation
                    if (
                        key == "y"
                        and fit_data is mapping.observable
                        and mapping.observable_model is not None
                    ):
                        continue
                    d = getattr(fit_data, key, None)
                    if isinstance(d, Data):
                        sources.append(d)
        sources.extend(self._figure_data())
        for d in sources:
            yield from walk(d)

    def _scan_dims(self, d: Data) -> set[str] | None:
        """Get the dimensions of the scan of task data after its `sel`.

        A variable or an observable of a scan has every dimension of the scan,
        a coordinate its own dimension, the time none on a common grid and
        every dimension of a ragged scan; a dimension selected by one label is
        gone. Dataset and function data are not known before they are drawn.

        Returns:
            The dimensions, `None` for dataset and function data.
        """
        if not d.is_task():
            return None
        simulation = self._simulations[self._tasks[str(d.task_id)].simulation_id]
        if not isinstance(simulation, Scan):
            return set()
        dims = [dimension.id for dimension in simulation.dimensions]
        kind = self._index_kind(d)
        if kind == "coordinate":
            head = d.selection.partition(".")[0]
            found = (
                {head}
                if head in dims
                else {
                    dimension.id
                    for dimension in simulation.dimensions
                    if d.selection in dimension.coordinates
                }
            )
        elif kind == "time":
            found = set(dims) if _ragged(simulation) else set()
        else:
            found = set(dims)
        single = {
            dim
            for dim, label in d.sel.items()
            if not isinstance(label, list | tuple | np.ndarray)
        }
        return found - single

    def _check_figures(self) -> None:
        """Check the curves and bands of the figures before anything is simulated.

        Every dimension of a scan which the task data of a curve has must be
        its axis (the one dimension of x which is not in `over`), in `over`,
        or selected by one label; a band reduces `across`. Dataset and function data are checked when they are drawn.

        Raises:
            ValueError: for a dimension which is not named, an `over` or
                `across` dimension the data has not, more points of a second
                `over` dimension than line styles.
        """
        for key, figure in self._figures.items():
            for plot in figure.get_plots():
                for curve in plot.curves:
                    self._check_lines(
                        key,
                        curve.sid,
                        curve.over,
                        None,
                        curve.x,
                        [curve.y, curve.xerr, curve.yerr],
                    )
                for band in plot.bands:
                    self._check_lines(
                        key, band.sid, band.over, band.across, band.x, [band.y]
                    )

    def _check_lines(
        self,
        figure: str,
        sid: str | None,
        over: tuple[str, ...],
        across: str | None,
        x: Data,
        others: Sequence[Data | None],
    ) -> None:
        """Check the dimensions of a curve or band, see `_check_figures`."""
        what = "band" if across is not None else "curve"
        xs = self._scan_dims(x)
        ys = [self._scan_dims(d) for d in others if d is not None]
        if xs is None or any(dims is None for dims in ys):
            return
        found = set(xs).union(*[dims for dims in ys if dims is not None])
        missing = [dim for dim in over if dim not in found]
        if missing:
            raise ValueError(
                f"The {what} '{sid}' of the figure '{figure}' draws a line per point of "
                f"{missing}, which its data has not: {sorted(found)}."
            )
        if across is not None and across not in found:
            raise ValueError(
                f"The band '{sid}' of the figure '{figure}' reduces the dimension "
                f"'{across}', which its data has not: {sorted(found)}."
            )
        axis = xs - set(over) - {across}
        if len(axis) > 1:
            raise ValueError(
                f"x of the {what} '{sid}' of the figure '{figure}' has the dimensions "
                f"{sorted(axis)} of the scan; name them in over= or select a label "
                f"with Data(sel=...)."
            )
        for dim in sorted(found - set(over) - axis - {across}):
            raise ValueError(
                f"y of {what} '{sid}' of the figure '{figure}' has the dimension "
                f"'{dim}'; name it with over='{dim}' or select a label with "
                f"Data(sel=...)."
            )
        if len(over) == 2:
            task_data = next(d for d in [x, *others] if d is not None and d.is_task())
            labels = _labels(
                self._simulations[self._tasks[str(task_data.task_id)].simulation_id]
            )
            known = labels.get(over[1])
            if known is not None:
                # the points which remain after the `sel` of the data, of y
                # if x and y select differently
                selected = [
                    d.sel[over[1]]
                    for d in (others[0], x)
                    if d is not None and d.is_task() and over[1] in d.sel
                ]
                if selected and isinstance(selected[0], list | tuple | np.ndarray):
                    point_linestyles(len(selected[0]))
                else:
                    point_linestyles(len(known))

    def scan_dimension(self, task: str, dim: str) -> Dimension | None:
        """Get a dimension of the scan of a task by its id, `None` if it has none of it."""
        simulation = self._simulations[self._tasks[task].simulation_id]
        if not isinstance(simulation, Scan):
            return None
        return next((d for d in simulation.dimensions if d.id == dim), None)

    def model_units(self, task: str) -> Mapping[str, str]:
        """Get the units of the symbols of the model of a task, `{}` for a model which is not loaded.

        The units information of the model itself, a mapping which derives the
        units of its reactions only when one of them is read.
        """
        model = self._models.get(self._tasks[task].model_id)
        uinfo = getattr(model, "uinfo", None)
        return uinfo if uinfo is not None else {}

    def _index_kind(self, d: Data) -> str:
        """Classify the index of task data.

        Returns:
            `"time"`, `"observable"` (an observable or a parameter of a `PK`
            observable), `"coordinate"` (a dimension of the scan of the task,
            `<dimension>.<target>` of a target it changes or a coordinate of
            a dimension) or `"selection"`.

        Raises:
            ValueError: if the data reads a task which does not exist, a `PK`
                observable without a parameter, or an index which is none of
                these.
        """
        task = self._tasks.get(str(d.task_id))
        if task is None:
            raise ValueError(
                f"{d} reads the task '{d.task_id}', which is no task of the "
                f"experiment '{self.sid}': {sorted(self._tasks)}."
            )
        index = d.selection
        if index == TIME:
            return "time"
        if index in self._observables:
            if isinstance(self._observables[index], PK):
                raise ValueError(
                    f"{d} of the experiment '{self.sid}' reads the PK observable "
                    f"'{index}', which has no value of its own: read a parameter "
                    f"of it as '{index}.<parameter>', e.g. '{index}.cmax'."
                )
            return "observable"
        head, _, parameter = index.partition(".")
        if parameter and isinstance(self._observables.get(head), PK):
            return "observable"
        if index in _coordinates(self._simulations[task.simulation_id]):
            return "coordinate"
        model = self._models.get(task.model_id)
        if isinstance(model, SBMLModel) and not model.has_selection(index):
            raise ValueError(
                f"{d} of the experiment '{self.sid}' reads '{index}', which is "
                f"neither an observable of the experiment "
                f"{sorted(self._observables)}, a coordinate of the scan of the "
                f"task '{d.task_id}' nor a selection of the model "
                f"'{task.model_id}'."
            )
        return "selection"

    def _check_task_data(self) -> None:
        """Check every task data before anything is simulated.

        The index, see `_index_kind`, and the dimensions and labels of `sel`
        against the scan of the task, see `check_sel`; the time of a task is
        selected by its values, which are known when the task ran.

        Raises:
            ValueError: see `_index_kind` and `check_sel`.
        """
        for d in self._task_data():
            self._index_kind(d)
            if d.sel:
                simulation = self._simulations[
                    self._tasks[str(d.task_id)].simulation_id
                ]
                check_sel(d, d.sel, _labels(simulation))

    def _task_outputs(self) -> dict[str, tuple[list[str], list[str]]]:
        """Group observables and selections in data order with one traversal.

        Build the groups from the current figure and fit definitions each time
        the experiment runs or is exported. A task may have no explicit outputs.
        """
        observed: dict[str, dict[str, None]] = {key: {} for key in self._tasks}
        selections: dict[str, dict[str, None]] = {key: {} for key in self._tasks}
        for d in self._task_data():
            key = str(d.task_id)
            kind = self._index_kind(d)
            if kind == "observable":
                observed[key][d.selection] = None
            elif kind == "selection":
                selections[key][d.selection] = None
        return {
            key: (list(observed[key]), list(selections[key])) for key in self._tasks
        }

    def _needed_observables(self, outputs: Iterable[str]) -> list[Observable]:
        """Get the observables the outputs need, in the order of `observables()`.

        An output is an observable id or `<id>.<parameter>` of a PK observable;
        an observable needs the observables its formula or function reads.
        """
        needed: set[str] = set()
        stack = [o if o in self._observables else o.partition(".")[0] for o in outputs]
        while stack:
            name = stack.pop()
            if name in needed or name not in self._observables:
                continue
            needed.add(name)
            for symbol in self._observables[name].reads:
                stack.append(
                    symbol if symbol in self._observables else symbol.partition(".")[0]
                )
        return [o for name, o in self._observables.items() if name in needed]

    def evaluate_fit_mappings(self):
        """Evaluate fit mappings."""
        for _, mapping in self._fit_mappings.items():
            for fit_data in [mapping.reference, mapping.observable]:
                # Get actual data from the results
                fit_data.get_data()
            progress.advance()

    # --- SERIALIZATION -------------------------------------------------------
    def to_json(self, path: Path | None = None, indent: int = 2):
        """Convert experiment to JSON for exchange.

        The experiment is encoded before the file is written, so a value which
        cannot be encoded leaves no truncated file. A file names the paths of
        the experiment (its base path, its data, its models) relative to its
        own directory, so it names no directory of the machine it was written
        on and stays valid where it is published with them, see `to_dict`.

        :param path: path for file, if None JSON str is returned
        :return:
        :raises TypeError: for a value which `ObjectJSONEncoder` cannot encode
        """
        relative_to = path.parent.resolve() if path is not None else None
        text = json.dumps(
            self.to_dict(relative_to=relative_to), cls=ObjectJSONEncoder, indent=indent
        )
        if path is None:
            return text
        path.write_text(text, encoding="utf-8")
        return None

    def _write_json(self, path: Path) -> None:
        """Write the JSON of the experiment in a run, see `to_json`.

        A value of the experiment which cannot be encoded is reported and the
        file is not written, a file of an earlier run is removed: the
        serialization is a description of the experiment and does not fail
        its run.

        Args:
            path: the file of the JSON.
        """
        try:
            self.to_json(path)
        except TypeError as err:
            path.unlink(missing_ok=True)
            logger.warning(
                "The experiment '%s' is not written as JSON to '%s', it has a "
                "value which cannot be encoded: %s",
                self.sid,
                path,
                err,
            )

    def to_dict(self, relative_to: Path | None = None):
        """Convert to dictionary.

        This is the basis for the JSON serialization. `engine` is the engine
        of the simulator which ran the tasks, `None` before they ran.

        Args:
            relative_to: the directory the paths of the experiment (its base
                path, its data, its models) are written relative to, the
                directory of its JSON file (`to_json`), see
                `sbmlsim.serialization.relative_path`; `None` for the paths
                as they are.
        """
        outputs = self._task_outputs()
        return {
            "experiment_id": self.sid,
            "engine": self._engine,
            "base_path": (
                relative_path(self.base_path, relative_to) if self.base_path else None
            ),
            "data_path": (
                [relative_path(p, relative_to) for p in self.data_path]
                if self.data_path
                else None
            ),
            "models": {k: v.to_dict(relative_to) for k, v in self._models.items()},
            "tasks": {
                k: {
                    **v.to_dict(),
                    "observables": [
                        o.id for o in self._needed_observables(outputs[k][0])
                    ],
                }
                for k, v in self._tasks.items()
            },
            "observables": self._observables,
            "simulations": {k: v.to_dict() for k, v in self._simulations.items()},
            "data": self._data,
            "figures": self._figures,
        }

    def dataset_file(self, key: str) -> Path:
        """Get the file of a dataset relative to the output path of a run.

        Args:
            key: the key of the dataset.

        Returns:
            `datasets/<sid>_<key>.tsv`, see `DATASETS_DIR`.
        """
        return Path(DATASETS_DIR) / f"{self.sid}_{key}.tsv"

    def save_datasets(self, results_path: Path) -> None:
        """Save the datasets as TSV into the folder `DATASETS_DIR`.

        Args:
            results_path: the output path of the run, see `dataset_file`.
        """
        if not self._datasets:
            return
        (results_path / DATASETS_DIR).mkdir(parents=True, exist_ok=True)
        for dkey, dset in self._datasets.items():
            dset.to_csv(results_path / self.dataset_file(dkey), sep="\t", index=False)
            progress.advance()

    def save_results(self, results_path: Path) -> None:
        """Save the result of every task as netCDF, see `ScanResult.to_netcdf`.

        Args:
            results_path: directory of the files, `<sid>_<task>.nc`.
        """
        if self.results is None:
            logger.warning("No results in SimulationExperiment: '%s'", self.sid)
        else:
            for rkey, result in self.results.items():
                result.to_netcdf(results_path / f"{self.sid}_{rkey}.nc")
                progress.advance()

    def create_figures(
        self,
        on_error: Literal["raise", "log"] = "raise",
        failed: dict[str, str] | None = None,
        figure_settings: FigureSettings | Mapping[str, Any] | None = None,
    ) -> dict[str, Chart]:
        """Resolve the figures of the experiment into charts of the renderer.

        Every figure of `figures()` reads its data from the results of the
        run, see `sbmlsim.plot.resolve.figure_chart`.

        Args:
            on_error: `"raise"` raises the error of a figure, `"log"` logs it,
                skips the figure and goes on with the next.
            failed: collects the failed figures as `{key: error}`.
            figure_settings: the settings of the run, see `run`.

        Returns:
            The charts by the keys of their figures, without the failed ones.
        """
        from sbmlsim.plot.resolve import figure_chart

        charts: dict[str, Chart] = {}
        for key, figure in self._figures.items():
            try:
                charts[key] = figure_chart(self, figure, settings=figure_settings)
            except Exception as err:
                self._figure_failed(key, err, on_error, failed)
            progress.advance()
        return charts

    def save_figures(
        self,
        results_path: Path,
        charts: Mapping[str, Chart],
        figure_formats: Sequence[str] | None = None,
        on_error: Literal["raise", "log"] = "raise",
        failed: dict[str, str] | None = None,
        dpi: float | None = None,
    ) -> dict[str, list[Path]]:
        """Draw charts with the renderer and write their files.

        A chart is written as `<sid>_<key>.<format>` in every format of the
        run, its spec (`SPEC_FORMAT`) included, see `figure_formats_of`.

        Args:
            results_path: directory of the files.
            charts: the charts by their keys, see `create_figures`.
            figure_formats: formats of the files, see `figure_formats_of`.
            on_error: `"raise"` raises the error of a figure, `"log"` logs it
                and goes on with the next figure.
            failed: collects the failed figures as `{key: error}`.
            dpi: the resolution of a PNG, the one of its chart without.

        Returns:
            The files of every chart which was written, by its key.
        """
        formats = figure_formats_of(figure_formats)
        results_path.mkdir(parents=True, exist_ok=True)
        written: dict[str, list[Path]] = {}
        for key, chart in charts.items():
            paths = self._save_chart(results_path, key, chart, formats, dpi)
            if isinstance(paths, Exception):
                self._figure_failed(key, paths, on_error, failed)
            else:
                written[key] = paths
            progress.advance()
        return written

    def _save_chart(
        self,
        results_path: Path,
        key: str,
        chart: Chart,
        formats: Sequence[str],
        dpi: float | None,
    ) -> list[Path] | Exception:
        """Write the files of a chart, or none and return the error."""
        paths: list[Path] = []
        try:
            targets = [self._figure_path(results_path, key, fmt) for fmt in formats]
            threads = parallel.png_threads()
            save_many = getattr(chart, "save_many", None)
            if save_many is not None:
                paths = targets
                save_many(paths, dpi=dpi, threads=threads)
            else:
                # Earlier sbmlsim-core releases write one format at a time.
                for path in targets:
                    paths.append(chart.save(path, dpi=dpi, threads=threads))
        except Exception as err:
            # a figure which is reported as failed has no file
            for path in paths:
                path.unlink(missing_ok=True)
            return err
        return paths

    def hook_figures(
        self,
        on_error: Literal["raise", "log"] = "raise",
        failed: dict[str, str] | None = None,
    ) -> dict[str, Chart]:
        """Get the charts the hook `charts()` returns.

        A failing `charts()` fails all of its figures under the key
        `HOOK_FAILURE`, which is no valid figure key. A figure which is no
        `Chart` fails under its own key with a `TypeError` which names the
        chart builder; the other figures are kept.

        Args:
            on_error: `"raise"` raises the error, `"log"` logs it.
            failed: collects the failures as `{key: error}`.

        Returns:
            The charts by their keys, none after an error of the hook.
        """
        try:
            figures = dict(self.charts())
        except Exception as err:
            self._figure_failed(HOOK_FAILURE, err, on_error, failed)
            return {}
        if not figures:
            return {}
        from sbmlsim.plot.chart import Chart

        charts: dict[str, Chart] = {}
        for key, figure in figures.items():
            if isinstance(figure, Chart):
                charts[key] = figure
            else:
                error = TypeError(_not_a_chart(type(self), key, figure))
                self._figure_failed(key, error, on_error, failed)
        return charts

    def save_hook_figures(
        self,
        results_path: Path,
        formats: Sequence[str] | None = None,
        on_error: Literal["raise", "log"] = "raise",
        failed: dict[str, str] | None = None,
        dpi: float | None = None,
        figures: Mapping[str, Chart] | None = None,
    ) -> dict[str, list[Path]]:
        """Write the charts the hook `charts()` returns, as `save_figures` does.

        Args:
            results_path: directory of the files.
            formats: formats of the files, see `figure_formats_of`.
            on_error: `"raise"` raises the error of a figure, `"log"` logs it
                and goes on with the next figure.
            failed: collects the failed figures as `{key: error}`.
            dpi: the resolution of a PNG, the one of each chart without.
            figures: the charts, `hook_figures()` without.

        Returns:
            The files of every chart which was written, by its key.
        """
        if figures is None:
            figures = self.hook_figures(on_error=on_error, failed=failed)
        if not figures:
            return {}
        return self.save_figures(
            results_path,
            figures,
            figure_formats=formats,
            on_error=on_error,
            failed=failed,
            dpi=dpi,
        )

    def _show_figures(self, figures: Mapping[str, Chart]) -> None:
        """Show the charts in a notebook, as SVG.

        Outside of a notebook nothing shows a figure, which is logged.
        """
        ipython = sys.modules.get("IPython")
        shell = ipython.get_ipython() if ipython is not None else None
        if shell is None:
            logger.warning(
                "The figures of '%s' are shown in a notebook only; open their "
                "files in the output path instead.",
                self.sid,
            )
            return
        display = importlib.import_module("IPython.display").display
        for figure in figures.values():
            display(figure)
            progress.advance()

    def _figure_failed(
        self,
        fig_key: str,
        err: Exception,
        on_error: Literal["raise", "log"],
        failed: dict[str, str] | None,
    ) -> None:
        """Handle the error of a figure: raise it or log it and record the key."""
        if on_error == "raise":
            raise err
        logger.error(
            "The figure '%s' of '%s' failed and is skipped: %s",
            fig_key,
            self.sid,
            err,
            exc_info=err,
        )
        if failed is not None:
            message = f"{type(err).__name__}: {err}"
            # a figure may fail in more than one pass
            failed[fig_key] = (
                f"{failed[fig_key]}; {message}" if fig_key in failed else message
            )

    def _figure_path(self, results_path: Path, key: str, fig_format: str) -> Path:
        """Get the path of the file of a figure in a format."""
        return results_path / f"{self.sid}_{key}.{fig_format}"

    def _remove_figure_files(
        self,
        results_path: Path,
        keys: Iterable[str],
        formats: Iterable[str],
        written: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Remove the files of figures which this run did not write.

        A file which an earlier run left in the output path would look like a
        figure of this run, e.g. in the report or when the figures are copied.

        Args:
            results_path: directory of the files.
            keys: the figures.
            formats: the formats of the run.
            written: the formats this run wrote of every figure, which are kept.
        """
        written = written if written is not None else {}
        for key in keys:
            for fig_format in formats:
                if fig_format in written.get(key, ()):
                    continue
                path = self._figure_path(results_path, key, fig_format)
                if not path.exists():
                    continue
                logger.info(
                    "The file '%s' of the figure '%s' of '%s' is from an earlier "
                    "run, it is removed",
                    path.name,
                    key,
                    self.sid,
                )
                try:
                    path.unlink()
                except OSError:
                    # the run and its report go on, the file is named in the log
                    logger.exception("Cannot remove the file '%s'", path)


class ExperimentRunError(Exception):
    """One or more experiments or figures of a run failed.

    Raised by `ExperimentRunner.run_experiments(raise_on_failure=True)` after
    every experiment ran.

    Attributes:
        results: the results of all experiments of the run, empty in a copy
            which was pickled.
        failures: the failed experiments and figures, one line each.
    """

    def __init__(self, results: list[ExperimentResult]) -> None:
        """Create the error from the results of a run."""
        self.results = results
        lines = []
        for result in results:
            sid = result.experiment.sid
            if result.error:
                lines.append(f"experiment '{sid}': {result.error}")
            for key, error in result.failed_figures.items():
                lines.append(f"figure '{key}' of '{sid}': {error}")
        super().__init__("\n".join(lines))
        self.failures = lines

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle the failures and not the results.

        The results hold the experiments and their models, which cannot be
        pickled, e.g. for the error of a run in a worker process.
        """
        return (_run_error_of_failures, (self.failures,))


def _run_error_of_failures(failures: list[str]) -> ExperimentRunError:
    """Recreate a pickled `ExperimentRunError` from its failures."""
    error = ExperimentRunError([])
    error.failures = list(failures)
    error.args = ("\n".join(failures),)
    return error


@dataclass
class ExperimentResult:
    """Result of a simulation experiment."""

    experiment: SimulationExperiment
    output_path: Path | None
    #: the error of an experiment which failed in a run of the `ExperimentRunner`
    error: str | None = None
    #: the figures which failed and were skipped, `{key: error}`; the custom
    #: figures of a failing `charts()` are under the key `HOOK_FAILURE`
    failed_figures: dict[str, str] = field(default_factory=dict)
    #: the figures this run wrote, `{key: [formats]}`, which the report shows;
    #: a figure which failed in one pass keeps the formats of the other one
    figures: dict[str, list[str]] = field(default_factory=dict)
    #: the datasets this run wrote
    datasets: list[str] = field(default_factory=list)
    #: the seconds of every phase of the experiment, by the values of
    #: `sbmlsim.experiment.progress.Phase`, measured in the process which ran
    #: it; a phase which did not run is missing, e.g. the models which an
    #: earlier experiment of the runner loaded
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        """Check whether the experiment or one of its figures failed."""
        return bool(self.error or self.failed_figures)

    def to_dict(self) -> dict:
        """Conversion to dictionary.

        Used in serialization and required for reports.
        """
        return {
            "output_path": self.output_path,
            "error": self.error,
            "failed_figures": self.failed_figures,
            "figures": self.figures,
            "datasets": self.datasets,
            "timings": self.timings,
        }


def _ragged(simulation: Scan) -> bool:
    """Check whether the result of a scan keeps the time points of every simulation.

    A scan with dimensions whose simulations output the steps of the
    integrator (neither `steps` nor `times`) is ragged.
    """
    return bool(simulation.dimensions) and any(
        s.steps is None and s.times is None for s in simulation.simulations()
    )


def _coordinates(simulation: Simulation | Scan) -> set[str]:
    """Get the names the result of a scan has as coordinates of its dimensions.

    The dimension ids, `<dimension>.<target>` of the targets and
    `<dimension>.<coordinate>` of the coordinates a dimension has, and the
    plain names of its coordinates; a plain target is the timecourse of the
    symbol, so it is no coordinate, and a simulation has none.
    """
    if not isinstance(simulation, Scan):
        return set()
    names: set[str] = set()
    for dimension in simulation.dimensions:
        names.add(dimension.id)
        names.update(f"{dimension.id}.{target}" for target in dimension.values)
        names.update(f"{dimension.id}.{name}" for name in dimension.coordinates)
        names.update(dimension.coordinates)
    return names


def _labels(simulation: Simulation | Scan) -> dict[str, list[Any] | None]:
    """Get the labels of the dimensions the result of a simulation has.

    The labels of every dimension of a scan, and the time (`time`, or
    `_point` of a ragged result), whose labels are not checked, see
    `check_sel`.
    """
    labels: dict[str, list[Any] | None] = {}
    if isinstance(simulation, Scan):
        for dimension in simulation.dimensions:
            labels[dimension.id] = np.asarray(dimension.labels).tolist()
    labels[TIME] = None
    labels[POINT] = None
    return labels
