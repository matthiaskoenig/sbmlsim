"""Runner for SimulationExperiments.

The ExperimentRunner is used to execute simulation experiments.
This includes
- loading of datasets
- loading of models
- running tasks (simulation on models)
- creating outputs

The experiments of a run are independent of each other, a run of several
experiments runs them in a pool of worker processes (`n_workers` of
`ExperimentRunner.run_experiments`): every worker initializes an experiment
again from its class, loads its models once and keeps them for the next
experiment, runs it serially (its scans included, a worker starts no pool) and
writes its outputs; the parent keeps its own initialized experiments, which
the report is created from, and logs the messages of the workers in the order
of the experiments. A run is serial when an experiment cannot be sent to a
worker, see `ExperimentRunner._serial_reason`. `run_experiments` of the module
starts the pool before the runner initializes the experiments, and every
worker initializes an experiment of the run meanwhile, so it loads the models
and its first experiment starts warm, see `_EarlyPool`.

The pool of the experiments and the pool of the simulator do not compose, so
the experiments of a run are spread over the two (`ExperimentRunner._workers`,
`_Spread`): an experiment of a scan which the simulator would run in a pool of
its own runs in the calling process, with that pool and the whole machine, and
the experiments which have no such scan run in the pool of the experiments
after it, so a project of a few scans and many cheap experiments uses the
machine for both. The table of the timings says how many experiments ran in
the calling process and why.

The models of the experiments are loaded in the engine of the simulator of the
runner, roadrunner without one, see `ExperimentRunner.engine`: a simulator of
another engine loads them again, and a worker loads them in the engine of the
run.

A run shows its progress on the console and ends with a table of the seconds
every experiment took in every phase, see `sbmlsim.experiment.progress`: the
phases are measured where they run, in a worker too, and the result of every
experiment carries them (`ExperimentResult.timings`). The workers of a run
with progress send what their experiments do through a queue, which a thread
of the parent forwards to the display, see `sbmlsim.progress.workers`.

The run of the experiments is an activity of `sbmlsim.progress` as well, which
says how many experiments are done, how long the rest takes and what of the
machine the run uses: a run without a display of its own (a log file, a pipe,
continuous integration) reports it as a line every 30 seconds, and every run
records it in the events, see `sbmlsim.progress.reporters`.
"""

import contextlib
import dataclasses
import inspect
import logging
import math
import pickle
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor, Future
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast, override

from sbmlsim import cgroup, parallel
from sbmlsim.engine import (
    DEFAULT_ENGINE,
    Engine,
    amici_cache,
    resolve_engine,
    using_amici_cache,
)
from sbmlsim.experiment import progress
from sbmlsim.experiment.draws import UncertaintyRun
from sbmlsim.experiment.experiment import (
    DATASETS_DIR,
    ExperimentResult,
    ExperimentRunError,
    SimulationExperiment,
    figure_formats_of,
)
from sbmlsim.experiment.progress import (
    Event,
    Listener,
    Phase,
    PhaseClock,
    RunProgress,
    current_listener,
    reporting,
    show_progress,
    show_timings,
    total_seconds,
)
from sbmlsim.model import AbstractModel, SBMLModel
from sbmlsim.model.model_roadrunner import JitOptimization, resolve_jit_optimization
from sbmlsim.model.model_sbml import IntegratorSetting, _is_hierarchical, load_model
from sbmlsim.plot import FigureSettings
from sbmlsim.progress import EventReporter, MultiReporter
from sbmlsim.progress import activity as progress_activity
from sbmlsim.progress import current_reporter as current_progress_reporter
from sbmlsim.progress import reporter as progress_reporter
from sbmlsim.progress import resolve as resolve_progress
from sbmlsim.progress.workers import forwarding, worker_reporting
from sbmlsim.report.experiment_report import ExperimentReport, ReportResults
from sbmlsim.simulation import Scan
from sbmlsim.simulator import Simulator
from sbmlsim.units import UnitRegistry
from sbmlsim.units import ureg as package_ureg

logger = logging.getLogger(__name__)

#: the experiments per worker of a pool of `run_experiments` for
#: `n_workers=None`: a worker imports sbmlsim and the modules of the
#: experiments and loads their models before its first experiment, about 2 s,
#: which it wins back over a few experiments. The 28 experiments of the HCTZ
#: model of pkdb_models take 20.8 s serially, 12.9 s on 4 workers, 11.9 s on
#: 8 and 12.8 s on 20, where the most expensive experiment is most of the time
#: and every worker keeps 330 MB.
EXPERIMENTS_PER_WORKER: int = 4

#: the cost of a figure in simulations, which orders the experiments of a pool
#: by their cost, see `_cost`: drawing and writing a figure takes about as
#: long as 30 simulations of a model of a whole body
FIGURE_COST: int = 30


class ModelKey(NamedTuple):
    """The model of an experiment in an engine, see `model_key`.

    It decides whether two experiments can share one loaded model.
    """

    #: the engine the model is loaded in
    engine: Engine
    #: the source and, for a hierarchical model of inline SBML, its directory
    identity: tuple[str, str | None]
    language: str
    changes: tuple[tuple[str, str], ...]
    parameters: tuple[tuple[str, float], ...]
    selections: tuple[str, ...] | None


def model_key(
    abstract_model: AbstractModel, engine: Engine | str = DEFAULT_ENGINE
) -> ModelKey:
    """Get the key a loaded model is cached under.

    Two experiments share a loaded model when they resolve to the same source,
    the same language, the same changes, the same added parameters and the
    same selections in the same engine; the changes and the selections are
    part of it because they are applied to the model when it is loaded. The source
    of a file is its resolved path, the one of inline SBML its content and, for
    a hierarchical model, the directory its external models are resolved
    against, see `SBMLModel`. The key is
    the description of the model and not the object: an experiment builds its
    own `AbstractModel`, which has no equality of its own, so caching on the
    object would never find anything and every experiment would load and
    compile the model again.

    Args:
        abstract_model: the model of an experiment.
        engine: the engine the model is loaded in.

    Returns:
        The key, hashable and equal for two descriptions of the same model in
        the same engine.
    """
    changes = tuple(
        sorted((key, str(value)) for key, value in abstract_model.changes.items())
    )
    source = abstract_model.source
    identity: tuple[str, str | None]
    if source.content is None:
        identity = (str(source.path), None)
    elif _is_hierarchical(source.content):
        directory = (abstract_model.base_path or Path.cwd()).resolve()
        identity = (source.content, str(directory))
    else:
        identity = (source.content, None)
    selections = abstract_model.selections
    return ModelKey(
        engine=resolve_engine(engine),
        identity=identity,
        language=str(abstract_model.language_type),
        changes=changes,
        parameters=tuple(sorted(abstract_model.parameters.items())),
        selections=tuple(selections) if selections is not None else None,
    )


@dataclasses.dataclass(frozen=True)
class _Spread:
    """How a run spreads its experiments over its processes, see `_workers`.

    Attributes:
        workers: the processes of the pool of the experiments, `1` for a run
            whose experiments all run in the calling process.
        reason: why a run which asked for a pool, or would get one by
            default, runs its experiments, or the ones of `in_process`, in
            this process; `None` otherwise. The table of the timings of the
            run shows it.
        in_process: the experiments which run in this process beside the pool
            of the others, those whose scans need the pool of the simulator
            (`ExperimentRunner._scan_pool`): they run before the pool of the
            others gets its work, so the two pools never run at the same
            time.
    """

    workers: int
    reason: str | None = None
    in_process: frozenset[str] = frozenset()


class ExperimentRunner:
    """Class for running simulation experiments."""

    def __init__(
        self,
        experiment_classes: type[SimulationExperiment]
        | Iterable[type[SimulationExperiment]],
        base_path: Path | None = None,
        data_path: Path | Iterable[Path] | None = None,
        simulator: Simulator | None = None,
        ureg: UnitRegistry | None = None,  # FIXME: is this needed on ExperimentRunner?
        on_error: Literal["raise", "log"] = "log",
        jit_optimization: JitOptimization | str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the runner.

        Args:
            experiment_classes: the simulation experiments.
            base_path: base path of the simulation experiments, `None` for none,
                e.g. for experiments whose models are absolute paths.
            data_path: path or paths of the datasets of the simulation
                experiments, `None` for experiments without datasets of files.
            simulator: the simulator of the tasks, the models are loaded in
                its engine, see `engine`.
            ureg: the unit registry of the experiments.
            on_error: what an error in the definition of an experiment does (its
                models, datasets, simulations, tasks, data, figures, fit mappings
                and their checks). `"log"` (the default) logs it with its
                traceback and goes on with the next experiment: the experiment
                is in `failed` and not in `experiments`, and `run_experiments`
                reports it as failed without running it. `"raise"` raises it,
                which is what a fit uses.
            jit_optimization: the optimization level every model is compiled
                with, see `RoadrunnerSBMLModel`.
            **kwargs: settings of the experiments, `SimulationExperiment.settings`.
        """
        # single UnitRegistry per runner
        if not ureg:
            ureg = package_ureg
        self.ureg = ureg

        # initialize experiments
        self.base_path = base_path
        self.data_path = data_path
        self.experiments: dict[str, SimulationExperiment] = {}
        #: the experiments whose definition raised, by sid, as the result of a
        #: failed experiment without an output path
        self.failed: dict[str, ExperimentResult] = {}
        self.on_error: Literal["raise", "log"] = on_error
        self.jit_optimization: JitOptimization = resolve_jit_optimization(
            jit_optimization
        )
        self.models: dict[ModelKey, SBMLModel] = {}
        # before the experiments are initialized, which load the models in
        # its engine
        self.simulator: Simulator | None = simulator
        # the sids of the experiments in the order of their classes
        self._order: list[str] = []
        # the settings every experiment was created with, which a worker
        # creates it with again
        self._settings: dict[str, dict[str, Any]] = {}
        # the seconds of the loading of the models and of the initialization
        # of every experiment, see `progress.Phase`
        self._timings: dict[str, dict[str, float]] = {}
        # the pool which `run_experiments` of the module started before the
        # experiments were initialized, which the next run takes, see
        # `_EarlyPool`
        self._early: _EarlyPool | None = None

        classes: list[type[SimulationExperiment]] = (
            list(experiment_classes)
            if isinstance(experiment_classes, (list, tuple, set))
            else [cast(type[SimulationExperiment], experiment_classes)]
        )
        self.initialize(classes, **kwargs)
        self.set_simulator(simulator)

    @property
    def engine(self) -> Engine:
        """Get the engine the models are loaded in: the one of the simulator.

        Roadrunner without a simulator.
        """
        return self.simulator.engine if self.simulator is not None else DEFAULT_ENGINE

    def set_simulator(self, simulator: Simulator | None) -> None:
        """Set the simulator on the runner and the experiments.

        A simulator of another engine than the one of the loaded models loads
        them again in its engine, the models of the runner and of every
        experiment, see `sbmlsim.model.model_sbml.load_model`; a state set on
        a model of the other engine is not carried over. A simulator of the
        same engine keeps them. `None` keeps the simulator.
        """
        if simulator is None:
            logger.debug(
                "No simulator set in ExperimentRunner. This warning can be "
                "ignored in parameter fitting."
            )
            return
        # the models first: a model which fails to load leaves the runner as
        # it was
        self._load_models_in(simulator.engine)
        self.simulator = simulator
        for experiment in self.experiments.values():
            experiment.simulator = simulator

    def _load_models_in(self, engine: Engine) -> None:
        """Load the models of another engine in the engine, see `set_simulator`."""
        loaded: dict[int, SBMLModel] = {}
        models: dict[ModelKey, SBMLModel] = {}
        for key, model in self.models.items():
            if model.engine is not engine:
                loaded[id(model)] = load_model(
                    model,
                    engine,
                    ureg=self.ureg,
                    jit_optimization=self.jit_optimization,
                )
            models[key._replace(engine=engine)] = loaded.get(id(model), model)
        if not loaded:
            return
        logger.debug("The models are loaded again in %s: %s", engine, len(loaded))
        self.models = models
        for experiment in self.experiments.values():
            experiment._models = {
                model_id: loaded.get(id(model), model)
                for model_id, model in experiment._models.items()
            }

    def initialize(
        self,
        experiment_classes: list[type[SimulationExperiment]]
        | tuple[type[SimulationExperiment]]
        | set[type[SimulationExperiment]],
        **kwargs,
    ):
        """Initialize ExperimentRunner.

        Initialization is required in addition to construction to allow serialization
        of information for parallelization.
        """
        if not isinstance(experiment_classes, (list, tuple, set)):
            experiment_classes = [experiment_classes]

        for exp_class in experiment_classes:
            if not isinstance(exp_class, type):
                raise ValueError(
                    f"All 'experiment_classes' must be a class definition deriving "
                    f"from 'SimulationExperiment', but '{exp_class}' is "
                    f"'{type(exp_class)}'."
                )

            logger.debug("Initialize SimulationExperiment: %s", exp_class.__name__)
            created = time.perf_counter()
            experiment: SimulationExperiment = exp_class(
                base_path=self.base_path,
                data_path=self.data_path,
                ureg=self.ureg,
                **kwargs,
            )

            sid = experiment.sid
            clock = PhaseClock(sid)
            clock.add(Phase.INITIALIZE, time.perf_counter() - created)
            self._timings[sid] = clock.timings
            if sid not in self._order:
                self._order.append(sid)
            self._settings[sid] = kwargs
            # an experiment of the same sid replaces an earlier one
            self.experiments.pop(sid, None)
            self.failed.pop(sid, None)
            try:
                self._initialize_experiment(experiment, clock)
            except Exception as err:
                if self.on_error == "raise":
                    raise
                logger.exception(
                    "The experiment '%s' cannot be initialized and is not run", sid
                )
                self.failed[sid] = ExperimentResult(
                    experiment=experiment,
                    output_path=None,
                    error=f"{type(err).__name__}: {err}",
                    timings=clock.timings,
                )
                continue
            self.experiments[sid] = experiment

    def _initialize_experiment(
        self, experiment: SimulationExperiment, clock: PhaseClock
    ) -> None:
        """Resolve the models of an experiment and initialize it.

        The models are loaded once per runner in the engine of the runner,
        see `model_key` and `engine`.

        Args:
            experiment: the experiment, created from its class.
            clock: measures the loading of the models and the initialization.
        """
        keys: dict[str, ModelKey] = {}
        # the models which are not loaded yet
        new: dict[ModelKey, AbstractModel] = {}
        for model_id, source in experiment.models().items():
            abstract_model = (
                source
                if isinstance(source, AbstractModel)
                else AbstractModel(source=source)
            )
            key = keys[model_id] = model_key(abstract_model, self.engine)
            if key not in self.models:
                new.setdefault(key, abstract_model)
        if new:
            with clock.phase(Phase.MODELS, "loading models", len(new)):
                for key, abstract_model in new.items():
                    # a model the experiment loaded itself is loaded again,
                    # with the unit registry and the optimization level of
                    # the runner
                    self.models[key] = load_model(
                        abstract_model,
                        self.engine,
                        ureg=self.ureg,
                        jit_optimization=self.jit_optimization,
                        reload=True,
                    )
                    progress.advance()

        # set resolved models in experiment
        experiment._models = {
            model_id: self.models[key] for model_id, key in keys.items()
        }
        # only after model loading the unit registry is filled
        with clock.phase(Phase.INITIALIZE, "initializing"):
            experiment.initialize()

    def run_experiments(
        self,
        output_path: Path,
        show_figures: bool = False,
        save_results: bool = False,
        figure_formats: list[str] | None = None,
        reduced_selections: bool = True,
        keep_results: bool = False,
        raise_on_failure: bool = False,
        figure_settings: FigureSettings | Mapping[str, Any] | None = None,
        n_workers: int | None = None,
        progress: bool | None = None,
        png_dpi: float | None = None,
    ) -> list[ExperimentResult]:
        """Run the experiments and write their outputs.

        The run shows its progress on the console of the package, a bar over
        the experiments and a row per running experiment with what it does,
        and ends with a table of the seconds every experiment took in every
        phase, see `sbmlsim.experiment.progress`. The seconds are in the
        results as well, `ExperimentResult.timings`.

        Args:
            output_path: directory of the outputs, one directory per experiment.
            show_figures: show the figures in a notebook.
            save_results: write the results of the tasks.
            figure_formats: formats of the figures, see
                `sbmlsim.figure_formats.figure_formats_of`.
            reduced_selections: simulate only the selections an experiment uses.
            keep_results: keep the results of every experiment after its outputs
                are written. By default they are released, so a run holds only
                the results of the experiment it runs and not of all experiments
                until its end; `SimulationExperiment.results` then raises.
            raise_on_failure: raise an `ExperimentRunError` after every
                experiment ran when an experiment or a figure failed. By default
                the failures are logged and recorded in the results
                (`ExperimentResult.failed`) only.
            figure_settings: the settings of the figures of every experiment,
                a `FigureSettings` or overrides of its defaults, which the
                `figure_settings` of an experiment and the settings of a figure
                override.
            n_workers: the processes which run the experiments: `1` runs them
                in the calling process, a number in a pool of that many
                workers (at most one per experiment), `None` in a pool of a
                worker per `EXPERIMENTS_PER_WORKER` experiments, at most one
                per CPU, i.e. serially for a few experiments, and serially in a
                worker. In a pool every experiment
                runs in its worker, its scans included (the engine core on the
                threads of the share of the worker of the CPUs,
                `parallel.worker_cores`, another engine serially), so an
                experiment whose scans the simulator would run in a pool of
                its own runs in the calling process, whatever this says, and
                the others in the pool after it (`_scan_pool`); a run with
                `show_figures`, `keep_results`, a unit registry of its own or
                an experiment which cannot be pickled is serial, see the
                module. The pool starts worker processes, a script which runs
                it needs the guard `if __name__ == "__main__":`.
            progress: show the progress and the timings on the console; `None`
                shows them on a terminal and in a notebook and not when the
                output is redirected, see `progress.show_progress`. `False`
                prints nothing, the progress bars of the scans of the tasks
                included. A run without progress inside of
                `progress.reporting` reports its events to the listener of
                that context, also from its workers.
            png_dpi: the resolution of every PNG, the `fig_dpi` of the
                settings of each figure without.

        Returns:
            The results of the experiments, which the report is created from.

        Raises:
            ExperimentRunError: with `raise_on_failure`, if something failed.
            ValueError: if a key of `figure_settings` is no setting, a figure
                format is no figure format or `n_workers` is less than
                1, before any experiment runs.
        """
        parallel.check_workers(n_workers)
        formats = figure_formats_of(figure_formats)
        settings = (
            FigureSettings.resolve(run=figure_settings)
            if figure_settings is not None
            else None
        )
        if settings == FigureSettings():
            # the run sets nothing, e.g. `{}`: an overridden `run` which does
            # not take the settings misses nothing
            settings = None
        if not output_path.exists():
            output_path.mkdir(parents=True)

        options: dict[str, Any] = {
            "show_figures": show_figures,
            "save_results": save_results,
            "reduced_selections": reduced_selections,
            "keep_results": keep_results,
            "figure_settings": settings,
            "png_dpi": png_dpi,
        }
        jobs = self._jobs(output_path, formats, figure_formats, options)
        spread = self._workers(n_workers, jobs, options)
        workers = spread.workers
        # the pool started while the experiments were initialized, if it is
        # the pool this run needs, see `_EarlyPool`
        early, self._early = self._early, None
        started = time.perf_counter()
        # the initialization of the experiments before this run, which the
        # timings of a serial run include, see `_run_timings`
        initialized = (
            sum(total_seconds(t) for t in self._timings.values())
            if self._timings
            else None
        )
        display = (
            RunProgress(len(self._order), workers) if show_progress(progress) else None
        )
        # a run without a display reports to the listener of an enclosing
        # reporting, e.g. of the run layer, which records the events
        listener: Listener | None = (
            display if display is not None else current_listener()
        )
        if early is not None and not early.fits(workers, listener is not None):
            early.pending.stop()
            early = None
        # the workers of a run with a listener report what they do through a
        # queue, which a worker receives when it starts
        events: Queue[Event] | None = (
            early.events
            if early is not None
            else parallel.process_context().Queue()
            if listener is not None and workers > 1
            else None
        )
        done: dict[str, ExperimentResult] = {}
        counted: set[str] = set()
        with contextlib.ExitStack() as stack:
            if display is not None:
                # before the workers start, which takes a moment
                display.start()
                stack.callback(display.stop)
                for sid in self.failed:
                    display.finished(sid, failed=True)
            stack.enter_context(reporting(listener, shown=display is not None))
            # a reporter of the context, e.g. of the run layer, reports the
            # run; without one the display of the run draws the experiments
            # itself and the activity is only recorded in the events, and a
            # run without a display renders what `progress` asks for
            if current_progress_reporter() is None:
                stack.enter_context(
                    progress_reporter(
                        MultiReporter([EventReporter()])
                        if display is not None
                        else resolve_progress(progress)
                    )
                )
            run = stack.enter_context(
                progress_activity(
                    "experiments", total=len(self._order), workers=workers
                )
            )
            run.advance(len(self.failed))

            def count(sid: str, failed: bool = False) -> None:
                """Count an experiment as done, once, in the run and the display."""
                if display is not None:
                    display.finished(sid, failed=failed)
                if sid not in counted:
                    counted.add(sid)
                    run.advance()

            stack.enter_context(
                forwarding(
                    events,
                    target=current_progress_reporter(),
                    listener=listener,
                    parent=run,
                    close=True,
                )
            )
            futures: dict[str, Future[_Outcome]] = {}

            def run_one(sid: str) -> ExperimentResult:
                """Run an experiment here, or take the outcome of its worker."""
                logger.debug("Running SimulationExperiment: '%s'", sid)
                # ExperimentResult used to create report; an error of the
                # experiment or of a figure is logged and recorded in it
                outcome = self._outcome(futures.get(sid))
                result = (
                    self._run_experiment(
                        sid,
                        output_path / sid,
                        formats,
                        figure_formats=figure_formats,
                        **options,
                    )
                    if outcome is None
                    else outcome.result(self.experiments[sid], output_path / sid)
                )
                count(sid, failed=result.failed)
                return result

            # the experiments whose scans need the pool of the simulator run
            # here. A pool of processes of the simulator (roadrunner) runs
            # before the pool of the others starts, so that the two pools
            # never run at the same time and the imports of the workers take
            # no core from a scan which runs here (#554). The engine core
            # runs a scan on threads and the rest of an experiment - its
            # outputs and figures - in python on one core, so its experiments
            # run here while the workers run the others: one after the other
            # the pool waited for the figures of the experiments here, the
            # long part of a run over draws (sbmlsim#664)
            beside = self.engine is Engine.CORE
            if not beside:
                for sid in self._order:
                    if sid in spread.in_process and sid not in self.failed:
                        done[sid] = run_one(sid)
            executor = (
                early.pending.take()
                if early is not None
                else parallel.start_pool(
                    workers,
                    preload=_modules(jobs.values()),
                    initializer=_set_events if events is not None else None,
                    initargs=(events,) if events is not None else (),
                )
                if workers > 1
                else None
            )
            if executor is not None:
                stack.callback(parallel.stop, executor)
                # the most expensive experiments first, so that none of them
                # starts last and keeps the others waiting
                futures.update(
                    (sid, executor.submit(_run_job, jobs[sid]))
                    for sid in sorted(
                        (s for s in jobs if s not in spread.in_process),
                        key=lambda sid: -_cost(self.experiments[sid]),
                    )
                )
            for sid, future in futures.items():
                future.add_done_callback(_on_done(display, count, sid))
            if beside:
                # the experiment here counts among the busy workers of the
                # pool, so its threads and the ones of the workers share the
                # CPUs (`parallel.beside`)
                with (
                    parallel.beside(executor)
                    if executor is not None
                    else contextlib.nullcontext()
                ):
                    for sid in self._order:
                        if sid in spread.in_process and sid not in self.failed:
                            done[sid] = run_one(sid)
            for sid in self._order:
                if sid in done:
                    continue
                if sid in self.failed:
                    # the definition raised, the experiment is reported, not run
                    done[sid] = self._failed_result(
                        self.failed[sid], output_path / sid, formats
                    )
                    continue
                done[sid] = run_one(sid)
        exp_results = [done[sid] for sid in self._order if sid in done]
        # the initialization is in the timings of this run, not of the next
        self._timings.clear()
        if display is not None:
            if workers > 1 and spread.in_process:
                where = (
                    f"on {workers} workers, {len(spread.in_process)} in this "
                    f"process ({spread.reason})"
                )
            elif workers > 1:
                where = f"on {workers} workers"
            else:
                where = "in this process" + (
                    f" ({spread.reason})" if spread.reason else ""
                )
            show_timings(
                exp_results,
                initialized=initialized,
                elapsed=time.perf_counter() - started,
                where=where,
            )
        self._log_summary(exp_results)
        if raise_on_failure and any(r.failed for r in exp_results):
            raise ExperimentRunError(exp_results)
        return exp_results

    def _jobs(
        self,
        output_path: Path,
        formats: list[str],
        figure_formats: list[str] | None,
        options: dict[str, Any],
    ) -> dict[str, _Job]:
        """Get what a worker needs to run every experiment, see `_run_job`."""
        levels = _logger_levels()
        cache = amici_cache(self.engine, self.models.values())
        return {
            sid: _Job(
                experiment_class=type(self.experiments[sid]),
                settings=self._settings[sid],
                base_path=self.base_path,
                data_path=self.data_path,
                jit_optimization=self.jit_optimization,
                on_error=self.on_error,
                engine=self.engine,
                amici_cache=cache,
                integrator_settings=(
                    dict(self.simulator.integrator_settings)
                    if self.simulator is not None
                    else None
                ),
                simulator_workers=(
                    self.simulator.n_workers if self.simulator is not None else 1
                ),
                output_path=output_path / sid,
                formats=formats,
                figure_formats=figure_formats,
                options=options,
                levels=levels,
            )
            for sid in self._order
            if sid in self.experiments
        }

    def _workers(
        self, n_workers: int | None, jobs: dict[str, _Job], options: dict[str, Any]
    ) -> _Spread:
        """Get how the experiments of a run are spread, see `run_experiments`.

        The pool of the experiments and the pool of the simulator do not
        compose: a worker starts no pool, so an experiment runs its scans
        serially in it. The experiments whose scans the simulator would run in
        a pool therefore run in this process whatever the run asked for
        (`_scan_pool`, #554) - a number of workers which is given is no reason
        to leave a scan on one core - and the others in the pool, whose size
        the default takes from those others alone.

        Returns:
            The processes of the pool, the experiments which run in this
            process beside it and why.
        """
        wanted = n_workers is None or n_workers > 1
        scans, scan_reason = self._scan_pool(jobs) if wanted else ([], None)
        pooled = [sid for sid in jobs if sid not in scans]
        if n_workers is None:
            if parallel.in_worker():
                return _Spread(1)
            n_workers = min(
                cgroup.available_cpus(),
                math.ceil(len(pooled) / EXPERIMENTS_PER_WORKER),
            )
        n_workers = min(n_workers, len(pooled))
        if n_workers > 1 and (reason := self._serial_reason(jobs, options)) is not None:
            logger.debug("The experiments run in this process: %s", reason)
            return _Spread(1, reason)
        if n_workers <= 1:
            # nothing, or one experiment, is left for a pool of the experiments
            if scan_reason is not None:
                logger.debug("The experiments run in this process: %s", scan_reason)
            return _Spread(1, scan_reason)
        if not scans:
            return _Spread(n_workers)
        logger.debug("%d experiments run in this process: %s", len(scans), scan_reason)
        return _Spread(n_workers, scan_reason, frozenset(scans))

    def _scan_pool(self, jobs: Mapping[str, _Job]) -> tuple[list[str], str | None]:
        """Get the experiments whose scans need the pool of the simulator, and why.

        An experiment runs its scans serially in a worker, so an experiment of
        a scan which the simulator would run in a pool is faster in this
        process: a simulator which runs every scan in a pool of its own
        (`n_workers` above one), or a scan which it runs in a pool of every
        CPU (`n_workers=None` and `parallel.POOL_THRESHOLD` points). An
        experiment of no such scan is faster in a worker, which is where it
        runs, so a project of a few scans and many cheap experiments uses the
        machine for both (#554).

        Args:
            jobs: the experiments of the run.

        Returns:
            The sids of those experiments, in the order of the run, and why
            their scans need the pool; `([], None)` without such an
            experiment.
        """
        if self.simulator is None or self.simulator.n_workers == 1:
            return [], None
        scans = {
            sid: [
                len(simulation)
                for simulation in self.experiments[sid]._simulations.values()
                if isinstance(simulation, Scan)
            ]
            for sid in jobs
        }
        # the engine core runs the points of a scan on threads, which a
        # worker has as well (its share of the CPUs, `parallel.worker_cores`):
        # only a scan which earns every CPU leaves the pool, as for
        # `n_workers=None`, and not every experiment of a scan - with the draws
        # of an uncertainty run every experiment, which then ran one after the
        # other in this process (sbmlsim#664)
        if self.simulator.n_workers is not None and self.engine is not Engine.CORE:
            sids = [sid for sid, points in scans.items() if points]
            if not sids:
                return [], None
            return sids, (
                f"the simulator runs the scans in a pool of "
                f"{self.simulator.n_workers} workers"
            )
        pooled = {
            sid: max(points)
            for sid, points in scans.items()
            if points and max(points) >= parallel.POOL_THRESHOLD
        }
        if not pooled:
            return [], None
        if self.engine is Engine.CORE:
            # one process runs one experiment at a time: the most expensive
            # runs here, already initialized, and the others of such a scan
            # in the pool, whose workers have their share of the CPUs as well,
            # instead of one after the other here
            sid = max(pooled, key=lambda s: _cost(self.experiments[s]))
            return [sid], (
                f"its scan of {pooled[sid]} points runs on the threads of this process"
            )
        return list(pooled), (
            f"the simulator runs a scan of {max(pooled.values())} points in a pool"
        )

    def _serial_reason(
        self, jobs: dict[str, _Job], options: dict[str, Any]
    ) -> str | None:
        """Get why the experiments cannot run in workers, see `_serial_reason`."""
        return _serial_reason(jobs.values(), options, self.ureg, self.simulator)

    @staticmethod
    def _outcome(future: Future[_Outcome] | None) -> _Outcome | None:
        """Get the outcome of an experiment in a worker and log its messages.

        `None` without a worker or when the worker died, e.g. by a crash of
        roadrunner; the experiment then runs in this process.
        """
        if future is None:
            return None
        try:
            outcome = future.result()
        except BrokenProcessPool:
            logger.error(
                "The worker of the experiment died, it runs in this process again"
            )
            return None
        for record in outcome.records:
            logging.getLogger(record.name).handle(record)
        return outcome

    def _run_experiment(
        self,
        sid: str,
        output_path: Path,
        formats: list[str],
        *,
        figure_formats: list[str] | None,
        **options: Any,
    ) -> ExperimentResult:
        """Run an experiment, an error which escapes its `run` is recorded.

        The base `run` records its errors itself. This is the backstop for a
        subclass which overrides `run` (e.g. to post-process its results) and
        raises, or which has the signature before `keep_results` and `on_error`:
        it must not stop the experiments after it. The new keyword arguments are
        passed only to a `run` which accepts them; the figures of a `run` which
        does not accept the `figure_settings` of the run are rendered without
        them, which is logged.

        Args:
            sid: the experiment.
            output_path: the directory of the experiment.
            formats: the figure formats of the run.
            figure_formats: the figure formats as given by the caller.
            **options: the other arguments of `SimulationExperiment.run`.
        """
        experiment = self.experiments[sid]
        kwargs: dict[str, Any] = {
            "simulator": self.simulator,
            "output_path": output_path,
            "figure_formats": figure_formats,
            **options,
            "on_error": "log",
        }
        parameters = inspect.signature(experiment.run).parameters
        if not any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        ):
            kwargs = {k: v for k, v in kwargs.items() if k in parameters}
            if options.get("figure_settings") is not None and (
                "figure_settings" not in kwargs
            ):
                logger.warning(
                    "The run of '%s' does not take `figure_settings`, its figures "
                    "are rendered without the figure settings of the run",
                    sid,
                )
        started = time.time()
        begin = time.perf_counter()
        try:
            result = experiment.run(**kwargs)
        except Exception as err:
            if self.on_error == "raise":
                raise
            logger.exception("The experiment '%s' failed", sid)
            result = self._written_result(
                ExperimentResult(
                    experiment=experiment,
                    output_path=output_path,
                    error=f"{type(err).__name__}: {err}",
                ),
                formats,
                started,
            )
        # the keys of a failing `figures_mpl()` are not known
        self._remove_unknown_figure_files(result, formats)
        return dataclasses.replace(
            result,
            timings=self._run_timings(sid, result.timings, time.perf_counter() - begin),
        )

    def _run_timings(
        self, sid: str, timings: Mapping[str, float], seconds: float
    ) -> dict[str, float]:
        """Get the timings of an experiment: its initialization and its run.

        The time of the run which none of its phases measured is `other`, e.g.
        what a `run` which a subclass overrides does around the run of its
        base class, so the timings add up to the time the experiment took.

        Args:
            sid: the experiment.
            timings: the phases its `run` measured.
            seconds: the time of its run.
        """
        merged = dict(self._timings.get(sid, {}))
        for phase, value in timings.items():
            merged[phase] = merged.get(phase, 0.0) + value
        merged[Phase.OTHER.value] = max(seconds - total_seconds(timings), 0.0)
        return merged

    @staticmethod
    def _written_result(
        result: ExperimentResult, formats: list[str], started: float
    ) -> ExperimentResult:
        """Add the files which a `run` wrote before an error escaped it.

        A file of the directory of the experiment which is not older than the
        start of the run is one of this run and is listed, an older one is
        removed by the caller as stale.

        Args:
            result: the failed result, with the directory of the experiment.
            formats: the figure formats of the run.
            started: the time the run started.
        """
        path = result.output_path
        if path is None:
            return result
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.exception("Cannot create the directory '%s'", path)
            return result
        sid = result.experiment.sid
        # the clock of a file system is coarser than the clock of the process
        since = started - 0.5

        def current(fmt: str, directory: Path = path) -> dict[str, Path]:
            return {
                p.name[len(sid) + 1 : -len(fmt) - 1]: p
                for p in directory.glob(f"{sid}_*.{fmt}")
                if p.is_file() and p.stat().st_mtime >= since
            }

        figures: dict[str, list[str]] = {}
        for fmt in formats:
            for key in current(fmt):
                figures.setdefault(key, []).append(fmt)
        datasets = [
            key
            for key in current("tsv", path / DATASETS_DIR)
            if key in result.experiment._datasets
        ]
        return dataclasses.replace(result, figures=figures, datasets=datasets)

    def _failed_result(
        self, failed: ExperimentResult, output_path: Path, formats: list[str]
    ) -> ExperimentResult:
        """Get the result of an experiment which failed outside of its `run`.

        Its directory is created for its report, and the files of its figures
        which an earlier run left there are removed, so that no figure looks
        like one of this run.

        Args:
            failed: the result of the failure, without an output path.
            output_path: the directory of the experiment.
            formats: the figure formats of the run.
        """
        result = dataclasses.replace(failed, output_path=output_path)
        sid = result.experiment.sid
        try:
            output_path.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.exception("Cannot create the directory of '%s'", sid)
            return result
        experiment = result.experiment
        experiment._remove_figure_files(output_path, experiment._figures, formats)
        self._remove_unknown_figure_files(result, formats)
        return result

    @staticmethod
    def _remove_unknown_figure_files(
        result: ExperimentResult, formats: list[str]
    ) -> None:
        """Remove the figure files of earlier runs from the directory of a failure.

        When the definition of an experiment failed before its figures were
        known, or its `figures_mpl()` failed, the files of its figures cannot
        be named. The runner gives every experiment a directory of its own, so
        every `<sid>_*.<format>` of the formats of the run in it is from the
        experiment, except for the files this run wrote. Never done in a
        directory which an experiment shares with others.

        Args:
            result: the result of the failed experiment.
            formats: the figure formats of the run.
        """
        if not result.failed or result.output_path is None:
            return
        sid = result.experiment.sid
        kept = {
            f"{sid}_{key}.{fig_format}"
            for key, written in result.figures.items()
            for fig_format in written
        }
        for fig_format in formats:
            for path in result.output_path.glob(f"{sid}_*.{fig_format}"):
                if path.name in kept or not path.is_file():
                    continue
                logger.info(
                    "The file '%s' of '%s' is from an earlier run, it is removed",
                    path.name,
                    sid,
                )
                try:
                    path.unlink()
                except OSError:
                    logger.exception("Cannot remove the file '%s'", path)

    @staticmethod
    def _log_summary(results: list[ExperimentResult]) -> None:
        """Log which experiments and figures failed in a run."""
        failed = [r for r in results if r.failed]
        if not failed:
            return
        lines = []
        for result in failed:
            sid = result.experiment.sid
            if result.error:
                lines.append(f"  experiment '{sid}': {result.error}")
            for key, error in result.failed_figures.items():
                lines.append(f"  figure '{key}' of '{sid}': {error}")
        logger.error(
            "%s of %s experiments failed or have failed figures:\n%s",
            len(failed),
            len(results),
            "\n".join(lines),
        )


@dataclasses.dataclass(frozen=True)
class _Job:
    """What a worker needs to run an experiment, see `_run_job`."""

    experiment_class: type[SimulationExperiment]
    #: the settings the experiment is created with
    settings: dict[str, Any]
    base_path: Path | None
    data_path: Path | Iterable[Path] | None
    jit_optimization: JitOptimization
    on_error: Literal["raise", "log"]
    #: the engine of the run, which the worker loads the models in and
    #: simulates them with, see `ExperimentRunner.engine`
    engine: Engine
    #: the directory of the compiled models of AMICI of the run, which the
    #: worker loads the models from, see `sbmlsim.engine.amici_cache`; `None` for the
    #: other engines
    amici_cache: str | None
    #: the settings of the integrator of the simulator of the run, `None` for
    #: a runner without a simulator
    integrator_settings: dict[str, IntegratorSetting] | None
    #: the workers of the simulator of the run, which the engine core runs the
    #: points of a scan in a worker on as threads, at most the share of the
    #: worker of the CPUs (`sbmlsim.simulator.scan_core.core_threads`)
    simulator_workers: int | None
    output_path: Path
    formats: list[str]
    figure_formats: list[str] | None
    #: the other arguments of `SimulationExperiment.run`
    options: dict[str, Any]
    #: the levels of the loggers of the run, see `_logger_levels`
    levels: dict[str, int]


@dataclasses.dataclass(frozen=True)
class _Outcome:
    """What a worker sends back of an experiment: its result and messages."""

    error: str | None
    failed_figures: dict[str, str]
    figures: dict[str, list[str]]
    datasets: list[str]
    records: list[logging.LogRecord]
    #: the seconds of the phases of the experiment in the worker
    timings: dict[str, float]

    def result(
        self, experiment: SimulationExperiment, output_path: Path
    ) -> ExperimentResult:
        """Get the result of the experiment of the run.

        Its results stayed in the worker, so they are released, as the ones of
        an experiment of a serial run are.
        """
        experiment._results_released = True
        return ExperimentResult(
            experiment=experiment,
            output_path=output_path,
            error=self.error,
            failed_figures=self.failed_figures,
            figures=self.figures,
            datasets=self.datasets,
            timings=self.timings,
        )


class _Collect(logging.Handler):
    """Collect the messages of a worker, which the parent logs, see `_Outcome`."""

    def __init__(self) -> None:
        """Collect every message the loggers pass on."""
        super().__init__(logging.NOTSET)
        self.records: list[logging.LogRecord] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        """Keep the message with its arguments and traceback as text, which pickle sends.

        A message with attributes which cannot be pickled, e.g. an `extra`,
        is kept with the attributes of a plain message.
        """
        record.msg = record.getMessage()
        record.args = None
        if record.exc_info:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
        try:
            pickle.dumps(record)
        except Exception:
            plain = logging.LogRecord(
                record.name,
                record.levelno,
                record.pathname,
                record.lineno,
                record.msg,
                None,
                None,
                record.funcName,
            )
            plain.exc_text = record.exc_text
            plain.created, plain.msecs = record.created, record.msecs
            record = plain
        self.records.append(record)


def _serial_reason(
    jobs: Iterable[_Job],
    options: Mapping[str, Any],
    ureg: UnitRegistry,
    simulator: Simulator | None,
) -> str | None:
    """Get why the experiments cannot run in workers, `None` if they can.

    A worker creates an experiment from its class, which pickle sends by
    its module and name: a class defined in a function or at runtime, or
    in the main module of an interactive session, which a worker cannot
    import, is not found; nor is one of the main script which is defined
    behind its guard `if __name__ == "__main__":`, which the worker does
    not run, so an experiment of the main script runs here. The figures
    shown and the results kept are in the worker, a worker has the unit
    registry of the package, and it builds a `Simulator` of the engine and
    the settings of the simulator of the runner, see `_Job`, which a
    subclass of `Simulator` is not.

    Args:
        jobs: the experiments of the run.
        options: the options of the run, `show_figures` and `keep_results`.
        ureg: the unit registry of the runner.
        simulator: the simulator of the runner.
    """
    if parallel.in_worker():
        return "a worker starts no pool"
    if options["show_figures"]:
        return "the figures are shown"
    if options["keep_results"]:
        return "the results of the experiments are kept"
    if ureg is not package_ureg:
        return "the runner has a unit registry of its own"
    if simulator is not None and type(simulator) is not Simulator:
        return (
            f"the simulator is a '{type(simulator).__name__}', a worker "
            f"builds a 'Simulator'"
        )
    for job in jobs:
        cls = job.experiment_class
        if cls.__module__ == "__main__":
            return (
                f"'{cls.__name__}' is defined in the main script, define it "
                f"in a module to run it in a worker"
            )
        try:
            pickle.dumps(job)
        except Exception as err:
            return f"'{cls.__name__}' cannot be sent to a worker: {err}"
    return None


@dataclasses.dataclass
class _EarlyPool:
    """The pool of a run of experiments, started before they are initialized.

    The runner initializes the experiments of a run in this process before
    it runs them (about 4 s for the 28 experiments of the HCTZ model of
    pkdb_models) and started its pool after it, whose start took 1.8 s (the
    forkserver imports the modules of the experiments), after which every
    worker loaded the models and initialized its first experiment again
    before it simulated. `run_experiments` of the module starts the pool
    before the runner initializes the experiments, from their classes
    (`_start_early_pool`), and every worker initializes an experiment of the
    run meanwhile (`_warm`), which loads the models into the cache of the
    worker and fills the caches of the process, e.g. of a library the
    experiments use, so its first experiment starts warm.

    Attributes:
        pending: the pool, which starts in a thread.
        events: the queue the workers report to, which they received when
            they started, `None` for a run without a listener.
    """

    pending: parallel.PendingPool
    events: Queue[Event] | None

    def fits(self, workers: int, listener: bool) -> bool:
        """Check whether the pool is one a run of a number of workers takes.

        A pool of more workers is taken, its other workers stay idle; the
        workers report to a queue only when the run has a listener.
        """
        return (
            workers > 1
            and self.pending.n_workers >= workers
            and (self.events is not None) == listener
        )


def _start_early_pool(
    classes: Sequence[type[SimulationExperiment]],
    simulator: Simulator,
    settings: dict[str, Any],
    n_workers: int | None,
    progress: bool | None,
    base_path: Path | None,
    data_path: Path | Iterable[Path] | None,
    jit_optimization: JitOptimization,
) -> _EarlyPool | None:
    """Start the pool of a run before the runner initializes the experiments.

    The workers are the ones `ExperimentRunner._workers` gives the run
    before it knows the experiments whose scans run in this process: at most
    one per experiment, a worker per `EXPERIMENTS_PER_WORKER` experiments
    and at most one per CPU for `n_workers=None`, so the run takes the pool
    or one of fewer workers from it. No pool is started where the run would
    start none or later: a run in a worker, of one worker or of an experiment
    which cannot run in a worker (`_serial_reason`); a simulator which runs
    its scans in a pool of processes before the pool of the experiments
    starts (another engine than the engine core without `n_workers=1`,
    #554); AMICI, whose workers load the modules the runner compiled; and
    the start method `fork`, see `parallel.start_pool_soon`.

    Returns:
        The pool, `None` for a run which starts none now.
    """
    if not classes:
        return None
    count = len(set(classes))
    workers = (
        min(cgroup.available_cpus(), math.ceil(count / EXPERIMENTS_PER_WORKER))
        if n_workers is None
        else n_workers
    )
    workers = min(workers, count)
    if workers <= 1 or simulator.engine is Engine.AMICI:
        return None
    if simulator.engine is not Engine.CORE and simulator.n_workers != 1:
        return None
    jobs = [
        _Job(
            experiment_class=cls,
            settings=settings,
            base_path=base_path,
            data_path=data_path,
            jit_optimization=jit_optimization,
            on_error="log",
            engine=simulator.engine,
            amici_cache=None,
            integrator_settings=dict(simulator.integrator_settings),
            simulator_workers=simulator.n_workers,
            output_path=Path(),
            formats=[],
            figure_formats=None,
            options={},
            levels=_logger_levels(),
        )
        for cls in dict.fromkeys(classes)
    ]
    options = {"show_figures": False, "keep_results": False}
    if _serial_reason(jobs, options, package_ureg, simulator) is not None:
        return None
    listener = show_progress(progress) or current_listener() is not None
    events: Queue[Event] | None = (
        parallel.process_context().Queue() if listener else None
    )

    def warm(executor: Executor) -> None:
        """Give every worker an experiment of the run to initialize."""
        for k in range(workers):
            executor.submit(_warm, jobs[k % len(jobs)])

    pending = parallel.start_pool_soon(
        workers,
        preload=_modules(jobs),
        initializer=_set_events if events is not None else None,
        initargs=(events,) if events is not None else (),
        then=warm,
    )
    if pending is None:
        if events is not None:
            events.close()
        return None
    return _EarlyPool(pending, events)


def _cost(experiment: SimulationExperiment) -> int:
    """Estimate the cost of an experiment: its simulations and figures.

    Every point of a scan is a simulation, a figure costs `FIGURE_COST`.
    """
    points = 0
    for task in experiment._tasks.values():
        simulation = experiment._simulations.get(task.simulation_id)
        points += len(simulation) if isinstance(simulation, Scan) else 1
    return points + FIGURE_COST * len(experiment._figures)


def _modules(jobs: Iterable[_Job]) -> list[str]:
    """Get the modules which the forkserver imports once for all workers.

    The runner and the modules of the experiments, with what they import
    (sbmlsim, the packages of a model); the main module is not
    preloaded, see `sbmlsim.parallel`.
    """
    modules = {job.experiment_class.__module__ for job in jobs} - {"__main__"}
    return sorted({__name__, *modules})


def _logger_levels() -> dict[str, int]:
    """Get the levels of the loggers which have one, the root logger included."""
    loggers = logging.root.manager.loggerDict.values()
    levels = {
        logger.name: logger.level
        for logger in loggers
        if isinstance(logger, logging.Logger) and logger.level != logging.NOTSET
    }
    levels[""] = logging.root.level
    return levels


def _run_job(job: _Job) -> _Outcome:
    """Run an experiment in a worker, see the module.

    The models of the experiments of the worker are kept for the next
    experiment, as the runner of the parent keeps them, per engine.
    """
    models: dict[ModelKey, SBMLModel] = parallel.worker_cache(
        ("experiment models", job.engine, job.jit_optimization), dict
    )
    for name, level in job.levels.items():
        logging.getLogger(name or None).setLevel(level)
    # the messages go to the run only: a handler of the worker, e.g. of a
    # script which configures logging when it is imported, would print them
    # a second time and out of order
    handler = _Collect()
    handlers = logging.root.handlers[:]
    logging.root.handlers[:] = [handler]
    simulator = _simulator(job)
    try:
        with (
            parallel.working(),
            reporting(_EVENTS.put if _EVENTS is not None else None),
            worker_reporting(_EVENTS),
            using_amici_cache(job.amici_cache),
        ):
            runner = ExperimentRunner(
                [],
                base_path=job.base_path,
                data_path=job.data_path,
                simulator=simulator,
                on_error=job.on_error,
                jit_optimization=job.jit_optimization,
            )
            runner.models = models
            runner.initialize([job.experiment_class], **job.settings)
            (sid,) = runner._order
            result = (
                runner._failed_result(runner.failed[sid], job.output_path, job.formats)
                if sid in runner.failed
                else runner._run_experiment(
                    sid,
                    job.output_path,
                    job.formats,
                    figure_formats=job.figure_formats,
                    **job.options,
                )
            )
    finally:
        logging.root.handlers[:] = handlers
    return _Outcome(
        error=result.error,
        failed_figures=result.failed_figures,
        figures=result.figures,
        datasets=result.datasets,
        records=handler.records,
        timings=result.timings,
    )


def _simulator(job: _Job) -> Simulator | None:
    """Get the simulator of an experiment in a worker, `None` without one.

    A worker runs the scans of its experiment itself, a pool of the
    simulator would be a pool in a worker; the engine core runs the points
    of a scan on threads in this process, its share of the CPUs
    (`parallel.worker_cores`). The simulator of COPASI or AMICI imports it
    through sbmlsim, see `sbmlsim.engine`.
    """
    if job.integrator_settings is None:
        return None
    simulator = Simulator(
        n_workers=job.simulator_workers if job.engine is Engine.CORE else 1,
        engine=job.engine,
    )
    simulator.set_integrator_settings(**job.integrator_settings)
    return simulator


def _warm(job: _Job) -> None:
    """Initialize an experiment in a worker while the parent initializes them.

    The models are loaded into the cache of the models of the worker, which
    `_run_job` takes them from, and the caches of the process are filled,
    e.g. a library which the experiments use loads its models, so the first
    experiment of the worker starts warm, see `_EarlyPool`. The experiment
    is not run and not kept. Its messages and warnings are dropped, the
    parent initializes it as well and reports them; an experiment which
    fails is reported by the parent, see `ExperimentRunner.initialize`.
    """
    models: dict[ModelKey, SBMLModel] = parallel.worker_cache(
        ("experiment models", job.engine, job.jit_optimization), dict
    )
    handlers = logging.root.handlers[:]
    logging.root.handlers[:] = [logging.NullHandler()]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            runner = ExperimentRunner(
                [],
                base_path=job.base_path,
                data_path=job.data_path,
                simulator=_simulator(job),
                on_error="log",
                jit_optimization=job.jit_optimization,
            )
            runner.models = models
            runner.initialize([job.experiment_class], **job.settings)
    except Exception:  # the parent reports the experiment
        pass
    finally:
        logging.root.handlers[:] = handlers


#: the queue of a worker to the display of the parent, see `_set_events`
_EVENTS: Queue[Event] | None = None


def _set_events(events: Queue[Event]) -> None:
    """Keep the queue to the display of the parent, the initializer of a worker."""
    global _EVENTS
    _EVENTS = events


def _on_done(
    display: RunProgress | None, count: Callable[..., None], sid: str
) -> Callable[[Future[_Outcome]], None]:
    """Get what counts an experiment of a worker as done when its result arrives.

    The results arrive in the order the experiments end, while the loop of
    the run takes them in the order of the experiments, so the bar counts an
    experiment when it ends. An experiment whose worker died runs again in
    the parent, which counts it then.

    Args:
        display: the display of the run, `None` for a run without one.
        count: what counts an experiment as done, once.
        sid: the experiment.
    """

    def done(future: Future[_Outcome]) -> None:
        """Count the experiment, or note that its worker died."""
        if future.cancelled():
            return
        if future.exception() is not None:
            if display is not None:
                display.note(sid, "[yellow]its worker died, it runs again")
            return
        outcome = future.result()
        count(sid, failed=bool(outcome.error or outcome.failed_figures))

    return done


def run_experiments(
    experiments: type[SimulationExperiment] | list[type[SimulationExperiment]],
    output_path: Path,
    base_path: Path | None = None,
    data_path: Path | Iterable[Path] | None = None,
    show_report: bool = False,
    raise_on_failure: bool = False,
    figure_settings: FigureSettings | Mapping[str, Any] | None = None,
    n_workers: int | None = None,
    progress: bool | None = None,
    simulator: Simulator | None = None,
    figure_formats: list[str] | None = None,
    save_results: bool = False,
    reduced_selections: bool = True,
    jit_optimization: JitOptimization | str | None = None,
    uncertainty: UncertaintyRun | None = None,
    png_dpi: float | None = None,
) -> list[ExperimentResult]:
    """Run simulation experiments and write their report to the output path.

    Args:
        experiments: the simulation experiments.
        output_path: directory of the results and the report.
        base_path: base path of the simulation experiments.
        data_path: path or paths of the datasets of the simulation experiments.
        show_report: open the report in a web browser.
        raise_on_failure: raise an `ExperimentRunError` when an experiment or
            a figure failed, after every experiment ran and the report was
            written.
        figure_settings: the settings of the figures of every experiment, see
            `ExperimentRunner.run_experiments`.
        n_workers: the processes which run the experiments, see
            `ExperimentRunner.run_experiments`.
        progress: show the progress and the timings of the run, see
            `ExperimentRunner.run_experiments`.
        simulator: the simulator of the tasks, `Simulator()` without one; the
            models are loaded in its engine, e.g. `Simulator(engine="copasi")`
            or `Simulator(engine="amici")`.
        figure_formats: the formats of the figures, see
            `ExperimentRunner.run_experiments`.
        save_results: write the results of the tasks.
        reduced_selections: simulate only the selections an experiment uses.
        jit_optimization: the optimization level every model is compiled
            with, see `ExperimentRunner`.
        uncertainty: run every experiment over the draws of the fitted
            parameters, its setting `uncertainty`, see
            `sbmlsim.experiment.draws`; `None` runs them once.
        png_dpi: the resolution of every PNG, see
            `ExperimentRunner.run_experiments`.

    Returns:
        The results of the experiments.

    Raises:
        ExperimentRunError: with `raise_on_failure`, if something failed.
    """
    if not isinstance(experiments, (list, tuple)):
        experiments = [experiments]
    if simulator is None:
        simulator = Simulator()

    # the settings of the experiments, see `SimulationExperiment.settings`
    settings: dict[str, Any] = {}
    if uncertainty is not None:
        settings["uncertainty"] = uncertainty
    parallel.check_workers(n_workers)
    # the workers start while the experiments are initialized, see
    # `_EarlyPool`
    early = _start_early_pool(
        experiments,
        simulator,
        settings,
        n_workers,
        progress,
        base_path,
        data_path,
        resolve_jit_optimization(jit_optimization),
    )
    try:
        runner = ExperimentRunner(
            experiments,
            simulator=simulator,
            data_path=data_path,
            base_path=base_path,
            jit_optimization=jit_optimization,
            **settings,
        )
        runner._early = early
        results = runner.run_experiments(
            output_path=output_path,
            show_figures=False,
            save_results=save_results,
            figure_formats=figure_formats,
            reduced_selections=reduced_selections,
            figure_settings=figure_settings,
            n_workers=n_workers,
            progress=progress,
            png_dpi=png_dpi,
        )
    finally:
        # a pool which the run did not take, e.g. after an error
        if early is not None:
            early.pending.stop()
    report_results = ReportResults()
    for exp_result in results:
        report_results.add_experiment_result(exp_result=exp_result)

    report = ExperimentReport(report_results)
    report.create_report(output_path=output_path, show_report=show_report)
    if raise_on_failure and any(r.failed for r in results):
        raise ExperimentRunError(results)
    return results
