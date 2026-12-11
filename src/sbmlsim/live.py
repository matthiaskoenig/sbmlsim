"""The live figures of a simulation experiment: its figures simulated in a page.

A live figure (`sbmlsim.panel.LiveFigure`) is a figure of an experiment whose
curves a renderer simulates: the spec `figure/1` of its static figure, the
elements of which a simulation draws bound to that simulation. `live_figures`
derives them from an experiment which ran, through the figure model itself
(`sbmlsim.plot.resolve.figure_elements`), so the spec of a live figure is the
spec of the static figure, element for element:

- a curve of task data whose x is the time or a formula and whose y is a
  selection of the model or a function of the selections of one task
  (`Data(function=...)`) is bound to the simulation of its point: the
  simulation of its task, of the point of the scan of the task its line draws
  (a curve over the points of a scan, `over`, draws one line per point, and
  `Data(sel=...)` selects the point of the other dimensions), its formulas in
  the units of the axes of its plot (`LiveBinding`, `binding_formula`);
- a curve whose line spans one dimension of values of the scan of its task
  (not `over`, of more than one label, not selected) is a curve of one point
  per simulation (`LiveBinding.points`): its points are the simulations of
  the labels of that dimension, in their order, each delivering its time in
  the time unit of the model, its x a coordinate `<dimension>.<target>` (the
  formula `<target>`) or a formula of the selections, its y a selection or a
  `Formula` observable all of whose reductions are `at(e, t)` of one number
  `t` (the formula with every `at(e, t)` replaced by `(e)`), and every point
  is read at the row of `t` (`LiveBinding.at`), which must be a row of every
  simulation: its end, a change after its start or one of its output times,
  with its shift, since a page reads rows and does not interpolate;
- the study data (a curve, bars or an area of dataset data) and every element
  of the legend alone stay as they are drawn;
- every other element of task data cannot be derived: bars, a band, an area,
  a curve over the time of an observable or of errors (a page fills the x
  and the y of an element and no error bar), a function of a reduction, of
  the time or of selected rows, the point of a dimension of models, a curve
  of points of a reduction other than `at`, of an `at` of a time which is no
  row, of an observable of other observables or of a parameter of a `PK`
  observable. It raises a `ContractError` which names the element and why.

A simulation is the plan of its point, compiled by sbmlsim-core against the
model of the task (`sbmlsim.simulator.plans.compile_scan`), so its values are
the ones the experiment ran with, in the units of the model: the
pre-initialization of the plan (the changes of the model included) and its
changes at their times, a change of a formula as that formula
(`sbmlsim.panel.PanelChange.formula`), which the service folds as the
experiment folds it, e.g. a medium change `(1 - f)*[X_res] + f*X_fresh`, its
steady state before the start (`sbmlsim.panel.PanelSteadyState`, the
criterion of the `SteadyState` of the simulation) and the shift of its time
(`PanelSimulation.time_shift`). A plan with a steady state which has a
pre-initialization of its own or which is after the end, or with a value of
a formula before its initialization cannot be derived either. The simulation
of a task runs on the variant whose file is the model of the task; a variant
the experiment names (`SimulationExperiment.variant_of`) must be that file.

`live_figure_of` derives the live figure a model declares
(`sbmlsim.panel.ExperimentFigure`) from a run of its experiment in its
project, which is where the service and the web app of a model resolve it.
"""

from __future__ import annotations

import copy
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from sbmlsim.panel import (
    ContractError,
    ExperimentFigure,
    Knob,
    LiveBinding,
    LiveFigure,
    PanelChange,
    PanelSimulation,
    PanelSteadyState,
)
from sbmlsim.simulator.formula import (
    CompiledFormula,
    FormulaTree,
    compile_formula,
    formula_tree,
)

if TYPE_CHECKING:
    from sbmlsim.experiment import SimulationExperiment
    from sbmlsim.model.model_sbml import SBMLModel
    from sbmlsim.plot.plotting import FigureSettings
    from sbmlsim.plot.resolve import ElementOrigin
    from sbmlsim.project import Project
    from sbmlsim.result import ScanResult
    from sbmlsim.simulation import Scan
    from sbmlsim.simulator.plan import Plan
    from sbmlsim.simulator.plans import CompiledScan

__all__ = [
    "KNOB_RTOL",
    "BindingFormula",
    "binding_formula",
    "derive_live_figures",
    "evaluate_binding",
    "live_figure_of",
    "live_figures",
]

logger = logging.getLogger(__name__)

#: the relative tolerance of the default of a knob in the units of the model
#: against the value its target has in a simulation of the experiment
KNOB_RTOL: Final = 1e-12
#: the selection of the time
_TIME: Final = "time"


@dataclass(frozen=True)
class BindingFormula:
    """A formula of a binding of a live figure, compiled against its model.

    Attributes:
        formula: the formula, see `sbmlsim.panel.LiveBinding`.
        compiled: the formula compiled with numpy, as the service evaluates it.
        tree: the tree of the formula a page evaluates
            (`sbmlsim.simulator.formula.formula_tree`).
        factor: the factor from the unit of the formula in the units of the
            model into the unit it is delivered in, 1 for none.
        unit: the unit it is delivered in, `None` for values of no unit.
        knobs: the knobs of the figure it reads.
    """

    formula: str
    compiled: CompiledFormula
    tree: FormulaTree
    factor: float
    unit: str | None
    knobs: frozenset[str] = frozenset()


def binding_formula(
    model: SBMLModel, formula: str, knobs: Sequence[str], unit: str | None
) -> BindingFormula:
    """Compile a formula of a binding of a live figure against its model.

    The unit of the formula is the one pint gives its operations on the units
    the model gives its selections, a knob a number of no unit, and the factor
    is the one from that unit into `unit`, the unit of the formula itself
    without, so a value of the formula on the numbers of its selections in the
    units of the model times the factor is its value in the unit of its axis.

    Args:
        model: the model of the simulation of the binding.
        formula: the formula.
        knobs: the ids of the knobs of the figure, which the formula may read.
        unit: the unit of its axis, `None` for the unit of the formula.

    Returns:
        The compiled formula.

    Raises:
        ValueError: naming the formula, for a formula which is no math of
            PEtab, which no page evaluates (`formula_tree`), whose unit pint
            cannot derive or which does not convert into `unit` by a factor.
    """
    from sbmlsim.serve.runner import delivered_unit, unit_factor

    compiled = compile_formula(formula)
    tree = formula_tree(formula, knobs)
    read = frozenset(knobs) & frozenset(compiled.symbols)
    try:
        value = compiled.apply(
            [
                1.0
                if symbol in read
                else model.Q(1.0, model.uinfo.get(symbol, "") or "dimensionless")
                for symbol in compiled.symbols
            ]
        )
    except Exception as err:
        raise ValueError(
            f"The formula '{formula}' has no unit of the units of its selections: {err}"
        ) from err
    source = str(getattr(value, "units", "dimensionless"))
    what = f"the formula '{formula}'"
    if unit is None:
        shown = delivered_unit(model, source, what).text
        return BindingFormula(formula, compiled, tree, 1.0, shown or None, read)
    factor = unit_factor(model, source, delivered_unit(model, unit, what), what)
    shown = delivered_unit(model, unit, what).text
    return BindingFormula(formula, compiled, tree, factor, shown or None, read)


def evaluate_binding(
    formula: BindingFormula,
    columns: Mapping[str, np.ndarray],
    knobs: Mapping[str, float],
    rows: int,
) -> np.ndarray:
    """Evaluate a formula of a binding on the result of a run, time by time.

    Args:
        formula: the formula, see `binding_formula`.
        columns: the values of every selection it reads, in the units of the
            model, one per row of the run.
        knobs: the number of every knob of the figure.
        rows: the rows of the run.

    Returns:
        The values, one per row, the result of the formula on the numbers of
        its selections times its factor (none for a factor of 1).
    """
    values = formula.compiled.apply(
        [
            float(knobs[symbol]) if symbol in formula.knobs else columns[symbol]
            for symbol in formula.compiled.symbols
        ]
    )
    result = np.broadcast_to(np.asarray(values, dtype=float), (rows,)).copy()
    return result if formula.factor == 1.0 else result * formula.factor


def live_figures(
    experiment: SimulationExperiment,
    *,
    knobs: Sequence[Knob] = (),
    figures: Sequence[str] | None = None,
    points: int | None = None,
    variants: Mapping[str, Path] | None = None,
    figure_settings: FigureSettings | Mapping[str, Any] | None = None,
) -> dict[str, LiveFigure]:
    """Derive the live figures of an experiment from its figures, see the module.

    Args:
        experiment: the experiment, initialized and run with its results kept
            (`SimulationExperiment.run(keep_results=True)`, the default), since
            the spec of a figure is drawn from them.
        knobs: the knobs of every live figure, each of which sets its target in
            every simulation of the figure; at its default it reproduces the
            experiment, see `_Derivation.check_knobs`.
        figures: the keys of the figures to derive, every figure of the
            experiment without.
        points: the intervals of a grid of output times of every simulation,
            the output `grid` of `PanelSimulation`; without, every simulation
            outputs what the simulation of the experiment outputs, the steps of
            the integrator or its times, so a live figure at the defaults of
            its knobs draws the curves of the static figure.
        variants: the SBML file of every variant of the project of the model
            by its name: the simulation of a task runs on the variant whose
            file is the source of the model of the task, else the one variant
            of its file name (a rebuild of the package writes the files of the
            package elsewhere), and a variant the experiment names
            (`SimulationExperiment.variant_of`) must be that file; without,
            every simulation runs on the default variant, or the variant the
            experiment names.
        figure_settings: the settings of the figures of the run, see
            `SimulationExperiment.run`, so the spec is the one of the static
            figure of that run.

    Returns:
        The live figures by the keys of their figures, each of the id of its
        key and the title of its figure.

    Raises:
        ContractError: naming the figure, the element and why, for an element
            of task data which cannot be derived, see the module; for a key
            which is no figure of the experiment and for a model which is no
            variant of `variants` or not the file of the variant the
            experiment names; naming the figure, the element and the knob,
            for a knob which does not reproduce the experiment at its default,
            see `_Derivation.check_knobs`.
    """
    from sbmlsim.plot.resolve import figure_elements

    defined = experiment._figures
    keys = list(defined) if figures is None else list(figures)
    unknown = sorted(set(keys).difference(defined))
    if unknown:
        raise ContractError(
            f"The figures {unknown} are no figures of the experiment "
            f"'{experiment.sid}'; its figures are {sorted(defined)}."
        )
    derivation = _Derivation(experiment, points, variants)
    live: dict[str, LiveFigure] = {}
    for key in keys:
        figure = defined[key]
        chart, origins = figure_elements(experiment, figure, settings=figure_settings)
        bindings: list[LiveBinding] = []
        simulations: dict[str, PanelSimulation] = {}
        for origin in origins:
            binding = derivation.binding(key, origin, simulations)
            if binding is not None:
                bindings.append(binding)
        derivation.check_knobs(key, knobs, bindings, simulations)
        try:
            live[key] = LiveFigure(
                id=key,
                title=figure.name or key,
                spec=_unbound(chart.spec(), bindings),
                bindings=tuple(bindings),
                simulations=simulations,
                knobs=tuple(knobs),
            )
        except ValueError as err:
            # the bounds of a live figure, e.g. more simulations than
            # `MAX_LIVE_SIMULATIONS`, named by the figure and its experiment
            raise ContractError(
                f"The figure '{key}' of the experiment '{experiment.sid}' is no "
                f"live figure: {err}"
            ) from err
    return live


def derive_live_figures(
    project: Project,
    declarations: Sequence[ExperimentFigure],
    variant: str | None = None,
) -> dict[str, LiveFigure]:
    """Derive the live figures a model declares from runs of their experiments.

    Every experiment is initialized with the paths of the project and run once
    with a serial simulator of the settings of the project, without writing a
    file, whatever number of figures it draws, and every live figure is the
    one of its figure, see `live_figures`, of the id and the title of its
    declaration.

    Args:
        project: the project of the model.
        declarations: the declarations of the live figures.
        variant: the variant of the model whose declarations they are, which
            names the variant every simulation of a model which is no variant
            of the project runs on; the default variant without.

    Returns:
        The live figures by the ids of their declarations, in their order.

    Raises:
        ContractError: naming the live figure, for a figure which cannot be
            derived, see `live_figures`, and for an experiment which cannot be
            run or is no experiment of the project.
    """
    variants = {name: project.variant_path(name) for name in project.variants}
    named = variant if variant is not None else next(iter(project.variants), None)
    by_experiment: dict[str, list[ExperimentFigure]] = {}
    for declaration in declarations:
        by_experiment.setdefault(declaration.experiment, []).append(declaration)
    derived: dict[str, LiveFigure] = {}
    for name, declared in by_experiment.items():
        ids = [one.id for one in declared]
        try:
            classes = project.experiment_classes([name])
            simulator = project.simulator.simulator(n_workers=1)
            runner = project.experiment_runner(
                classes, simulator=simulator, on_error="raise"
            )
            experiment = runner.experiments[classes[0].__name__]
            experiment.run(
                simulator,
                output_path=None,
                keep_results=True,
                figure_settings=project.figure_settings,
            )
        except ContractError:
            raise
        except Exception as err:
            raise ContractError(
                f"The live figures {ids} of the model '{project.name}' cannot be "
                f"derived, their experiment '{name}' does not run: {err}"
            ) from err
        for declaration in declared:
            try:
                figure = live_figures(
                    experiment,
                    knobs=declaration.knobs,
                    figures=[declaration.figure],
                    points=declaration.points,
                    variants=variants,
                    figure_settings=project.figure_settings,
                )[declaration.figure]
            except ContractError as err:
                raise ContractError(
                    f"The live figure '{declaration.id}' of the model "
                    f"'{project.name}' cannot be derived: {err}"
                ) from err
            simulations = {
                key: (
                    simulation
                    if simulation.variant is not None or named is None
                    else simulation.model_copy(update={"variant": named})
                )
                for key, simulation in figure.simulations.items()
            }
            try:
                derived[declaration.id] = LiveFigure(
                    id=declaration.id,
                    title=declaration.title,
                    spec=figure.spec,
                    bindings=figure.bindings,
                    simulations=simulations,
                    knobs=figure.knobs,
                )
            except ValueError as err:
                raise ContractError(
                    f"The live figure '{declaration.id}' of the model "
                    f"'{project.name}' (the figure '{declaration.figure}' of the "
                    f"experiment '{name}') cannot be derived: {err}"
                ) from err
    return {one.id: derived[one.id] for one in declarations}


def live_figure_of(
    project: Project, declaration: ExperimentFigure, variant: str | None = None
) -> LiveFigure:
    """Derive one live figure a model declares, see `derive_live_figures`.

    Raises:
        ContractError: see `derive_live_figures`.
    """
    return derive_live_figures(project, [declaration], variant)[declaration.id]


def _unbound(spec: dict[str, Any], bindings: Sequence[LiveBinding]) -> dict[str, Any]:
    """Get a spec with no data of its bound elements.

    The `x` and the `y` of every bound element are empty arrays, which a page
    fills with the curves of its own runs, so a live figure carries nothing a
    simulation computed: its study data and every element which is not bound
    are drawn as the static figure draws them.

    Args:
        spec: the spec of the static figure.
        bindings: the bound elements.

    Returns:
        A copy of the spec.
    """
    bound = {binding.element for binding in bindings}
    unbound = copy.deepcopy(spec)
    for plot in unbound.get("plots") or ():
        for element in plot.get("elements") or ():
            if element.get("id") in bound:
                element["x"] = []
                element["y"] = []
    return unbound


@dataclass(frozen=True)
class _Located:
    """The point of the scan of a task a line of a curve draws, see `_Derivation._locate`.

    Attributes:
        task: the key of the task.
        scan: the scan of the task.
        position: the position of the point along every dimension of the scan,
            0 along the dimension the line spans.
        spanned: the index of the dimension of values the line spans, one
            point per simulation, `None` for a line over the rows of one
            simulation.
    """

    task: str
    scan: Scan
    position: tuple[int, ...]
    spanned: int | None


class _Derivation:
    """The simulations of the elements of the figures of one experiment.

    The scan of a task is compiled once and the simulation of a point of it is
    derived once, whatever elements and figures draw it.
    """

    def __init__(
        self,
        experiment: SimulationExperiment,
        points: int | None,
        variants: Mapping[str, Path] | None,
    ) -> None:
        """Create the derivation of the figures of an experiment.

        Args:
            experiment: the experiment, run with its results kept.
            points: the intervals of a grid of output times of every
                simulation, `None` for the output of the experiment, see
                `live_figures`.
            variants: the SBML file of every variant by its name, see
                `live_figures`.
        """
        self.experiment = experiment
        self.points = points
        self.variants = variants
        self._compiled: dict[str, CompiledScan] = {}
        #: the task of every simulation by its key
        self._tasks: dict[str, str] = {}
        #: the run of a task again with the selections it keeps, see `_run`
        self._runs: dict[str, tuple[tuple[str, ...], ScanResult]] = {}

    def binding(
        self,
        figure: str,
        origin: ElementOrigin,
        simulations: dict[str, PanelSimulation],
    ) -> LiveBinding | None:
        """Get the binding of an element of a figure, `None` for a static one.

        Args:
            figure: the key of the figure, for the messages.
            origin: the origin of the element.
            simulations: the simulations of the figure by their key, which the
                simulation of the element is added to.

        Returns:
            The binding of an element which a simulation draws, `None` for an
            element of the study data or of the legend alone.

        Raises:
            ContractError: naming the figure, the element and why, for an
                element of task data which cannot be derived.
        """
        from sbmlsim.plot.plotting import Curve

        source = origin.source
        if source is None:
            return None
        data = [
            one
            for one in (
                getattr(source, "x", None),
                getattr(source, "y", None),
                getattr(source, "yfrom", None),
                getattr(source, "yto", None),
                getattr(source, "xerr", None),
                getattr(source, "yerr", None),
            )
            if one is not None
        ]
        if not any(_reads_task(one) for one in data):
            return None
        where = (
            f"The element '{origin.id}' of the figure '{figure}' of the experiment "
            f"'{self.experiment.sid}' ({type(source).__name__} "
            f"'{source.sid or source.name or ''}')"
        )
        if not isinstance(source, Curve) or origin.kind != "curve":
            raise ContractError(
                f"{where} draws task data as a {origin.kind}; a live figure "
                f"simulates the curves of a selection over the time."
            )
        x, y = source.x, source.y
        if source.xerr is not None or source.yerr is not None:
            raise ContractError(
                f"{where} draws errors of task data, which a live figure does not "
                f"draw: a page fills the x and the y of an element and no error bar."
            )
        read = _task_ids(x) | _task_ids(y)
        located = (
            self._locate(where, next(iter(read)), source, origin)
            if len(read) == 1
            else None
        )
        if located is not None and located.spanned is not None:
            return self._points(
                where, located, located.spanned, source, origin, simulations
            )
        x_formula, x_tasks, x_reads = self._formula(where, x)
        y_formula, y_tasks, y_reads = self._formula(where, y)
        if y_formula == _TIME:
            raise ContractError(
                f"{where} draws the time as its y; a live figure draws a formula "
                f"of the selections of a simulation over its time or a formula."
            )
        tasks = x_tasks | y_tasks
        if len(tasks) != 1:
            raise ContractError(
                f"{where} draws x and y of different sources; a live figure "
                f"simulates the x and the y of one task."
            )
        task = next(iter(tasks))
        if located is None:
            located = self._locate(where, task, source, origin)
        over_time = x_formula == _TIME
        x_unit = origin.x_unit if over_time else None
        if x_unit is not None and self._is_model_time(located.task, x_unit):
            # the time of the model is delivered as it is, so a point is one
            # simulation for a curve over its time and a curve of points
            x_unit = None
        key = self._add_simulation(
            where, located, located.position, x_unit, simulations
        )
        reads = list(dict.fromkeys([*x_reads, *y_reads]))
        plain = over_time and y_reads == [y_formula]
        binding = LiveBinding(
            element=origin.id,
            simulation=key,
            x=x_formula,
            y=y_formula,
            unit=origin.y_unit,
            x_unit=None if over_time else origin.x_unit,
            reads=() if plain else tuple(reads),
        )
        self._check_static(where, key, binding, source)
        return binding

    def _formula(
        self, where: str, data: Any, variable: bool = False
    ) -> tuple[str, set[str], list[str]]:
        """Get the formula of the selections of a task which data draws.

        Task data of a selection is that selection, of the time `time`, and a
        function of task data (`Data(function=...)`) its formula with every
        variable replaced by the formula of its data, in parentheses, and every
        parameter by the exact text of its number (`repr`), which reads the
        double back, so the formula computes what the function computes.

        Args:
            where: the element, which a problem names.
            data: the data, the x or the y of a curve.
            variable: whether the data is a variable of a function, whose rows
                are those of the point the line draws and of no selection.

        Returns:
            The formula, the tasks it reads and the selections it reads.

        Raises:
            ContractError: naming the element, for study data in a function,
                an observable or a coordinate of a task, a function of a
                reduction, of the time or of rows it selects, and a variable
                which is no data.
        """
        from sbmlsim.simulator.formula import reduce_formula

        experiment = self.experiment
        if isinstance(data, str):
            data = experiment._data[data]
        if data.is_task():
            if variable and data.sel:
                raise ContractError(
                    f"{where} draws a function of '{data.selection}' of the rows "
                    f"{data.sel}; a live figure evaluates a function of the "
                    f"selections of the point its line draws."
                )
            if data.selection == _TIME:
                return _TIME, {str(data.task_id)}, []
            kind = experiment._index_kind(data)
            if kind != "selection":
                raise ContractError(
                    f"{where} draws '{data.selection}', which is a {kind} of the "
                    f"task and no selection of the model; a live figure simulates "
                    f"selections."
                )
            return data.selection, {str(data.task_id)}, [data.selection]
        if not data.is_function():
            raise ContractError(
                f"{where} draws study data in a function of task data; a live "
                f"figure simulates functions of the selections of one task."
            )
        formula = str(data.function)
        if data.sel or reduce_formula(formula).reductions:
            raise ContractError(
                f"{where} draws the function '{formula}' of a reduction or of "
                f"selected rows; a live figure evaluates a function time by time."
            )
        tasks: set[str] = set()
        reads: list[str] = []
        texts: dict[str, str] = {}
        for name, one in data.variables.items():
            text, of, read = self._formula(where, one, variable=True)
            if text == _TIME:
                raise ContractError(
                    f"{where} draws the function '{formula}' of the time; a live "
                    f"figure draws its time as the x."
                )
            texts[name] = text if text == name else f"({text})"
            tasks |= of
            reads += [one for one in read if one not in reads]
        for name, value in data.parameters.items():
            texts[name] = f"({float(value)!r})"
        if texts:
            # every name in one pass, so a replacement is never replaced again,
            # e.g. `rate / M` of `rate` the variable `M` and the parameter `M`
            names = "|".join(re.escape(name) for name in sorted(texts, key=len)[::-1])
            formula = re.sub(
                rf"(?<![A-Za-z0-9_.\[])(?:{names})(?![A-Za-z0-9_\]])",
                lambda match: texts[match.group(0)],
                formula,
            )
        return formula, tasks, reads

    def _check_static(
        self, where: str, key: str, binding: LiveBinding, curve: Any
    ) -> None:
        """Check that the formulas of a binding compute the curve of the static figure.

        The formula a binding serves, compiled as the service compiles it
        (`binding_formula`), is evaluated on the numbers of the selections it
        reads in the results of the experiment, in the units of the model,
        times its factor into the unit of its axis, which is what the service
        and a page compute; the static figure evaluates the function of its
        data on quantities, whose units pint may convert in an operation (e.g.
        the sum of two concentrations of different units). The two are
        compared element by element and to the bit.

        Raises:
            ContractError: naming the element, for a formula whose values are
                not the values of the figure, and for a formula which no page
                evaluates (`formula_tree`).
        """
        import xarray as xr

        from sbmlsim.data import Data, to_quantity

        experiment = self.experiment
        model = self._model(key)
        task = self._tasks[key]
        axes = [(binding.y, curve.y, binding.unit)]
        if binding.x != _TIME:
            axes.append((binding.x, curve.x, binding.x_unit))
        for formula, data, unit in axes:
            try:
                resolved = binding_formula(model, formula, (), unit)
            except ValueError as err:
                raise ContractError(f"{where}: {err}") from err
            static = data.get_data(experiment=experiment)
            quantity = to_quantity(static, experiment.ureg)
            if unit is not None:
                quantity = quantity.to(unit)
            expected = np.asarray(quantity.magnitude, dtype=float)
            # the selections the served formula reads, at the rows of the data
            rows = getattr(data, "sel", None) if data.is_task() else None
            columns = []
            for symbol in resolved.compiled.symbols:
                array = Data(symbol, task=task, sel=rows).get_data(
                    experiment=experiment
                )
                columns.append(
                    xr.DataArray(array.values, dims=array.dims, coords=array.coords)
                )
            aligned = xr.broadcast(*columns)
            values = np.asarray(
                resolved.compiled.apply([one.values for one in aligned]), dtype=float
            )
            if resolved.factor != 1.0:
                values = values * resolved.factor
            served = xr.DataArray(
                np.broadcast_to(values, aligned[0].shape), dims=aligned[0].dims
            ).transpose(*static.dims)
            plain = np.asarray(served.values, dtype=float)
            if plain.shape != expected.shape or not np.array_equal(
                plain, expected, equal_nan=True
            ):
                raise ContractError(
                    f"{where} draws '{formula}', whose values on the numbers of "
                    f"its selections are not the values of the figure, which "
                    f"evaluates its function with units; a live figure evaluates "
                    f"a formula on numbers."
                )

    def _locate(
        self, where: str, task: str, curve: Any, origin: ElementOrigin
    ) -> _Located:
        """Get the point of the scan of a task a line draws, or the dimension it spans.

        The position along a dimension is the point of the line of a curve
        over it (`over`), the label `Data(sel=...)` of the y selects or the one
        label of a dimension of one; a dimension of values of more labels,
        which none of them names, is the dimension the line spans, one point
        per simulation (see `_points`).

        Raises:
            ContractError: naming the element, for a point of a dimension of
                models, a line which spans a dimension of simulations or more
                than one dimension, and a label the dimension has not.
        """
        from sbmlsim.simulation import Scan
        from sbmlsim.simulation.scan import DimensionKind

        experiment = self.experiment
        scan = Scan.of(experiment._simulations[experiment._tasks[task].simulation_id])
        position: list[int] = []
        spanned: list[int] = []
        for i, dimension in enumerate(scan.dimensions):
            if dimension.kind is DimensionKind.MODELS:
                raise ContractError(
                    f"{where} draws a point of the dimension of models "
                    f"'{dimension.id}'; a live figure runs one model per variant."
                )
            names = list(dimension.labels)
            if dimension.id in curve.over:
                label = origin.point[list(curve.over).index(dimension.id)]
            elif dimension.id in curve.y.sel:
                label = curve.y.sel[dimension.id]
            elif len(names) == 1:
                label = names[0]
            else:
                if dimension.kind is not DimensionKind.VALUES:
                    raise ContractError(
                        f"{where} draws every point of the dimension "
                        f"'{dimension.id}' in one line; a curve of one point per "
                        f"simulation spans a dimension of values."
                    )
                spanned.append(i)
                position.append(0)
                continue
            matches = [k for k, name in enumerate(names) if _same_label(name, label)]
            if not matches:
                raise ContractError(
                    f"{where} draws the point '{label}' of the dimension "
                    f"'{dimension.id}', which it has not."
                )
            position.append(matches[0])
        if len(spanned) > 1:
            ids = [scan.dimensions[i].id for i in spanned]
            raise ContractError(
                f"{where} draws every point of the dimensions {ids} in one line; a "
                f"curve of one point per simulation spans one dimension."
            )
        return _Located(task, scan, tuple(position), spanned[0] if spanned else None)

    def _add_simulation(
        self,
        where: str,
        located: _Located,
        position: Sequence[int],
        x_unit: str | None,
        simulations: dict[str, PanelSimulation],
        *,
        grid: bool = True,
    ) -> str:
        """Add the simulation of a point of the scan of a task to those of a figure.

        Args:
            where: the element, which a problem names.
            located: the task and its scan.
            position: the position of the point along every dimension.
            x_unit: the unit the simulation delivers its time in, `None` for
                the time unit of the model.
            simulations: the simulations of the figure by their key.
            grid: whether the simulation outputs the grid of the derivation,
                if it has one, see `_panel_simulation`.

        Returns:
            The key of the simulation, `<task>[<flat index>]` of a point of a
            scan, with `@<x_unit>`, else `@<output>`, for a point another
            element draws in another unit of the time or another output.

        Raises:
            ContractError: naming the element, for a point which cannot be
                derived, see the module.
        """
        key, simulation = self._simulation(where, located, position, x_unit, grid=grid)
        if key in simulations and simulations[key] != simulation:
            # the point drawn on an axis of another unit of the time, or read
            # at a row of the output of the experiment beside a grid
            key = f"{key}@{simulation.x_unit or simulation.output}"
        known = simulations.setdefault(key, simulation)
        self._tasks[key] = located.task
        if known != simulation:
            raise ContractError(
                f"{where} draws the simulation '{key}' otherwise than another "
                f"element of the figure, e.g. in another unit of the time."
            )
        return key

    def _simulation(
        self,
        where: str,
        located: _Located,
        position: Sequence[int],
        x_unit: str | None,
        *,
        grid: bool = True,
    ) -> tuple[str, PanelSimulation]:
        """Get the key and the simulation of a point of the scan of a task.

        Raises:
            ContractError: naming the element, for a point which cannot be
                derived, see the module.
        """
        from sbmlsim.simulation.definition import child_seed

        scan = located.scan
        plan = self._plan(where, located.task, scan, list(position))
        flat = int(np.ravel_multi_index(position, scan.shape)) if position else 0
        # the point of the flat index `i` of the scan of the task draws from
        # `child_seed(seed, i)` of the seed of the scan, as the experiment runs it
        seed = None if scan.seed is None else child_seed(scan.seed, flat)
        simulation = self._panel_simulation(
            where, located.task, plan, x_unit, seed, grid=grid
        )
        task = located.task
        return (task if scan.size == 1 else f"{task}[{flat}]"), simulation

    def _points(
        self,
        where: str,
        located: _Located,
        spanned: int,
        curve: Any,
        origin: ElementOrigin,
        simulations: dict[str, PanelSimulation],
    ) -> LiveBinding:
        """Get the binding of a curve of one point per simulation of a dimension.

        The line of the curve spans the dimension of values `D` of the scan of
        its task: its point `k` is the simulation of the label `k` of `D`, the
        other dimensions resolved as for a line over the time, each delivering
        its time in the time unit of the model. Its x is a coordinate
        `D.<target>` (the formula `<target>`, the value the simulation sets),
        a selection or a function of the selections, its y a selection or a
        `Formula` observable all of whose reductions are `at(e, t)` of one
        number `t` (the formula with every `at(e, t)` replaced by `(e)`), and
        every point is read at the row of `t`, which must be a row of every
        simulation (`_rows`).

        Raises:
            ContractError: naming the element, for an x of the time, a curve
                which reads no time or two, a time which is no row of a
                simulation, the problems of `_point_formula` and a formula
                whose values are not the ones of the figure (`_check_points`).
        """
        dimension = located.scan.dimensions[spanned]
        x_formula, x_reads, x_times = self._point_formula(where, curve.x, dimension)
        if x_formula == _TIME:
            raise ContractError(
                f"{where} draws every point of the dimension '{dimension.id}' in "
                f"one line over the time; a curve of one point per simulation has "
                f"an x of the selections or of a coordinate of the dimension."
            )
        y_formula, y_reads, y_times = self._point_formula(where, curve.y, dimension)
        if y_formula == _TIME:
            raise ContractError(
                f"{where} draws the time as its y; a live figure draws a formula "
                f"of the selections of a simulation over its time or a formula."
            )
        times = sorted({*x_times, *y_times})
        if not times:
            raise ContractError(
                f"{where} draws one point per simulation of the dimension "
                f"'{dimension.id}' and reads them at no time; a curve of points "
                f"reads every point at one time, an observable `at(e, t)`."
            )
        if len(times) > 1:
            raise ContractError(
                f"{where} reads its points at the times {times}; a curve of points "
                f"reads every point at one time."
            )
        at = times[0]
        keys: list[str] = []
        for k in range(len(dimension.labels)):
            position = list(located.position)
            position[spanned] = k
            key = self._add_simulation(
                where, located, position, None, simulations, grid=False
            )
            rows = _rows(simulations[key])
            if at not in rows:
                raise ContractError(
                    f"{where} reads its points at {at!r}, which is no row of the "
                    f"simulation '{key}': its rows of exact times are "
                    f"{sorted(rows)} (its end, its changes after the start and its "
                    f"output times, with its shift); a page reads the rows of a run "
                    f"and does not interpolate."
                )
            keys.append(key)
        reads = list(dict.fromkeys([*x_reads, *y_reads]))
        plain = x_reads == [x_formula] and y_reads == [y_formula]
        try:
            binding = LiveBinding(
                element=origin.id,
                points=tuple(keys),
                at=at,
                x=x_formula,
                y=y_formula,
                unit=origin.y_unit,
                x_unit=origin.x_unit,
                reads=() if plain else tuple(reads),
            )
        except ValueError as err:
            # e.g. a curve of more points than `MAX_LIVE_SIMULATIONS`
            raise ContractError(f"{where}: {err}") from err
        self._check_points(where, located, spanned, binding, curve)
        return binding

    def _point_formula(
        self, where: str, data: Any, dimension: Any
    ) -> tuple[str, list[str], set[float]]:
        """Get the formula of an axis of a curve of points, see `_points`.

        Returns:
            The formula, the selections it reads and the times of its
            reductions `at`, empty for none.

        Raises:
            ContractError: naming the element, for a coordinate which is no
                target of the dimension the points span, the problems of
                `_observable` and of `_formula`.
        """
        experiment = self.experiment
        if isinstance(data, str):
            data = experiment._data[data]
        if not data.is_task() or data.selection == _TIME:
            formula, _, reads = self._formula(where, data)
            return formula, reads, set()
        kind = experiment._index_kind(data)
        if kind == "coordinate":
            head, _, target = str(data.selection).partition(".")
            if head != dimension.id or target not in dimension.values:
                raise ContractError(
                    f"{where} draws the coordinate '{data.selection}', which is no "
                    f"target the dimension '{dimension.id}' its points span sets; "
                    f"a curve of points draws the value a target of that "
                    f"dimension has in every simulation, `{dimension.id}.<target>`."
                )
            return target, [target], set()
        if kind == "observable":
            return self._observable(where, str(data.selection))
        formula, _, reads = self._formula(where, data)
        return formula, reads, set()

    def _observable(self, where: str, name: str) -> tuple[str, list[str], set[float]]:
        """Get the formula of an observable read at a row of every point.

        A `Formula` observable all of whose reductions are `at(e, t)` of a
        number `t` is its formula with every reduction replaced by `(e)`, the
        value of `e` at the row of `t`.

        Returns:
            The formula, the selections it reads and the times `t`.

        Raises:
            ContractError: naming the element, for an observable which is no
                `Formula` (a parameter of a `PK` observable), reads other
                observables, has a reduction other than `at`, an `at` inside a
                reduction or an `at` of a time which is no finite number.
        """
        from sbmlsim.simulation import Formula
        from sbmlsim.simulator.formula import reduce_formula

        experiment = self.experiment
        observable = experiment._observables.get(name)
        if not isinstance(observable, Formula):
            kind = (
                "a parameter of a PK observable"
                if observable is None
                else f"a {type(observable).__name__} observable"
            )
            raise ContractError(
                f"{where} draws '{name}', {kind}; a curve of points draws a Formula "
                f"observable whose reductions are values at a time, `at(e, t)`."
            )
        what = f"the observable '{name}' = '{observable.formula}'"
        reduced = reduce_formula(observable.formula)
        others = sorted(set(reduced.symbols) & set(experiment._observables))
        if others:
            raise ContractError(
                f"{where} draws {what}, which reads the observables {others}; a "
                f"curve of points draws an observable of the selections."
            )
        texts: dict[str, str] = {}
        times: set[float] = set()
        for reduction in reduced.reductions:
            if reduction.function != "at":
                raise ContractError(
                    f"{where} draws {what} of the reduction '{reduction.function}'; "
                    f"a curve of points reads the value of a row of every point, "
                    f"`at(e, t)`."
                )
            value, time = (one.strip() for one in reduction.arguments)
            inner = reduced.placeholders & set(compile_formula(value).symbols)
            try:
                number = float(time)
            except ValueError:
                number = math.nan
            if inner or not math.isfinite(number):
                raise ContractError(
                    f"{where} draws {what}, which reads `at({value}, {time})`; a "
                    f"curve of points reads a value of the selections at a time "
                    f"which is a number."
                )
            # a symbol alone is its own formula, a binding of selections alone
            single = compile_formula(value).symbols == (value,)
            texts[reduction.symbol] = value if single else f"({value})"
            times.add(number)
        formula = reduced.outer
        if texts:
            names = "|".join(re.escape(one) for one in sorted(texts, key=len)[::-1])
            formula = re.sub(
                rf"(?<![A-Za-z0-9_])(?:{names})(?![A-Za-z0-9_])",
                lambda match: texts[match.group(0)],
                formula,
            )
        return formula, list(compile_formula(formula).symbols), times

    def _run(
        self,
        where: str,
        task: str,
        scan: Scan,
        model: SBMLModel,
        reads: Sequence[str],
    ) -> ScanResult:
        """Get a run of the scan of a task again which keeps the selections read.

        The run of a task is kept and run again only for a selection it has
        not kept, with the selections of every run of the task before, since
        the curves of the engine core do not change with the selections. The
        selections of the experiment's model are set for the run and given
        back after it.

        Raises:
            ContractError: naming the element, for a run which fails.
        """
        simulator = self.experiment.simulator
        if simulator is None:
            raise ContractError(
                f"{where}: the experiment has no simulator; a live figure is "
                f"derived from an experiment which ran."
            )
        kept, result = self._runs.get(task, ((), None))
        if result is not None and set(reads) <= set(kept):
            return result
        wanted = tuple(dict.fromkeys([*kept, *reads]))
        selections, given = list(model.selections or ()), model.selections_given
        try:
            model.set_selections([_TIME, *wanted])
            result = simulator.run(model, scan, progress=False)
        except ValueError as err:
            raise ContractError(f"{where}: {err}") from err
        finally:
            model.set_selections(selections if given else None)
        self._runs[task] = (wanted, result)
        return result

    def _check_points(
        self,
        where: str,
        located: _Located,
        spanned: int,
        binding: LiveBinding,
        curve: Any,
    ) -> None:
        """Check that the formulas of a binding of points compute the static curve.

        The scan of the task runs again with the selections the binding reads
        (`_run`), and the formulas the binding serves, compiled as the service
        compiles them (`binding_formula`), are evaluated on the row of its time
        of every point, the last one of that time, as the service reads it,
        times their factor into the unit of their axis, and compared with the
        x and the y of the line of the static figure, every other dimension of
        the scan at the position of the line, to the bit.

        Raises:
            ContractError: naming the element, for an experiment without a
                simulator, a point without the row of the time and a formula
                whose values are not the values of the figure.
        """
        from sbmlsim.data import to_quantity
        from sbmlsim.result.scan import point_timecourse

        experiment = self.experiment
        model = self._model(binding.points[0])
        reads = binding.selections
        result = self._run(where, located.task, located.scan, model, reads)
        dims = [dimension.id for dimension in located.scan.dimensions]
        columns: dict[str, list[float]] = {one: [] for one in reads}
        for k in range(len(located.scan.dimensions[spanned].labels)):
            position = list(located.position)
            position[spanned] = k
            point = dict(zip(dims, position, strict=True))
            for symbol in reads:
                times, values = point_timecourse(result, symbol, **point)
                rows = np.flatnonzero(times == binding.at)
                if not len(rows):
                    raise ContractError(
                        f"{where} reads its points at {binding.at!r}, which is no "
                        f"row of the run of the point {point}."
                    )
                columns[symbol].append(float(values[rows[-1]]))
        arrays = {
            one: np.asarray(values, dtype=float) for one, values in columns.items()
        }
        for formula, data, unit in (
            (binding.x, curve.x, binding.x_unit),
            (binding.y, curve.y, binding.unit),
        ):
            try:
                resolved = binding_formula(model, formula, (), unit)
            except ValueError as err:
                raise ContractError(f"{where}: {err}") from err
            served = evaluate_binding(resolved, arrays, {}, len(binding.points))
            static = data.get_data(experiment=experiment)
            # the line of the points: every other dimension at the position of
            # the line, e.g. a line per point of an `over` dimension
            line = static.isel(
                {
                    name: located.position[i]
                    for i, name in enumerate(dims)
                    if i != spanned and name in static.dims
                }
            )
            if dims[spanned] in line.dims:
                line = line.transpose(dims[spanned], ...)
            quantity = to_quantity(line, experiment.ureg)
            if unit is not None:
                quantity = quantity.to(unit)
            expected = np.asarray(quantity.magnitude, dtype=float).ravel()
            if served.shape != expected.shape or not np.array_equal(
                served, expected, equal_nan=True
            ):
                raise ContractError(
                    f"{where} draws '{formula}' at {binding.at!r}, whose values on "
                    f"the rows of the points are not the values of the figure; a "
                    f"curve of points reads the rows of the runs of its points."
                )

    def _plan(self, where: str, task: str, scan: Any, position: list[int]) -> Plan:
        """Get the plan of a point of the scan of a task, in the units of its model.

        Raises:
            ContractError: naming the element, for a scan sbmlsim-core does
                not compile against the model.
        """
        from sbmlsim.simulation.scan import DimensionKind
        from sbmlsim.simulator.plans import compile_scan
        from sbmlsim.simulator.simulator import point_plan

        model = self.experiment._models[self.experiment._tasks[task].model_id]
        compiled = self._compiled.get(task)
        if compiled is None:
            try:
                compiled = self._compiled[task] = compile_scan(scan, [model])
            except ValueError as err:
                raise ContractError(f"{where}: {err}") from err
        simulation = 0
        values: dict[str, np.ndarray] = {}
        timed: dict[float, dict[str, np.ndarray]] = {}
        for i, dimension in enumerate(scan.dimensions):
            if dimension.kind is DimensionKind.SIMULATIONS:
                simulation = position[i]
        at_times = compiled.at_times[(simulation, 0)]
        for i, dimension in enumerate(scan.dimensions):
            if dimension.kind is not DimensionKind.VALUES:
                continue
            for target, vector in compiled.vectors[0][i].items():
                value = np.asarray([vector[position[i]]], dtype=float)
                at = at_times[i]
                if at is None:
                    values[target] = value
                else:
                    timed.setdefault(at, {})[target] = value
        return point_plan(compiled.plans[(simulation, 0)], values, timed, 0)

    def _panel_simulation(
        self,
        where: str,
        task: str,
        plan: Plan,
        x_unit: str | None,
        seed: int | None,
        *,
        grid: bool = True,
    ) -> PanelSimulation:
        """Get the simulation of a panel of a plan, see the module.

        Its `seed` is the seed of the point of the scan of the task the plan
        is of, so a model with draws of distrib draws what the experiment
        draws at that point.

        Its output is the grid of the derivation (`live_figures(points=...)`)
        if it has one and `grid`, else the output of the experiment: a
        simulation of a curve of points keeps it, since a page reads one exact
        row of it (`_rows`).

        Raises:
            ContractError: naming the element, for a plan of a steady state
                with a pre-initialization of its own or after the end, of a
                formula before its initialization, of a time which a panel
                does not run or of a model with draws of distrib without a seed.
        """
        if plan.steady_state_output is not None:
            raise ContractError(
                f"{where} draws a simulation with a steady state after its end, "
                f"which a live figure does not run."
            )
        steady = plan.steady_state
        if steady is not None and steady.preinit:
            targets = sorted({assignment.target for assignment in steady.preinit})
            raise ContractError(
                f"{where} draws a simulation whose steady state has a "
                f"pre-initialization of its own, of {targets}; a live figure "
                f"equilibrates in the pre-initialization of its simulation."
            )
        formulas = [
            assignment.target for assignment in plan.preinit if assignment.value is None
        ]
        if formulas:
            raise ContractError(
                f"{where} draws a simulation which sets {sorted(set(formulas))} by "
                f"a formula before its initialization; a live figure sets numbers "
                f"there, and formulas at its changes."
            )
        model = self.experiment._models[self.experiment._tasks[task].model_id]
        if getattr(model, "draws", None) and seed is None:
            raise ContractError(
                f"{where} draws a model with the draws of distrib "
                f"{list(model.draws)} in its initial assignments, whose "
                f"simulation has no seed: give it one, `Simulation(..., seed=...)`."
            )
        if getattr(model, "parameters", None):
            raise ContractError(
                f"{where} draws a model with the added parameters "
                f"{sorted(model.parameters)}, which no variant of the model has."
            )
        from sbmlsim.simulator.plan import OutputMode

        output: dict[str, Any]
        if grid and self.points is not None:
            output = {"output": "grid", "points": self.points}
        elif plan.output is OutputMode.INTEGRATOR:
            output = {"output": "steps"}
        else:
            output = {"output": "times", "times": tuple(plan.times)}
        variant = self._variant(where, task)
        try:
            return PanelSimulation(
                variant=variant,
                start=plan.start,
                end=plan.end,
                x_unit=x_unit,
                **output,
                preinit={
                    assignment.target: float(assignment.value)
                    for assignment in plan.preinit
                    if assignment.value is not None
                },
                changes=tuple(
                    PanelChange(
                        time=event.time,
                        target=assignment.target,
                        value=(
                            None
                            if assignment.value is None
                            else float(assignment.value)
                        ),
                        formula=assignment.formula,
                    )
                    for event in plan.events
                    for assignment in event.assignments
                ),
                steady_state=(
                    None
                    if steady is None
                    else PanelSteadyState(
                        absolute_tolerance=steady.absolute_tolerance,
                        relative_tolerance=steady.relative_tolerance,
                        max_time=steady.max_time,
                    )
                ),
                time_shift=plan.time_shift,
                seed=seed,
            )
        except ValueError as err:
            raise ContractError(f"{where}: {err}") from err

    def check_knobs(
        self,
        figure: str,
        knobs: Sequence[Knob],
        bindings: Sequence[LiveBinding],
        simulations: Mapping[str, PanelSimulation],
    ) -> None:
        """Check that the knobs of a figure reproduce the experiment at their defaults.

        A knob sets its target in every simulation of the figure before its
        initialization. It reproduces the experiment at its default only where
        every simulation the figure binds has its target at that default: a
        simulation which sets the target at a change would set it again after
        the knob, simulations which set it to different values, e.g. the
        points of a scan the figure draws one line each of or groups of the
        experiment, would all be drawn at the one value of the knob, and a
        default which is not the value of the experiment draws another figure.

        Args:
            figure: the key of the figure, for the messages.
            knobs: the knobs of the figure.
            bindings: the bound elements of the figure.
            simulations: the simulations of the figure by their key.

        Raises:
            ContractError: naming the figure, an element and the knobs, for a
                formula of a change which reads an entity of the id of a knob of
                the figure, which the service and a page would read as the knob
                (a binding reads selections and no knob); naming the figure, an element and the knob,
                for a target a simulation sets at a change, for a target the bound
                simulations set to different values and for a default which is
                not the value of the target in the simulations, within
                `KNOB_RTOL`, in the units of the model.
        """
        from sbmlsim.serve.runner import knob_conversion

        experiment = self.experiment
        element_of = {
            key: binding.element for binding in bindings for key in binding.simulations
        }
        ids = {knob.id for knob in knobs}
        # a formula of the experiment reads the entities of the model, and a
        # page and the service read a knob of its id in its place
        for key, simulation in simulations.items():
            for change in simulation.changes:
                if change.formula is None:
                    continue
                read = sorted(ids.intersection(compile_formula(change.formula).symbols))
                if read:
                    raise ContractError(
                        f"The figure '{figure}' of the experiment '{experiment.sid}' "
                        f"(the element '{element_of[key]}') changes "
                        f"'{change.target}' at {change.time} by the formula "
                        f"'{change.formula}', which reads {read} of the model, the "
                        f"ids of knobs of the figure; a formula reads a knob or an "
                        f"entity by its id, so the knobs need ids of their own."
                    )
        for knob in knobs:
            if knob.target is None:
                continue
            target = knob.target

            def where(key: str, knob: Knob = knob) -> str:
                return (
                    f"The knob '{knob.id}' of the figure '{figure}' of the experiment "
                    f"'{experiment.sid}' (the element '{element_of[key]}')"
                )

            values: dict[str, float] = {}
            for key, simulation in simulations.items():
                if any(change.target == target for change in simulation.changes):
                    raise ContractError(
                        f"{where(key)} sets '{target}', which the simulation "
                        f"'{key}' sets at a change after the knob; a knob sets what "
                        f"the simulations of the figure set before they start only."
                    )
                if target in simulation.preinit:
                    values[key] = simulation.preinit[target]
                    continue
                try:
                    values[key] = float(self._model(key).loaded_value(target))
                except KeyError as err:
                    raise ContractError(
                        f"{where(key)} sets '{target}', which is no parameter, "
                        f"compartment or species of the model."
                    ) from err
            if not values:
                continue
            first, value = next(iter(values.items()))
            for key, other in values.items():
                if not math.isclose(other, value, rel_tol=KNOB_RTOL):
                    raise ContractError(
                        f"{where(key)} sets '{target}', which the simulations of "
                        f"the figure set to different values ({value} in "
                        f"'{first}', {other} in '{key}'): the knob would draw them "
                        f"all at its one value, e.g. the lines of a scan of "
                        f"'{target}'."
                    )
            # the number the service and a page set, `value * factor + offset`,
            # e.g. 37 °C the 310.15 of a target in kelvin and the 37 of a
            # reading on the Celsius scale (`knob_conversion`, #792)
            try:
                factor, offset = knob_conversion(self._model(first), knob)
            except ValueError as err:
                raise ContractError(f"{where(first)}: {err}") from err
            default = knob.default * factor + offset
            if not math.isclose(default, value, rel_tol=KNOB_RTOL):
                raise ContractError(
                    f"{where(first)} sets '{target}' to {default} at its default, "
                    f"where the simulations of the experiment have {value} in the "
                    f"units of the model; at its default a knob reproduces the "
                    f"figure of the experiment."
                )

    def _is_model_time(self, task: str, unit: str) -> bool:
        """Tell whether a unit of the time is the time unit of the model of a task."""
        from sbmlsim.serve.runner import delivered_unit, time_unit

        experiment = self.experiment
        model = experiment._models[experiment._tasks[task].model_id]
        model_unit = time_unit(model)
        if not model_unit:
            return False
        try:
            delivered = delivered_unit(model, unit, "the time")
            own = delivered_unit(model, model_unit, "the time of the model")
        except ValueError:
            return False
        return delivered.unit is not None and delivered.unit == own.unit

    def _model(self, key: str) -> Any:
        """Get the model of the task of a simulation of the figures."""
        experiment = self.experiment
        return experiment._models[experiment._tasks[self._tasks[key]].model_id]

    def _variant(self, where: str, task: str) -> str | None:
        """Get the variant the simulation of a task runs on, `None` for the default.

        The variant is the one whose file is the source of the model of the
        task, else the one variant of its file name (a rebuild of the package
        writes the files of the package elsewhere). A variant the experiment
        names (`SimulationExperiment.variant_of`) must be that file.

        Raises:
            ContractError: naming the element, for a model which is no variant
                of the variants of the derivation; naming the element, the
                model file and the variant, for a variant the experiment names
                whose file is not the one of the model.
        """
        experiment = self.experiment
        chosen = experiment.variant_of(experiment._tasks[task].simulation_id)
        if self.variants is None:
            return None if chosen is None else str(chosen)
        model = experiment._models[experiment._tasks[task].model_id]
        path = getattr(getattr(model, "source", None), "path", None)
        files: list[str] = []
        if path is not None:
            resolved = Path(path).resolve()
            files = [
                name
                for name, variant_path in self.variants.items()
                if Path(variant_path).resolve() == resolved
            ]
            if not files:
                # the variants of a rebuild of the package are the files of the
                # factory written elsewhere, of the names of the package's files
                named = [
                    name
                    for name, variant_path in self.variants.items()
                    if Path(variant_path).name == resolved.name
                ]
                files = named if len(named) == 1 else []
        if chosen is not None:
            chosen = str(chosen)
            if chosen not in files:
                model_file = "an SBML of no file" if path is None else f"'{path}'"
                fix = (
                    "which is no variant of the project: declare it as a variant "
                    "and let `variant_of` answer that variant (or `None`) for "
                    "this simulation"
                    if not files
                    else f"which is the file of the variant {files[0]!r}: let "
                    f"`variant_of` answer that variant (or `None`) for this "
                    f"simulation"
                )
                raise ContractError(
                    f"{where} draws the model {model_file}, which is not the file "
                    f"of the variant '{chosen}' the experiment names "
                    f"('{self.variants.get(chosen)}'), {fix}; a simulation runs "
                    f"on the variant whose file is the model of its task."
                )
            return chosen
        if files:
            return files[0]
        raise ContractError(
            f"{where} draws the model '{path}', which is no variant of the model: "
            f"{sorted(self.variants)}."
        )


def _task_ids(data: Any) -> set[str]:
    """Get the tasks data reads, also through the variables of a function."""
    if data.is_task():
        return {str(data.task_id)}
    return {task for one in data.variables.values() for task in _task_ids(one)}


def _rows(simulation: PanelSimulation) -> set[float]:
    """Get the times of the rows of a run which are exact, with the shift.

    They are the end of a simulation which outputs the steps of the integrator
    or a grid, the times of a simulation of output times, and the time of
    every change after the start, in the time unit of the model, each plus the
    shift, as the service and a page compute the time of a row.
    """
    rows = set(simulation.times) if simulation.output == "times" else {simulation.end}
    rows.update(
        change.time for change in simulation.changes if change.time > simulation.start
    )
    return {row + simulation.time_shift for row in rows}


def _reads_task(data: Any) -> bool:
    """Tell whether data reads a task, also through the variables of a function."""
    if data.is_task():
        return True
    return any(_reads_task(one) for one in data.variables.values())


def _same_label(name: Any, label: Any) -> bool:
    """Tell whether a label of a dimension is a label a curve names."""
    try:
        return bool(name == label)
    except TypeError, ValueError:
        return str(name) == str(label)
