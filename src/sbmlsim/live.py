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
- the study data (a curve, bars or an area of dataset data) and every element
  of the legend alone stay as they are drawn;
- every other element of task data cannot be derived: bars, a band, an area,
  a curve of an observable or of errors (a page fills the x and the y of an
  element and no error bar), a function of a reduction, of the time or of
  selected rows, the point of a dimension of models. It raises a
  `ContractError` which names the element and why.

A simulation is the plan of its point, compiled by sbmlsim-core against the
model of the task (`sbmlsim.simulator.plans.compile_scan`), so its values are
the ones the experiment ran with, in the units of the model: the
pre-initialization of the plan (the changes of the model included) and its
changes at their times, a change of a formula as that formula
(`sbmlsim.panel.PanelChange.formula`), which the service folds as the
experiment folds it, e.g. a medium change `(1 - f)*[X_res] + f*X_fresh`. A
plan with a steady state, before the start or after the end, or with a value
of a formula before its initialization cannot be derived either.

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
            package elsewhere), unless the experiment names the variant
            (`SimulationExperiment.variant_of`); without, every simulation
            runs on the default variant.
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
            variant of `variants`; naming the figure, the element and the knob,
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
        live[key] = LiveFigure(
            id=key,
            title=figure.name or key,
            spec=_unbound(chart.spec(), bindings),
            bindings=tuple(bindings),
            simulations=simulations,
            knobs=tuple(knobs),
        )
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
            derived[declaration.id] = LiveFigure(
                id=declaration.id,
                title=declaration.title,
                spec=figure.spec,
                bindings=figure.bindings,
                simulations=simulations,
                knobs=figure.knobs,
            )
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
        over_time = x_formula == _TIME
        key, simulation = self._simulation(
            where, task, source, origin, origin.x_unit if over_time else None
        )
        if key in simulations and simulations[key] != simulation:
            # the point drawn on an axis of another unit of the time
            key = f"{key}@{simulation.x_unit}"
        known = simulations.setdefault(key, simulation)
        self._tasks[key] = task
        if known != simulation:
            raise ContractError(
                f"{where} draws the simulation '{key}' otherwise than another "
                f"element of the figure, e.g. in another unit of the time."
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

    def _simulation(
        self,
        where: str,
        task: str,
        curve: Any,
        origin: ElementOrigin,
        x_unit: str | None,
    ) -> tuple[str, PanelSimulation]:
        """Get the key and the simulation of the point of a task a line draws.

        Raises:
            ContractError: naming the element, for a point which cannot be
                derived, see the module.
        """
        from sbmlsim.simulation import Scan
        from sbmlsim.simulation.scan import DimensionKind

        experiment = self.experiment
        scan = Scan.of(experiment._simulations[experiment._tasks[task].simulation_id])
        position: list[int] = []
        for dimension in scan.dimensions:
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
                raise ContractError(
                    f"{where} draws every point of the dimension '{dimension.id}' "
                    f"in one line."
                )
            matches = [k for k, name in enumerate(names) if _same_label(name, label)]
            if not matches:
                raise ContractError(
                    f"{where} draws the point '{label}' of the dimension "
                    f"'{dimension.id}', which it has not."
                )
            position.append(matches[0])
        plan = self._plan(where, task, scan, position)
        simulation = self._panel_simulation(where, task, plan, x_unit)
        flat = int(np.ravel_multi_index(position, scan.shape)) if position else 0
        return (task if scan.size == 1 else f"{task}[{flat}]"), simulation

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
        self, where: str, task: str, plan: Plan, x_unit: str | None
    ) -> PanelSimulation:
        """Get the simulation of a panel of a plan, see the module.

        Raises:
            ContractError: naming the element, for a plan of a steady state, of
                a formula before its initialization or of a time which a panel
                does not run.
        """
        if plan.steady_state is not None or plan.steady_state_output is not None:
            raise ContractError(
                f"{where} draws a simulation with a steady state, which a live "
                f"figure does not run."
            )
        if plan.time_shift != 0.0:
            raise ContractError(
                f"{where} draws a simulation whose times are shifted by "
                f"{plan.time_shift}, which a live figure does not run."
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
        if getattr(model, "parameters", None):
            raise ContractError(
                f"{where} draws a model with the added parameters "
                f"{sorted(model.parameters)}, which no variant of the model has."
            )
        from sbmlsim.simulator.plan import OutputMode

        output: dict[str, Any]
        if self.points is not None:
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
        from sbmlsim.serve.runner import knob_factor

        experiment = self.experiment
        element_of = {binding.simulation: binding.element for binding in bindings}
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
            try:
                default = knob.default * knob_factor(self._model(first), knob)
            except ValueError as err:
                raise ContractError(f"{where(first)}: {err}") from err
            if not math.isclose(default, value, rel_tol=KNOB_RTOL):
                raise ContractError(
                    f"{where(first)} sets '{target}' to {default} at its default, "
                    f"where the simulations of the experiment have {value} in the "
                    f"units of the model; at its default a knob reproduces the "
                    f"figure of the experiment."
                )

    def _model(self, key: str) -> Any:
        """Get the model of the task of a simulation of the figures."""
        experiment = self.experiment
        return experiment._models[experiment._tasks[self._tasks[key]].model_id]

    def _variant(self, where: str, task: str) -> str | None:
        """Get the variant the simulation of a task runs on, `None` for the default.

        Raises:
            ContractError: naming the element, for a model which is no variant
                of the variants of the derivation.
        """
        experiment = self.experiment
        chosen = experiment.variant_of(experiment._tasks[task].simulation_id)
        if chosen is not None:
            return str(chosen)
        if self.variants is None:
            return None
        model = experiment._models[experiment._tasks[task].model_id]
        path = getattr(getattr(model, "source", None), "path", None)
        if path is not None:
            resolved = Path(path).resolve()
            for name, variant_path in self.variants.items():
                if Path(variant_path).resolve() == resolved:
                    return name
            # the variants of a rebuild of the package are the files of the
            # factory written elsewhere, of the names of the package's files
            named = [
                name
                for name, variant_path in self.variants.items()
                if Path(variant_path).name == resolved.name
            ]
            if len(named) == 1:
                return named[0]
        raise ContractError(
            f"{where} draws the model '{path}', which is no variant of the model: "
            f"{sorted(self.variants)}."
        )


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
