"""The simulation experiments over the draws of the fitted parameters of a model.

A fit of a project becomes part of its model in three steps:

1. **Adopt** the fit: the kind `fit` with `adopt` (or the kind `adopt`) writes
   the record of a finished fit (its parameters, the profile likelihood and the
   Fisher information) and the adopted fits of the project with it, which a
   person copies into the directory of the fit records of the project
   (`Project.fits_dir`), see `sbmlsim.fit.records.adopt_fit`.
2. **Use** it in the factory: a model file takes the value of a fitted
   parameter from the records of the adopted fits, together with its
   uncertainty, a distribution of the SBML package distrib, see
   `sbmlsim.fit.records.AdoptedRecords.parameter`:

   ```python
   # not executed
   FITS = PROJECT.fit_records()
   Parameter("k", **FITS.parameter("k", unit=U.per_min), name="rate")
   ```

   `check_fit_parameters` checks that every variant of the model has the
   values and the distributions of the records.
3. **Draw** it: a run of the experiments with `UncertaintySettings`
   (`Project.run_experiments(..., uncertainty=...)`, the field `uncertainty` of
   the kind `simulate`) draws the parameters of the default variant of the
   model which have a distribution once (`UncertaintyRun.create`, a Latin
   hypercube into the dimension `sbmlsim.distrib.UNCERTAINTY_DIMENSION`) and
   gives every experiment the draws as its setting `uncertainty`;
   `SimulationExperiment.initialize` then runs every simulation over the draws
   and every curve of a simulation becomes the band of a quantile range with
   the median, see `apply_uncertainty`.

distrib states one distribution per parameter, the dependence of the
parameters of a fit stays in its record: the draws have the correlation of the
Laplace posterior of every adopted fit (`posterior.json`, the field
`posterior` of the kind `fit`), else of its Fisher information of full rank,
as the correlation of the normal scores of a Gaussian copula of the
distributions of the SBML (`sbmlsim.fit.records.AdoptedRecord.correlation`).
The parameters of different fits, and the ones of a fit without either, are
independent.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sbmlutils.native import inspect_sbml

from sbmlsim.data import Data
from sbmlsim.distrib import check_band
from sbmlsim.fit.error_model import FittedNoise
from sbmlsim.plot.plotting import BandStyle, Curve
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulator import OnError
from sbmlsim.task import Task

if TYPE_CHECKING:
    from sbmlsim.experiment.experiment import SimulationExperiment
    from sbmlsim.project import Project
    from sbmlsim.simulation.sampling import Distribution
    from sbmlsim.uncertainty.covariance import Covariance

# the sampler is imported where the draws are made: it imports the fits,
# which import the experiments

__all__ = [
    "FITTED_SUFFIX",
    "VALUE_RTOL",
    "UncertaintyRun",
    "UncertaintySettings",
    "apply_uncertainty",
    "check_fit_parameters",
    "correlations",
]

logger = logging.getLogger(__name__)

#: the relative tolerance of the value of a fitted parameter in the model
VALUE_RTOL = 1e-12

#: the suffix of the simulation and the task of the fitted values, which the
#: curves draw whose x is neither the time nor the values of a dimension of the scan
FITTED_SUFFIX = "_fitted"


# ----------------------------------------------------------------------------
# the settings and the draws of a run
# ----------------------------------------------------------------------------
@dataclass(frozen=True, kw_only=True)
class UncertaintySettings:
    """The settings of a run over the draws of the fitted parameters.

    Attributes:
        draws: the number of draws.
        seed: the seed of the draws.
        quantiles: the lower and the upper quantile of the bands.
        on_error: what a draw which the engine cannot simulate does. `flag`
            (the default) gives it `NaN` and keeps the run: the band is the
            quantiles of the draws which ran, which it is drawn from (the
            quantiles ignore `NaN`), and the run logs how many draws of which
            task failed; a task every draw of which fails ends its experiment.
            `raise` ends the experiment at the first draw which fails. The
            draws reach the tails of the distributions of the fitted
            parameters, where a model is not always integrable, so one draw of
            a hundred should not cost the band of an experiment.
        prediction: draw the prediction band of the observations of a curve
            whose observable has an error model which an adopted fit
            estimated, beneath the band of the draws: the quantiles of the
            mixture of the fitted noise over the draws, see
            `sbmlsim.fit.error_model.ObservationNoise.prediction_band`.
            `False` draws the band of the draws alone. A curve without a
            fitted error model has the band of the draws alone either way.
    """

    draws: int = 100
    seed: int = 1234
    quantiles: tuple[float, float] = (0.05, 0.95)
    on_error: OnError = "flag"
    prediction: bool = True

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            ValueError: for less than two draws or quantiles which are not an
                increasing pair within `(0, 1)`, see `sbmlsim.distrib.check_band`.
        """
        object.__setattr__(
            self, "quantiles", check_band(self.draws, tuple(self.quantiles))
        )


@dataclass(frozen=True)
class UncertaintyRun:
    """The draws and the settings of a run, a setting of the experiments.

    Attributes:
        settings: the settings of the run.
        dimension: the draws of the fitted parameters.
        noise: the fitted noise of the observables of the adopted fits, whose
            curves draw a prediction band; none without
            `UncertaintySettings.prediction`.
    """

    settings: UncertaintySettings
    dimension: Dimension
    noise: FittedNoise = field(default_factory=FittedNoise)

    @property
    def quantiles(self) -> tuple[float, float]:
        """The quantiles of the bands."""
        return self.settings.quantiles

    @property
    def id(self) -> str:
        """The id of the dimension of the draws."""
        return self.dimension.id

    @classmethod
    def create(
        cls,
        project: Project,
        settings: UncertaintySettings,
        variant: str | None = None,
    ) -> UncertaintyRun:
        """Draw the fitted parameters of the model of a project.

        The draws are those of a variant of the model, the default variant
        (`Project.model_path`) without; every variant has the same fitted
        parameters with the same distributions (`check_fit_parameters`), so
        the draws run on the experiments of every variant.

        Args:
            project: the project, whose variant has the distributions.
            settings: the settings of the run.
            variant: the variant whose distributions are drawn, the default
                variant without.

        The parameters of an adopted fit are drawn with the correlation of its
        record, see `correlations`. The noise of the observations of the error
        groups of the adopted fits comes with the run, for the prediction
        bands (`UncertaintySettings.prediction`). A model whose fitted values or
        distributions are not the ones of the records (`check_fit_parameters`),
        because the factory has not rebuilt it since a fit was adopted, is
        named in a warning: the draws are the ones of the model.

        Returns:
            The run.

        Raises:
            ValueError: if the project has no variants, or no parameter of the
                variant has a distribution.
            KeyError: naming the variants, for an unknown variant.
        """
        from sbmlsim.simulation.sampling import (
            parameter_distributions,
            uncertainty_dimension,
        )

        path = project.variant_path(variant)
        stale = check_fit_parameters(project)
        if stale:
            logger.warning(
                "The model of '%s' differs from the records of its adopted fits, "
                "the draws are the ones of the model: %s. The factory has not "
                "rebuilt the model since a fit was adopted, run it.",
                project.name,
                "; ".join(stale),
            )
        drawn = set(parameter_distributions(path))
        correlation = correlations(project, drawn)
        n = len(drawn)
        if correlation and settings.draws <= n:
            logger.warning(
                "The %s draws are not more than the %s drawn parameters, which "
                "a correlated Latin hypercube needs: the parameters are drawn "
                "independently.",
                settings.draws,
                n,
            )
            correlation = []
        noise = project.fitted_noise() if settings.prediction else FittedNoise()
        return cls(
            settings=settings,
            dimension=uncertainty_dimension(
                path, settings.draws, settings.seed, correlation=correlation
            ),
            noise=noise,
        )


def correlations(project: Project, pids: set[str]) -> list[Covariance]:
    """Get the correlations of the fitted parameters of the adopted fits of a project.

    Args:
        project: the project.
        pids: the parameters which are drawn, the ones of the model with a
            distribution.

    Returns:
        One correlation of the normal scores per adopted fit whose drawn
        parameters are correlated, see `AdoptedRecord.correlation`; empty for
        a project without adopted fits.
    """
    from sbmlsim.uncertainty.covariance import Covariance

    if not project.adopted_fits():
        return []
    result: list[Covariance] = []
    for fit_id, record in project.fit_records().records.items():
        drawn = [pid for pid in record.parameters if pid in pids]
        correlation = record.correlation(drawn)
        logger.info("The draws of the fit '%s': %s.", fit_id, correlation.source)
        if correlation.matrix is not None:
            result.append(
                Covariance.correlation(
                    matrix=correlation.matrix, targets=drawn, nearest=True
                )
            )
    return result


# ----------------------------------------------------------------------------
# the experiments over the draws
# ----------------------------------------------------------------------------
def _set_targets(simulation: Simulation) -> set[str]:
    """Get the targets a simulation sets itself."""
    targets = set(simulation.preinit_changes)
    if simulation.presimulation is not None:
        targets |= set(simulation.presimulation.preinit_changes)
    for change in simulation.changes:
        targets |= set(change.values)
    return targets


def _without(dimension: Dimension, targets: set[str]) -> Dimension | None:
    """Get the dimension without the values of some targets, `None` if none is left."""
    shared = targets & set(dimension.values)
    if not shared:
        return dimension
    values = {k: v for k, v in dimension.values.items() if k not in shared}
    if not values:
        return None
    return Dimension(
        dimension.id, values=values, labels=dimension.labels, design=dimension.design
    )


def _over_draws(
    simulation: Simulation | Scan,
    dimension: Dimension,
    key: str,
    sid: str,
    available: set[str] | None = None,
) -> Simulation | Scan:
    """Get a simulation or a scan over the draws of the fitted parameters.

    A parameter which the simulation, or a dimension of the scan, sets itself
    keeps its value: it is left out of the draws of this simulation, as is a
    parameter which the model of the simulation does not have.

    Args:
        simulation: the simulation or scan.
        dimension: the draws.
        key: the key of the simulation, for the messages.
        sid: the id of the experiment, for the messages.
        available: the parameters of the model of the simulation, `None` for
            all of the draws.

    Returns:
        The scan over the draws, the simulation itself if no drawn parameter
        is left.

    Raises:
        ValueError: if the scan has a dimension of the id of the draws.
    """
    if isinstance(simulation, Scan):
        if any(d.id == dimension.id for d in simulation.dimensions):
            raise ValueError(
                f"The scan '{key}' of the experiment '{sid}' has a dimension "
                f"'{dimension.id}', the id of the draws of the fitted parameters."
            )
        base = simulation.simulation
        targets = _set_targets(base)
        for d in simulation.dimensions:
            targets |= set(d.values)
            for s in d.simulations.values():
                targets |= _set_targets(s)
        dimensions = list(simulation.dimensions)
    else:
        base = simulation
        targets = _set_targets(simulation)
        dimensions = []
    left_out = sorted(targets & set(dimension.values))
    if left_out:
        logger.info(
            "The simulation '%s' of '%s' sets the fitted parameters %s itself, "
            "they are not drawn.",
            key,
            sid,
            left_out,
        )
    excluded = set(targets)
    if available is not None:
        excluded |= set(dimension.values) - available
    draws = _without(dimension, excluded)
    if draws is None:
        return simulation
    return Scan(base, [*dimensions, draws])


def _has_dimension(simulation: Simulation | Scan, dimension_id: str) -> bool:
    """Check whether a simulation is a scan with a dimension of an id."""
    return isinstance(simulation, Scan) and any(
        d.id == dimension_id for d in simulation.dimensions
    )


def _curve_color(curve: Curve) -> str | None:
    """Get the color of a curve, `None` for the color cycle."""
    color = (curve.kwargs or {}).get("color")
    if color is None:
        line = getattr(curve.style, "line", None)
        line_color = getattr(line, "color", None)
        color = getattr(line_color, "color", line_color)
    return None if color is None else str(color)


def _model_parameters(
    experiment: SimulationExperiment, model_id: str
) -> set[str] | None:
    """Get the parameters of a model of an experiment, `None` if it is not loaded.

    The global parameters of the SBML of the model, whatever its engine.
    """
    model = experiment._models.get(model_id)
    if model is None:
        return None
    return set(model.symbols.parameters)


def _fitted_task(
    experiment: SimulationExperiment,
    task_id: str,
    originals: Mapping[str, Simulation | Scan],
) -> str:
    """Get the task of the simulation of a task with the fitted values, created once.

    Returns:
        The id of the task.
    """
    task = experiment._tasks[task_id]
    fitted_task = f"{task_id}{FITTED_SUFFIX}"
    if fitted_task not in experiment._tasks:
        fitted_simulation = f"{task.simulation_id}{FITTED_SUFFIX}"
        experiment._simulations[fitted_simulation] = originals[task.simulation_id]
        experiment._tasks[fitted_task] = Task(
            model=task.model_id, simulation=fitted_simulation
        )
    return fitted_task


def _on_task(data: Data | None, task_id: str) -> Data | None:
    """Get the data of a task from another task."""
    if data is None or data.task_id is None:
        return data
    return Data(data.selection, task=task_id, sel=data.sel)


def _over_scan_dimension(data: Data, simulation: Simulation | Scan) -> bool:
    """Check whether data are the values of a dimension of a scan.

    The values of a dimension (`<dimension>.<target>`) are the same in every
    draw, a curve over them has a band across the draws.
    """
    if not isinstance(simulation, Scan):
        return False
    dimension = str(data.index).split(".", 1)[0]
    return any(d.id == dimension for d in simulation.dimensions)


def _draw_data(data: Data, run_id: str, k: int) -> Data:
    """Get the data of a draw, an id of its own (the id does not depend on `sel`)."""
    sid = Data(data.selection, task=data.task_id, sel=data.sel).sid
    return Data(
        data.selection,
        task=data.task_id,
        sel={**data.sel, run_id: k},
        sid=f"{sid}__{run_id}_{k}",
    )


def _draw_curves(curve: Curve, run: UncertaintyRun) -> list[Curve]:
    """Get a line of every draw of a curve over another variable than the time.

    x differs between the draws, so the quantiles of y have no common x: the
    lines of the draws, thin, translucent and without a legend entry, in the
    colour of the curve, give the area of the draws; their opacity falls with
    the number of draws, so that the area is denser where more draws lie.
    """
    draws = run.settings.draws
    kwargs: dict[str, Any] = {
        **(curve.kwargs or {}),
        "label": None,
        "alpha": min(0.3, 10 / draws),
        "linewidth": 0.5,
        "marker": "",
    }
    kwargs.pop("markeredgecolor", None)
    color = _curve_color(curve)
    if color is not None:
        kwargs["color"] = color
    return [
        Curve(
            x=_draw_data(curve.x, run.id, k),
            y=_draw_data(curve.y, run.id, k),
            readout=curve.readout,
            yaxis_position=curve.yaxis_position,
            **kwargs,
        )
        for k in range(draws)
    ]


def apply_uncertainty(experiment: SimulationExperiment, run: UncertaintyRun) -> None:
    """Run an initialized experiment over the draws of the fitted parameters.

    `SimulationExperiment.initialize` applies it for the setting
    `uncertainty`. Every simulation becomes a scan over the draws (a scan gets
    the dimension of the draws appended); a parameter which the simulation
    sets itself, or which the model of the simulation does not have, is not
    drawn, and a simulation without a drawn parameter runs once. Every curve
    of a figure over the time of a task over the draws, or over the values of
    a dimension of its scan (e.g. an amount at a time over the scanned renal
    function), becomes the band of the quantiles of the draws with the
    median, with the name, the colour and the order of the curve and the
    opacity and the colour of the area of its `BandStyle` (`Curve.band`, the
    defaults of a band without; the areas of the bands are drawn beneath
    every line of the plot, see `sbmlsim.plot.plotting.Band`). A curve whose
    observable has an error model which an adopted fit estimated (`run.noise`,
    the group of the experiment and the observed quantity of the curve)
    draws the prediction band of its observations beneath that band. A curve whose x is
    another variable of the task (e.g. an effect over a concentration) has no
    common x across the draws: it draws the simulation with the fitted
    values, which runs once next to the draws (`<simulation>_fitted`), over a
    thin translucent line of every draw in its colour (the area of the draws,
    without a legend entry; not for a curve with a line per point of a
    dimension). The curves of the data stay.

    Args:
        experiment: the initialized experiment.
        run: the draws and the settings.

    Raises:
        ValueError: if a scan of the experiment has a dimension of the id of
            the draws, or a curve of a task draws a line per point of more
            than one dimension (a band is drawn per point of one).
    """
    sid = experiment.sid
    simulations = experiment._simulations
    originals = dict(simulations)
    available: dict[str, set[str] | None] = {}
    for task in experiment._tasks.values():
        parameters = _model_parameters(experiment, task.model_id)
        known = available.get(task.simulation_id)
        if task.simulation_id not in available or known is None:
            available[task.simulation_id] = parameters
        elif parameters is not None:
            available[task.simulation_id] = known & parameters
    for key, simulation in originals.items():
        simulations[key] = _over_draws(
            simulation, run.dimension, key, sid, available.get(key)
        )
    # the tasks whose simulation runs over the draws; a simulation without a
    # drawn parameter runs once and keeps its curves
    drawn = {
        task_id
        for task_id, task in experiment._tasks.items()
        if _has_dimension(simulations[task.simulation_id], run.id)
    }
    for figure in experiment._figures.values():
        for plot in figure.get_plots():
            curves: list[Curve] = []
            # the lines of the draws come first, below every curve of the plot
            draw_curves: list[Curve] = []
            for curve in plot.curves:
                task_id = None if curve.y.task_id is None else str(curve.y.task_id)
                if task_id is None or task_id not in drawn:
                    curves.append(curve)
                    continue
                original = originals[experiment._tasks[task_id].simulation_id]
                if curve.x.index != "time" and not _over_scan_dimension(
                    curve.x, original
                ):
                    if not curve.over:
                        draw_curves.extend(_draw_curves(curve, run))
                    fitted = _fitted_task(experiment, task_id, originals)
                    curve.x = _on_task(curve.x, fitted)  # ty: ignore[invalid-assignment]
                    curve.y = _on_task(curve.y, fitted)  # ty: ignore[invalid-assignment]
                    curve.xerr = _on_task(curve.xerr, fitted)
                    curve.yerr = _on_task(curve.yerr, fitted)
                    curve.name = f"{curve.name} (fit)" if curve.name else curve.name
                    curves.append(curve)
                    continue
                if len(curve.over) > 1:
                    raise ValueError(
                        f"The curve '{curve.sid}' of the figure '{figure.sid}' of "
                        f"'{sid}' draws a line per point of {list(curve.over)}; a "
                        f"band is drawn per point of one dimension."
                    )
                style = curve.band or BandStyle()
                noise = run.noise.of(curve.y.selection, sid) if run.noise else None
                plot.band(
                    x=curve.x,
                    y=curve.y,
                    across=run.id,
                    quantiles=run.quantiles,
                    over=curve.over or None,
                    name=curve.name,
                    color=_curve_color(curve),
                    fill=style.fill,
                    alpha=style.alpha,
                    order=curve.order,
                    yaxis_position=curve.yaxis_position,
                    noise=noise,
                    readout=curve.readout,
                )
            # the orders of the lines of the draws below every other one, so
            # the curve of the fitted values is drawn over its draws
            orders = [
                c.order
                for c in (*curves, *plot.areas, *plot.bands)
                if c.order is not None
            ]
            lowest = min(orders, default=0)
            for k, line in enumerate(draw_curves):
                line.order = lowest - len(draw_curves) + k
            plot.curves = draw_curves + curves


# ----------------------------------------------------------------------------
# the check of a model
# ----------------------------------------------------------------------------
def check_fit_parameters(project: Project) -> list[str]:
    """Check that the model has the fitted values and the uncertainty of the adopted fits.

    Every parameter of an adopted fit must be a parameter of every variant of
    the model (`Project.variants`) with the value of the record of the fit
    (within `VALUE_RTOL`) and a distribution of its draws. A run over the
    draws draws the parameters of the default variant only
    (`UncertaintyRun.create`), and every draw replaces the parameter in every
    variant: a variant whose value or distribution of a fitted parameter
    differs would be simulated with the draws of another value, so it is a
    problem, as is a value of the default variant other than the record's.

    Args:
        project: the project.

    Returns:
        The problems, one line each; empty for a project without adopted fits.
    """
    from sbmlsim.simulation.sampling import parameter_distributions

    try:
        if not project.adopted_fits():
            return []
        records = project.fit_records()
    except (FileNotFoundError, ValueError) as err:
        return [str(err)]
    problems: list[str] = []
    default: dict[str, Distribution] | None = None
    single = len(project.variants) == 1
    for index, (variant, path) in enumerate(project.variants.items()):
        name = "model" if single else f"variant '{variant}'"
        if not path.exists():
            problems.append(f"the {name} {path} does not exist")
            continue
        model_values = {p["id"]: p["value"] for p in inspect_sbml(path)["parameters"]}
        distributions = parameter_distributions(path)
        if index == 0:
            default = distributions
        where = "" if single else f" (the {name}, {path.name})"
        for pid, parameter in records.parameters.items():
            if pid not in model_values:
                problems.append(
                    f"the parameter '{pid}' of the fit '{parameter.fit_id}' is no "
                    f"parameter of {path.name}{where}"
                )
                continue
            value = model_values[pid]
            if value is None or not math.isclose(
                value, parameter.value, rel_tol=VALUE_RTOL
            ):
                problems.append(
                    f"the parameter '{pid}' is {value!r} in the model, the "
                    f"fit '{parameter.fit_id}' gives {parameter.value!r}: take it "
                    f"from the record (`AdoptedRecords.parameter`){where}"
                )
            if pid not in distributions:
                problems.append(
                    f"the parameter '{pid}' of the fit '{parameter.fit_id}' has no "
                    f"distribution in the model{where}"
                )
            elif (
                default is not None
                and pid in default
                and distributions[pid] != default[pid]
            ):
                problems.append(
                    f"the distribution of the parameter '{pid}' of the fit "
                    f"'{parameter.fit_id}' differs from the default variant"
                    f"{where}: {distributions[pid]} instead of {default[pid]}"
                )
    return problems
