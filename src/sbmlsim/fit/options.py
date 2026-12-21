"""Main options for the parameter fitting.

In the optimization the cost is minimized for Nk curves with every curve having Nki
data points.

sum(Nk)( w{k}^2 * sum(NKi) (w{i,k}^2 * res{i,k}))
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import Any

import numpy as np

from sbmlsim.fit.error_model import ErrorModel
from sbmlsim.model.tolerances import AbsoluteTolerance

#: where the optimizer of a fit or the walk of its profiles ran: in the engine
#: (`sbmlsim.fit.fit_core`), which minimizes the whole objective itself, or in
#: python, whose optimizer evaluates the objective through the engine of the
#: problem. They are the `optimizer_of` of an `OptimizationResult` and the
#: `profiles_of` of an `IdentifiabilityResult`, as the `jacobian_of` of a
#: `FisherInformation` says where its jacobian comes from; a record written
#: before they were recorded has neither (`None`), and `RUN_MIXED` is a result
#: whose parts did not all run in one place (`combine`).
RUN_IN_THE_ENGINE = "engine"
RUN_IN_PYTHON = "python"
RUN_MIXED = "mixed"


def run_place(places: Iterable[str | None]) -> str | None:
    """Get where the parts of a result ran, see `RUN_IN_THE_ENGINE`.

    Args:
        places: where every part ran, `None` for a part which did not record it.

    Returns:
        The one place all parts which recorded it ran in, `RUN_MIXED` if they
        ran in more than one, and `None` if no part recorded one.
    """
    recorded = {place for place in places if place is not None}
    if not recorded:
        return None
    if len(recorded) == 1:
        return recorded.pop()
    return RUN_MIXED


class OptimizationStrategy(StrEnum):
    """Strategy for fitting a set of fit experiments.

    `ALL` : fit all experiments together, i.e., one parameter set describes
    every experiment.

    `SINGLE` : fit every experiment on its own, i.e., one parameter set per
    experiment. These are the individual parameters, see `sbmlsim.fit.metrics`.
    """

    ALL = "ALL"
    SINGLE = "SINGLE"


class OptimizationAlgorithmType(Enum):
    """Type of optimization, run by the optimizers of sbmlsim-core.

    `least square` : the trust region reflective of
    `scipy.optimize.least_squares`, a local optimization method which works well
    in combination with many start values, i.e., many repeats of the
    optimization problem.

    `differential evolution` : the differential evolution of
    `scipy.optimize.differential_evolution` with the least squares polish of its
    best member, a global optimization method which is normally run with a
    limited number of repeats.

    Both take the arguments of their optimizer of scipy which sbmlsim-core runs,
    see `sbmlsim.fit.optimization.OptimizationProblem.check_optimizer_arguments`.
    """

    LEAST_SQUARE = 1
    DIFFERENTIAL_EVOLUTION = 2


class SamplingType(Enum):
    """Type of sampling of the start values of the runs of a least squares fit.

    The start values are drawn by sbmlsim-core from the streams of the seed of
    the fit (`sbmlsim_core.fitproblem.starts`), the same on every platform: a
    parameter with an infinite bound starts from its start value in every run, a
    parameter which a logarithmic sampling draws is log-uniform in its bounds (a
    lower bound which is not positive replaced by `1e-10`), every other one, and
    a parameter on the linear scale of its own (`FitParameter.scale`), uniform.
    The LHS options are latin hypercube sampling types. `START` does not sample:
    every run starts from the start values of the parameters, which is what a
    fit needs when the start values are a solution to improve, e.g. the nominal
    values of a model or the trained network of a hybrid problem, instead of a
    point of the bounds. The runs are identical then, so one run is enough for a
    local optimizer.
    """

    LOGUNIFORM = 1
    UNIFORM = 2
    LOGUNIFORM_LHS = 3
    UNIFORM_LHS = 4
    START = 5

    @property
    def is_log(self) -> bool:
        """Check if the samples are drawn in logarithmic space."""
        return self in {SamplingType.LOGUNIFORM, SamplingType.LOGUNIFORM_LHS}

    @property
    def is_lhs(self) -> bool:
        """Check if latin hypercube sampling is used."""
        return self in {SamplingType.UNIFORM_LHS, SamplingType.LOGUNIFORM_LHS}


class ResidualType(Enum):
    """Handling of the residuals.

    How are the residuals calculated? Are the absolute residuals used,
    or are the residuals normalized based on the data points, i.e., relative
    residuals.

    `absolute` (default) : uses the absolute data values for calculation of the
    residuals::

        r(i,k) = y(i,k) - f(xi,k)

    `normalized` : normalizing residuals of curve with 1/mean of the timecourse::

        r(i,k) = (y(i,k) - f(xi,k))/mean(y(k))

    This allows to use time courses with very different absolute values in a single
    optimization problem.

    `absolute_to_baseline` (experimental) : uses the absolute changes to
    baseline with baseline being the first data point. This requires appropriate
    pre-simulations for the model to reach a baseline.
    Data and fits have to be checked carefully.
    Residuals are calculated as::

        r(i,k) = (y(i,k) - ybase(k)) - (f(xi,k) - fbase(k))

    `normalized changes baseline` (experimental): Uses the normalized changes to
    baseline with baseline being the first data point.
    This requires appropriate pre-simulations for the model to reach a baseline.
    Data and fits have to be checked carefully.
    The residuals are calculated as::

        r(i,k) = (y(i,k) - ybase(k)) - (f(xi,k) - fbase(k))/mean(y(k))
    """

    ABSOLUTE = 1
    NORMALIZED = 2
    ABSOLUTE_TO_BASELINE = 3
    NORMALIZED_TO_BASELINE = 4


class LossFunctionType(Enum):
    """Determines the loss function.

    minimize F(x) = 0.5 * sum(rho(residuals_weighted(x)**2)

    The following loss functions are supported are allowed:

    ‘linear’ (default) : rho(z) = z. Gives a standard least-squares problem.

    ‘soft_l1’ : rho(z) = 2 * ((1 + z)**0.5 - 1). The smooth approximation of l1
    (absolute value) loss. Usually a good choice for robust least squares.

    ‘cauchy’ : rho(z) = ln(1 + z). Severely weakens outliers influence,
    but may cause difficulties in optimization process.

    ‘arctan’ : rho(z) = arctan(z). Limits a maximum loss on a single residual,
    has properties similar to ‘cauchy’.
    """

    LINEAR = 1
    SOFT_L1 = 2
    CAUCHY = 3
    ARCTAN = 4


class WeightingCurvesType(Enum):
    """Weighting w_{k} of the curves k.

    Users can provide set of weightings for the individual curves. By default no
    weightings are applied, i.e. all curves are weighted equally if no weighting
    option is provided::

      w_{k} = 1.0

    `mapping` : curves k are weighted with the provided user weights in the fit
    mappings, e.g., counts::

        w_{k} = wu_{k}

    A mapping whose count differs per row weights every point with the count
    of its row instead, `w_{k,i} = n_{k,i}`, see `CountWeightingType`.

    `points` : weighting with the number of data points. Often time courses
    contain different number of data points. The residuals should contribute
    equally per data point::

        w_{k} = 1.0/count{k}


    The various options can be combined, e.g. mapping and points results in::

        w_{k} = wu_{k}/count{k}/mean{y(k)}
    """

    MAPPING = 1
    POINTS = 2


class ParameterScaleType(Enum):
    """Space the optimizer searches the parameters in.

    A parameter of a model is a positive quantity which often spans orders of
    magnitude, e.g. a rate constant, and an optimizer which searches it on the
    linear scale spends its steps on the largest of them. Searching the
    logarithm makes the steps relative, which is what such a parameter needs.

    The scale is a property of the optimization and not of the model or of the
    data: PEtab v2 removed the `parameterScale` of its parameter table for that
    reason, so it is part of the `FitSettings` here and is stored with them.

    The bounds and the start value of a `FitParameter` are always on the linear
    scale, i.e. in the units of the model, and so are the fitted parameters a
    fit reports; only the search happens in the scaled space.
    """

    LINEAR = 1
    LOG = 2
    LOG10 = 3

    @property
    def is_log(self) -> bool:
        """Check whether the optimizer searches a logarithm."""
        return self in {ParameterScaleType.LOG, ParameterScaleType.LOG10}

    def to_scale(self, x: Any) -> Any:
        """Transform parameters from the model into the space of the optimizer.

        Args:
            x: parameters in the units of the model, positive for a logarithm.

        Returns:
            The parameters in the space the optimizer searches.
        """
        if self is ParameterScaleType.LOG10:
            return np.log10(x)
        if self is ParameterScaleType.LOG:
            return np.log(x)
        return np.asarray(x, dtype=float)

    def from_scale(self, x: Any) -> Any:
        """Transform parameters of the optimizer back into the model.

        Args:
            x: parameters in the space the optimizer searches.

        Returns:
            The parameters in the units of the model.
        """
        if self is ParameterScaleType.LOG10:
            return np.power(10, np.asarray(x, dtype=float))
        if self is ParameterScaleType.LOG:
            return np.exp(np.asarray(x, dtype=float))
        return np.asarray(x, dtype=float)


class WeightingPointsType(Enum):
    """Weighting w_{i,k} of the data points i within a single fit mapping k.

    This decides how the data points within a single fit mapping are
    weighted.

    `no weighting` (default) : all data points are weighted equally::

        w_{i,k} = 1.0

    `error_weighting`: data points are weighted by the inverse of their
    coefficient of variation, so that the weights of curves of different units
    are comparable, the larger the error the smaller the weight::

        w_{i,k} = |y_{i,k} / yerr_{i,k}|

    A curve without errors gets the weight of a coefficient of variation of
    0.5, `w_{i,k} = 2`.
    """

    NO_WEIGHTING = 1
    ERROR_WEIGHTING = 2


class CountWeightingType(StrEnum):
    """The weight of the data of a fit mapping whose count differs per row.

    The weighting of the curves `WeightingCurvesType.MAPPING` weights a fit
    mapping without a `weight` of its own (in a collection which uses the
    weights of its mappings) with the number of subjects of its data, the
    count. A count column gives every row its own count, e.g. the number of
    subjects of every time point of a study which lost subjects or of every
    flow rate of a machine perfusion. A count which is the same in every row
    is the weight of the curve whatever the setting. Only the weighted least
    squares (`ObjectiveType.LEAST_SQUARES`) reads the weights; a likelihood or
    a posterior is the same with either rule.

    `row` (default) : every data point is weighted with the count of its own
    row, `w_{i,k} = n_{i,k}`, in place of one weight `n_k` of the curve; the
    counts are the ones of the data points with a value, so counts which
    differ only in rows without a value are one count of the curve. A
    data point which is the mean of `n` subjects has the variance `sigma^2 / n`
    of the variance `sigma^2` of a subject, so `n` is its weight in least
    squares, as for every point of a curve of one count. A row of the data
    without a positive count raises when the problem is initialized.

    `smallest` : the weight of the curve is the smallest count of its rows,
    the rule of sbmlsim 0.59 and earlier, which `sbmlsim.fit.records.migrate`
    writes into the stored settings of such a fit, so a report of it
    reproduces it; it is warned of where it weights a mapping.

    The count of every row stays the count of its point (the conversion of a
    standard error into a standard deviation, the report and the document of
    the problem) with either rule.
    """

    ROW = "row"
    SMALLEST = "smallest"


class DataAtChangeType(StrEnum):
    """The state a data point at the time of a change is compared with.

    At the time of a `Change` a simulation has two states, the one before the
    change and the one after it, which the output of a run has both, in two
    rows of that time; PEtab v2 compares a measurement at that time with the
    state after it. A measurement at that time is mostly taken before:
    cumulative urine data which ends at a collection reset, i.e. a change
    which empties the urine, is the amount collected until then, not `0`,
    and a sample at the time of a dose is a pre-dose sample.

    With `before` a time is at the time of a change if they differ by at most
    the resolution of the time of the simulation, on either side of the
    change, see `sbmlsim.simulator.plan.time_tolerance`. `after` takes the
    time of a data point as it is, as PEtab does: a time a little before a
    change, e.g. `23.9999999999` for a reset at `24`, is before the change
    and is compared with the state before it. A change at the start of the
    simulation is the initial condition of the experiment and no change of
    its output: data at the start sees the state after the changes at the
    start, whatever the setting.

    `before` (default) : a data point at the time of a change after the
    start is compared with the state before the change, also at the end of
    the simulation, except the points at the start of a curve, i.e. the data
    point or points (replicates included) at `FitMapping.start`, else at the
    smallest time of the data of the mapping before the rows an error model
    leaves out, of a mapping which has data at a later time, which are
    compared with the state after the change: the start of a collection,
    e.g. a cumulative amount which starts at `0` at a reset after the start.
    A curve which starts before its data, e.g. urine collected from the dose
    whose first row is the end of the first collection at the reset, has a
    `start` of the dose and compares that row with the state before the
    reset. A curve of a single time
    is no start of a collection, e.g. a total amount at the end of a
    collection or a pre-dose trough, and is compared with the state before
    the change. The observables of a simulation, e.g. the parameters of a
    `PK` observable, are computed on its timecourse as a run has it.

    `after` : a data point at the time of a change is compared with the state
    after it, the semantics of PEtab v2, which a PEtab problem without the
    `sbmlsim` extension has.
    """

    BEFORE = "before"
    AFTER = "after"


class ObjectiveType(StrEnum):
    """What a fit minimizes.

    `least_squares` (default) : the weighted sum of squares of the residuals,
    `0.5 * sum(w * r**2)`, with the residuals of `ResidualType`, the weights of
    `WeightingPointsType` and `WeightingCurvesType` and the `LossFunctionType`.
    The spread of the data weights the points, it is data and no parameter.

    `likelihood` : the negative log-likelihood of the training data under
    the noise model of every fit mapping (`FitMapping.noise`, PEtab v2: the
    noise formula and the distribution; without one the normal noise of the
    errors of the data, see `sbmlsim.fit.petab_v2.likelihood`), i.e. the
    maximum likelihood estimate. A parameter of a noise formula, e.g. the
    standard deviation `sd_obs` of an observable, is estimated with the
    parameters of the model. The residuals, the weights and the loss function
    of the settings do not enter.

    `posterior` : the negative unnormalized log posterior, the negative
    log-likelihood minus the log density of the priors of the parameters
    (`FitParameter.prior`), i.e. the maximum a posteriori estimate.

    The likelihood is written as residuals for the least squares optimizer,
    see `sbmlsim.fit.optimization.likelihood_residuals`, so the cost of a fit
    is the negative log-likelihood or log posterior itself.
    """

    LEAST_SQUARES = "least_squares"
    LIKELIHOOD = "likelihood"
    POSTERIOR = "posterior"


#: the settings of `FitSettings.to_dict`, every one of which a stored
#: dictionary has, in the order they are written
SETTING_NAMES: tuple[str, ...] = (
    "residual",
    "parameter_scale",
    "loss_function",
    "weighting_curves",
    "weighting_points",
    "relative_tolerance",
    "absolute_tolerance",
    "initial_time_step",
    "data_at_change",
    "objective",
    "count_weighting",
    "error_model",
)


@dataclass(frozen=True)
class FitSettings:
    """Settings of a parameter fit.

    The settings decide how the residuals of an optimization problem are
    calculated, so the same settings are needed to run a fit and to report it
    afterwards. They are stored with the result of a fit and read back by the
    report, see `sbmlsim.fit.report.FitReport`.

    Attributes:
        residual: handling of the residuals.
        parameter_scale: space the optimizer searches the parameters in.
        loss_function: loss function applied to the squared residuals.
        weighting_curves: weighting of the curves (fit mappings).
        weighting_points: weighting of the data points within a curve.
        relative_tolerance: relative tolerance of the simulator.
        absolute_tolerance: absolute tolerance of the simulator, one per kind
            of state, see `sbmlsim.model.tolerances`; a float is the same for
            every kind. The default is the one of the simulator.
        initial_time_step: first step of the integrator after every start and
            change, in the time unit of the model; 0 lets the integrator
            choose it. A small positive value avoids the CVODE warning
            "t + h = t", which the estimate of the first step gives at a late
            time when the state starts from 0, e.g. a dose after a reset.
        data_at_change: whether a data point at the time of a change after the
            start is compared with the state before the change (the default,
            except the first point of a curve) or after it, see
            `DataAtChangeType`; a string is converted.
        objective: what the fit minimizes, the weighted least squares (the
            default), the negative log-likelihood of the noise models or the
            negative log posterior, see `ObjectiveType`; a string is
            converted.
        count_weighting: the weight of the data of a fit mapping whose count
            differs per row under the weighting `WeightingCurvesType.MAPPING`,
            the count of every row (the default) or the smallest count as the
            weight of the curve, see `CountWeightingType`; a string is
            converted.
        error_model: the estimated noise of every mapping without a noise
            model of its own in a fit of the likelihood or the posterior,
            `None` for the noise of the errors of the data, see
            `sbmlsim.fit.error_model`. Least squares reads no noise and
            refuses one.
    """

    residual: ResidualType = ResidualType.ABSOLUTE
    parameter_scale: ParameterScaleType = ParameterScaleType.LOG10
    loss_function: LossFunctionType = LossFunctionType.LINEAR
    # any sequence is accepted, it is normalized to a tuple so that the
    # settings are hashable and compare by value
    weighting_curves: Sequence[WeightingCurvesType] = field(default_factory=tuple)
    weighting_points: WeightingPointsType = WeightingPointsType.NO_WEIGHTING
    relative_tolerance: float = 1e-6
    absolute_tolerance: float | AbsoluteTolerance = 1e-10
    initial_time_step: float = 0.0
    data_at_change: DataAtChangeType = DataAtChangeType.BEFORE
    objective: ObjectiveType = ObjectiveType.LEAST_SQUARES
    count_weighting: CountWeightingType = CountWeightingType.ROW
    error_model: ErrorModel | None = None

    def __post_init__(self) -> None:
        """Normalize the weighting, the absolute tolerance, the data at a change and the objective.

        Raises:
            ValueError: if `data_at_change` is neither `before` nor `after`,
                the objective is no `ObjectiveType`, the count weighting no
                `CountWeightingType`, or an error model is given with least
                squares.
        """
        try:
            objective = ObjectiveType(self.objective)
        except ValueError:
            raise ValueError(
                f"'objective' is one of {[member.value for member in ObjectiveType]}, "
                f"but '{self.objective}' is given."
            ) from None
        object.__setattr__(self, "objective", objective)
        if not isinstance(self.weighting_curves, tuple):
            curves: Iterable[WeightingCurvesType] = self.weighting_curves
            object.__setattr__(self, "weighting_curves", tuple(curves))
        object.__setattr__(
            self, "absolute_tolerance", AbsoluteTolerance.of(self.absolute_tolerance)
        )
        try:
            data_at_change = DataAtChangeType(self.data_at_change)
        except ValueError:
            raise ValueError(
                f"'data_at_change' is one of "
                f"{[member.value for member in DataAtChangeType]}, but "
                f"'{self.data_at_change}' is given."
            ) from None
        object.__setattr__(self, "data_at_change", data_at_change)
        try:
            count_weighting = CountWeightingType(self.count_weighting)
        except ValueError:
            raise ValueError(
                f"'count_weighting' is one of "
                f"{[member.value for member in CountWeightingType]}, but "
                f"'{self.count_weighting}' is given."
            ) from None
        object.__setattr__(self, "count_weighting", count_weighting)
        if self.error_model is not None and objective is ObjectiveType.LEAST_SQUARES:
            raise ValueError(
                f"The error model '{self.error_model.kind}' estimates the noise of "
                f"a likelihood, and the objective '{objective.value}' reads no "
                f"noise: choose the objective 'likelihood' or 'posterior'."
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON serializable values."""
        return {
            "residual": self.residual.name,
            "parameter_scale": self.parameter_scale.name,
            "loss_function": self.loss_function.name,
            "weighting_curves": [w.name for w in self.weighting_curves],
            "weighting_points": self.weighting_points.name,
            "relative_tolerance": self.relative_tolerance,
            "absolute_tolerance": AbsoluteTolerance.of(
                self.absolute_tolerance
            ).to_dict(),
            "initial_time_step": self.initial_time_step,
            "data_at_change": self.data_at_change.value,
            "objective": self.objective.value,
            "count_weighting": self.count_weighting.value,
            "error_model": None
            if self.error_model is None
            else self.error_model.to_dict(),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> FitSettings:
        """Create settings from a dictionary, i.e., from the stored JSON.

        Args:
            d: dictionary as created by `to_dict`, with every setting.

        Returns:
            The settings.

        Raises:
            ValueError: for a dictionary which lacks a setting or has one
                which is none, e.g. the stored settings of a fit of sbmlsim
                0.62 or earlier, without `count_weighting` or with
                `variable_step_size`, which `sbmlsim.fit.records.migrate`
                rewrites.
        """
        missing = [name for name in SETTING_NAMES if name not in d]
        unknown = sorted(set(d) - set(SETTING_NAMES))
        if missing or unknown:
            problems = [
                *([f"lack {missing}"] if missing else []),
                *([f"have no settings {unknown}"] if unknown else []),
            ]
            raise ValueError(
                f"The fit settings {' and '.join(problems)}: stored settings of "
                f"an older version, rewrite them with sbmlsim.fit.records.migrate."
            )
        return FitSettings(
            residual=ResidualType[d["residual"]],
            parameter_scale=ParameterScaleType[d["parameter_scale"]],
            loss_function=LossFunctionType[d["loss_function"]],
            weighting_curves=tuple(
                WeightingCurvesType[w] for w in d["weighting_curves"]
            ),
            weighting_points=WeightingPointsType[d["weighting_points"]],
            relative_tolerance=float(d["relative_tolerance"]),
            absolute_tolerance=AbsoluteTolerance.from_dict(d["absolute_tolerance"]),
            initial_time_step=float(d["initial_time_step"]),
            data_at_change=d["data_at_change"],
            objective=d["objective"],
            count_weighting=d["count_weighting"],
            error_model=None
            if d["error_model"] is None
            else ErrorModel.from_dict(d["error_model"]),
        )

    def __str__(self) -> str:
        """Get string representation."""
        info = [f"{self.__class__.__name__}:"]
        info.extend(f"\t{key}: {value}" for key, value in self.to_dict().items())
        return "\n".join(info)
