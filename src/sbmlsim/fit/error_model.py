"""The estimated error models of the log-likelihood (#921).

The SD of the data is the known part of the noise of a measurement, an
estimated part per group of observables covers what the SD does not: the
variability between the studies and the error of the model. For a row `i` of a
mapping of the group `g` with the simulation `f_i`:

| kind | distribution | sigma |
| --- | --- | --- |
| `additive` | normal | `sqrt(SD_i^2 + a_g^2)` |
| `proportional` | normal | `sqrt(SD_i^2 + (b_g * f_i)^2)` |
| `combined` | normal | `sqrt(SD_i^2 + a_g^2 + (b_g * f_i)^2)` |
| `log` | log-normal | `sqrt(SDlog_i^2 + s_g^2)` |

`SD_i` is the standard deviation of the row as the problem resolves it (an SE
is converted with the count of its row, `SE * sqrt(n)`), 0 for a row without
an error; `SDlog_i` is the SD of the logarithm, `log(gsd_i)` of a geometric
row and `sqrt(log(1 + (SD_i / y_i)^2))` of an arithmetic SD. The parameters
`sigma_a__<group>`, `sigma_b__<group>` and `sigma_s__<group>` are parameters
of the fit, see `NoiseFitParameter`, which sbmlsim-core estimates as the noise
parameters of the document of the problem.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from sbmlsim.log import warn_once

if TYPE_CHECKING:
    from sbmlsim.fit.objects import NoiseFitParameter, NoiseModel

logger = logging.getLogger(__name__)

#: the parameters of every kind of error model, by their role: `a` the
#: additive SD, `b` the proportional SD and `s` the SD of the logarithm
ROLES: Mapping[str, tuple[str, ...]] = {
    "additive": ("a",),
    "proportional": ("b",),
    "combined": ("a", "b"),
    "log": ("s",),
}

#: the id of a noise parameter of an error model, `sigma_<role>__<group>`,
#: see `NoiseFitParameter`
NOISE_PID = re.compile(r"sigma_(a|b|s)__\w+")

#: the default bounds of a parameter, relative to the mean absolute value of the
#: data of its group for the additive `a`
DEFAULT_BOUNDS: tuple[float, float] = (1e-3, 10.0)

#: the placeholder of the known SD of a row in the noise formula
SD_PLACEHOLDER = "sd"

#: the symbol of the simulation in the noise formula of a proportional part
OBSERVABLE_SYMBOL = "f"

#: what a log-normal noise does with a row of the data which is not positive:
#: `raise` refuses training data, naming the mapping and the row, `exclude`
#: leaves the row out of the mapping, see `ErrorModel.on_nonpositive`
ON_NONPOSITIVE: tuple[str, ...] = ("raise", "exclude")

#: what a log-normal noise does with a row of a timecourse before the first
#: dose, at the start of its simulation: `keep` keeps it, `exclude` leaves the
#: row out of the mapping, see `ErrorModel.on_predose`
ON_PREDOSE: tuple[str, ...] = ("keep", "exclude")


@dataclass(frozen=True)
class ErrorModel:
    """The estimated noise of the mappings of a fit of the likelihood.

    One error model of the settings (`FitSettings.error_model`) applies to
    every mapping without a noise model of its own; a mapping chooses its own
    kind with `FitMapping(error_model=...)` and its group with
    `FitMapping(error_group=...)`, its observed quantity without one. The
    mappings of a group share their noise parameters.

    Attributes:
        kind: `additive`, `proportional`, `combined` or `log` (the default),
            see the module.
        bounds: the bounds of the parameters by their role (`a`, `b`, `s`),
            the defaults `[1e-3, 10]`, for `a` times the mean absolute value
            of the data of its group, without.
        start: the start values of the parameters by their role, the
            geometric mean of the bounds without.
        on_nonpositive: what the log-normal noise of `log` does with a row
            whose value is not positive, which it does not take: `raise` (the
            default) refuses training data, naming the mapping and the row, and
            an evaluated mapping of such data keeps the noise of its errors;
            `exclude` leaves the row out of the mapping, training and evaluated
            data alike, and logs the rows it leaves out. A predose value of 0 or
            a value below the limit of quantification entered as 0 is such a
            row: the data says it is below some limit, not its value. The other
            kinds take every value and refuse `exclude`.
        on_predose: what the log-normal noise of `log` does with a row of a
            timecourse over time before the first dose, at the start of its
            simulation (the doses of a simulation are changes at its start or
            later, and a sample at the time of a dose is taken before it; in
            the time of the data the start is shifted by the `time_shift` of
            the simulation, so the trough before the last dose of a profile of
            the last dose is no such row): `keep` (the default) keeps it, and
            `exclude` leaves the row out of the mapping, training and evaluated
            data alike, where its value is not positive or the model is 0 at
            the start for every value of the parameters, and logs the rows it
            leaves out. Before its first dose a drug without a baseline is
            exactly 0 in the model: the row holds no information on the
            parameters, and a value > 0 there (an endogenous or a dietary
            baseline the model does not describe, a carryover, the residue of
            the assay or of the digitization) has a log-likelihood which is not
            finite. The model is evaluated at the start values and at the
            middle of the bounds, a prediction of exactly 0 at both is 0 for
            every value; a baseline of the model, a dose in the observed
            compartment at the start and an effect keep their rows, which
            inform the parameters. A simulation which starts before its first
            dose (a run-in) keeps its rows before the dose, so it starts at
            the dose. The rows of a mapping of no time (a value per simulation,
            a scan over another dimension, a timecourse over another
            selection) are kept, and an evaluated mapping of which every row
            would be left out keeps them with the noise of its errors. The
            other kinds take every row and refuse `exclude`.
    """

    kind: str = "log"
    bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    start: Mapping[str, float] = field(default_factory=dict)
    on_nonpositive: str = "raise"
    on_predose: str = "keep"

    def __post_init__(self) -> None:
        """Check the kind, the bounds and the start values.

        Raises:
            ValueError: for another kind, a role of another kind, bounds which
                are not positive and ascending, a start value which is not
                positive or outside of the bounds, another `on_nonpositive` or
                `on_predose`, or `exclude` of a kind which is not `log`.
        """
        if self.kind not in ROLES:
            raise ValueError(
                f"'kind' is one of {list(ROLES)}, but '{self.kind}' is given."
            )
        if self.on_nonpositive not in ON_NONPOSITIVE:
            raise ValueError(
                f"'on_nonpositive' is one of {list(ON_NONPOSITIVE)}, but "
                f"'{self.on_nonpositive}' is given."
            )
        if self.on_nonpositive == "exclude" and self.kind != "log":
            raise ValueError(
                f"The error model '{self.kind}' takes every value of the data, "
                f"only 'log' excludes the values which are not positive."
            )
        if self.on_predose not in ON_PREDOSE:
            raise ValueError(
                f"'on_predose' is one of {list(ON_PREDOSE)}, but "
                f"'{self.on_predose}' is given."
            )
        if self.on_predose == "exclude" and self.kind != "log":
            raise ValueError(
                f"The error model '{self.kind}' takes every row of the data, "
                f"only 'log' excludes the rows before the first dose."
            )
        roles = ROLES[self.kind]
        bounds = {
            role: (float(lower), float(upper))
            for role, (lower, upper) in dict(self.bounds or {}).items()
        }
        start = {role: float(value) for role, value in dict(self.start or {}).items()}
        for role in [*bounds, *start]:
            if role not in roles:
                raise ValueError(
                    f"The error model '{self.kind}' has the parameters {list(roles)}, "
                    f"not '{role}'."
                )
        for role, (lower, upper) in bounds.items():
            if not (0.0 < lower < upper < math.inf):
                raise ValueError(
                    f"The bounds of the parameter '{role}' of the error model are "
                    f"positive, finite and ascending, but are [{lower}, {upper}]."
                )
        for role, value in start.items():
            if not (0.0 < value < math.inf):
                raise ValueError(
                    f"The start of the parameter '{role}' of the error model is "
                    f"positive and finite, but is {value}."
                )
            if role in bounds and not bounds[role][0] <= value <= bounds[role][1]:
                raise ValueError(
                    f"The start {value} of the parameter '{role}' of the error "
                    f"model is outside of its bounds {list(bounds[role])}."
                )
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "start", start)

    def __hash__(self) -> int:
        """Get the hash of the values, as the settings it is part of."""
        return hash(
            (
                self.kind,
                tuple(sorted(self.bounds.items())),
                tuple(sorted(self.start.items())),
                self.on_nonpositive,
                self.on_predose,
            )
        )

    def __str__(self) -> str:
        """Get the kind with the bounds and the starts it gives, e.g. `log, s in [0.01, 1]`.

        A model which excludes the values which are not positive ends with
        `excludes values <= 0`, one which excludes the rows before the first
        dose with `excludes predose rows`.
        """
        parts = [self.kind]
        parts.extend(
            f"{role} in [{lower:g}, {upper:g}]"
            for role, (lower, upper) in self.bounds.items()
        )
        parts.extend(f"{role} from {value:g}" for role, value in self.start.items())
        if self.excludes_nonpositive:
            parts.append("excludes values <= 0")
        if self.excludes_predose:
            parts.append("excludes predose rows")
        return ", ".join(parts)

    @property
    def roles(self) -> tuple[str, ...]:
        """Get the roles of the parameters of the kind, e.g. `("a", "b")`."""
        return ROLES[self.kind]

    @property
    def is_log(self) -> bool:
        """Check whether the noise is log-normal."""
        return self.kind == "log"

    @property
    def excludes_nonpositive(self) -> bool:
        """Check whether the rows of the data which are not positive are left out."""
        return self.on_nonpositive == "exclude"

    @property
    def excludes_predose(self) -> bool:
        """Check whether the rows before the first dose are left out."""
        return self.on_predose == "exclude"

    def formula(self, group_id: str) -> str:
        """Get the noise formula of the mappings of a group."""
        a = f"sigma_a__{group_id}^2"
        b = f"(sigma_b__{group_id}*{OBSERVABLE_SYMBOL})^2"
        s = f"sigma_s__{group_id}^2"
        terms = {"additive": [a], "proportional": [b], "combined": [a, b], "log": [s]}
        return f"sqrt({SD_PLACEHOLDER}^2 + {' + '.join(terms[self.kind])})"

    def parameter_bounds(self, role: str, scale: float) -> tuple[float, float, float]:
        """Get the bounds and the start of a parameter.

        Args:
            role: the role of the parameter.
            scale: the mean absolute value of the data of the group, which the
                default bounds of `a` are relative to.

        Returns:
            The lower bound, the upper bound and the start value.
        """
        if role in self.bounds:
            lower, upper = self.bounds[role]
        else:
            factor = scale if role == "a" else 1.0
            lower, upper = DEFAULT_BOUNDS[0] * factor, DEFAULT_BOUNDS[1] * factor
        start = self.start.get(role, math.sqrt(lower * upper))
        if not lower <= start <= upper:
            raise ValueError(
                f"The start {start} of the parameter '{role}' of the error model is "
                f"outside of its bounds [{lower}, {upper}]."
            )
        return lower, upper, start

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON values."""
        return {
            "kind": self.kind,
            "bounds": {role: list(bounds) for role, bounds in self.bounds.items()},
            "start": dict(self.start),
            "on_nonpositive": self.on_nonpositive,
            "on_predose": self.on_predose,
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> ErrorModel:
        """Create an error model of its dictionary, see `to_dict`."""
        return ErrorModel(
            kind=d["kind"],
            bounds={role: tuple(bounds) for role, bounds in d["bounds"].items()},
            start=dict(d["start"]),
            on_nonpositive=d["on_nonpositive"],
            on_predose=d["on_predose"],
        )


@dataclass(frozen=True)
class MappingNoise:
    """What decides the error group of a fit mapping, see `error_groups`.

    Attributes:
        name: `<experiment>.<mapping>`, for the errors.
        model: the error model of the mapping, `FitMapping.error_model`.
        group: the error group of the mapping, `FitMapping.error_group`.
        observable: the observed quantity, the group of a mapping without one.
        own_noise: the mapping has a noise model of its own,
            `FitMapping.noise`, which keeps it out of every group.
    """

    name: str
    model: ErrorModel | None
    group: str | None
    observable: str
    own_noise: bool


def error_groups(
    mappings: Sequence[MappingNoise], default: ErrorModel | None, opid: str
) -> dict[str, tuple[str, ErrorModel, list[int]]]:
    """Group the fit mappings by the error groups whose noise they share.

    A mapping without a noise model of its own has its error model or else the
    one of the settings (`default`); its group is its error group or else its
    observed quantity.

    Args:
        mappings: the fit mappings of a problem, in their order.
        default: the error model of the settings, `FitSettings.error_model`.
        opid: the id of the problem, for the errors.

    Returns:
        The name, the error model and the indices of the mappings of every
        group, by the id of the group (`group_id`).

    Raises:
        ValueError: for two groups of one id, or the mappings of a group with
            different error models.
    """
    groups: dict[str, tuple[str, ErrorModel, list[int]]] = {}
    for k, mapping in enumerate(mappings):
        model = mapping.model or default
        if mapping.own_noise or model is None:
            continue
        group = mapping.group or mapping.observable
        gid = group_id(group)
        name, first_model, members = groups.setdefault(gid, (group, model, []))
        if name != group:
            raise ValueError(
                f"'{opid}': the error groups '{name}' and '{group}' have "
                f"the same id '{gid}' of their noise parameters; rename one."
            )
        if model != first_model:
            first = mappings[members[0]].name
            raise ValueError(
                f"'{opid}': the error group '{group}' has the mapping "
                f"'{first}' of the error model '{first_model.kind}' "
                f"and '{mapping.name}' of the error model '{model.kind}' "
                f"({first_model} and {model}); the mappings of a group share "
                f"one error model."
            )
        members.append(k)
    return groups


def estimated_groups(
    groups: Mapping[str, tuple[str, ErrorModel, list[int]]], training: set[int]
) -> list[str]:
    """Get the groups whose noise a fit estimates, in the order of their parameters.

    A group with training data, in the order of its first mapping of any kind,
    which is the order sbmlsim-core joins their parameters in: at the first
    mapping which names a parameter a training mapping estimates.

    Args:
        groups: the groups, see `error_groups`.
        training: the indices of the training mappings.

    Returns:
        The ids of the groups.
    """
    return [
        gid
        for _, gid in sorted(
            (min(members), gid)
            for gid, (_, _, members) in groups.items()
            if any(k in training for k in members)
        )
    ]


def noise_parameter_ids(
    groups: Mapping[str, tuple[str, ErrorModel, list[int]]], estimated: Sequence[str]
) -> list[str]:
    """Get the ids of the noise parameters of the estimated groups, in their order.

    Args:
        groups: the groups, see `error_groups`.
        estimated: the ids of the groups whose noise is estimated, see
            `estimated_groups`.

    Returns:
        `sigma_<role>__<group>` of every role of the error model of every group.
    """
    return [
        f"sigma_{role}__{gid}" for gid in estimated for role in groups[gid][1].roles
    ]


def group_id(group: str) -> str:
    """Get the id of a group in the ids of its parameters, an SId.

    Every character which is no letter, digit or underscore is an underscore,
    and the underscores around are left out: `[Cve_cod]` is `Cve_cod`.

    Raises:
        ValueError: for a group of no letter or digit.
    """
    sid = re.sub(r"\W+", "_", group, flags=re.ASCII).strip("_")
    if not sid:
        raise ValueError(f"The error group '{group}' has no letter or digit.")
    return f"g_{sid}" if sid[0].isdigit() else sid


def sd_of_rows(
    model: ErrorModel,
    y: np.ndarray,
    errors: np.ndarray | None,
    measured: np.ndarray | None,
    log_errors: np.ndarray | None,
) -> np.ndarray:
    """Get the known SD of every row of a mapping, the value of the placeholder `sd`.

    Args:
        model: the error model of the mapping.
        y: the reference data.
        errors: the SD of every row as the problem resolves it, see
            `OptimizationProblem.y_errors`, `None` without errors.
        measured: which rows have an error of their own, the others have the
            largest error of their mapping in `errors` and 0 here.
        log_errors: the SD of the logarithm of every row of geometric data,
            `log(gsd)`, `None` for other data.

    Returns:
        The SD of a row, of its logarithm for a log-normal noise, 0 for a row
        without an error.
    """
    y = np.asarray(y, dtype=float)
    if errors is None:
        return np.zeros(y.size)
    known = np.ones(y.size, dtype=bool) if measured is None else np.asarray(measured)
    if model.is_log:
        sd = (
            np.asarray(log_errors, dtype=float)
            if log_errors is not None
            else np.sqrt(np.log1p((np.asarray(errors, dtype=float) / y) ** 2))
        )
    else:
        # the SD of a geometric row is the one of its log-normal distribution
        sd = np.asarray(errors, dtype=float)
    return np.where(known, sd, 0.0)


def noise_model(
    model: ErrorModel,
    group: str,
    sd: Sequence[float] | np.ndarray,
    parameters: Sequence[NoiseFitParameter],
) -> NoiseModel:
    """Get the noise model of a mapping of a group of an error model.

    Args:
        model: the error model of the group.
        group: the id of the group, see `group_id`.
        sd: the known SD of every row, see `sd_of_rows`.
        parameters: the parameters of the group.

    Returns:
        The noise model, with the parameters of the group as estimated noise
        parameters.
    """
    from sbmlsim.fit.objects import NoiseDistribution, NoiseModel, NoiseParameter

    formula = model.formula(group)
    return NoiseModel(
        formula=formula,
        distribution=NoiseDistribution.LOG_NORMAL
        if model.is_log
        else NoiseDistribution.NORMAL,
        placeholders=(SD_PLACEHOLDER,),
        placeholder_values=tuple((float(value),) for value in sd),
        parameters=tuple(
            NoiseParameter(
                pid=parameter.pid,
                value=float(parameter.start_value),  # ty: ignore[invalid-argument-type]
                estimate=True,
                lower_bound=parameter.lower_bound,
                upper_bound=parameter.upper_bound,
                scale=parameter.scale,
            )
            for parameter in parameters
        ),
        observable=OBSERVABLE_SYMBOL if "b" in model.roles else None,
    )


# ----------------------------------------------------------------------------
# the fitted noise of the observations, the prediction bands of a run
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ErrorGroup:
    """An error group of a fit with the observables of its mappings.

    The result of a fit stores it (`OptimizationResult.error_groups`), so the
    noise of the observations a group estimated is found for a curve of the
    same observable, see `FittedNoise`.

    Attributes:
        group: the id of the group, the one in the ids of its parameters.
        name: the name of the group, its observed quantity without an
            `error_group`.
        kind: the kind of its error model.
        observables: the experiment and the observed quantity (`yid`) of
            every mapping of the group, without repeats, in their order.
    """

    group: str
    name: str
    kind: str
    observables: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON values."""
        return {
            "group": self.group,
            "name": self.name,
            "kind": self.kind,
            "observables": [
                {"experiment": experiment, "yid": yid}
                for experiment, yid in self.observables
            ],
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> ErrorGroup:
        """Create an error group of its dictionary, see `to_dict`."""
        return ErrorGroup(
            group=d["group"],
            name=d["name"],
            kind=d["kind"],
            observables=tuple(
                (str(o["experiment"]), str(o["yid"])) for o in d["observables"]
            ),
        )


@dataclass(frozen=True)
class ObservationNoise:
    """The fitted noise of the observations of an error group.

    The parameters of the kind at their fitted values, see the module; a
    parameter the kind has not is 0. It is the estimated part of the noise
    alone, without the known SD of a row of data (`SD_i`), which no
    prediction of a new observation has. The prediction band of a curve over the
    draws of the fitted parameters is the quantiles of the mixture of this
    noise over the draws (`prediction_band`).

    Attributes:
        kind: the kind of the error model.
        a: the additive SD, in `unit`.
        b: the proportional SD.
        s: the SD of the logarithm.
        unit: the unit of `a`, the one of the data of the group, `None` for a
            kind without `a`.
        group: the id of the error group.
        fit: the id of the fit which estimated it.
    """

    kind: str
    a: float = 0.0
    b: float = 0.0
    s: float = 0.0
    unit: str | None = None
    group: str = ""
    fit: str = ""

    def __post_init__(self) -> None:
        """Check the kind and its parameters.

        Raises:
            ValueError: for another kind, or a parameter of the kind which is
                negative or not finite.
        """
        if self.kind not in ROLES:
            raise ValueError(
                f"'kind' is one of {list(ROLES)}, but '{self.kind}' is given."
            )
        for role in ROLES[self.kind]:
            value = getattr(self, role)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"The parameter '{role}' of the noise of the error group "
                    f"'{self.group}' is finite and not negative, not {value}."
                )

    def in_unit(
        self, unit: Any, quantity: Callable[[float, Any], Any]
    ) -> ObservationNoise:
        """Get the noise with `a` in another unit.

        Args:
            unit: the unit of the values the band is of (a text or a unit of
                pint), `None` for the unit of `a`.
            quantity: makes a quantity of pint of a value and a unit, one which
                knows both units, e.g. `SBMLModel.Q` with the unit ids of a
                model.

        Returns:
            The noise itself for a kind without `a` or the same unit.

        Raises:
            ValueError: naming both units, for units of other dimensions.
        """
        if "a" not in ROLES[self.kind] or unit is None or unit == self.unit:
            return self
        try:
            a = quantity(self.a, self.unit or "dimensionless").to(unit).magnitude
        except Exception as err:  # pint raises several kinds
            raise ValueError(
                f"The additive noise of the error group '{self.group}' is in "
                f"'{self.unit}', which is no unit of the values in '{unit}': {err}"
            ) from err
        return ObservationNoise(
            kind=self.kind,
            a=float(a),
            b=self.b,
            s=self.s,
            unit=str(unit),
            group=self.group,
            fit=self.fit,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to the noise of a bundle and of an answer: kind, parameters, group and fit."""
        return {
            "kind": self.kind,
            "a": self.a,
            "b": self.b,
            "s": self.s,
            "group": self.group,
            "fit": self.fit,
        }

    def sample(self, values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Draw one observation per simulated value, independently at each point.

        Apply a derived readout to the returned observations. For example, a
        percent change of a ratio takes its log noise on the positive ratio.

        Args:
            values: simulated values of the fitted observable, in the unit of
                the additive SD where applicable. Any array shape is accepted.
            rng: random generator for the observation errors.

        Returns:
            Observations of the same shape. Missing values stay missing and
            nonpositive values under log noise give NaN, as in `prediction_band`.
        """
        values = np.asarray(values, dtype=float)
        errors = rng.standard_normal(values.shape)
        if self.kind == "log":
            return np.where(values > 0, values, np.nan) * np.exp(self.s * errors)
        if self.kind == "additive":
            return values + self.a * errors
        proportional = self.b * np.abs(values)
        sd = np.hypot(self.a, proportional) if self.kind == "combined" else proportional
        return values + sd * errors

    def prediction_band(
        self, values: np.ndarray, quantiles: tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get the prediction band of the observations of draws.

        The quantiles of the mixture of the noise over the draws, exact roots
        of its distribution function, the kernel `prediction_band` of
        sbmlsim-core (`sbmlsim_core.stats`), whose bits the panel endpoint of
        a page answers as well. A draw which is `NaN` (it did not integrate)
        and, for `log`, one which is not positive is no member; a time without
        a member is `NaN`.

        Args:
            values: the values of the draws, of the shape `(..., draws)`.
            quantiles: the lower and the upper quantile, each in `(0, 1)`.

        Returns:
            The lower and the upper end, of the shape `(...)`.
        """
        from sbmlsim.engine import core_module

        values = np.asarray(values, dtype=float)
        shape = values.shape[:-1]
        draws = values.shape[-1]
        # the kernel takes the draws by the times
        matrix = values.reshape(-1, draws).T
        band = core_module("stats").prediction_band(
            np.ascontiguousarray(matrix),
            self.kind,
            [float(quantiles[0]), float(quantiles[1])],
            a=self.a,
            b=self.b,
            s=self.s,
        )
        return band[0].reshape(shape), band[1].reshape(shape)


@dataclass(frozen=True)
class FittedNoise:
    """The fitted noise of the observables of the adopted fits of a project.

    The noise of a curve is the one of the error group of its observable: the
    group of the experiment and the observed quantity (`yid`) of a mapping,
    else the one group of the observed quantity in any experiment (e.g. of an
    experiment of the validation), else none. The quantity is the selection
    as written, so a quantity which an experiment defines on its own (e.g. an
    output of the same name in two experiments) takes the group of the other
    experiment where its own has none. An observable of two groups
    (two fits, or a quantity whose mappings name other error groups) is
    ambiguous and has none, with a warning once per process and observable
    (`sbmlsim.log.warn_once`), as is a curve of no fitted error model: it
    gets no prediction band.

    Attributes:
        entries: the experiment, the observed quantity and the noise of every
            observable of an error group.
        project: the name of the project of the adopted fits, which the
            warnings name, empty without one.
    """

    entries: tuple[tuple[str, str, ObservationNoise], ...] = ()
    project: str = ""

    def __bool__(self) -> bool:
        """Check whether a fit estimated the noise of any observable."""
        return bool(self.entries)

    def of(self, yid: str, experiment: str | None = None) -> ObservationNoise | None:
        """Get the noise of the observations of an observable.

        Args:
            yid: the observed quantity, e.g. `[Cve_mid]`.
            experiment: the id of the experiment of the curve, `None` for a
                curve of no experiment (a panel).

        Returns:
            The noise, `None` without one or for an ambiguous observable.
        """
        own = {
            noise
            for e, y, noise in self.entries
            if y == yid and experiment is not None and e == experiment
        }
        found = own or {noise for _, y, noise in self.entries if y == yid}
        if len(found) == 1:
            return next(iter(found))
        if len(found) > 1:
            groups = sorted(f"{n.fit}/{n.group}" for n in found)
            warn_once(
                logger,
                "The observable '%s'%s%s is in the error groups %s, it has no "
                "prediction band: one group of its observations is needed.",
                yid,
                "" if experiment is None else f" of '{experiment}'",
                f" of the project '{self.project}'" if self.project else "",
                groups,
            )
        return None
